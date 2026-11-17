#!/usr/bin/env python3
"""Replay an independently generated GPM/oracle corpus through standalone.

The corpus is the cases.tsv directory emitted by IMRMLP_NATIVE_GPM=1
generate_native_test_models. IMR-MLP is needed to generate the oracle, not to
build or run this script or the candidate plugin.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import shlex
from process_run import run_logged
from precision_policy import MODES, metrics as precision_metrics, dump_volume


def root_node(path):
    with Path(path).open('rb') as stream:
        header = stream.read(64)
        manifest = json.loads(stream.read(struct.unpack_from('<Q', header, 16)[0]))
    return manifest['models'][manifest['root_model']]


def compare(expected, actual, label, atol=1e-8, rtol=2e-9):
    if len(expected) != len(actual):
        raise AssertionError(f'{label}: output dimensions differ')
    for i, (left, right) in enumerate(zip(expected, actual)):
        if isinstance(left, list):
            compare(left, right, f'{label}/row{i}', atol, rtol)
        elif not math.isfinite(right) or abs(left - right) > atol + rtol * abs(left):
            raise AssertionError(f'{label}/{i}: {left:.17g} != {right:.17g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=MODES, default='fp64')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument('--style', default='mlip/opt')
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--rank-wrapper', default='')
    parser.add_argument('--pair-options', default='')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--ranks', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--types', nargs='+')
    parser.add_argument('--names', nargs='+')
    parser.add_argument(
        '--global-only',
        action='store_true',
        help='Request global E/F/W without per-atom energy or virial tallies',
    )
    parser.add_argument(
        '--backend-reference', type=Path, help='Completed full-output FP64 suite on this backend'
    )
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if args.precision != 'fp64':
        if args.style != 'mlip/gpudirect':
            parser.error('reduced precision requires mlip/gpudirect')
        if 'precision' in args.pair_options.split():
            parser.error('use --precision instead of a precision pair option')
        args.pair_options += ' precision ' + args.precision
    args.work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    results = []
    with (args.models / 'cases.tsv').open() as stream:
        cases = list(csv.DictReader(stream, delimiter='\t'))
    for case in cases:
        if args.names and case['name'] not in args.names:
            continue
        model = args.models / Path(case['model']).name
        node = root_node(model)
        if args.types and node['type'] not in args.types:
            continue
        if args.types and node.get('configuration', {}).get('metadata', {}).get('long_range'):
            continue
        for ranks in args.ranks:
            directory = args.work / f'{case["name"]}-{case["geometry"]}-{ranks}'
            directory.mkdir()
            box = (
                'prism 0 12 0 12 0 12 1.1 -0.7 0.8'
                if case['geometry'] == 'triclinic'
                else 'block 0 12 0 12 0 12'
            )
            positions = (
                ['6 6 6', '8 6 6', '4 6 6']
                if case['geometry'] == 'tie'
                else ['2 2 2', '4.4 2.6 2.5', '7.1 2.8 2.9']
            )
            if case['geometry'] == 'four_rank':
                positions = ['1.5 2 2', '4.5 2.6 2.5', '7.5 2.8 2.9', '10.5 3.1 3.3']
            script = []
            if args.plugin:
                script.append(f'plugin load {args.plugin.resolve()}')
            script += [
                'units metal',
                'atom_style charge',
                'boundary ' + ('f f f' if case['geometry'] == 'cluster' else 'p p p'),
                'newton on',
                'processors * 1 1',
            ]
            if args.style.endswith('/omp'):
                script.append(f'package omp {args.threads}')
            script += [f'region box {box} units box', 'create_box 2 box']
            script += [
                f'create_atoms {2 if i % 2 == 0 else 1} single {p} units box'
                for i, p in enumerate(positions)
            ]
            script += [
                'mass * 27',
                'set atom 1 charge 0.2',
                'set atom 2 charge -0.1',
                'set atom 3 charge 0.2',
                f'pair_style {args.style} {args.pair_options}',
                f'pair_coeff * * {model.resolve()} 0 1',
                'compute pressure all pressure NULL pair',
            ]
            columns = 'id fx fy fz'
            if not args.global_only:
                script += ['compute energy all pe/atom', 'compute stress all stress/atom NULL pair']
                columns += ' c_energy ' + ' '.join(f'c_stress[{i}]' for i in range(1, 7))
            if int(case['charges']) and not args.global_only:
                script.append('compute charge all mlip/standalone/charge')
                columns += ' c_charge'
            channels = int(case['channels'])
            if channels and not args.global_only:
                script.append('compute latent all mlip/standalone/latent')
                columns += (
                    ' c_latent'
                    if channels == 1
                    else ' ' + ' '.join(f'c_latent[{i}]' for i in range(1, channels + 1))
                )
            columns += ' q'
            thermo = 'step pe'
            if args.global_only:
                thermo += ' ' + ' '.join(f'c_pressure[{i}]' for i in range(1, 7))
            script += ['thermo 1', 'thermo_style custom ' + thermo, 'run 0', 'variable e equal pe']
            for i in range(1, 7):
                script.append(f'variable w{i} equal c_pressure[{i}]*vol/1.6021765e6')
            metrics = directory / 'global.txt'
            dump = directory / 'atoms.dump'
            script += [
                'print "${e} '
                + ' '.join('${w' + str(i) + '}' for i in range(1, 7))
                + f'" file {metrics.resolve()} screen no',
                f'write_dump all custom {dump.resolve()} {columns} modify sort id format float %.17g',
            ]
            source = directory / 'in.family'
            source.write_text('\n'.join(script) + '\n')
            command = (
                shlex.split(args.mpiexec)
                + ['-n', str(ranks)]
                + shlex.split(args.rank_wrapper)
                + [str(args.lmp.resolve()), '-log', 'none', '-in', str(source.resolve())]
            )
            run = run_logged(command, env, directory / 'run.log', 180)
            (directory / 'run.log').write_text(run.stdout)
            if run.returncode:
                raise RuntimeError(run.stdout)
            reference = (args.models / Path(case['reference']).name).read_text().splitlines()
            reference_global = list(map(float, reference[0].split()))
            actual_global = list(map(float, metrics.read_text().split()))
            if args.precision == 'fp64':
                compare(reference_global, actual_global, str(directory))
            lines = dump.read_text().splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith('ITEM: ATOMS')) + 1
            rows = [list(map(float, line.split())) for line in lines[start:]]
            for row in rows:
                original_charge = {
                    1: 0.2,
                    2: -0.1,
                    3: 0.2,
                }.get(int(row[0]), 0.0)
                if abs(row.pop() - original_charge) > 1e-14:
                    raise AssertionError('Predicted charges changed atom->q')
                if not args.global_only:
                    for i in range(5, 11):
                        row[i] /= -1.6021765e6
            expected = [list(map(float, line.split())) for line in reference[1:]]
            count = 4 if args.global_only else 11
            accuracy = None
            if args.precision == 'fp64':
                compare([r[:count] for r in expected], [r[:count] for r in rows], str(directory))
                if not args.global_only:
                    compare(
                        [r[11:] for r in expected],
                        [r[11:] for r in rows],
                        str(directory) + '/observables',
                        1e-10,
                        1e-9,
                    )
            else:
                accuracy = precision_metrics(
                    reference_global,
                    actual_global,
                    expected,
                    rows,
                    args.precision,
                    args.global_only,
                    volume=dump_volume(dump),
                )
            if accuracy and args.backend_reference:
                frozen = args.backend_reference / directory.name
                global_file = frozen / 'global.txt'
                atom_file = frozen / 'atoms.dump'
                backend_global = list(map(float, global_file.read_text().split()))
                lines = atom_file.read_text().splitlines()
                at = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
                backend_rows = [
                    list(map(float, l.split()))[:-1] for l in lines[at:]
                ]  # original atom charge
                for row in backend_rows:
                    for i in range(5, 11):
                        row[i] /= -1.6021765e6
                backend = precision_metrics(
                    backend_global,
                    actual_global,
                    backend_rows,
                    rows,
                    args.precision,
                    args.global_only,
                    volume=dump_volume(dump),
                )
                backend['reference_sha256'] = {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [global_file, atom_file]
                }
                accuracy['backend_fp64'] = backend
                accuracy['checks']['backend_fp64'] = backend['passed']
                accuracy['passed'] = all(accuracy['checks'].values())
            results.append(
                dict(
                    name=case['name'],
                    geometry=case['geometry'],
                    ranks=ranks,
                    output='global' if args.global_only else 'full',
                    precision=args.precision,
                    accuracy=accuracy,
                )
            )
            (args.work / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    if not results:
        raise AssertionError('No cases selected')
    failures = [r for r in results if r['accuracy'] and not r['accuracy']['passed']]
    print(
        json.dumps(
            dict(
                comparisons=len(results),
                style=args.style,
                precision=args.precision,
                failed=len(failures),
            )
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
