#!/usr/bin/env python3
"""Three-step coordinate and six cell-strain finite differences in real LAMMPS."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
from family_lifecycle import definitions, snapshot, read
from process_run import run_logged
from precision_policy import MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', choices=MODES, default='fp64')
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--lmp', type=Path, required=True)
    p.add_argument('--plugin', type=Path)
    p.add_argument('--style', default='mlip/opt')
    p.add_argument('--options', default='')
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', default='')
    p.add_argument('--ranks', type=int, default=1)
    p.add_argument('--names', nargs='+')
    p.add_argument('--work', type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    if a.precision != 'fp64':
        if a.style != 'mlip/gpudirect' or 'precision' in a.options.split():
            p.error('use --precision with mlip/gpudirect')
        a.options += ' precision ' + a.precision
    steps = [2e-4, 1e-4, 5e-5] if a.precision == 'fp64' else [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    threshold = 2e-7 if a.precision == 'fp64' else (1e-3 if a.precision == 'fp32' else 1e-4)
    with (a.models / 'cases.tsv').open() as stream:
        cases = [
            c
            for c in csv.DictReader(stream, delimiter='\t')
            if c['geometry'] == 'triclinic' and (not a.names or c['name'] in a.names)
        ]
    axes = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    cell = [[12.0, 0.0, 0.0], [1.1, 12.0, 0.0], [-0.7, 0.8, 12.0]]
    positions = [[2.0, 2.0, 2.0], [4.4, 2.6, 2.5], [7.1, 2.8, 2.9]]
    results = []
    for case in cases:
        name = case['name']
        folder = (a.work / name).resolve()
        folder.mkdir()
        commands = [f'plugin load {a.plugin.resolve()}'] if a.plugin else []
        commands += [
            'units metal',
            'atom_style charge',
            'boundary p p p',
            'newton on',
            'processors * 1 1',
            'region box prism 0 12 0 12 0 12 1.1 -0.7 0.8 units box',
            'create_box 2 box',
        ]
        commands += [
            f'create_atoms {2 if i % 2 == 0 else 1} single ' + ' '.join(map(str, r)) + ' units box'
            for i, r in enumerate(positions)
        ]
        commands += [
            'mass * 27',
            f'pair_style {a.style} {a.options}',
            f'pair_coeff * * {(a.models / Path(case["model"]).name).resolve()} 0 1',
        ]
        define, columns, _ = definitions(case, False)
        commands += define + snapshot(folder, 'reference', columns)
        for degree in range(9):
            for step, h in enumerate(steps):
                for side, sign in enumerate([-1, 1]):
                    delta = h * sign
                    c = [r[:] for r in cell]
                    x = [r[:] for r in positions]
                    if degree < 3:
                        x[0][degree] += delta
                    else:
                        dest, src = axes[degree - 3]
                        for r in c:
                            r[dest] += delta * r[src]
                        for r in x:
                            r[dest] += delta * r[src]
                    commands += [
                        f'change_box all x final 0 {c[0][0]:.17g} y final 0 {c[1][1]:.17g} z final 0 {c[2][2]:.17g} xy final {c[1][0]:.17g} xz final {c[2][0]:.17g} yz final {c[2][1]:.17g} units box'
                    ]
                    commands += [
                        f'set atom {i + 1} x {r[0]:.17g} y {r[1]:.17g} z {r[2]:.17g}'
                        for i, r in enumerate(x)
                    ]
                    commands += [
                        'run 0',
                        f'print "$(pe:%.17g)" file {folder}/d{degree}-h{step}-s{side}.energy screen no',
                    ]
        source = folder / 'in.differences'
        source.write_text('\n'.join(commands) + '\n')
        command = (
            shlex.split(a.mpiexec)
            + ['-n', str(a.ranks)]
            + shlex.split(a.rank_wrapper)
            + [str(a.lmp.resolve()), '-log', 'none', '-in', str(source)]
        )
        run = run_logged(command, dict(os.environ, OMP_NUM_THREADS='1'), folder / 'run.log', 300)
        (folder / 'run.log').write_text(run.stdout)
        if run.returncode:
            raise RuntimeError(str(folder) + '\n' + run.stdout[-4000:])
        global_values, rows = read(folder, 'reference')
        analytic = rows[0][1:4] + global_values[1:7]
        errors = []
        for degree, reference in enumerate(analytic):
            samples = []
            for step, h in enumerate(steps):
                values = [
                    float((folder / f'd{degree}-h{step}-s{s}.energy').read_text()) for s in [0, 1]
                ]
                derivative = -(values[1] - values[0]) / (2 * h)
                samples.append(
                    dict(
                        h=h,
                        derivative=derivative,
                        error=abs(derivative - reference) / (1 + abs(reference)),
                    )
                )
            if min(v['error'] for v in samples) > threshold:
                raise AssertionError(f'{name} degree {degree}: {reference}, {samples}')
            errors.append(dict(analytic=reference, samples=samples))
        results.append(dict(name=name, precision=a.precision, threshold=threshold, errors=errors))
        (a.work / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    if not results:
        raise RuntimeError('No cases selected')
    print(json.dumps(dict(models=len(results), directions=9, step_lengths=len(steps))))


if __name__ == '__main__':
    main()
