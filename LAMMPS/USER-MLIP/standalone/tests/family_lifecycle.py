#!/usr/bin/env python3
"""Compare evolving standalone states and cross-rank restarts to native LAMMPS."""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
from family_regression import compare
from process_run import run_logged
from precision_policy import MODES, metrics, dump_volume

P = 1.6021765e6


def definitions(case, native):
    commands = [
        'compute energy all pe/atom',
        'compute stress all stress/atom NULL pair',
        'compute pressure all pressure NULL pair',
    ]
    columns = ['id', 'fx', 'fy', 'fz', 'c_energy'] + [f'c_stress[{i}]' for i in range(1, 7)]
    prefix = 'mlip/native' if native else 'mlip/standalone'
    names = ['energy', 'stress', 'pressure']
    if int(case['charges']):
        commands += [f'compute charge all {prefix}/charge']
        columns += ['c_charge']
        names += ['charge']
    channels = int(case['channels'])
    if channels:
        commands += [f'compute latent all {prefix}/latent']
        names += ['latent']
        columns += (
            ['c_latent'] if channels == 1 else [f'c_latent[{i}]' for i in range(1, channels + 1)]
        )
    commands += ['thermo 1', 'thermo_style custom step pe', 'thermo_modify format float %.17g']
    return commands, columns, names


def snapshot(path, stage, columns):
    values = ['$(pe:%.17g)'] + [f'$(c_pressure[{i}]*vol/{P}:%.17g)' for i in range(1, 7)]
    return [
        'run 0',
        f'print "{" ".join(values)}" file {path}/{stage}.global screen no',
        f'write_dump all custom {path}/{stage}.dump {" ".join(columns)} modify sort id format float %.17g',
    ]


def read(path, stage):
    global_values = list(map(float, (path / (stage + '.global')).read_text().split()))
    lines = (path / (stage + '.dump')).read_text().splitlines()
    at = next(i for i, v in enumerate(lines) if v.startswith('ITEM: ATOMS')) + 1
    rows = [list(map(float, v.split())) for v in lines[at:]]
    for row in rows:
        for c in range(5, 11):
            row[c] /= -P
    return global_values, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--precision', choices=MODES, default='fp64')
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--lmp', type=Path, required=True)
    p.add_argument('--native-style', default='mlip/native', choices=['mlip/native', 'mlip/opt'])
    p.add_argument('--native-lmp', type=Path, required=True)
    p.add_argument('--plugin', type=Path)
    p.add_argument('--native-plugin', type=Path)
    p.add_argument('--style', default='mlip/opt')
    p.add_argument('--options', default='')
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', default='')
    p.add_argument('--ranks', type=int, default=4)
    p.add_argument('--restart-ranks', type=int, default=1)
    p.add_argument('--names', nargs='+')
    p.add_argument('--work', type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    if a.precision != 'fp64':
        if a.style != 'mlip/gpudirect' or 'precision' in a.options.split():
            p.error('use --precision with mlip/gpudirect')
        a.options += ' precision ' + a.precision
    cases = {}
    with (a.models / 'cases.tsv').open() as stream:
        for case in csv.DictReader(stream, delimiter='\t'):
            if case['geometry'] == 'orthogonal' and (not a.names or case['name'] in a.names):
                cases[case['name']] = case
    results = []
    stages = ['initial', 'migration_sort', 'types', 'cell', 'insert', 'delete', 'reload', 'restart']
    for name, case in cases.items():
        outputs = []
        for native in (True, False):
            folder = (a.work / (name + ('-native' if native else '-candidate'))).resolve()
            folder.mkdir()
            model = (a.models / Path(case['model']).name).resolve()
            style = a.native_style if native else a.style
            options = (
                ('device cpu precision fp64' if a.native_style == 'mlip/native' else '')
                if native
                else a.options
            )
            pair = [f'pair_style {style} {options}', f'pair_coeff * * {model} 0 1']
            define, columns, computes = definitions(
                case, native and a.native_style == 'mlip/native'
            )
            plugin = a.native_plugin if native else a.plugin
            prefix = [f'plugin load {plugin.resolve()}'] if plugin else []
            script = (
                prefix
                + [
                    'units metal',
                    'atom_style charge',
                    'boundary p p p',
                    'newton on',
                    'processors * 1 1',
                    'region box prism 0 12 0 12 0 12 1.1 -0.7 0.8 units box',
                    'create_box 2 box',
                    'create_atoms 2 single 2 2 2 units box',
                    'create_atoms 1 single 4.4 2.6 2.5 units box',
                    'create_atoms 2 single 7.1 2.8 2.9 units box',
                    'mass * 27',
                    'set atom 1 charge 0.2',
                    'set atom 2 charge -0.1',
                    'set atom 3 charge 0.5',
                    'atom_modify sort 1 0.5',
                    'neighbor 0.3 bin',
                    'neigh_modify every 1 delay 0 check yes',
                ]
                + pair
                + define
            )
            changes = [
                [],
                ['group moving id 1', 'displace_atoms moving move 6 0 0 units box', 'run 1'],
                ['set atom 2 type 2'],
                ['change_box all x scale 1.07 xy delta 0.1 remap units box'],
                ['create_atoms 1 single 3.2 5.5 4.1 units box'],
                ['group remove id 3', 'delete_atoms group remove compress no'],
                [f'uncompute {v}' for v in computes]
                + ['pair_style zero 1.0', 'pair_coeff * *']
                + pair
                + define,
            ]
            for stage, mutation in zip(stages, changes):
                script += mutation + snapshot(folder, stage, columns)
            script += [f'write_restart {folder}/state.restart']
            resume = (
                prefix
                + ['processors * 1 1', f'read_restart {folder}/state.restart']
                + define
                + snapshot(folder, 'restart', columns)
            )
            lmp = (a.native_lmp if native else a.lmp).resolve()
            for label, lines, ranks in [
                ('evolving', script, a.ranks),
                ('resume', resume, a.restart_ranks),
            ]:
                source = folder / ('in.' + label)
                source.write_text('\n'.join(lines) + '\n')
                command = (
                    shlex.split(a.mpiexec)
                    + ['-n', str(ranks)]
                    + shlex.split(a.rank_wrapper)
                    + [str(lmp), '-log', 'none', '-in', str(source)]
                )
                run = run_logged(
                    command, dict(os.environ, OMP_NUM_THREADS='1'), folder / (label + '.log'), 240
                )
                (folder / (label + '.log')).write_text(run.stdout)
                if run.returncode:
                    raise RuntimeError(str(folder) + '\n' + run.stdout[-5000:])
            outputs.append({stage: read(folder, stage) for stage in stages})
        for stage in stages:
            expected, actual = outputs[0][stage], outputs[1][stage]
            if a.precision != 'fp64':
                result = metrics(
                    expected[0],
                    actual[0],
                    expected[1],
                    actual[1],
                    a.precision,
                    volume=dump_volume(folder / (stage + '.dump')),
                )
                (a.work / (name + '-' + stage + '-accuracy.json')).write_text(
                    json.dumps(result, indent=2) + '\n'
                )
                if not result['passed']:
                    raise AssertionError(name + '/' + stage + ': ' + str(result))
                continue
            compare(expected[0], actual[0], name + '/' + stage + '/global')
            compare(
                [r[:11] for r in expected[1]],
                [r[:11] for r in actual[1]],
                name + '/' + stage + '/atoms',
            )
            compare(
                [r[11:] for r in expected[1]],
                [r[11:] for r in actual[1]],
                name + '/' + stage + '/observables',
                1e-10,
                1e-9,
            )
        if a.precision == 'fp64':
            compare(outputs[1]['reload'][0], outputs[1]['restart'][0], name + '/restart-continuity')
        else:
            left, right = outputs[1]['reload'], outputs[1]['restart']
            if not metrics(
                left[0],
                right[0],
                left[1],
                right[1],
                a.precision,
                volume=dump_volume(folder / 'restart.dump'),
            )['passed']:
                raise AssertionError(name + '/restart-continuity')
        results.append(
            dict(
                name=name,
                precision=a.precision,
                stages=len(stages),
                ranks=a.ranks,
                restart_ranks=a.restart_ranks,
            )
        )
        (a.work / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    if not results:
        raise RuntimeError('No cases selected')
    print(json.dumps(dict(models=len(results), stages=len(results) * len(stages))))


if __name__ == '__main__':
    main()
