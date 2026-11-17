#!/usr/bin/env python3
"""Record independent model/mode/backend acceptance from a frozen package.

Run inside an allocation. A rank wrapper may restrict each MPI rank to its own
allocated accelerator. Failed suites remain failed; this runner never substitutes
another precision/device, or counts an unavailable GPU as a pass.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import threading


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', required=True, choices=['cuda', 'hip'])
    p.add_argument('--lmp', type=Path, required=True)
    p.add_argument('--plugin-lmp', type=Path)
    p.add_argument('--plugin', type=Path)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--radial-models', type=Path)
    p.add_argument('--stable-models', type=Path)
    p.add_argument('--native-lmp', type=Path)
    p.add_argument('--native-plugin', type=Path)
    p.add_argument('--native-style', choices=['mlip/native', 'mlip/opt'], default='mlip/native')
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', default='')
    p.add_argument('--ranks', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument(
        '--precision',
        nargs='+',
        choices=['mixed', 'mixed-compute', 'fp32'],
        default=['mixed', 'mixed-compute', 'fp32'],
    )
    p.add_argument(
        '--suites',
        nargs='+',
        choices=['static', 'radial', 'plugin', 'lifecycle', 'differences', 'geometry', 'dynamics'],
        default=['static', 'radial', 'plugin', 'lifecycle', 'differences', 'geometry', 'dynamics'],
    )
    p.add_argument('--work', type=Path, required=True)
    p.add_argument(
        '--jobs',
        type=int,
        default=1,
        help='Concurrent suites within the existing allocation; reserve CPUs and memory for every MPI process',
    )
    a = p.parse_args()
    if any(r < 1 for r in a.ranks):
        p.error('ranks must be positive')
    if a.jobs < 1:
        p.error('jobs must be positive')
    for suite, needed in [
        ('radial', a.radial_models),
        ('dynamics', a.stable_models),
        ('plugin', a.plugin and a.plugin_lmp),
        ('lifecycle', a.native_lmp),
    ]:
        if suite in a.suites and not needed:
            p.error(suite + ' requires its explicit inputs')
    tests = Path(__file__).resolve().parent
    a.work.mkdir(parents=True, exist_ok=False)
    paths = {a.lmp.resolve(), *tests.glob('*.py')}
    for path in [a.plugin, a.plugin_lmp, a.native_lmp, a.native_plugin]:
        if path:
            paths.add(path.resolve())
    for folder in [a.models, a.radial_models, a.stable_models]:
        if folder:
            paths.update(f.resolve() for f in folder.rglob('*') if f.is_file())
    record = tests.parent.parent / 'source-record.json'
    if record.exists():
        paths.add(record)
    freeze = dict(
        host=socket.gethostname(),
        backend=a.backend,
        ranks=a.ranks,
        precision=a.precision,
        suites=a.suites,
        jobs=a.jobs,
        files={str(f): digest(f) for f in sorted(paths)},
        environment={
            k: os.environ.get(k)
            for k in [
                'SLURM_JOB_ID',
                'CUDA_VISIBLE_DEVICES',
                'HIP_VISIBLE_DEVICES',
                'ROCR_VISIBLE_DEVICES',
            ]
        },
    )
    (a.work / 'freeze.json').write_text(json.dumps(freeze, indent=2) + '\n')
    results = []
    status_lock = threading.Lock()
    common = ['--mpiexec', a.mpiexec, '--rank-wrapper', a.rank_wrapper]

    def verify_inputs():
        changed = [
            name for name, expected in freeze['files'].items() if digest(Path(name)) != expected
        ]
        if changed:
            (a.work / 'invalidated.json').write_text(
                json.dumps(dict(changed_files=changed), indent=2) + '\n'
            )
            raise RuntimeError('Frozen acceptance inputs changed: ' + ', '.join(changed))

    def run(label, script, options, plugin=False):
        verify_inputs()
        binary = a.plugin_lmp if plugin else a.lmp
        cmd = [sys.executable, str(tests / script), '--lmp', str(binary.resolve())] + common
        if plugin:
            cmd += ['--plugin', str(a.plugin.resolve())]
        cmd += options + ['--work', str((a.work / label).resolve())]
        start = time.time()
        env = dict(os.environ, IMRMLP_REQUIRE_GPU='1', OMP_NUM_THREADS='1')
        with (a.work / (label + '.log')).open('w') as log:
            process = subprocess.Popen(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = process.wait(timeout=14400)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124
        with status_lock:
            results.append(
                dict(label=label, command=cmd, returncode=code, seconds=time.time() - start)
            )
            temporary = a.work / 'status.json.tmp'
            temporary.write_text(json.dumps(results, indent=2) + '\n')
            temporary.replace(a.work / 'status.json')
            print(label, code, flush=True)
        verify_inputs()

    pair = ['--style', 'mlip/gpudirect', '--pair-options', 'device ' + a.backend]
    ranks = ['--ranks'] + [str(r) for r in a.ranks]

    def parallel(tasks):
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            # Consume all results so worker failures cannot become silent passes.
            list(pool.map(lambda task: task(), tasks))

    if 'static' in a.suites:

        def static(precision):
            reference = (
                ['--backend-reference', str((a.work / 'static-fp64').resolve())]
                if precision != 'fp64'
                else []
            )
            run(
                'static-' + precision,
                'family_regression.py',
                ['--models', str(a.models.resolve()), '--precision', precision]
                + pair
                + ranks
                + reference,
            )

        static('fp64')
        parallel([lambda precision=precision: static(precision) for precision in a.precision])
    if 'radial' in a.suites:
        run(
            'radial-fp64',
            'family_regression.py',
            ['--models', str(a.radial_models.resolve()), '--precision', 'fp64'] + pair + ranks,
        )

    def candidate(precision):
        if 'radial' in a.suites:
            run(
                'radial-' + precision,
                'family_regression.py',
                [
                    '--models',
                    str(a.radial_models.resolve()),
                    '--precision',
                    precision,
                    '--backend-reference',
                    str((a.work / 'radial-fp64').resolve()),
                ]
                + pair
                + ranks,
            )
        if 'plugin' in a.suites:
            reference = (
                ['--backend-reference', str((a.work / 'static-fp64').resolve())]
                if 'static' in a.suites
                else []
            )
            run(
                'plugin-' + precision,
                'family_regression.py',
                ['--models', str(a.models.resolve()), '--precision', precision]
                + pair
                + ranks
                + reference,
                True,
            )
        if 'static' in a.suites:
            run(
                'global-' + precision,
                'family_regression.py',
                [
                    '--models',
                    str(a.models.resolve()),
                    '--precision',
                    precision,
                    '--global-only',
                    '--backend-reference',
                    str((a.work / 'static-fp64').resolve()),
                ]
                + pair
                + ranks,
            )
        options = [
            '--models',
            str(a.models.resolve()),
            '--style',
            'mlip/gpudirect',
            '--options',
            'device ' + a.backend,
            '--precision',
            precision,
            '--ranks',
            str(max(a.ranks)),
        ]
        if 'lifecycle' in a.suites:
            native = [
                '--native-lmp',
                str(a.native_lmp.resolve()),
                '--native-style',
                a.native_style,
                '--restart-ranks',
                '1',
            ]
            if a.native_plugin:
                native += ['--native-plugin', str(a.native_plugin.resolve())]
            run('lifecycle-' + precision, 'family_lifecycle.py', options + native)
        if 'differences' in a.suites:
            run('differences-' + precision, 'family_differences.py', options)
        if 'geometry' in a.suites and precision in ['mixed-compute', 'fp32']:
            run(
                'geometry-' + precision,
                'precision_geometry.py',
                ['--backend', a.backend, '--precision', precision] + ranks,
            )

    parallel([lambda precision=precision: candidate(precision) for precision in a.precision])
    if 'dynamics' in a.suites:
        tasks = []
        for precision in a.precision:
            with (a.stable_models / 'models.tsv').open() as stream:
                for row in csv.DictReader(stream, delimiter='\t'):
                    for rank in a.ranks:
                        tasks.append(
                            lambda precision=precision, row=row, rank=rank: run(
                                'nve-' + precision + '-' + row['name'] + '-' + str(rank),
                                'family_dynamics.py',
                                [
                                    '--model',
                                    str((a.stable_models / row['model']).resolve()),
                                    '--device',
                                    a.backend,
                                    '--precision',
                                    precision,
                                    '--vary-dimers',
                                    '--duration',
                                    '10',
                                    '--ranks',
                                    str(rank),
                                    '--restart-ranks',
                                    '1',
                                ],
                            )
                        )
        parallel(tasks)
    verify_inputs()
    (a.work / 'completion.json').write_text(
        json.dumps(
            dict(
                completed=True,
                suites=len(results),
                failed=[r['label'] for r in results if r['returncode']],
            ),
            indent=2,
        )
        + '\n'
    )
    return int(any(r['returncode'] for r in results))


if __name__ == '__main__':
    sys.exit(main())
