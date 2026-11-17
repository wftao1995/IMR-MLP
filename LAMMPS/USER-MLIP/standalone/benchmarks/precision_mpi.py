#!/usr/bin/env python3
"""Replay precision pilots with the existing blocking-Allreduce interposer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from process_run import run_logged


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--point', nargs='+', required=True)
    p.add_argument('--ranks', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--compiler', default='mpicxx')
    p.add_argument(
        '--interposer-source', type=Path, default=Path(__file__).with_name('mpi_audit.cpp')
    )
    a = p.parse_args()
    if a.steps < 1 or min(a.ranks) < 1:
        p.error('Positive step/rank counts required')
    work = a.work.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((work / 'freeze.json').read_text())
    opts = frozen['options']
    executable = opts['lmp']
    visible = os.environ.get(
        'CUDA_VISIBLE_DEVICES' if opts['backend'] == 'cuda' else 'HIP_VISIBLE_DEVICES'
    )
    if visible is not None and max(a.ranks) > len([v for v in visible.split(',') if v.strip()]):
        raise RuntimeError('Requested MPI ranks exceed the accelerators exposed by this job step')
    for name, expected in frozen['files'].items():
        if sha(Path(name)) != expected:
            raise RuntimeError('Frozen input changed: ' + name)
    library = out / 'mpi-audit.so'
    source = a.interposer_source.resolve()
    compile_command = shlex.split(a.compiler) + [
        '-std=c++17',
        '-O2',
        '-shared',
        '-fPIC',
        str(source),
        '-ldl',
        '-o',
        str(library),
    ]
    compiled = run_logged(compile_command, os.environ.copy(), out / 'compile.log', 300)
    if compiled.returncode:
        raise RuntimeError('MPI interposer compilation failed')
    report = dict(
        backend=opts['backend'],
        freeze_sha256=sha(work / 'freeze.json'),
        script_sha256=sha(Path(__file__)),
        source_sha256=sha(source),
        library_sha256=sha(library),
        compile_command=compile_command,
        runs=[],
        scope='Separate diagnostic, excluded from formal timings. Blocking Allreduce includes initialization and warmup; payload bytes are not wire traffic. Built-in pair calls appear as lammps_or_other. Other MPI calls are not intercepted; formal Comm timing is reported separately.',
    )
    for name in a.point:
        for mode in ['fp64'] + opts['precision']:
            candidate = opts['precision'][0] if mode == 'fp64' else mode
            original = work / name / candidate / ('pilot-' + mode) / 'input.lmp'
            record = json.loads(original.with_name('record.json').read_text())
            if sha(original) != record['input_sha256']:
                raise RuntimeError('Pilot input changed')
            for ranks in a.ranks:
                folder = out / name / (mode + '-r' + str(ranks))
                folder.mkdir(parents=True)
                text = original.read_text()
                runs = list(re.finditer(r'^run\s+\d+\b', text, re.M))
                if len(runs) != 2:
                    raise RuntimeError('Expected two run commands')
                for match, steps in reversed(list(zip(runs, [2, a.steps]))):
                    text = text[: match.start()] + 'run ' + str(steps) + text[match.end() :]
                script = folder / 'input.lmp'
                script.write_text(text)
                command = record['command'].copy()
                command[command.index('-n') + 1] = str(ranks)
                command[-1] = str(script)
                at = command.index(executable)
                preload = str(library) + (
                    ':' + os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else ''
                )
                command[at:at] = [
                    '/usr/bin/env',
                    'LD_PRELOAD=' + preload,
                    'STANDALONE_MPI_AUDIT=' + str(folder),
                ]
                result = run_logged(
                    command,
                    dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
                    folder / 'output.log',
                    1800,
                    cwd=folder,
                )
                if result.returncode:
                    raise RuntimeError('MPI replay failed: ' + str(folder))
                if sha(Path(executable)) != frozen['files'][executable]:
                    raise RuntimeError('Frozen executable changed')
                records = [
                    json.loads((folder / ('rank-%d-mpi.json' % rank)).read_text())
                    for rank in range(ranks)
                ]
                if any(row['rank'] != rank for rank, row in enumerate(records)):
                    raise RuntimeError('MPI rank records differ')
                report['runs'].append(
                    dict(
                        point=name,
                        precision=mode,
                        ranks=ranks,
                        steps=a.steps,
                        command=command,
                        input_sha256=sha(script),
                        original_sha256=sha(original),
                        allreduce=records,
                    )
                )
                save(out / 'results.json', report)
                print(name, mode, ranks, flush=True)


if __name__ == '__main__':
    main()
