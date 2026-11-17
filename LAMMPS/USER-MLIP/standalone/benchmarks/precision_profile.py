#!/usr/bin/env python3
"""Profile frozen precision benchmark pilots, separately from formal timings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--point', nargs='+', required=True)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument(
        '--include-fp64',
        action='store_true',
        help='Replay a matching FP64 pilot for stage/allocation comparisons',
    )
    a = p.parse_args()
    work = a.work.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((work / 'freeze.json').read_text())
    opts = frozen['options']
    backend = opts['backend']
    for name, expected in frozen['files'].items():
        if sha(Path(name)) != expected:
            raise RuntimeError('Frozen input changed: ' + name)
    executable = opts['lmp']
    profiler = shutil.which('nsys' if backend == 'cuda' else 'hipprof')
    if not profiler:
        raise RuntimeError('Required profiler unavailable for ' + backend)
    report = dict(
        backend=backend,
        freeze_sha256=sha(work / 'freeze.json'),
        scope='Instrumented replay; excluded from paired timings. Kernel/API summaries include initialization and warmup.',
        runs=[],
    )
    if backend == 'cuda':
        # Retain disassembly separately: executed-kernel timing and instruction
        # presence must both be checked; template names alone are not proof.
        utility = shutil.which('cuobjdump')
        if utility:
            with (out / 'instructions.sass').open('w') as stream:
                subprocess.run(
                    [utility, '--dump-sass', executable],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=600,
                )
            text = (out / 'instructions.sass').read_text()
            records = {}
            for section in re.split(r'Function\s*:\s*', text)[1:]:
                name = section.splitlines()[0].strip()
                if 'PrecisionInference' not in name:
                    continue
                records[name] = {
                    op: len(re.findall(r'\b' + op + r'\b', section))
                    for op in ['FADD', 'FMUL', 'FFMA', 'DADD', 'DMUL', 'DFMA']
                }
            (out / 'instruction-counts.json').write_text(json.dumps(records, indent=2) + '\n')
    for name in a.point:
        for mode in (['fp64'] if a.include_fp64 else []) + opts['precision']:
            candidate = opts['precision'][0] if mode == 'fp64' else mode
            original = work / name / candidate / ('pilot-' + mode) / 'input.lmp'
            if not original.exists():
                raise RuntimeError('Missing completed pilot: ' + str(original))
            record = json.loads(original.with_name('record.json').read_text())
            if record['input_sha256'] != sha(original):
                raise RuntimeError('Pilot input changed')
            directory = out / name / mode
            directory.mkdir(parents=True)
            text = original.read_text()
            runs = list(re.finditer(r'^run\s+\d+\b', text, re.M))
            if len(runs) != 2:
                raise RuntimeError('Expected two separate run commands')
            for match, steps in reversed(list(zip(runs, [2, a.steps]))):
                text = text[: match.start()] + 'run ' + str(steps) + text[match.end() :]
            source = directory / 'input.lmp'
            source.write_text(text)
            command = record['command'].copy()
            command[-1] = str(source)
            at = command.index(executable)
            if backend == 'cuda':
                flags = [
                    profiler,
                    'profile',
                    '--trace=cuda,nvtx,osrt',
                    '--sample=none',
                    '--cuda-memory-usage=true',
                    '--output',
                    str(directory / 'capture'),
                ]
            else:
                flags = [
                    profiler,
                    '--hip-trace',
                    '--stats',
                    '-d',
                    str(directory),
                    '-o',
                    str(directory / 'profile.csv'),
                ]
            command[at:at] = flags
            with (directory / 'profile.log').open('w') as log:
                subprocess.run(
                    command,
                    cwd=directory,
                    env=dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=1800,
                )
            if sha(Path(executable)) != frozen['files'][executable]:
                raise RuntimeError('Profiler changed the frozen executable')
            if backend == 'cuda':
                with (directory / 'stats.csv').open('w') as log:
                    subprocess.run(
                        [
                            profiler,
                            'stats',
                            '--format',
                            'csv',
                            '--report',
                            'cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum',
                            str(directory / 'capture.nsys-rep'),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=600,
                    )
            report['runs'].append(
                dict(
                    point=name,
                    precision=mode,
                    command=command,
                    original_sha256=sha(original),
                    input_sha256=sha(source),
                    directory=str(directory),
                )
            )
            (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
