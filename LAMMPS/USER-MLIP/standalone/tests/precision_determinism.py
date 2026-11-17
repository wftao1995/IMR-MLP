#!/usr/bin/env python3
"""Check independent-process repeatability of supported deterministic GPU heads."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

from process_run import run_logged


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True, help='Frozen precision profiler pilots')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ranks', nargs='+', type=int, default=[1, 2, 4])
    a = p.parse_args()
    work = a.work.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((work / 'freeze.json').read_text())
    opts = frozen['options']
    executable = opts['lmp']
    for name, expected in frozen['files'].items():
        if sha(Path(name)) != expected:
            raise RuntimeError('Frozen input changed: ' + name)
    visible = os.environ.get(
        'CUDA_VISIBLE_DEVICES' if opts['backend'] == 'cuda' else 'HIP_VISIBLE_DEVICES'
    )
    if (
        min(a.ranks) < 1
        or visible is not None
        and max(a.ranks) > len([v for v in visible.split(',') if v.strip()])
    ):
        raise RuntimeError('Invalid rank count or insufficient allocated accelerators')
    report = dict(
        backend=opts['backend'],
        freeze_sha256=sha(work / 'freeze.json'),
        script_sha256=sha(Path(__file__)),
        scope='Two independent LAMMPS processes per head/mode/rank; fixed hardware, input, rank count and options. Exact finite global and sorted per-atom E/F/virial values. Composite/long-range rejection is tested separately.',
        cases=[],
    )
    for head in ['mtp', 'mtp_m_li', 'mtp_m_q2', 'mtp_m_fs', 'mtp_m_n1', 'mtp_m_n2', 'nn1', 'nn2']:
        point = head + '-small-256-EFW-r1-profile'
        for mode in ['fp64'] + opts['precision']:
            candidate = opts['precision'][0] if mode == 'fp64' else mode
            original = work / point / candidate / ('pilot-' + mode) / 'input.lmp'
            record = json.loads(original.with_name('record.json').read_text())
            if record['input_sha256'] != sha(original):
                raise RuntimeError('Pilot input changed')
            for ranks in a.ranks:
                results = []
                commands = []
                for repeat in range(2):
                    folder = out / (head + '-' + mode + '-r' + str(ranks)) / str(repeat)
                    folder.mkdir(parents=True)
                    text = original.read_text()
                    text, count = re.subn(
                        r'^(pair_style mlip/gpudirect[^\n]*)$',
                        r'\1 deterministic yes',
                        text,
                        flags=re.M,
                    )
                    if count != 1:
                        raise RuntimeError('Expected one GPU pair style')
                    text = re.sub(r'^run\s+\d+\b', 'run 0', text, flags=re.M)
                    text += (
                        'compute de all pe/atom pair\ncompute dw all stress/atom NULL pair\nrun 0\n'
                    )
                    text += (
                        'print "$(c_be:%.17g) '
                        + ' '.join('$(c_bp[%d]:%%.17g)' % i for i in range(1, 7))
                        + '" file global.txt screen no\n'
                    )
                    text += (
                        'write_dump all custom atoms.dump id fx fy fz c_de '
                        + ' '.join('c_dw[%d]' % i for i in range(1, 7))
                        + ' modify sort id format float %.17g\n'
                    )
                    script = folder / 'input.lmp'
                    script.write_text(text)
                    command = record['command'].copy()
                    command[command.index('-n') + 1] = str(ranks)
                    command[-1] = str(script)
                    run = run_logged(
                        command,
                        dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
                        folder / 'output.log',
                        300,
                        cwd=folder,
                    )
                    if run.returncode:
                        raise RuntimeError('Deterministic run failed: ' + str(folder))
                    lines = (folder / 'atoms.dump').read_text().splitlines()
                    start = next(i for i, s in enumerate(lines) if s.startswith('ITEM: ATOMS')) + 1
                    values = list(map(float, (folder / 'global.txt').read_text().split())) + [
                        float(v) for row in lines[start:] for v in row.split()
                    ]
                    if not all(math.isfinite(v) for v in values):
                        raise RuntimeError('Nonfinite deterministic result')
                    results.append(values)
                    commands.append(dict(command=command, input_sha256=sha(script)))
                passed = results[0] == results[1]
                report['cases'].append(
                    dict(head=head, precision=mode, ranks=ranks, passed=passed, runs=commands)
                )
                (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
                if not passed:
                    raise RuntimeError(
                        'Deterministic outputs differ: '
                        + head
                        + ' '
                        + mode
                        + ' ranks '
                        + str(ranks)
                    )
                if sha(Path(executable)) != frozen['files'][executable]:
                    raise RuntimeError('Frozen executable changed')
                print(head, mode, ranks, 'passed', flush=True)


if __name__ == '__main__':
    main()
