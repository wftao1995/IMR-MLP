#!/usr/bin/env python3
"""Frozen bulk-model 10 ps NVE supplement, with FP64 drift as the reference."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys

from family_dynamics import energies, positions
from precision_policy import drift_limit
from process_run import run_logged


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quote(value):
    return '"' + str(value).replace('"', '\\"') + '"'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lmp', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--backend', choices=['cuda', 'hip'], required=True)
    p.add_argument('--mapping', nargs='+', type=int, required=True)
    p.add_argument('--masses', nargs='+', type=float, required=True)
    p.add_argument('--replicate', nargs=3, type=int, default=[1, 1, 1])
    p.add_argument('--atoms', type=int, required=True)
    p.add_argument('--temperature', type=float, default=300.0)
    p.add_argument('--seed', type=int, default=20261026)
    p.add_argument('--duration', type=float, default=10.0)
    p.add_argument('--timesteps', nargs=2, type=float, default=[0.001, 0.0005])
    p.add_argument(
        '--precision',
        nargs='+',
        choices=['mixed', 'mixed-compute', 'fp32'],
        default=['mixed-compute', 'fp32', 'mixed'],
    )
    p.add_argument('--ranks', type=int, default=1)
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', required=True)
    p.add_argument('--timeout', type=float, default=7200)
    a = p.parse_args()
    if len(a.masses) != len(a.mapping) or any(not math.isfinite(m) or m <= 0 for m in a.masses):
        p.error('Provide a positive mass for each mapped atom type')
    if (
        not all(math.isfinite(v) for v in [a.duration, a.temperature, *a.timesteps])
        or a.temperature < 0
    ):
        p.error('Nonfinite or negative simulation settings')
    if a.duration < 10 or a.timesteps[0] <= 0 or a.timesteps[1] != a.timesteps[0] / 2:
        p.error('At least 10 ps and an original/half timestep pair are required')
    if a.atoms < 2 or a.ranks < 1 or min(a.replicate) < 1:
        p.error('Invalid atom/rank/replicate count')
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=False)
    files = [a.lmp.resolve(), a.model.resolve(), a.data.resolve(), Path(__file__).resolve()]
    files += [
        Path(__file__).with_name(n)
        for n in ['family_dynamics.py', 'precision_policy.py', 'process_run.py']
    ]
    frozen = dict(
        files={str(f): sha(f) for f in files},
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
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
    save(a.work / 'freeze.json', frozen)
    report = dict(
        reference='same-backend FP64',
        runs={},
        comparisons={},
        passed=False,
        scope='Bulk NVE supplement. Static CPU/native comparisons and family lifecycle checks are separate evidence.',
    )
    env = dict(
        os.environ,
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        IMRMLP_REQUIRE_GPU='1',
    )
    for mode in ['fp64'] + a.precision:
        report['runs'][mode] = {}
        for dt in a.timesteps:
            folder = a.work / (mode + '-' + str(dt))
            folder.mkdir()
            steps = round(a.duration / dt)
            script = (
                'units metal\natom_style atomic\nboundary p p p\nnewton on\nread_data '
                + quote(a.data.resolve())
                + '\n'
            )
            script += 'replicate ' + ' '.join(map(str, a.replicate)) + '\n'
            script += ''.join('mass %d %.17g\n' % (i + 1, m) for i, m in enumerate(a.masses))
            script += 'pair_style mlip/gpudirect device ' + a.backend + ' precision ' + mode + '\n'
            script += (
                'pair_coeff * * '
                + quote(a.model.resolve())
                + ' '
                + ' '.join(map(str, a.mapping))
                + '\n'
            )
            script += 'neighbor 0.5 bin\nneigh_modify every 1 delay 0 check yes\n'
            script += 'velocity all create %.17g %d mom yes rot no dist gaussian loop all\n' % (
                a.temperature,
                a.seed,
            )
            script += 'fix integrate all nve\nthermo 100\nthermo_style custom step time pe ke etotal\nthermo_modify format float %.17g\n'
            script += 'timestep %.17g\nrun %d\n' % (dt, steps)
            script += 'write_dump all custom final.dump id x y z vx vy vz modify sort id format float %.17g\n'
            source = folder / 'input.lmp'
            source.write_text(script)
            command = (
                shlex.split(a.mpiexec)
                + ['-n', str(a.ranks)]
                + shlex.split(a.rank_wrapper)
                + [str(a.lmp.resolve()), '-log', 'none', '-in', str(source)]
            )
            row = dict(
                command=command,
                input_sha256=sha(source),
                duration_ps=steps * dt,
                steps=steps,
                passed=False,
            )
            report['runs'][mode][str(dt)] = row
            try:
                result = run_logged(command, env, folder / 'output.log', a.timeout, cwd=folder)
                if result.returncode:
                    raise RuntimeError('LAMMPS exit ' + str(result.returncode))
                output = result.stdout
                values = energies(output)
                loops = re.findall(r'Loop time of .*? for (\d+) steps with (\d+) atoms', output)
                if not loops or tuple(map(int, loops[-1])) != (steps, a.atoms):
                    raise AssertionError('Invalid trajectory length or atom count')
                if 'Lost atoms' in output or 'Dangerous builds = 0' not in output:
                    raise AssertionError('Lost atoms or missing zero dangerous builds')
                if abs(values[-1][1] - steps * dt) > 1e-9 or values[0][0] != 0:
                    raise AssertionError('Incomplete trajectory')
                final = positions(folder / 'final.dump')
                if len(final) != a.atoms or not all(
                    math.isfinite(v) for atom in final for v in atom
                ):
                    raise AssertionError('Invalid final positions/velocities')
                row['maximum_drift_eV_per_atom'] = (
                    max(abs(v[4] - values[0][4]) for v in values) / a.atoms
                )
                row['passed'] = True
            except Exception as error:
                row['failure'] = str(error)
            save(a.work / 'dynamics.json', report)
            print(mode, dt, 'complete' if row['passed'] else row['failure'], flush=True)
    for mode in a.precision:
        checks = report['comparisons'][mode] = {}
        for dt in map(str, a.timesteps):
            ref = report['runs']['fp64'][dt]
            row = report['runs'][mode][dt]
            passed = ref['passed'] and row['passed']
            check = dict(passed=False)
            if passed:
                limit = drift_limit(ref['maximum_drift_eV_per_atom'])
                check.update(
                    fp64_drift=ref['maximum_drift_eV_per_atom'],
                    candidate_drift=row['maximum_drift_eV_per_atom'],
                    limit=limit,
                    passed=row['maximum_drift_eV_per_atom'] <= limit,
                )
            checks[dt] = check
    report['inputs_unchanged'] = all(sha(Path(f)) == h for f, h in frozen['files'].items())
    report['passed'] = report['inputs_unchanged'] and all(
        v['passed'] for checks in report['comparisons'].values() for v in checks.values()
    )
    save(a.work / 'dynamics.json', report)
    return int(not report['passed'])


if __name__ == '__main__':
    sys.exit(main())
