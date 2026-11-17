#!/usr/bin/env python3
"""Check LAMMPS candidate coverage against an independent FP32 all-pair dimer.

The manufactured MTP has exactly E_i=(cutoff-r)^2. In particular, a translated
pair outside the double cutoff can lie inside the float cutoff. Zero skin
makes a missing conservative search expansion observable in both E and F.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess


def f(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def oracle(left, right, cutoff, precision):
    if precision == 'fp32':
        v = f(f(right) - f(left))
        r2 = f(v * v)
        hi = f(cutoff)
        if r2 >= f(hi * hi):
            return 0.0, 0.0, 0.0
        if r2 <= 0:
            raise ValueError('collapsed geometry')
        r = f(math.sqrt(r2))
    else:
        v = right - left
        r2 = v * v
        if r2 >= cutoff * cutoff:
            return 0.0, 0.0, 0.0
        r = f(math.sqrt(r2))
        v = f(v)
        hi = f(cutoff)
    delta = f(hi - r)
    e = f(delta * delta)
    gradient = f(f(f(-2.0 * delta) * f(1.0 / r)) * v)
    if precision == 'fp32':
        return f(2.0 * e), f(2.0 * gradient), f(2.0 * f(-gradient * v))
    return 2.0 * e, 2.0 * gradient, -2.0 * gradient * v


def triclinic(a, model, work, ranks, origin):
    """Enumerate all periodic image pairs independently of a neighbor list."""
    cell = [[12.0, 0.0, 0.0], [1.1, 12.0, 0.0], [-0.7, 0.8, 12.0]]
    positions = [
        [origin + x, y, z] for x, y, z in [(1.0, 1.0, 1.0), (4.1, 2.1, 1.8), (10.9, 1.9, 2.3)]
    ]
    low = a.precision == 'fp32'
    acc = f if low else float
    cutoff = 5.001
    energy = 0.0
    forces = [[0.0] * 3 for _ in positions]
    virial = [0.0] * 6
    for i, left in enumerate(positions):
        for j, base in enumerate(positions):
            for image in itertools.product([-1, 0, 1], repeat=3):
                if i == j and image == (0, 0, 0):
                    continue
                right = [base[d] + sum(image[k] * cell[k][d] for k in range(3)) for d in range(3)]
                vec = [f(f(y) - f(x)) if low else y - x for x, y in zip(left, right)]
                r2 = 0.0
                for v in vec:
                    r2 = acc(r2 + acc(v * v))
                if r2 >= (f(f(cutoff) ** 2) if low else cutoff**2):
                    continue
                r = f(math.sqrt(r2))
                vec = list(map(f, vec))
                delta = f(f(cutoff) - r)
                value = f(delta * delta)
                energy = acc(energy + value)
                gradient = [f(f(f(-2 * delta) * f(1 / r)) * v) for v in vec]
                for d, g in enumerate(gradient):
                    forces[i][d] = acc(forces[i][d] + g)
                    forces[j][d] = acc(forces[j][d] - g)
                w = [acc(-gradient[d] * vec[d]) for d in range(3)]
                w += [
                    acc(-0.5 * acc(acc(gradient[d] * vec[e]) + acc(gradient[e] * vec[d])))
                    for d, e in [(0, 1), (0, 2), (1, 2)]
                ]
                virial = [acc(x + y) for x, y in zip(virial, w)]
    folder = work / ('triclinic-%g-r%d' % (origin, ranks))
    folder.mkdir()
    source = folder / 'in.lammps'
    script = f'plugin load {a.plugin.resolve()}\n' if a.plugin else ''
    script += 'units metal\natom_style atomic\nboundary p p p\nnewton on\nprocessors * 1 1\n'
    script += f'region box prism {origin:.17g} {origin + 12:.17g} 0 12 0 12 1.1 -0.7 0.8 units box\ncreate_box 1 box\n'
    for pos in positions:
        script += 'create_atoms 1 single ' + ' '.join('%.17g' % x for x in pos) + ' units box\n'
    script += f'mass * 27\nneighbor 0 nsq\nneigh_modify every 1 delay 0 check yes\npair_style mlip/gpudirect device {a.backend} precision {a.precision}\npair_coeff * * {model} 0\n'
    script += 'compute pressure all pressure NULL pair\nthermo 1\nthermo_style custom step pe\nthermo_modify norm no format float %.17g\nrun 0\n'
    script += (
        'print "$(pe:%.17g) '
        + ' '.join('$(c_pressure[%d]*vol/1.6021765e6:%%.17g)' % d for d in range(1, 7))
        + f'" file {folder}/global screen no\n'
    )
    script += (
        f'write_dump all custom {folder}/atoms.dump id fx fy fz modify sort id format float %.17g\n'
    )
    source.write_text(script)
    command = (
        shlex.split(a.mpiexec)
        + ['-n', str(ranks)]
        + shlex.split(a.rank_wrapper)
        + [str(a.lmp.resolve()), '-log', 'none', '-in', str(source)]
    )
    run = subprocess.run(
        command,
        env=dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    (folder / 'run.log').write_text(run.stdout)
    actual = None
    expected = [energy] + virial + [x for row in forces for x in row]
    if not run.returncode:
        lines = (folder / 'atoms.dump').read_text().splitlines()
        at = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
        rows = [list(map(float, l.split())) for l in lines[at:]]
        actual = list(map(float, (folder / 'global').read_text().split())) + [
            x for row in rows for x in row[1:]
        ]
    passed = (
        actual is not None
        and len(actual) == len(expected)
        and all(
            math.isfinite(x) and abs(x - y) <= 1e-5 + 2e-5 * abs(y)
            for x, y in zip(actual, expected)
        )
    )
    return dict(
        case='triclinic',
        ranks=ranks,
        origin=origin,
        expected=expected,
        actual=actual,
        passed=passed,
        returncode=run.returncode,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lmp', required=True, type=Path)
    p.add_argument('--plugin', type=Path)
    p.add_argument('--backend', required=True, choices=['cuda', 'hip'])
    p.add_argument('--precision', choices=['fp32', 'mixed-compute'], default='fp32')
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', default='')
    p.add_argument('--ranks', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--work', required=True, type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    work = a.work.resolve()
    cutoff = 5.001
    model = work / 'dimer.mtp'
    model.write_text(
        'MTP\nversion = 1.1.0\npotential_name = PrecisionCoverage\nscaling = 1\nspecies_count = 1\npotential_tag =\nradial_basis_type = RBChebyshev\nmin_dist = 0\nmax_dist = 5.001\nradial_basis_size = 1\nradial_funcs_count = 1\nradial_coeffs\n0-0\n{1}\nalpha_moments_count = 1\nalpha_index_basic_count = 1\nalpha_index_basic = {{0, 0, 0, 0}}\nalpha_index_times_count = 0\nalpha_index_times = {}\nalpha_scalar_moments = 1\nalpha_moment_mapping = {0}\nspecies_coeffs = {0}\nmoment_coeffs = {1}\n'
    )
    cases = [
        (0.0, cutoff - 1e-6),
        (0.0, cutoff),
        (0.0, cutoff + 1e-6),
        (1e5, cutoff + 0.001),
        (-1e5, cutoff + 0.001),
        (0.0, 1e-10),
        (1e10, 2.5),
        (1e30, 1e24),
    ]
    results = []
    for ranks in a.ranks:
        for index, (origin, distance) in enumerate(cases):
            expected_failure = a.precision == 'fp32' and index >= 6
            if a.precision != 'fp32' and index == 7:
                continue  # FP32 coverage-bound overflow guard
            folder = work / ('case-%d-r%d' % (index, ranks))
            folder.mkdir()
            if expected_failure:
                expected = None
            else:
                expected = oracle(origin, origin + distance, cutoff, a.precision)
            # 3D finite box keeps cutoff coverage independent of periodic images.
            low, high = origin - 10.0, origin + 15.0
            if index == 7:
                low, high = origin * 0.9, origin * 1.1
            script = f'plugin load {a.plugin.resolve()}\n' if a.plugin else ''
            script += f'''units metal
atom_style atomic
boundary f f f
newton on
processors * 1 1
region box block {low:.17g} {high:.17g} -10 10 -10 10 units box
create_box 1 box
create_atoms 1 single {origin:.17g} 0 0 units box
create_atoms 1 single {origin + distance:.17g} 0 0 units box
mass * 27
neighbor 0 nsq
neigh_modify every 1 delay 0 check yes
pair_style mlip/gpudirect device {a.backend} precision {a.precision}
pair_coeff * * {model} 0
compute pressure all pressure NULL pair
thermo 1
thermo_style custom step pe c_pressure[1]
thermo_modify norm no format float %.17g
run 0
print "$(pe:%.17g) $(c_pressure[1]*vol/1.6021765e6:%.17g)" file {folder}/global screen no
write_dump all custom {folder}/atoms.dump id fx fy fz modify sort id format float %.17g
'''
            source = folder / 'in.lammps'
            source.write_text(script)
            command = (
                shlex.split(a.mpiexec)
                + ['-n', str(ranks)]
                + shlex.split(a.rank_wrapper)
                + [str(a.lmp.resolve()), '-log', 'none', '-in', str(source)]
            )
            result = subprocess.run(
                command,
                env=dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
            (folder / 'run.log').write_text(result.stdout)
            if expected_failure:
                passed = result.returncode != 0 and any(
                    s in result.stdout for s in ['collapsed', 'not representable', 'nonfinite']
                )
                values = None
            elif result.returncode:
                passed = False
                values = None
            else:
                energy, virial = map(float, (folder / 'global').read_text().split())
                lines = (folder / 'atoms.dump').read_text().splitlines()
                at = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
                rows = [list(map(float, l.split())) for l in lines[at:]]
                values = [energy, rows[0][1], virial]
                passed = len(rows) == 2 and all(
                    math.isfinite(x) and abs(x - y) <= 2e-8 + 2e-6 * abs(y)
                    for x, y in zip(values, expected)
                )
                passed = passed and abs(rows[0][1] + rows[1][1]) < 1e-8
            results.append(
                dict(
                    case=index,
                    ranks=ranks,
                    origin=origin,
                    distance=distance,
                    expected_failure=expected_failure,
                    expected=expected,
                    actual=values,
                    passed=passed,
                    returncode=result.returncode,
                )
            )
            (work / 'results.json').write_text(
                json.dumps(
                    dict(
                        precision=a.precision,
                        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                        cases=results,
                    ),
                    indent=2,
                )
                + '\n'
            )
        for origin in [0.0, 1e5]:
            results.append(triclinic(a, model, work, ranks, origin))
            (work / 'results.json').write_text(
                json.dumps(
                    dict(
                        precision=a.precision,
                        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                        cases=results,
                    ),
                    indent=2,
                )
                + '\n'
            )
        if a.precision == 'fp32':
            for tilted in [False, True]:
                for algorithm in ['nsq', 'bin']:
                    results.append(moving_box(a, model, work, ranks, tilted, algorithm))
                    (work / 'results.json').write_text(
                        json.dumps(
                            dict(
                                precision=a.precision,
                                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                                cases=results,
                            ),
                            indent=2,
                        )
                        + '\n'
                    )
    if not all(r['passed'] for r in results):
        raise SystemExit(1)
    print('Passed independent all-pair geometry checks:', len(results))


def moving_box(a, model, work, ranks, tilted, algorithm):
    """A box translation makes a previously excluded pair enter the FP32 cutoff."""
    folder = work / (
        'moving-%s-%s-r%d' % ('triclinic' if tilted else 'orthogonal', algorithm, ranks)
    )
    folder.mkdir()
    shift = -1e5 if tilted else 1e5
    region = 'prism 0 12 0 12 0 12 1.1 -0.7 0.8' if tilted else 'block 0 12 0 12 0 12'
    source = folder / 'in.lammps'
    script = f'plugin load {a.plugin.resolve()}\n' if a.plugin else ''
    script += f'''units metal
atom_style atomic
boundary p p p
newton on
processors * 1 1
region box {region} units box
create_box 1 box
create_atoms 1 single 1 2 2 units box
create_atoms 1 single 6.002 2 2 units box
mass * 27
neighbor 0 {algorithm}
neigh_modify every 1 delay 0 check yes
pair_style mlip/gpudirect device {a.backend} precision fp32
pair_coeff * * {model} 0
fix move all deform 1 x delta {shift:.17g} {shift:.17g} remap x units box
compute pressure all pressure NULL pair
thermo 1
thermo_style custom step pe c_pressure[1]
thermo_modify norm no format float %.17g
run 4
print "$(pe:%.17g) $(c_pressure[1]*vol/1.6021765e6:%.17g)" file {folder}/global screen no
write_dump all custom {folder}/atoms.dump id fx fy fz modify sort id format float %.17g
'''
    source.write_text(script)
    command = (
        shlex.split(a.mpiexec)
        + ['-n', str(ranks)]
        + shlex.split(a.rank_wrapper)
        + [str(a.lmp.resolve()), '-log', 'none', '-in', str(source)]
    )
    run = subprocess.run(
        command,
        env=dict(os.environ, OMP_NUM_THREADS='1', IMRMLP_REQUIRE_GPU='1'),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    (folder / 'run.log').write_text(run.stdout)
    # fix deform remaps after the force calculation. At steps 3 and 4 the
    # independent float geometries coincide; no extra run/reinitialization hides the guard.
    expected = oracle(1 + 0.75 * shift, 6.002 + 0.75 * shift, 5.001, 'fp32')
    assert expected == oracle(1 + shift, 6.002 + shift, 5.001, 'fp32') and expected[0] > 0
    actual = None
    if not run.returncode:
        lines = (folder / 'atoms.dump').read_text().splitlines()
        at = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
        rows = [list(map(float, l.split())) for l in lines[at:]]
        energy, virial = map(float, (folder / 'global').read_text().split())
        actual = [energy, rows[0][1], virial]
    passed = (
        actual is not None
        and 'expanded FP32 coverage envelope' in run.stdout
        and all(
            math.isfinite(x) and abs(x - y) <= 2e-8 + 2e-6 * abs(y)
            for x, y in zip(actual, expected)
        )
    )
    return dict(
        case='moving_box',
        ranks=ranks,
        triclinic=tilted,
        neighbor=algorithm,
        expected=expected,
        actual=actual,
        passed=passed,
        returncode=run.returncode,
    )


if __name__ == '__main__':
    main()
