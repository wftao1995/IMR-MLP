#!/usr/bin/env python3
"""Five-head transport regression with independent site-energy differences.

No IMR-MLP Python extension or library is required. The reference differentiates
each directed neighbor displacement, including angular moments, then constructs
the heat current and interface forces independently of the C++ tally helpers.
"""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'standalone/tests'))
from fixtures import HEADS, CELL, FRACTIONAL, TYPES, description, head_energy, matvec, write_models
from verify_lammps import read_dump, read_thermo

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
MASS = (26.9815385, 58.6934)
MVV2E = 1.0364269e-4
NKTv2P = 1.6021765e6


def close(actual, expected, label, atol=3e-8, rtol=3e-7):
    if not math.isfinite(actual) or abs(actual - expected) > atol + rtol * abs(expected):
        raise AssertionError(f'{label}: {actual:.17g} != {expected:.17g}')


def models(directory):
    write_models(directory)
    for head in HEADS:
        path = directory / (head + '.mtp')
        text = path.read_text().replace('alpha_moments_count = 2', 'alpha_moments_count = 6')
        text = text.replace('alpha_index_basic_count = 1', 'alpha_index_basic_count = 4')
        text = text.replace(
            'alpha_index_basic = {{0, 0, 0, 0}}',
            'alpha_index_basic = {{0,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}}',
        )
        text = text.replace('alpha_index_times_count = 2', 'alpha_index_times_count = 5')
        text = text.replace(
            'alpha_index_times = {{0, 0, 1, 1}, {0, 0, 1, 1}}',
            'alpha_index_times = {{0,0,1,4},{0,0,1,4},{1,1,1,5},{2,2,1,5},{3,3,1,5}}',
        )
        text = text.replace('alpha_scalar_moments = 3', 'alpha_scalar_moments = 4')
        text = text.replace('alpha_moment_mapping = {0, 1, 1}', 'alpha_moment_mapping = {0,4,4,5}')
        coefficients = [
            v
            for p, row in enumerate(description(head)['projection'])
            for v in row + [0.009 * (p + 1)]
        ]
        text = (
            '\n'.join(
                'moment_coeffs = {' + ', '.join(map(repr, coefficients)) + '}'
                if line.startswith('moment_coeffs =')
                else line
                for line in text.splitlines()
            )
            + '\n'
        )
        path.write_text(text)
        tag = json.loads(
            next(
                line.split('=', 1)[1]
                for line in text.splitlines()
                if line.startswith('potential_tag')
            )
        )
        footer = f'# mtp_model = mtp_m_{head}\n# mtp_descriptor_count = {tag["q"]}\n'
        footer += f'# mtp_model_coeffs_count = {tag["model_coeffs_count"]}\n'
        if 'nn' in tag:
            layers = tag['nn']['hidden_layers']
            footer += f'# mtp_activation = TANH\n# mtp_hidden1 = {layers[0]}\n'
            footer += f'# mtp_hidden2 = {layers[1] if len(layers) > 1 else 0}\n'
        legacy = (
            '\n'.join(line for line in text.splitlines() if not line.startswith('potential_tag'))
            + '\n'
        )
        (directory / (head + '-legacy.mtp')).write_text(legacy + footer)


def site(head, center, edges):
    m0, vector = 0.0, [0.0] * 3
    for _, species, r in edges:
        distance = math.sqrt(sum(x * x for x in r))
        if distance >= 4.8:
            continue
        t = (2 * distance - 0.5 - 4.8) / (4.8 - 0.5)
        radial = (distance - 4.8) ** 2 * (
            0.025 * (1 + 0.2 * center + 0.1 * species)
            + 0.01 * (1 + 0.1 * center - 0.1 * species) * t
        )
        m0 += radial
        for k in range(3):
            vector[k] += radial * r[k] / distance
    scalar = [m0, 2 * m0 * m0, 2 * m0 * m0, sum(x * x for x in vector)]
    model = description(head)
    q = [
        model['bias'][p][center] + sum(a * b for a, b in zip(row + [0.009 * (p + 1)], scalar))
        for p, row in enumerate(model['projection'])
    ]
    return model['species'][center] + head_energy(model, q)


def oracle(head, atoms, reverse=False, delta=1e-5):
    count = len(atoms)
    positions = [[a[k] for k in ('x', 'y', 'z')] for a in atoms.values()]
    velocity = [[a[k] for k in ('vx', 'vy', 'vz')] for a in atoms.values()]
    types = [(2 - int(a['type'])) if reverse else int(a['type']) - 1 for a in atoms.values()]
    shifts = [matvec(CELL, n) for n in itertools.product((-1, 0, 1), repeat=3)]
    energy, forces, virials = [], [[0.0] * 3 for _ in atoms], [[0.0] * 6 for _ in atoms]
    heat = [[0.0] * 3 for _ in atoms]
    sides = ([int(i >= 4) for i in range(count)], [int(i % 2 == 1) for i in range(count)])
    interfaces = [[[0.0] * 3 for _ in atoms] for _ in sides]
    transverse = 0.0
    for i, xi in enumerate(positions):
        edges = []
        for j, xj in enumerate(positions):
            for shift in shifts:
                r = [xj[k] + shift[k] - xi[k] for k in range(3)]
                rsq = sum(x * x for x in r)
                if 0 < rsq < 4.8**2:
                    edges.append((j, types[j], r))
        energy.append(site(head, types[i], edges))
        for edge, (j, species, r) in enumerate(edges):
            derivative = []
            for k in range(3):
                plus, minus = r.copy(), r.copy()
                plus[k] += delta
                minus[k] -= delta
                edges[edge] = (j, species, plus)
                ep = site(head, types[i], edges)
                edges[edge] = (j, species, minus)
                em = site(head, types[i], edges)
                edges[edge] = (j, species, r)
                derivative.append((ep - em) / (2 * delta))
            transverse = max(transverse, abs(r[0] * derivative[1] - r[1] * derivative[0]))
            for k in range(3):
                forces[i][k] += derivative[k]
                forces[j][k] -= derivative[k]
                heat[j][k] -= r[k] * sum(derivative[d] * velocity[j][d] for d in range(3))
                for channel, h in enumerate(sides):
                    interfaces[channel][j][k] -= (h[j] - h[i]) * derivative[k]
            for k, (a, b) in enumerate(PAIRS):
                w = -0.5 * (r[a] * derivative[b] + r[b] * derivative[a])
                virials[i][k] += 0.5 * w
                virials[j][k] += 0.5 * w
    convective = [
        sum(
            (energy[i] + 0.5 * MVV2E * MASS[types[i]] * sum(v * v for v in velocity[i]))
            * velocity[i][k]
            for i in range(count)
        )
        for k in range(3)
    ]
    flux = [convective[k] + sum(b[k] for b in heat) for k in range(3)] + convective
    currents = [
        sum(g[i][k] * velocity[i][k] for i in range(count) for k in range(3)) for g in interfaces
    ]
    return dict(
        energy=energy,
        forces=forces,
        virials=virials,
        flux=flux,
        interfaces=interfaces,
        currents=currents,
        transverse=transverse,
    )


def setup(threads=1, reverse=False):
    text = f'package omp {threads}\nsuffix off\nunits metal\natom_style atomic\nboundary p p p\nnewton on\n'
    text += 'processors * 1 1\natom_modify sort 1 0.0\nregion box prism 0 12 0 12 0 12 1.1 -0.7 0.8 units box\ncreate_box 2 box\n'
    for xyz, species in zip([matvec(CELL, x) for x in FRACTIONAL], TYPES):
        atom_type = 2 - species if reverse else species + 1
        text += f'create_atoms {atom_type} single ' + ' '.join(map(repr, xyz)) + ' units box\n'
    for atom_type in (1, 2):
        text += f'mass {atom_type} {MASS[2 - atom_type if reverse else atom_type - 1]}\n'
    for i in range(8):
        text += f'group a{i} id {i + 1}\nvelocity a{i} set {1.7 * math.sin(i + 0.3)} {1.2 * math.cos(i + 0.7)} {0.9 * math.sin(2 * i + 0.5)}\n'
    text += 'group left id 1:4\ngroup right subtract all left\ngroup odd id 1 3 5 7\ngroup even subtract all odd\n'
    text += 'neighbor 0.5 bin\nneigh_modify every 2 delay 0 check no\n'
    return text


def run(args, label, text, ranks=1, threads=1, expected_error=None):
    folder = args.work / label
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / 'in.lmp'
    script.write_text(text)
    command = [args.mpiexec, '-np', str(ranks)] if ranks > 1 else []
    command += [str(args.lmp), '-log', str(folder / 'log'), '-screen', 'none', '-in', str(script)]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=90,
        env={**os.environ, 'OMP_NUM_THREADS': str(threads), 'OMP_PROC_BIND': 'false'},
    )
    output = (folder / 'log').read_text() if (folder / 'log').exists() else ''
    if expected_error is not None:
        if result.returncode == 0 or expected_error not in output + result.stderr:
            raise AssertionError(
                f'{label}: expected {expected_error!r}: {output[-2000:]} {result.stderr}'
            )
    elif result.returncode:
        raise AssertionError(f'{label}: {output[-3000:]} {result.stderr}')
    return folder


def snapshot(args, head, style, ranks, threads, mode='full', legacy=False, reverse=False):
    label = f'{head}-{style.replace("/", "_")}-r{ranks}-t{threads}-{mode}-{legacy}-{reverse}'
    folder = args.work / label
    model = args.work / 'models' / (head + ('-legacy' if legacy else '') + '.mtp')
    mapping = ('1 0' if reverse else '0 1') if legacy else ('Ni Al' if reverse else 'Al Ni')
    text = setup(threads, reverse)
    text += (
        f'pair_style {style} {model} {mapping}\npair_coeff * *\n'
        if legacy
        else f'pair_style {style}\npair_coeff * * {model} {mapping}\n'
    )
    full = mode in ('full', 'reference')
    virial = full or mode == 'virial'
    flux = mode in ('full', 'flux')
    current = mode in ('full', 'current')
    thermo = ['step']
    fields = ['id', 'type', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'fx', 'fy', 'fz']
    if full:
        text += 'compute eatom all pe/atom\n'
        thermo += ['pe']
        fields += ['c_eatom']
    if virial:
        text += (
            'compute satom all stress/atom NULL pair\ncompute pressure all pressure NULL virial\n'
        )
        thermo += ['vol'] + [f'c_pressure[{k}]' for k in range(1, 7)]
        fields += [f'c_satom[{k}]' for k in range(1, 7)]
    if flux:
        text += 'compute heat all mlip/heat/flux\n'
        thermo += [f'c_heat[{k}]' for k in range(1, 7)]
    if current:
        text += 'compute qlr left mlip/heat/current right\ncompute qrl right mlip/heat/current left\ncompute qodd odd mlip/heat/current even\n'
        text += 'compute gsum all reduce sum c_qlr[1] c_qlr[2] c_qlr[3]\n'
        thermo += ['c_qlr', 'c_qrl', 'c_qodd'] + [f'c_gsum[{k}]' for k in range(1, 4)]
        fields += [f'c_{name}[{k}]' for name in ('qlr', 'qrl', 'qodd') for k in range(1, 4)]
    text += (
        'thermo 1\nthermo_style custom ' + ' '.join(thermo) + '\nthermo_modify format float %.17g\n'
    )
    text += (
        f'dump out all custom 1 {folder}/atoms.dump '
        + ' '.join(fields)
        + '\ndump_modify out sort id format float %.17g\n'
    )
    # Build buffers once, then force migration, neighbor rebuilding and sorting.
    text += 'run 0\ndisplace_atoms right move 2.7 0.2 -0.1 units box\nfix integrate all nve\ntimestep 0.001\nrun 4\n'
    run(args, label, text, ranks, threads)
    atoms, thermo = read_dump(folder / 'atoms.dump'), read_thermo(folder / 'log')
    expected = oracle(head, atoms, reverse)
    finer = oracle(head, atoms, reverse, delta=3e-6)
    if expected['transverse'] < 1e-8:
        raise AssertionError('fixture must exercise a non-symmetric heat virial')
    for k, value in enumerate(expected['flux']):
        close(value, finer['flux'][k], 'finite-difference convergence', atol=1e-9, rtol=1e-7)
    for i, atom in enumerate(atoms.values()):
        for k, name in enumerate(('fx', 'fy', 'fz')):
            close(atom[name], expected['forces'][i][k], label + ' ' + name)
        if full:
            close(
                atom['c_eatom'],
                expected['energy'][i],
                label + ' site energy',
                atol=1e-11,
                rtol=1e-10,
            )
        if virial:
            for k in range(6):
                close(
                    -atom[f'c_satom[{k + 1}]'] / NKTv2P,
                    expected['virials'][i][k],
                    label + ' site virial',
                )
        if current:
            for k in range(3):
                g = atom[f'c_qlr[{k + 1}]']
                close(g, expected['interfaces'][0][i][k], label + ' interface force')
                close(
                    -atom[f'c_qrl[{k + 1}]'], g, label + ' group exchange', atol=1e-12, rtol=1e-12
                )
                close(
                    atom[f'c_qodd[{k + 1}]'],
                    expected['interfaces'][1][i][k],
                    label + ' second partition',
                )
    if full:
        close(
            thermo['PotEng'],
            sum(expected['energy']),
            label + ' total energy',
            atol=1e-11,
            rtol=1e-10,
        )
    if virial:
        for k in range(6):
            close(
                thermo[f'c_pressure[{k + 1}]'] * thermo['Volume'] / NKTv2P,
                sum(w[k] for w in expected['virials']),
                label + ' global virial',
            )
    if flux:
        for k, value in enumerate(expected['flux']):
            close(thermo[f'c_heat[{k + 1}]'], value, label + ' heat current')
    if current:
        for name, value in zip(
            ('qlr', 'qrl', 'qodd'),
            (expected['currents'][0], -expected['currents'][0], expected['currents'][1]),
        ):
            close(thermo['c_' + name], value, label + ' ' + name)
        for k in range(3):
            close(
                thermo[f'c_gsum[{k + 1}]'],
                sum(g[k] for g in expected['interfaces'][0]),
                label + ' repeated access',
            )
    return atoms, thermo


def negative_cases(args):
    text = (args.work / 'models/n2.mtp').read_text()
    cases = {
        'conflict': (text + '# mtp_model = mtp_m_q2\n', 'conflicting'),
        'wrong-type': (text.replace('"type":"MTP_M"', '"type":"MTP"'), 'conflicting model type'),
        'unsupported-type': (
            text.replace('"type":"MTP_M"', '"type":"MTPNN1"'),
            'does not support model type',
        ),
        'short-coefficients': (
            text.replace('moment_coeffs = {', 'moment_coeffs = {}\nunused = {'),
            'moment_coeffs',
        ),
        'missing-head': (
            '\n'.join(s for s in text.splitlines() if not s.startswith('model_coeffs')),
            'model_coeffs',
        ),
        'long-range': (text + 'les_version = 2\n', 'long-range'),
        'legacy-long-range': (
            (args.work / 'models/n2-legacy.mtp').read_text() + '# sog_channels = 1\n',
            'long-range',
        ),
    }
    for name, (contents, error) in cases.items():
        model = args.work / 'models' / ('invalid-' + name + '.mtp')
        model.write_text(contents)
        run(
            args,
            name,
            setup() + f'pair_style mlip/transport {model} 0 1\npair_coeff * *\nrun 0\n',
            args.ranks[-1],
            expected_error=error,
        )
    for suffix in ('', '-legacy'):
        model = args.work / 'models' / ('n2' + suffix + '.mtp')
        run(
            args,
            'spline-reject' + suffix,
            setup() + f'pair_style mlip/transport/spline {model} 0 1\n',
            args.ranks[-1],
            expected_error='does not support',
        )
    model = args.work / 'models/n2.mtp'
    run(
        args,
        'bad-mapping',
        setup() + f'pair_style mlip/transport {model} Al Fe\n',
        args.ranks[-1],
        expected_error='Fe',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--ranks', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument(
        '--without-opt', action='store_true', help='For a transport-only installation'
    )
    args = parser.parse_args()
    args.lmp, args.work = args.lmp.resolve(), args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    models(args.work / 'models')
    count = 0
    for head in HEADS:
        reference = None
        for rank in args.ranks:
            for style, threads in (('mlip/transport', 1), ('mlip/transport/omp', 2)):
                actual = snapshot(args, head, style, rank, threads)
                if reference is None:
                    reference = actual
                else:
                    for i, atom in actual[0].items():
                        for field, value in atom.items():
                            close(
                                value,
                                reference[0][i][field],
                                f'{head} parallel {field}',
                                atol=3e-9,
                                rtol=3e-9,
                            )
                    for field, value in actual[1].items():
                        close(
                            value,
                            reference[1][field],
                            f'{head} parallel {field}',
                            atol=3e-8,
                            rtol=3e-9,
                        )
                count += 1
        if not args.without_opt:
            actual = snapshot(args, head, 'mlip/opt', 1, 1, 'reference')
            for i, atom in actual[0].items():
                for field, value in atom.items():
                    close(
                        value, reference[0][i][field], f'{head} opt {field}', atol=3e-9, rtol=3e-9
                    )
            count += 1
        for mode in ('flux', 'current', 'virial'):
            snapshot(
                args, head, 'mlip/transport/omp', args.ranks[-1], 2, mode, legacy=True, reverse=True
            )
            count += 1
        print(
            f'PASS {head}: angular finite differences, energy/force/virial, heat, MPI/OMP and legacy mapping',
            flush=True,
        )
    negative_cases(args)
    print(f'PASS {count} numerical cases and 10 rejection cases', flush=True)


if __name__ == '__main__':
    main()
