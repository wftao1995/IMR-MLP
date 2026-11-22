"""LAMMPS entry-point tests for classic MTP projections, virials and neighbor lists."""

import argparse
import os
import re
import tempfile
from pathlib import Path

from run_regression import PRESSURE, close, dump_rows, execute, thermo


def write_model(path, duplicate=False, angular=False):
    basics = ['{0,0,0,0}']
    mapping = [0, 0] if duplicate else [0]
    weights = [0.25, 0.5] if duplicate else [0.75]
    rules = []
    if angular:
        # An oriented squared moment gives different unsymmetrized xy and yx.
        basics.append('{0,1,0,0}')
        rules.append('{1,1,1,2}')
        mapping.append(2)
        weights.append(0.2)
    path.write_text(
        'MTP\nversion = 1.1.0\npotential_name = classic-regression\nspecies_count = 1\n'
        'radial_basis_type = RBChebyshev\nmin_dist = 0\nmax_dist = 5\nradial_basis_size = 2\n'
        'radial_funcs_count = 1\nradial_coeffs\n0-0\n{0.32, 0.075}\n'
        f'alpha_moments_count = {len(basics) + len(rules)}\n'
        f'alpha_index_basic_count = {len(basics)}\nalpha_index_basic = {{{",".join(basics)}}}\n'
        f'alpha_index_times_count = {len(rules)}\nalpha_index_times = {{{",".join(rules)}}}\n'
        f'alpha_scalar_moments = {len(mapping)}\nalpha_moment_mapping = {{{",".join(map(str, mapping))}}}\n'
        f'species_coeffs = {{0.18}}\nmoment_coeffs = {{{",".join(map(str, weights))}}}\n'
    )


def prefix(args):
    text = f'plugin load "{args.plugin.resolve()}"\n' if args.plugin else ''
    if args.backend == 'omp':
        text += f'package omp {args.threads}\n'
    return text


def geometry(args, delta=(2.0, 0.0, 0.0), size=12, extra=None, tilted=False, second_type=1):
    region = (
        f'prism 0 {size} 0 {size} 0 {size} 1.1 -0.7 0.8'
        if tilted
        else f'block 0 {size} 0 {size} 0 {size}'
    )
    text = (
        prefix(args)
        + f'units metal\natom_style atomic\nprocessors {args.ranks} 1 1\n'
        + f'region box {region} units box\ncreate_box {second_type} box\n'
    )
    # Straddle the x-domain boundary in the two-rank small fixture.
    origin = (5.0, 4.0, 4.0)
    positions = [(1, origin), (second_type, tuple(a + b for a, b in zip(origin, delta)))]
    if extra:
        positions.append((1, extra))
    for atom_type, point in positions:
        text += f'create_atoms {atom_type} single ' + ' '.join(map(str, point)) + ' units box\n'
    return text + 'mass * 26.98\nneighbor 1 nsq\nneigh_modify delay 0 every 1 check yes\n'


def pair(args, model, options='', mapping='0', precision='fp64'):
    styles = {'cpu': 'mlip/opt', 'omp': 'mlip/opt/omp', 'fallback': 'mlip/gpudirect device cpu'}
    style = styles.get(args.backend, f'mlip/gpudirect device {args.backend} precision {precision}')
    return f'pair_style {style} {options}\npair_coeff * * "{model}" {mapping}\n'


def outputs(dump, mode='all'):
    fields, columns, text = ['step', 'vol'], ['id', 'fx', 'fy', 'fz'], ''
    if mode in ('all', 'energy'):
        fields.append('pe')
        columns.append('c_e')
        text += 'compute e all pe/atom\n'
    if mode in ('all', 'global'):
        text += 'compute p all pressure NULL pair\n'
        fields.append('c_p[*]')
    if mode in ('all', 'site'):
        text += 'compute w all stress/atom NULL pair\n'
        columns.append('c_w[*]')
    return (
        text
        + 'thermo 1\nthermo_style custom '
        + ' '.join(fields)
        + '\nthermo_modify norm no format float %.17g\n'
        + f'dump d all custom 1 "{dump}" '
        + ' '.join(columns)
        + '\ndump_modify d sort id format float %.17g\n'
    )


def run(args, work, name, text, error=None):
    script = work / f'in.{name}'
    script.write_text(text)
    return execute(args, script, args.ranks, work / f'{name}.log', error)


def projections(args, work):
    cases = {}
    for name in ('single', 'duplicate'):
        for mode in ('force', 'energy'):
            cases[f'{name}-{mode}'] = (name, (2.0, 0.0, 0.0), mode)
    h = 1e-5
    for sign in (-1, 1):
        cases[f'dx{sign}'] = ('duplicate', (2.0 + sign * h, 0.0, 0.0), 'energy')
    delta = (2.0, 1.0, 0.7)
    for mode in ('global', 'site', 'all'):
        cases[mode] = ('angular', delta, mode)
    cases['overlay'] = ('angular', delta, 'all')
    components = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for k, (a, b) in enumerate(components):
        for sign in (-1, 1):
            d = list(delta)
            shift = sign * h if a == b else sign * h / 2
            d[a] += shift * delta[b]
            if a != b:
                d[b] += shift * delta[a]
            cases[f'strain{k}_{sign}'] = ('angular', d, 'energy')
    decks = []
    for label, (model, d, mode) in cases.items():
        spec = pair(args, work / (model + '.mtp'))
        if label == 'overlay':
            style, coeff = spec.splitlines()
            substyle = style.split()[1]
            spec = (
                style.replace('pair_style ', 'pair_style hybrid/overlay ')
                + ' zero 5.0\n'
                + coeff.replace('pair_coeff * * ', f'pair_coeff * * {substyle} ')
                + '\npair_coeff * * zero\n'
            )
        decks.append(geometry(args, d) + spec + outputs(work / label, mode) + 'run 0\n')
    values = thermo(run(args, work, 'projections', 'clear\n'.join(decks)))
    if len(values) != len(cases):
        raise AssertionError('Missing projection snapshots')
    frame = dict(zip(cases, values))
    for label in ('single-force', 'single-energy', 'duplicate-force', 'duplicate-energy'):
        close([r[1] for r in dump_rows(work / label)], [-2.34, 2.34], label)
    close([frame['duplicate-energy']['PotEng']], [frame['single-energy']['PotEng']], 'energy')
    fd = -(frame['dx1']['PotEng'] - frame['dx-1']['PotEng']) / (2 * h)
    close([fd], [2.34], 'coordinate finite difference')
    for label in ('global', 'site', 'all', 'overlay'):
        for k in range(6):
            fd = -(frame[f'strain{k}_1']['PotEng'] - frame[f'strain{k}_-1']['PotEng']) / (2 * h)
            if label != 'site':
                w = frame[label][f'c_p[{k + 1}]'] * frame[label]['Volume'] / PRESSURE
                close([w], [fd], f'{label} global strain component {k}')
            if label != 'global':
                site = [-r[-6 + k] / PRESSURE for r in dump_rows(work / label)]
                close(site, [fd / 2, fd / 2], f'{label} site strain component {k}')


def species_pairs(args, work):
    # Two-digit labels exercise both sides of the radial pair header, even when
    # LAMMPS only uses one of the eleven model species.
    species = 11
    model = work / 'eleven.mtp'
    text = (work / 'single.mtp').read_text()
    radial = '\n'.join(
        f'{i}-{j}\n' + ('{0.32, 0.075}' if i == j == 10 else '{0, 0}')
        for i in range(species)
        for j in range(species)
    )
    text = text.replace('species_count = 1\n', f'species_count = {species}\n')
    text = text.replace('0-0\n{0.32, 0.075}', radial)
    model.write_text(text.replace('{0.18}', '{' + ','.join(['0.18'] * species) + '}'))
    dump = work / 'eleven-forces'
    run(
        args,
        work,
        'eleven',
        geometry(args) + pair(args, model, mapping='10') + outputs(dump) + 'run 0\n',
    )
    close([r[1] for r in dump_rows(dump)], [-2.34, 2.34], 'eleven species')


def filtered_overlay(args, work):
    base = geometry(args, second_type=2)
    style, coeff = pair(args, work / 'single.mtp', mapping='0 0').splitlines()
    style = style.removeprefix('pair_style ')
    substyle = style.split()[0]
    overlay = (
        f'pair_style hybrid/overlay {style} zero 5\n'
        + coeff.replace('* * ', f'* * {substyle} ')
        + '\npair_coeff * * zero\n'
    )
    dump = work / 'full-overlay'
    changes = 'pair_coeff 1 2 none\npair_coeff 1 2 zero\nrun 0\n'
    run(args, work, 'initial-filter', base + overlay + changes, 'hybrid filters type pair 1 2')
    run(
        args,
        work,
        'filtered-overlay',
        base + overlay + outputs(dump) + 'run 0\n' + changes,
        'hybrid filters type pair 1 2',
    )
    close([r[1] for r in dump_rows(dump)], [-2.34, 2.34], 'full two-type overlay')


def environment(args, work, model, options=''):
    work.mkdir(exist_ok=True)
    base = geometry(args)
    spec = pair(args, model, options)
    run(
        args,
        work,
        'units',
        base.replace('units metal', 'units real') + spec + 'run 0\n',
        'units metal',
    )
    if args.backend in ('cpu', 'omp'):
        run(
            args,
            work,
            'budget-units',
            base.replace('units metal', 'units real')
            + pair(args, model, 'memory_budget_mib 32')
            + 'run 0\n',
            'units metal',
        )
    run(
        args,
        work,
        'newton',
        base.replace('atom_style atomic', 'newton off\natom_style atomic') + spec + 'run 0\n',
        'Newton pair on',
    )
    two = base.replace('atom_style atomic', 'dimension 2\natom_style atomic').replace(
        '0 12 0 12 0 12', '0 12 0 12 -0.5 0.5'
    )
    two = re.sub(r'(create_atoms 1 single \S+ \S+) \S+', r'\1 0', two)
    run(args, work, 'dimension', two + spec + 'run 0\n', 'dimension 3')
    run(
        args,
        work,
        'late-exclude',
        base + spec + 'run 0\nneigh_modify exclude type 1 1\nrun 0\n',
        'neighbor exclusions',
    )
    restart = work / 'classic.restart'
    run(args, work, 'restart', base + spec + f'run 0\nwrite_restart "{restart}"\n')
    if model.read_bytes() not in restart.read_bytes():
        raise AssertionError('Restart did not retain the original model bytes')
    run(
        args,
        work,
        'restart-include',
        prefix(args)
        + f'read_restart "{restart}"\n'
        + 'group subset type 1\natom_modify first subset\nneigh_modify include subset\nrun 0\n',
        'neigh_modify include',
    )
    if args.molecular:
        run(
            args,
            work,
            'special',
            base.replace('atom_style atomic', 'atom_style bond')
            + spec
            + 'special_bonds lj/coul 0 0 0\nrun 0\n',
            'special_bonds',
        )


def device_lists(args, work):
    # nsq provides a bounded LAMMPS reference even for the large vacuum boxes.
    os.environ['GPML_VERIFY_DEVICE_NEIGHBORS'] = '1'
    for size, precision in ((12, 'fp64'), (2100, 'fp64'), (6000, 'fp64'), (2100, 'mixed')):
        base = geometry(
            args, (2.0, 1.0, 0.7), size=size, extra=(size - 3.0,) * 3, tilted=size == 12
        )
        if size == 12:
            base += 'lattice sc 2.4\ncreate_atoms 1 box basis 1 1\n'
        reference = []
        for mode in ('host', 'resident', 'tiled', 'auto'):
            label = f'list-{size}-{precision}-{mode}'
            spec = pair(
                args,
                work / 'angular.mtp',
                f'neighbor_mode {mode} memory_budget_mib 32 centers_per_chunk 2',
                precision=precision,
            )
            restart = work / f'{label}.restart'
            dump = work / f'{label}.*'
            monitor = outputs(dump) + 'fix integ all nve\n'
            if size > 12:
                # LAMMPS's separate atom-sorting grid is also dense.
                monitor = 'atom_modify sort 0 0.0\n' + monitor
            if size == 2100:
                monitor = 'neigh_modify binsize 0.1\n' + monitor
            deck = (
                base
                + spec
                + 'velocity all set 0.01 0 0\n'
                + monitor
                + f'run 2\nwrite_restart "{restart}"\nclear\n'
            )
            deck += prefix(args) + f'read_restart "{restart}"\nneighbor 1 nsq\n'
            deck += 'neigh_modify delay 0 every 1 check no\n' + monitor + 'run 1\n'
            log = run(args, work, label, deck)
            if mode != 'host':
                peaks = [int(x) for x in re.findall(r'peak tracked bytes (\d+)', log)]
                if not peaks or max(peaks) > 32 * 2**20:
                    raise AssertionError(f'{label} did not honor the device budget: {peaks}')
            frames = thermo(
                '\n'.join(line for line in log.splitlines() if 'mlip/gpudirect rank ' not in line)
            )
            if [r['Step'] for r in frames] != [0, 1, 2, 2, 3]:
                raise AssertionError(f'{label} did not report every trajectory frame')
            values = [r['PotEng'] for r in frames]
            for r in frames:
                values.extend(r[f'c_p[{k}]'] * r['Volume'] / PRESSURE for k in range(1, 7))
            for step in range(4):
                for atom in dump_rows(work / f'{label}.{step}'):
                    values.extend(atom[1:5])
                    values.extend(v / PRESSURE for v in atom[5:])
            if mode == 'host':
                reference = values
            else:
                if precision == 'mixed':
                    close(values, reference, label, 1e-5, 1e-5)
                else:
                    close(values, reference, label)


def auto_tiled(args, work):
    # Replicate along the decomposition axis to keep the full edge array
    # above 2 MiB per rank while the snapshot and an inference chunk fit.
    base = geometry(args) + 'lattice sc 1.0 origin 0.5 0.5 0.5\ncreate_atoms 1 box basis 1 1\n'
    if args.ranks > 1:
        base += f'replicate {args.ranks} 1 1\n'
    model = work / 'single.mtp'
    reference = None
    for mode in ('host', 'auto'):
        label = f'capacity-{mode}'
        dump = work / f'{label}.dump'
        options = f'neighbor_mode {mode}'
        if mode == 'auto':
            options += ' memory_budget_mib 2 centers_per_chunk 64'
        log = run(args, work, label, base + pair(args, model, options) + outputs(dump) + 'run 0\n')
        frame = thermo(log)[0]
        values = [frame['PotEng']]
        values.extend(frame[f'c_p[{k}]'] * frame['Volume'] / PRESSURE for k in range(1, 7))
        for row in dump_rows(dump):
            values.extend(row[1:5])
            values.extend(v / PRESSURE for v in row[5:])
        if mode == 'host':
            reference = values
        else:
            if 'device neighbors tiled (capacity selection)' not in log:
                raise AssertionError('auto did not select tiled under the constrained budget')
            close(values, reference, label, 1e-6, 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lmp', required=True, type=Path)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument(
        '--backend', choices=['cpu', 'omp', 'fallback', 'cuda', 'hip'], required=True
    )
    parser.add_argument('--ranks', type=int, default=1)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--molecular', action='store_true')
    parser.add_argument('--always-mpi', action='store_true')
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    args.threads = 2 if args.backend == 'omp' else 1
    args.timeout = 120
    with tempfile.TemporaryDirectory(prefix='standalone-classic-') as tmp:
        work = (args.work or Path(tmp)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        for name in ('single', 'duplicate', 'angular'):
            write_model(
                work / (name + '.mtp'), duplicate=name != 'single', angular=name == 'angular'
            )
        projections(args, work)
        species_pairs(args, work)
        filtered_overlay(args, work)
        model = work / 'duplicate.mtp'
        if args.backend in ('cuda', 'hip'):
            for mode in ('host', 'resident'):
                environment(args, work / mode, model, f'neighbor_mode {mode}')
            device_lists(args, work)
            auto_tiled(args, work)
        else:
            environment(args, work, model)


if __name__ == '__main__':
    main()
