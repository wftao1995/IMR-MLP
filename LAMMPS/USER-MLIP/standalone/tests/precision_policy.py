"""Frozen, unit-aware reduced-precision gates; FP64 comparisons stay unchanged."""

import math

MODES = ('fp64', 'mixed', 'mixed-aggressive', 'mixed-compute', 'fp32')
MIXED_POLICY_VERSION = 3
VIRIAL_COMPONENTS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')
METAL_PRESSURE = 1.6021765e6  # bar per eV/angstrom^3, LAMMPS metal units
PRESSURE_ABSOLUTE_BAR = 1.0
MD_RELATIVE_TOLERANCE = 1e-4


def relative(reference, actual, floor):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(reference, actual))) / max(
        math.sqrt(sum(a * a for a in reference)), floor * math.sqrt(len(reference))
    )


def dump_volume(path):
    with path.open() as stream:
        header = next(line for line in stream if line.startswith('ITEM: BOX BOUNDS'))
        return cell_volume(header, [list(map(float, next(stream).split())) for _ in range(3)])


def cell_volume(header, b):
    fields = header.split()
    if 'abc' in fields:
        a, v, c = [row[:3] for row in b]
        volume = (
            a[0] * (v[1] * c[2] - v[2] * c[1])
            + a[1] * (v[2] * c[0] - v[0] * c[2])
            + a[2] * (v[0] * c[1] - v[1] * c[0])
        )
    else:
        lx, ly, lz = [v[1] - v[0] for v in b]
        if 'xy' in fields:
            xy, xz, yz = [v[2] for v in b]
            lx -= max(0.0, xy, xz, xy + xz) - min(0.0, xy, xz, xy + xz)
            ly -= max(0.0, yz) - min(0.0, yz)
        volume = lx * ly * lz
    if not math.isfinite(volume) or volume <= 0:
        raise AssertionError('Invalid cell volume')
    return volume


def worst_pressure_component(components, volume):
    factor = METAL_PRESSURE / volume
    worst = None
    for atom, component, reference, actual in components:
        reference_bar = reference * factor
        error_eV = abs(actual - reference)
        error_bar = error_eV * factor
        allowed = PRESSURE_ABSOLUTE_BAR + MD_RELATIVE_TOLERANCE * abs(reference_bar)
        ratio = error_bar / allowed
        if worst is None or ratio > worst['ratio']:
            worst = dict(
                component=component,
                reference=reference_bar,
                absolute_error=error_bar,
                allowed=allowed,
                ratio=ratio,
                unit='bar',
                virial_error_eV=error_eV,
            )
            if atom is not None:
                worst['atom_id'] = int(atom)
    return worst


def metrics(reference, actual, expected, rows, precision, global_only=False, volume=1728.0):
    if not math.isfinite(volume) or volume <= 0:
        raise AssertionError('Invalid cell volume')
    if len(reference) != 7 or len(actual) != 7 or len(expected) != len(rows) or not rows:
        raise AssertionError('Invalid global result or atom count')
    if len({r[0] for r in rows}) != len(rows) or any(
        len(r) < (4 if global_only else 11) for r in expected + rows
    ):
        raise AssertionError('Repeated atom ID or missing atom components')
    if any(len(a) != len(b) for a, b in zip(expected, rows)) and not global_only:
        raise AssertionError('Per-atom result dimensions differ')
    if any(a[0] != b[0] for a, b in zip(expected, rows)):
        raise AssertionError('Atom identities differ')
    values = reference + actual + [x for row in expected + rows for x in row]
    if not all(math.isfinite(v) for v in values):
        raise AssertionError('Nonfinite reduced-precision output')
    scale = 10 if precision == 'fp32' else 1
    f0 = [v for row in expected for v in row[1:4]]
    f1 = [v for row in rows for v in row[1:4]]
    result = dict(
        energy_per_atom=abs(actual[0] - reference[0]) / len(rows),
        force_relative_l2=relative(f0, f1, 1e-12),
        force_max_absolute=max(abs(a - b) for a, b in zip(f0, f1)),
        virial_relative_l2=relative(reference[1:], actual[1:], 1e-10 * volume / METAL_PRESSURE),
    )
    limits = dict(
        energy_per_atom=scale * 1e-5,
        force_relative_l2=scale * 1e-4,
        force_max_absolute=scale * 1e-3,
        virial_relative_l2=5e-4 if precision == 'mixed-aggressive' else scale * 1e-4,
    )
    if precision == 'mixed':
        result['policy_version'] = MIXED_POLICY_VERSION
        legacy = ['force_relative_l2', 'virial_relative_l2']
        result['legacy_relative_passed'] = all(result[k] <= limits[k] for k in legacy)
        for key in legacy:
            del limits[key]
        for label, ref, value, absolute in (
            ('force', f0, f1, 1e-4),
            (
                'pressure',
                [x * METAL_PRESSURE / volume for x in reference[1:]],
                [x * METAL_PRESSURE / volume for x in actual[1:]],
                PRESSURE_ABSOLUTE_BAR,
            ),
        ):
            ref_rms = math.sqrt(math.fsum(x * x for x in ref) / len(ref))
            error_rms = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(ref, value)) / len(ref))
            allowed = absolute + MD_RELATIVE_TOLERANCE * ref_rms
            result[label + '_rms_reference'] = ref_rms
            result[label + '_rms_error'] = error_rms
            result[label + '_rms_allowed'] = allowed
            result[label + '_rms_ratio'] = error_rms / allowed
            limits[label + '_rms_ratio'] = 1.0
        index = max(range(len(f0)), key=lambda i: abs(f0[i] - f1[i]))
        result['worst_force'] = dict(
            atom_id=int(rows[index // 3][0]),
            component='xyz'[index % 3],
            absolute_error=result['force_max_absolute'],
        )
    passed = {key: result[key] <= limit for key, limit in limits.items()}
    if not global_only:
        passed['site_energy_sum'] = (
            abs(sum(r[4] for r in rows) - actual[0]) / len(rows) <= scale * 1e-5
        )
        passed['site_virial_sum'] = all(
            abs(sum(r[5 + d] for r in rows) - actual[1 + d])
            <= scale * (1e-6 + 1e-4 * abs(actual[1 + d]))
            for d in range(6)
        )
        passed['site_energy'] = all(
            abs(a[4] - b[4]) <= scale * (1e-5 + 1e-4 * abs(a[4])) for a, b in zip(expected, rows)
        )
        passed['site_virial'] = all(
            abs(a[d] - b[d]) <= scale * (1e-6 + 1e-4 * abs(a[d]))
            for a, b in zip(expected, rows)
            for d in range(5, 11)
        )
        passed['observables'] = all(
            abs(a - b) <= scale * (1e-6 + 1e-4 * abs(a))
            for left, right in zip(expected, rows)
            for a, b in zip(left[11:], right[11:])
        )
        if precision == 'mixed':
            result['legacy_site_virial_checks'] = {
                key: passed[key] for key in ('site_virial', 'site_virial_sum')
            }
            atomic_volume = volume / len(rows)
            result['mean_atomic_volume_angstrom3'] = atomic_volume
            for key, label, values, normalizer in (
                (
                    'site_virial',
                    'site_pressure',
                    (
                        (a[0], component, a[k], b[k])
                        for a, b in zip(expected, rows)
                        for k, component in enumerate(VIRIAL_COMPONENTS, 5)
                    ),
                    atomic_volume,
                ),
                (
                    'site_virial_sum',
                    'sum_pressure',
                    (
                        (None, component, actual[k + 1], math.fsum(r[k + 5] for r in rows))
                        for k, component in enumerate(VIRIAL_COMPONENTS)
                    ),
                    volume,
                ),
            ):
                worst = worst_pressure_component(values, normalizer)
                result['worst_' + label] = worst
                result[label + '_max_ratio'] = worst['ratio']
                limits[label + '_max_ratio'] = 1.0
                passed[key] = worst['ratio'] <= 1.0
            if not passed['site_energy']:
                a, b = max(
                    zip(expected, rows),
                    key=lambda pair: abs(pair[0][4] - pair[1][4]) / (1e-5 + 1e-4 * abs(pair[0][4])),
                )
                error, allowed = abs(a[4] - b[4]), 1e-5 + 1e-4 * abs(a[4])
                result['worst_site_energy'] = dict(
                    atom_id=int(a[0]),
                    component='energy',
                    absolute_error=error,
                    allowed=allowed,
                    ratio=error / allowed,
                    unit='eV',
                )
    result.update(
        limits=limits,
        checks=passed,
        passed=all(passed.values()),
        stress_floor_bar=1e-10,
        force_floor_eV_A=1e-12,
        volume_angstrom3=volume,
    )
    return result


def drift_limit(fp64):
    return min(1e-4, max(2 * fp64, 1e-5))
