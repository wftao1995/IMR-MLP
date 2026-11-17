"""Frozen, unit-aware reduced-precision gates; FP64 comparisons stay unchanged."""

import math

MODES = ('fp64', 'mixed', 'mixed-aggressive', 'mixed-compute', 'fp32')


def relative(reference, actual, floor):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(reference, actual))) / max(
        math.sqrt(sum(a * a for a in reference)), floor * math.sqrt(len(reference))
    )


def dump_volume(path):
    lines = path.read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith('ITEM: BOX BOUNDS'))
    b = [list(map(float, lines[at + d].split())) for d in (1, 2, 3)]
    lx, ly, lz = [v[1] - v[0] for v in b]
    if 'xy' in lines[at].split():
        xy, xz, yz = [v[2] for v in b]
        lx -= max(0.0, xy, xz, xy + xz) - min(0.0, xy, xz, xy + xz)
        ly -= max(0.0, yz) - min(0.0, yz)
    volume = lx * ly * lz
    if not math.isfinite(volume) or volume <= 0:
        raise AssertionError('Invalid cell volume')
    return volume


def metrics(reference, actual, expected, rows, precision, global_only=False, volume=1728.0):
    if len(reference) != 7 or len(actual) != 7 or len(expected) != len(rows) or not rows:
        raise AssertionError('Invalid global result or atom count')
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
        virial_relative_l2=relative(reference[1:], actual[1:], 1e-10 * volume / 1.6021765e6),
    )
    limits = dict(
        energy_per_atom=scale * 1e-5,
        force_relative_l2=scale * 1e-4,
        force_max_absolute=scale * 1e-3,
        virial_relative_l2=5e-4 if precision == 'mixed-aggressive' else scale * 1e-4,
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
