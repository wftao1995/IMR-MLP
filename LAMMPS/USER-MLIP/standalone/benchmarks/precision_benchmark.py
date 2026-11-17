#!/usr/bin/env python3
"""Frozen precision accuracy and paired performance on allocated accelerators.

Dataset JSON contains models, configurations and explicit points. Each point
names a model, configuration, ranks and F/EFW/atom profile. Five alternating
warm pairs are retained, including pilots, raw logs, process VRAM samples and
FP64 CPU/device accuracy references. Missing memory evidence never passes a gate.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from precision_policy import metrics, dump_volume


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def quote(path):
    return '"' + str(path).replace('"', '\\"') + '"'


def validate_dynamics(settings):
    """A moving benchmark must specify physical masses and a stable timestep."""
    required = {'masses', 'timestep', 'temperature', 'seed'}
    if set(settings) != required:
        raise ValueError('Dynamics requires exactly masses, timestep, temperature and seed')
    if not settings['masses'] or any(not math.isfinite(v) or v <= 0 for v in settings['masses']):
        raise ValueError('Invalid dynamics masses')
    if not math.isfinite(settings['timestep']) or settings['timestep'] <= 0:
        raise ValueError('Invalid dynamics timestep')
    if not math.isfinite(settings['temperature']) or settings['temperature'] < 0:
        raise ValueError('Invalid dynamics temperature')
    if not isinstance(settings['seed'], int) or not 0 < settings['seed'] < 900000000:
        raise ValueError('Invalid dynamics velocity seed')


def sample_lengths(rates, target, moving):
    counts = {r: max(1, math.ceil(target / rates[r])) for r in rates}
    warms = {r: max(1, math.ceil(0.3 / rates[r])) for r in rates}
    if moving:
        # Match the physical time and initial equilibration of every paired run.
        counts = {r: max(counts.values()) for r in rates}
        warms = {r: max(warms.values()) for r in rates}
    return counts, warms


class Memory:
    """Sample actual process VRAM, including runtime allocations, outside counters.

    CUDA uses nvidia-smi process accounting; HIP uses KFD process vram_* sysfs.
    This is a sampled lower bound on peak (100 ms requested cadence), never the
    allocator's tracked byte count. A missing sample remains unavailable.
    """

    def __init__(self, backend, folder):
        self.backend, self.folder = backend, folder
        self.done = threading.Event()
        self.rows = []

    def sample(self):
        pids = []
        for p in self.folder.glob('placement-*.json'):
            try:
                pids.append(int(json.loads(p.read_text()).get('pid', p.stem.rsplit('-', 1)[-1])))
            except (OSError, ValueError, KeyError):
                pass
        if not pids:
            return
        if self.backend == 'cuda':
            r = subprocess.run(
                [
                    'nvidia-smi',
                    '--query-compute-apps=pid,used_memory',
                    '--format=csv,noheader,nounits',
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            if r.returncode:
                raise RuntimeError(r.stderr)
            found = {
                int(a): int(b) * 1024**2
                for a, b in (line.split(',') for line in r.stdout.splitlines())
                if b.strip().isdigit()
            }
        else:
            found = {}
            for pid in pids:
                files = list(Path('/sys/class/kfd/kfd/proc', str(pid)).glob('vram_*'))
                if files:
                    found[pid] = sum(int(f.read_text()) for f in files)
        sizes = {str(pid): found[pid] for pid in pids if pid in found}
        self.rows.append(dict(time_ns=time.time_ns(), bytes_by_pid=sizes, expected_pids=pids))

    def collect(self):
        with (self.folder / 'memory.jsonl').open('w') as out:
            while not self.done.is_set():
                try:
                    self.sample()
                except Exception as e:
                    self.rows.append(dict(time_ns=time.time_ns(), error=str(e)))
                if self.rows:
                    out.write(json.dumps(self.rows[-1]) + '\n')
                    out.flush()
                self.done.wait(0.1)

    def __enter__(self):
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.done.set()
        self.thread.join()

    def report(self, ranks):
        valid = [
            sum(r['bytes_by_pid'].values())
            for r in self.rows
            if len(r.get('bytes_by_pid', {})) == ranks
        ]
        return dict(
            sampled_peak_bytes=max(valid) if valid else None,
            complete_samples=len(valid),
            method='nvidia-smi process VRAM' if self.backend == 'cuda' else 'KFD process vram_*',
            requested_interval_seconds=0.1,
            peak_is_sampled_lower_bound=True,
        )


def source(model, configuration, root, backend, precision, profile, warmup, steps, check=False):
    cpu = precision == 'cpu'
    style = 'mlip/opt' if cpu else 'mlip/gpudirect'
    options = '' if cpu else 'device ' + backend + ' precision ' + precision
    s = 'units metal\natom_style atomic\nboundary p p p\nnewton on\n'
    s += (
        'read_data ' + quote(root / configuration['file']) + '\nmass * 27\nvelocity all set 0 0 0\n'
    )
    if configuration.get('replicate'):
        s += 'replicate ' + ' '.join(map(str, configuration['replicate'])) + '\n'
    dynamics = configuration.get('dynamics')
    if dynamics:
        validate_dynamics(dynamics)
        if len(dynamics['masses']) != len(model.get('mapping', '0 1').split()):
            raise ValueError('One dynamics mass is required per mapped atom type')
        s += ''.join('mass %d %.17g\n' % (i + 1, m) for i, m in enumerate(dynamics['masses']))
    s += (
        'pair_style '
        + style
        + ' '
        + options
        + '\npair_coeff * * '
        + quote(root / model['model'])
        + ' '
        + model.get('mapping', '0 1')
        + '\n'
    )
    s += 'neighbor 0.5 bin\nneigh_modify every 1 delay 0 check yes\ntimer full nosync\n'
    s += 'compute be all pe pair\ncompute bp all pressure NULL pair\n'
    if check or profile == 'atom':
        s += 'compute ba all pe/atom pair\ncompute bs all stress/atom NULL pair\n'
    globals_ = 'c_be ' + ' '.join('c_bp[%d]' % i for i in range(1, 7))
    s += (
        'thermo 1000000000\nthermo_style custom step atoms'
        + (' ' + globals_ if check or profile != 'F' else '')
        + '\nthermo_modify norm no format float %.17g\n'
    )
    if check:
        s += (
            'run 0\nprint "$(c_be:%.17g) '
            + ' '.join('$(c_bp[%d]*vol/1.6021765e6:%%.17g)' % i for i in range(1, 7))
            + '" file global.txt screen no\n'
        )
        s += (
            'write_dump all custom atoms.dump id fx fy fz c_ba '
            + ' '.join('c_bs[%d]' % i for i in range(1, 7))
            + ' modify sort id format float %.17g\n'
        )
    else:
        if dynamics:
            s += 'velocity all create %.17g %d mom yes rot no dist gaussian loop all\n' % (
                dynamics['temperature'],
                dynamics['seed'],
            )
            s += 'fix integrate all nve\ntimestep %.17g\n' % dynamics['timestep']
        if profile != 'F':
            values = globals_
            if profile == 'atom':
                s += (
                    'compute br all reduce sum c_ba '
                    + ' '.join('c_bs[%d]' % i for i in range(1, 7))
                    + '\n'
                )
                values += ' ' + ' '.join('c_br[%d]' % i for i in range(1, 8))
            s += 'fix consume all ave/time 1 1 1 ' + values + '\n'
        s += 'run %d\nrun %d\n' % (warmup, steps)
        if dynamics:
            s += 'write_dump all custom final.dump id x y z vx vy vz modify sort id format float %.17g\n'
    return s


def run(args, model, configuration, root, precision, point, folder, warmup, steps, check=False):
    folder.mkdir(parents=True)
    script = folder / 'input.lmp'
    script.write_text(
        source(
            model,
            configuration,
            root,
            args.backend,
            precision,
            point['profile'],
            warmup,
            steps,
            check,
        )
    )
    command = (
        shlex.split(args.mpiexec)
        + ['-n', str(point['ranks'])]
        + shlex.split(args.rank_wrapper)
        + [str(args.lmp.resolve()), '-log', 'none', '-in', str(script)]
    )
    env = dict(
        os.environ,
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        IMRMLP_REQUIRE_GPU='1',
    )
    begin = time.monotonic()
    with (folder / 'output.log').open('w') as log, Memory(args.backend, folder) as memory:
        child = subprocess.Popen(
            command,
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = child.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise RuntimeError('timeout: ' + str(folder))
    if code:
        raise RuntimeError('LAMMPS exit %d: %s' % (code, folder))
    output = (folder / 'output.log').read_text()
    record = dict(
        command=command,
        input_sha256=sha(script),
        wall_seconds=time.monotonic() - begin,
        timing_scope='static accuracy'
        if check
        else 'NVE including integration and neighbor updates'
        if configuration.get('dynamics')
        else 'fixed geometry without integration',
        memory=memory.report(point['ranks']),
        tracked_allocations=[s for s in output.splitlines() if 'GPU bytes:' in s],
    )
    if check:
        lines = (folder / 'atoms.dump').read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
        atoms = [list(map(float, l.split())) for l in lines[start:]]
        for row in atoms:
            for i in range(5, 11):
                row[i] /= -1.6021765e6
        record.update(
            global_values=list(map(float, (folder / 'global.txt').read_text().split())),
            atoms=atoms,
            volume=dump_volume(folder / 'atoms.dump'),
        )
    else:
        loops = re.findall(
            r'Loop time of ([\d.eE+-]+) on .*? for (\d+) steps with (\d+) atoms', output
        )
        if not loops or int(loops[-1][1]) != steps or int(loops[-1][2]) != configuration['atoms']:
            raise RuntimeError('Invalid timed workload')
        record.update(steps=steps, loop_ms=float(loops[-1][0]) * 1000 / steps)
        for stage in ['Pair', 'Neigh', 'Comm', 'Modify', 'Other']:
            rows = re.findall(
                r'^' + stage + r'\s*\|\s*([\d.eE+-]+)\s*\|\s*([\d.eE+-]+)\s*\|\s*([\d.eE+-]+)',
                output,
                re.M,
            )
            if rows:
                record[stage.lower() + '_ms'] = float(rows[-1][1]) * 1000 / steps
        if not math.isfinite(record['loop_ms']) or record.get('pair_ms', 0) <= 0:
            raise RuntimeError('Invalid timing')
        if configuration.get('dynamics'):
            if (
                'Lost atoms' in output
                or not re.findall(r'Dangerous builds = (\d+)', output)
                or any(int(v) for v in re.findall(r'Dangerous builds = (\d+)', output))
            ):
                raise RuntimeError('Lost atoms or dangerous/missing neighbor rebuild diagnostics')
            lines = (folder / 'final.dump').read_text().splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith('ITEM: ATOMS')) + 1
            atoms = [list(map(float, line.split())) for line in lines[start:]]
            if len(atoms) != configuration['atoms'] or any(
                not math.isfinite(v) for row in atoms for v in row
            ):
                raise RuntimeError('Invalid final dynamics state')
            record['dynamics'] = configuration['dynamics']
    save(folder / 'record.json', record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--lmp', type=Path, required=True)
    p.add_argument('--backend', required=True, choices=['cuda', 'hip'])
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--rank-wrapper', required=True)
    p.add_argument(
        '--precision',
        nargs='+',
        choices=['mixed', 'mixed-compute', 'fp32'],
        default=['mixed', 'mixed-compute', 'fp32'],
    )
    p.add_argument('--target-seconds', type=float, default=1.5)
    p.add_argument('--pairs', type=int, default=5)
    p.add_argument('--timeout', type=float, default=7200)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--point', nargs='+')
    a = p.parse_args()
    if a.pairs < 5 or a.target_seconds < 1:
        p.error('At least five pairs and a one-second target are required')
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=a.resume)
    d = json.loads(a.dataset.read_text())
    root = a.dataset.resolve().parent
    paths = {
        a.lmp.resolve(),
        a.dataset.resolve(),
        Path(__file__).resolve(),
        Path(__file__).resolve().parents[1] / 'tests/precision_policy.py',
    }
    paths.update(root / m['model'] for m in d['models'])
    paths.update(root / c['file'] for c in d['configurations'])
    frozen = dict(
        files={str(f): sha(f) for f in sorted(paths)},
        options=vars(a).copy(),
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
    frozen['options'] = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in frozen['options'].items()
        if k != 'resume'
    }
    if a.resume:
        old = json.loads((a.work / 'freeze.json').read_text())
        if old['files'] != frozen['files'] or old['options'] != frozen['options']:
            raise RuntimeError('Frozen inputs changed')
        result = json.loads((a.work / 'results.json').read_text())
    else:
        save(a.work / 'freeze.json', frozen)
        result = {}
    models = {m['name']: m for m in d['models']}
    configs = {c['name']: c for c in d['configurations']}

    def verify_inputs():
        changed = [
            name for name, expected in frozen['files'].items() if sha(Path(name)) != expected
        ]
        if changed:
            save(a.work / 'invalidated.json', dict(changed_files=changed))
            raise RuntimeError('Frozen benchmark inputs changed: ' + ', '.join(changed))

    for point in d['points']:
        name = point['name']
        if a.point and name not in a.point:
            continue
        if result.get(name, {}).get('complete'):
            continue
        verify_inputs()
        model, configuration = models[point['model']], configs[point['configuration']]
        folder = a.work / name
        folder.mkdir(exist_ok=True)
        item = result[name] = dict(point=point, checks={}, comparisons={}, complete=False)
        try:
            references = {}
            for mode in ['cpu', 'fp64'] + a.precision:
                saved = folder / ('check-' + mode) / 'record.json'
                row = (
                    json.loads(saved.read_text())
                    if saved.exists()
                    else run(a, model, configuration, root, mode, point, saved.parent, 0, 0, True)
                )
                if mode in ['cpu', 'fp64']:
                    references[mode] = row
                item['checks'][mode] = {}
                for role, ref in references.items():
                    if role == mode:
                        continue
                    if mode == 'fp64':
                        passed = all(
                            abs(x - y) <= 1e-8 + 2e-9 * abs(x)
                            for x, y in zip(ref['global_values'], row['global_values'])
                        ) and all(
                            abs(x - y) <= 1e-8 + 2e-9 * abs(x)
                            for left, right in zip(ref['atoms'], row['atoms'])
                            for x, y in zip(left, right)
                        )
                        error = dict(passed=passed)
                    else:
                        error = metrics(
                            ref['global_values'],
                            row['global_values'],
                            ref['atoms'],
                            row['atoms'],
                            mode,
                            volume=row['volume'],
                        )
                    item['checks'][mode][role] = error
                save(a.work / 'results.json', result)
            if not a.check_only:
                for mode in a.precision:
                    series = item['comparisons'][mode] = dict(
                        samples=[],
                        eligible_static=all(x['passed'] for x in item['checks'][mode].values()),
                        timing_scope='NVE including integration and neighbor updates'
                        if configuration.get('dynamics')
                        else 'fixed geometry without integration',
                    )
                    pilots = {}
                    for role in ['fp64', mode]:
                        sub = folder / mode / ('pilot-' + role)
                        record = sub / 'record.json'
                        pilots[role] = (
                            json.loads(record.read_text())
                            if record.exists()
                            else run(a, model, configuration, root, role, point, sub, 1, 1)
                        )
                    rates = {r: pilots[r]['loop_ms'] / 1000 for r in pilots}
                    counts, warms = sample_lengths(
                        rates, a.target_seconds, bool(configuration.get('dynamics'))
                    )
                    series.update(pilots=pilots, steps=counts, warmup=warms)
                    for repeat in range(a.pairs):
                        pair = {}
                        for role in ['fp64', mode] if repeat % 2 == 0 else [mode, 'fp64']:
                            sub = folder / mode / ('%d-%s' % (repeat, role))
                            record = sub / 'record.json'
                            pair[role] = (
                                json.loads(record.read_text())
                                if record.exists()
                                else run(
                                    a,
                                    model,
                                    configuration,
                                    root,
                                    role,
                                    point,
                                    sub,
                                    warms[role],
                                    counts[role],
                                )
                            )
                        series['samples'].append(pair)
                        save(a.work / 'results.json', result)
                    series['pair_speedup_median'] = statistics.median(
                        s['fp64']['pair_ms'] / s[mode]['pair_ms'] for s in series['samples']
                    )
                    series['step_speedup_median'] = statistics.median(
                        s['fp64']['loop_ms'] / s[mode]['loop_ms'] for s in series['samples']
                    )
                    memory_pairs = [
                        (
                            s['fp64']['memory']['sampled_peak_bytes'],
                            s[mode]['memory']['sampled_peak_bytes'],
                        )
                        for s in series['samples']
                    ]
                    series['sampled_memory_reduction_median'] = (
                        statistics.median(1 - y / x for x, y in memory_pairs)
                        if all(x and y for x, y in memory_pairs)
                        else None
                    )
                    series['timing_window_valid'] = all(
                        s[r]['loop_ms'] * s[r]['steps'] >= 1000
                        for s in series['samples']
                        for r in ['fp64', mode]
                    )
                    series['pair_gate'] = (
                        series['timing_window_valid'] and series['pair_speedup_median'] >= 1.15
                    )
                    # Sampled VRAM cannot prove a maximum-memory bound. Profiler/allocation
                    # trace evidence is required before certifying the memory alternative.
                    series['memory_gate'] = 'requires allocation trace or verified peak capture'
                    series['production_candidate'] = False
            item['complete'] = True
        except Exception as error:
            item['failure'] = str(error)
        save(a.work / 'results.json', result)
        print(name, 'complete' if item['complete'] else item['failure'], flush=True)
        verify_inputs()
    return int(
        any(
            not row['complete']
            or any(not v['passed'] for refs in row['checks'].values() for v in refs.values())
            for row in result.values()
        )
    )


if __name__ == '__main__':
    sys.exit(main())
