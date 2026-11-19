#!/usr/bin/env python3
"""Summarize completed precision evidence without treating absent suites as passes."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_worst_frame(summary, source, accuracy, row):
    if accuracy.get('policy_version') not in (2, 3):
        return
    summary['policy_version'] = accuracy['policy_version']
    worst = summary.setdefault('worst_frames', {}).setdefault(source, {})
    context = {key: row[key] for key in ('name', 'geometry', 'ranks', 'step') if key in row}
    context['volume_angstrom3'] = accuracy['volume_angstrom3']
    for label in ('force', 'pressure'):
        values = {
            key: accuracy[f'{label}_rms_{key}']
            for key in ('reference', 'error', 'allowed', 'ratio')
        }
        if label not in worst or values['ratio'] > worst[label]['ratio']:
            worst[label] = {**context, **values}
    for label in (
        'worst_site_energy',
        'worst_site_virial',
        'worst_site_pressure',
        'worst_sum_pressure',
    ):
        if label in accuracy and (
            label not in worst or accuracy[label]['ratio'] > worst[label]['ratio']
        ):
            worst[label] = {**context, **accuracy[label]}


def profile_tables(path, backend):
    tables = {}
    if backend == 'cuda':
        for file in sorted(path.glob('*/*/stats.csv')):
            sections = {}
            for block in file.read_text().split('\n\n'):
                lines = block.splitlines()
                for i, line in enumerate(lines):
                    if not line.startswith('Time (%),Total Time (ns),'):
                        continue
                    kind = (
                        'kernels'
                        if ',Instances,' in line
                        else 'gpu_transfers'
                        if ',Count,' in line
                        else 'host_api'
                    )
                    sections[kind] = list(csv.DictReader(io.StringIO('\n'.join(lines[i:]))))
                    break
            tables[str(file.relative_to(path))] = dict(sha256=sha(file), tables=sections)
    else:
        for file in sorted(path.glob('*/*/*.csv')):
            if not file.name.endswith(('.kernel.csv', '.hiptrace.csv')):
                continue
            tables[str(file.relative_to(path))] = dict(
                sha256=sha(file),
                scope='device kernels'
                if file.name.endswith('.kernel.csv')
                else 'host API time, including synchronous copy waits',
                rows=list(csv.DictReader(io.StringIO(file.read_text()))),
            )
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cuda', 'hip'], required=True)
    p.add_argument('--static', type=Path)
    p.add_argument('--dynamics', type=Path)
    p.add_argument('--performance', type=Path, nargs='+')
    p.add_argument('--geometry', type=Path, nargs='*', default=[])
    p.add_argument('--bulk-dynamics', type=Path, nargs='*', default=[])
    p.add_argument('--profile', type=Path, nargs='*', default=[])
    p.add_argument('--trace', type=Path, nargs='*', default=[])
    p.add_argument('--mpi', type=Path, nargs='*', default=[])
    p.add_argument('--determinism', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = dict(
        backend=a.backend,
        certification='NOT_CERTIFIED',
        sources={},
        suites={},
        driver_completion={},
        static={},
        diagnostics={},
        dynamics={},
        performance={},
        geometry=[],
    )
    inputs = [('static', a.static), ('dynamics', a.dynamics)] + [
        ('performance/' + path.name, path) for path in a.performance or []
    ]
    if not a.performance:
        out['suites']['performance'] = 'not provided'
    for label, path in inputs:
        if not path:
            out['suites'][label] = 'not provided'
            continue
        for name in [
            'freeze.json',
            'status.json',
            'results.json',
            'invalidated.json',
            'completion.json',
        ]:
            if (path / name).exists():
                out['sources'][str((path / name).resolve())] = sha(path / name)
        if (path / 'completion.json').exists():
            out['driver_completion'][label] = read(path / 'completion.json')
        if (path / 'status.json').exists():
            out['suites'][label] = read(path / 'status.json')
        else:
            out['suites'][label] = 'no completed driver status'
        if (path / 'invalidated.json').exists():
            out['suites'][label] = dict(
                status='INVALIDATED',
                reason=read(path / 'invalidated.json'),
                recorded_status=out['suites'][label],
            )
    if a.static:
        for path in sorted(a.static.glob('*/results.json')):
            out['sources'][str(path.resolve())] = sha(path)
            rows = read(path)
            if path.parent.name.startswith(('differences-', 'lifecycle-', 'geometry-')):
                out['diagnostics'][path.parent.name] = dict(
                    results=rows, sha256=sha(path), stage_accuracy={}
                )
                for file in sorted(path.parent.glob('*-accuracy.json')):
                    out['diagnostics'][path.parent.name]['stage_accuracy'][file.name] = read(file)
                    out['sources'][str(file.resolve())] = sha(file)
                continue
            if not isinstance(rows, list):
                continue
            summary = dict(
                completed_cases=len(rows),
                failed_cases=[],
                max_errors={},
                backend_fp64_max_errors={},
                models={},
            )
            for row in rows:
                name = row.get('name', 'unknown')
                accuracy = row.get('accuracy')
                model = summary['models'].setdefault(
                    name, dict(completed_cases=0, failed_cases=0, max_errors={})
                )
                model['completed_cases'] += 1
                if accuracy:
                    for target in (model, summary):
                        record_worst_frame(target, 'reference', accuracy, row)
                        record_worst_frame(
                            target, 'backend_fp64', accuracy.get('backend_fp64', {}), row
                        )
                    for key in [
                        'energy_per_atom',
                        'force_relative_l2',
                        'force_max_absolute',
                        'force_rms_error',
                        'force_rms_ratio',
                        'pressure_rms_error',
                        'pressure_rms_ratio',
                        'site_pressure_max_ratio',
                        'sum_pressure_max_ratio',
                        'virial_relative_l2',
                    ]:
                        if key in accuracy:
                            summary['max_errors'][key] = max(
                                summary['max_errors'].get(key, 0), accuracy[key]
                            )
                            model['max_errors'][key] = max(
                                model['max_errors'].get(key, 0), accuracy[key]
                            )
                        backend = accuracy.get('backend_fp64', {})
                        if key in backend:
                            summary['backend_fp64_max_errors'][key] = max(
                                summary['backend_fp64_max_errors'].get(key, 0), backend[key]
                            )
                            values = model.setdefault('backend_fp64_max_errors', {})
                            values[key] = max(values.get(key, 0), backend[key])
                    if not accuracy['passed']:
                        model['failed_cases'] += 1
                        summary['failed_cases'].append(
                            dict(
                                name=name,
                                geometry=row.get('geometry'),
                                ranks=row.get('ranks'),
                                checks=[k for k, v in accuracy['checks'].items() if not v],
                            )
                        )
            out['static'][path.parent.name] = summary
    if a.dynamics:
        for path in sorted(a.dynamics.glob('*/dynamics.json')):
            out['sources'][str(path.resolve())] = sha(path)
            out['dynamics'][path.parent.name] = read(path)
    for path in a.geometry:
        file = path / 'results.json'
        if file.exists():
            rows = read(file)
            out['geometry'].append(dict(path=str(path.resolve()), sha256=sha(file), **rows))
        else:
            out['geometry'].append(dict(path=str(path.resolve()), status='missing results'))
    for directory in a.performance or []:
        if not (directory / 'results.json').exists():
            continue
        for name, row in read(directory / 'results.json').items():
            if name in out['performance']:
                raise ValueError('Overlapping performance point: ' + name)
            summary = dict(
                source=str(directory.resolve()),
                point=row['point'],
                complete=row['complete'],
                checks=row['checks'],
                failure=row.get('failure'),
                comparisons={},
            )
            for mode, v in row['comparisons'].items():
                summary['comparisons'][mode] = {
                    k: value for k, value in v.items() if k not in ['pilots', 'samples']
                }
                summary['comparisons'][mode]['completed_pairs'] = len(v['samples'])
                summary['comparisons'][mode]['sampled_peak_bytes'] = [
                    {r: x['memory']['sampled_peak_bytes'] for r, x in sample.items()}
                    for sample in v['samples']
                ]
            out['performance'][name] = summary
    for label, paths, filename in [
        ('bulk_dynamics', a.bulk_dynamics, 'dynamics.json'),
        ('profile', a.profile, 'results.json'),
        ('trace', a.trace, 'evidence.json'),
        ('mpi', a.mpi, 'results.json'),
        ('determinism', a.determinism, 'results.json'),
    ]:
        out[label] = {}
        for directory in paths:
            file = directory / filename
            if not file.exists():
                out[label][str(directory.resolve())] = dict(status='missing results')
                continue
            record = dict(result=read(file), sha256=sha(file))
            for extra in ['freeze.json', 'invalidated.json', 'instruction-counts.json']:
                if (directory / extra).exists():
                    record[extra] = dict(
                        sha256=sha(directory / extra), value=read(directory / extra)
                    )
            if label == 'profile':
                record['timing_tables'] = profile_tables(directory, a.backend)
            out[label][str(directory.resolve())] = record
            out['sources'][str(file.resolve())] = sha(file)
    out['interpretation'] = [
        'Each source/result hash identifies the evidence used. Raw logs and commands remain beside these files.',
        'Completed case counts are not expected case counts. Missing suites, models, ranks, backends or profiler evidence remain unverified.',
        'FP64 static rows retain their original strict checks. Reduced precision rows include both specified aggregate gates and additional site diagnostics.',
        'A failed numerical case cannot be certified by an average speedup. Sampled VRAM is a lower bound on actual peak and cannot alone certify the memory gate.',
        'Production certification requires a separate review of complete model-specific accuracy, 10 ps NVE at both timesteps, measured pair/memory gate and profiler evidence. FP32 remains experimental.',
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(a.output)


if __name__ == '__main__':
    main()
