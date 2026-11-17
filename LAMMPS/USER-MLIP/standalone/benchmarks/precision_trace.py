#!/usr/bin/env python3
"""Audit allocation traces and HIP machine instructions from precision profiles.

Allocation peaks exclude driver/context memory. They complement, and do not
replace, the process VRAM samples retained by precision_benchmark.py.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import struct
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak(events):
    live = {}
    current = maximum = 0
    errors = []
    count = 0
    for time, key, size, allocate in sorted(events, key=lambda row: row[0]):
        count += 1
        if allocate:
            if key in live:
                errors.append('Duplicate live allocation: ' + str(key))
                continue
            live[key] = size
            current += size
            maximum = max(maximum, current)
        else:
            old = live.pop(key, None)
            if old is None:
                errors.append('Free without allocation: ' + str(key))
                continue
            if size and size != old:
                errors.append('Inconsistent free size: ' + str(key))
            current -= old
    return dict(
        events=count,
        peak_live_allocation_bytes=maximum,
        remaining_bytes=current,
        errors=errors,
        complete_trace=bool(count) and not errors and not live,
        excludes_driver_context_memory=True,
    )


def allocations(path, backend):
    connection = sqlite3.connect('file:' + str(path.resolve()) + '?mode=ro', uri=True)
    events = []
    if backend == 'cuda':
        operations = {
            name: i
            for i, name, *_ in connection.execute('SELECT * FROM ENUM_CUDA_DEV_MEM_EVENT_OPER')
        }
        allocate = operations['CUDA_DEV_MEM_EVENT_OPR_ALLOCATION']
        free = operations['CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION']
        device_kinds = {
            i
            for i, name, *_ in connection.execute('SELECT * FROM ENUM_CUDA_MEM_KIND')
            if any(x in name for x in ['_DEVICE', '_MANAGED', '_ARRAY'])
        }
        for time, pid, device, context, address, size, kind, op in connection.execute(
            'SELECT start,globalPid,deviceId,contextId,address,bytes,memKind,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS'
        ):
            if kind not in device_kinds:
                continue
            if op not in [allocate, free]:
                raise ValueError('Unknown memory operation')
            events.append((time, (pid, device, context, address), size, op == allocate))
    else:
        tables = [
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            if re.fullmatch(r'HIP_\d+', row[0])
        ]
        for table in tables:
            for time, pid, args in connection.execute(
                'SELECT EndNs,pid,args FROM ' + table + ' ORDER BY EndNs'
            ):
                match = re.fullmatch(
                    r'hip(Malloc|Free)\(ptr=(0x[0-9a-fA-F]+|0),\s*size=(\d+)\)', args
                )
                if match:
                    kind, address, size = match.groups()
                    address = int(address, 16)
                    if address:
                        events.append((time, (pid, address), int(size), kind == 'Malloc'))
                elif re.match(r'hip(Malloc|ExtMalloc|Free)\(', args):
                    raise ValueError('Unsupported allocation record: ' + args)
    connection.close()
    return dict(path=str(path.resolve()), sha256=sha(path), **peak(events))


def hip_instructions(executable, llvm, output):
    """Extract every uncompressed clang bundle, including multiple translation units."""
    original = sha(executable)
    fat = output / 'instructions.fatbin'
    # Without an explicit output ELF, llvm-objcopy rewrites its input even for
    # --dump-section. Never mutate a frozen executable or a running mapping.
    subprocess.run(
        [
            str(llvm / 'llvm-objcopy'),
            '--dump-section',
            '.hip_fatbin=' + str(fat),
            str(executable),
            str(output / 'host-copy.elf'),
        ],
        check=True,
    )
    if sha(executable) != original:
        raise RuntimeError('Instruction extraction changed the frozen executable')
    data = fat.read_bytes()
    magic = b'__CLANG_OFFLOAD_BUNDLE__'
    position = 0
    records = []
    while True:
        start = data.find(magic, position)
        if start < 0:
            break
        cursor = start + len(magic)
        count = struct.unpack_from('<Q', data, cursor)[0]
        cursor += 8
        if count > 100:
            raise ValueError('Invalid offload bundle count')
        end = cursor
        for _ in range(count):
            offset, size, length = struct.unpack_from('<QQQ', data, cursor)
            cursor += 24
            target = data[cursor : cursor + length].decode('ascii')
            cursor += length
            if start + offset + size > len(data):
                raise ValueError('Truncated offload bundle')
            end = max(end, start + offset + size)
            if 'amdgcn' not in target:
                continue
            payload = data[start + offset : start + offset + size]
            if not payload.startswith(b'\x7fELF'):
                raise ValueError('Compressed/unsupported HIP code object')
            code = output / ('device-%d.co' % len(records))
            code.write_bytes(payload)
            assembly = code.with_suffix('.s')
            with assembly.open('w') as stream:
                subprocess.run(
                    [str(llvm / 'llvm-objdump'), '-d', '--demangle', str(code)],
                    stdout=stream,
                    check=True,
                )
            text = assembly.read_text()
            functions = {}
            chunks = re.split(r'^([0-9a-f]+) <(.+)>:\s*$', text, flags=re.M)
            for i in range(1, len(chunks), 3):
                name, body = chunks[i + 1 : i + 3]
                if 'PrecisionInference' not in name and 'precision_' not in name:
                    continue
                opcodes = re.findall(r'\b(v_\w+_f(?:32|64))(?:_e(?:32|64))?\b', body)
                functions[name] = {op: opcodes.count(op) for op in sorted(set(opcodes))}
            records.append(
                dict(
                    target=target,
                    code_sha256=sha(code),
                    assembly_sha256=sha(assembly),
                    functions=functions,
                )
            )
        position = max(cursor, end)
    if not records:
        raise ValueError('No supported HIP code objects found')
    return dict(
        executable_sha256=original,
        code_objects=records,
        interpretation='Static instruction presence; correlate functions with executed kernel timings.',
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', required=True, choices=['cuda', 'hip'])
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--executable', type=Path)
    p.add_argument('--hip-llvm', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    files = a.profile.rglob('capture.sqlite' if a.backend == 'cuda' else 'hip-prof*.db')
    report = dict(
        backend=a.backend,
        allocation_traces=[allocations(path, a.backend) for path in sorted(files)],
    )
    if not report['allocation_traces']:
        raise ValueError('No profiler databases found')
    if a.backend == 'hip' and a.executable:
        if not a.hip_llvm:
            p.error('--executable requires --hip-llvm on HIP')
        report['instructions'] = hip_instructions(
            a.executable.resolve(), a.hip_llvm, a.output.resolve()
        )
    (a.output / 'evidence.json').write_text(json.dumps(report, indent=2) + '\n')
    print(a.output / 'evidence.json')


if __name__ == '__main__':
    main()
