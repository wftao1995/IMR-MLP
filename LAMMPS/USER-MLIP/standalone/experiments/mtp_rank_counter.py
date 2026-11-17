#!/usr/bin/env python3
"""Run a command for each MPI rank; sample Linux user-space events for rank 0.

The launcher supplies the rank environment. Optional MTP_LAB_CPU_LIST pins ranks.
MTP_TUNER_COUNTER_FILE identifies a new JSON output file for the sampled rank.
"""

import ctypes
import fcntl
import json
import os
import platform
import signal
import struct
import sys
from pathlib import Path

from mtp_rank_launch import setup_rank

EVENTS = {
    "cycles": (0, 0),
    "instructions": (0, 1),
    "cache_references": (0, 2),
    "cache_misses": (0, 3),
}
L1_EVENTS = {
    "cycles": (0, 0),
    "instructions": (0, 1),
    "l1d_read_accesses": (3, 0),
    "l1d_read_misses": (3, 65536),
}


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: mtp_rank_counter.py EXECUTABLE [ARG ...]")
    rank = setup_rank()
    target = int(os.environ.get("MTP_TUNER_COUNTER_RANK", "0"))
    if rank != target:
        os.execv(sys.argv[1], sys.argv[1:])
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("hardware counter wrapper currently requires x86_64 Linux")
    output = Path(os.environ["MTP_TUNER_COUNTER_FILE"])
    event_set = os.environ.get("MTP_TUNER_COUNTER_SET", "general")
    if event_set not in ("general", "l1"):
        raise ValueError("unknown hardware event set")
    events = L1_EVENTS if event_set == "l1" else EVENTS
    pid = os.fork()
    if pid == 0:
        os.kill(os.getpid(), signal.SIGSTOP)
        os.execv(sys.argv[1], sys.argv[1:])
    _, status = os.waitpid(pid, os.WUNTRACED)
    if not os.WIFSTOPPED(status):
        raise RuntimeError("cannot stop the sampled rank before initialization")
    result = {"rank": rank, "event_set": event_set, "events": {}, "errors": {}}
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    fds = {}
    child_reaped = False
    try:
        for name, (event_type, config) in events.items():
            # perf_event_attr: hardware event, disabled, user mode, read time metadata.
            attr = (ctypes.c_uint64 * 8)()
            attr[0] = (64 << 32) | event_type
            attr[1] = config
            attr[4] = 3
            attr[5] = 1 | (1 << 5) | (1 << 6)
            fd = libc.syscall(298, ctypes.byref(attr), pid, -1, -1, 0)
            if fd < 0:
                result["errors"][name] = os.strerror(ctypes.get_errno())
                continue
            fds[name] = fd
            fcntl.ioctl(fd, 0x2403, 0)  # PERF_EVENT_IOC_RESET
            fcntl.ioctl(fd, 0x2400, 0)  # PERF_EVENT_IOC_ENABLE
        os.kill(pid, signal.SIGCONT)
        _, status = os.waitpid(pid, 0)
        child_reaped = True
        for name, fd in fds.items():
            fcntl.ioctl(fd, 0x2401, 0)  # PERF_EVENT_IOC_DISABLE
            raw = os.read(fd, 24)
            if len(raw) != 24:
                result["errors"][name] = "short read"
                continue
            value, enabled, running = struct.unpack("QQQ", raw)
            result["events"][name] = {
                "count": value,
                "time_enabled_ns": enabled,
                "time_running_ns": running,
                "scaled_count": value * enabled / running if running else None,
            }
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        for fd in fds.values():
            os.close(fd)
        if not child_reaped:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    return 128 + os.WTERMSIG(status) if os.WIFSIGNALED(status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
