#!/usr/bin/env python3
"""Record each MPI rank's actual affinity and optionally bind it to a CPU."""

import json
import os
import signal
import socket
import sys
from pathlib import Path

RANK_KEYS = (
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "PMIX_RANK",
    "MV2_COMM_WORLD_RANK",
    "SLURM_PROCID",
)


def collect_rank_logs(directory, ranks):
    """Keep records intact even when an MPI launcher interleaves stderr chunks."""
    expected = {f"rank-{rank}.log" for rank in range(ranks)}
    actual = {path.name for path in directory.glob("rank-*.log")}
    output = "\n".join(
        (directory / f"rank-{rank}.log").read_text()
        for rank in range(ranks)
        if f"rank-{rank}.log" in actual
    )
    error = None
    if actual != expected:
        error = (
            f"rank logs missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    return output, error


def setup_rank() -> int:
    rank = next((int(os.environ[key]) for key in RANK_KEYS if key in os.environ), None)
    if rank is None:
        raise RuntimeError("MPI rank environment variable is missing")
    if "MTP_TUNER_RANK_LOG_DIR" in os.environ:
        target = Path(os.environ["MTP_TUNER_RANK_LOG_DIR"]) / f"rank-{rank}.log"
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
        os.close(descriptor)
    if "MTP_LAB_CPU_LIST" in os.environ:
        cpus = json.loads(os.environ["MTP_LAB_CPU_LIST"])
        os.sched_setaffinity(0, {cpus[rank]})
        if os.sched_getaffinity(0) != {cpus[rank]}:
            raise RuntimeError("cannot bind the MPI rank")
    record = {
        "rank": rank,
        "host": socket.gethostname(),
        "cpus": sorted(os.sched_getaffinity(0)),
    }
    os.write(
        2,
        ("MTP_TUNER_AFFINITY " + json.dumps(record, separators=(",", ":")) + "\n").encode(),
    )
    return rank


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: mtp_rank_launch.py EXECUTABLE [ARG ...]")
    rank = setup_rank()
    if "MTP_TUNER_RSS_DIR" in os.environ:
        child = os.fork()
        if child == 0:
            os.execv(sys.argv[1], sys.argv[1:])
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda number, frame: os.kill(child, number))
        _, status, usage = os.wait4(child, 0)
        target = Path(os.environ["MTP_TUNER_RSS_DIR"]) / f"rank-{rank}.json"
        target.write_text(json.dumps({"rank": rank, "maxrss_KiB": usage.ru_maxrss}))
        code = os.waitstatus_to_exitcode(status)
        raise SystemExit(code if code >= 0 else 128 - code)
    os.execv(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
