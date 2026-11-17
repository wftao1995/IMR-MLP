"""Collect rank records locally on a single node, preserving success and failure evidence."""

import contextlib
import fcntl
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from tune_mtp_cpu import sha256


def open_session(out, identity, resume=False):
    """Lock a run and allow checkpoints only within the identical allocation."""
    out.mkdir(parents=True, exist_ok=resume)
    lock = (out / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "session.json"
        if resume:
            if not identity.get("allocation"):
                raise ValueError("resume requires a scheduler allocation or --session-id")
            if json.loads(path.read_text()) != identity:
                raise ValueError("resume identity changed: allocation, inputs, runtime or settings")
        else:
            path.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
    except BaseException:
        lock.close()
        raise
    return lock  # Keep alive until the process exits, including exceptional exits.


def load_checkpoint(work):
    path = work / "checkpoint.json"
    if not path.is_file():
        return None
    checkpoint = json.loads(path.read_text())
    for filename, digest in checkpoint["files"].items():
        if sha256(Path(filename)) != digest:
            raise ValueError("checkpoint evidence changed: " + filename)
    return (work / "output.log").read_text(), checkpoint["sample"]


def save_checkpoint(work, sample, outputs=()):
    files = [p for p in work.rglob("*") if p.is_file() and p.name != "checkpoint.json"]
    files.extend(outputs)
    checkpoint = {"sample": sample, "files": {str(p): sha256(p) for p in files}}
    temporary = work / "checkpoint.tmp"
    temporary.write_text(json.dumps(checkpoint, allow_nan=False) + "\n")
    temporary.replace(work / "checkpoint.json")


def preserve_incomplete(work, outputs=()):
    if work.exists():
        attempt = 1
        while work.with_name(work.name + f".incomplete-{attempt}").exists():
            attempt += 1
        backup = work.with_name(work.name + f".incomplete-{attempt}")
        work.rename(backup)
        for path in outputs:
            if path.is_file():
                path.rename(backup / path.name)


@contextlib.contextmanager
def rank_storage(work, scratch_root=None):
    local = (
        Path(tempfile.mkdtemp(prefix="mtp-ranks-", dir=Path(scratch_root).resolve()))
        if scratch_root
        else work
    )
    rss, logs = local / "rss", local / "rank-logs"
    rss.mkdir()
    logs.mkdir()
    try:
        yield rss, logs
    finally:
        if scratch_root:
            # Only remove our own temporary directory after durable publication.
            # A failed archive deliberately leaves scratch data available for recovery.
            temporary = work / "rank-records.tmp"
            with tarfile.open(temporary, "w:gz") as archive:
                archive.add(rss, arcname="rss")
                archive.add(logs, arcname="rank-logs")
            temporary.replace(work / "rank-records.tar.gz")
            shutil.rmtree(local)
