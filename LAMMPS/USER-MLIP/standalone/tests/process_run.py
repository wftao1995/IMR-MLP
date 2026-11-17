"""Run one MPI test with retained output and bounded process-group cleanup."""

import os
import signal
import subprocess


def run_logged(command, env, log, timeout, cwd=None):
    process = subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        cwd=cwd,
    )
    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
    log.write_text(output)
    if timed_out:
        raise RuntimeError(
            'MPI test timed out after %s seconds; retained output: %s' % (timeout, log)
        )
    return subprocess.CompletedProcess(command, process.returncode, output)
