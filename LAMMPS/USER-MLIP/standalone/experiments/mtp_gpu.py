#!/usr/bin/env python3
"""GPU entry for classic linear MTP CUDA/HIP FP64 and mixed AOT experiments.

tune: build, validate and benchmark model-specific strategy combinations.
generate: generate a layered GPU AOT header from a model or test fixture.
compare: compare two plugins for performance, E/F/virial accuracy and memory.
Run a subcommand with --help for its existing options.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELEGATES = {
    "tune": "tune_mtp_gpu.py",
    "generate": "generate_mtp_gpu_aot.py",
    "compare": "compare_mtp_gpu.py",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in DELEGATES:
        return subprocess.run(
            [sys.executable, str(HERE / DELEGATES[argv[0]]), *argv[1:]], check=False
        ).returncode
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tune", help="build and scan CUDA/HIP AOT strategies")
    sub.add_parser("generate", help="generate a model-specific GPU AOT header")
    sub.add_parser("compare", help="compare plugin timings, accuracy and memory")
    parser.parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
