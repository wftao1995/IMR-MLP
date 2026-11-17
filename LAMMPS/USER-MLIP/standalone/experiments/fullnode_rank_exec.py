#!/usr/bin/env python3
"""Bind each MPI rank to its assigned CPU before starting LAMMPS."""

import json
import os
import sys

for key in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "MV2_COMM_WORLD_RANK"):
    if key in os.environ:
        rank = int(os.environ[key])
        break
else:
    raise RuntimeError("MPI rank environment variable was not provided")
cpus = json.loads(os.environ["MTP_LAB_CPU_LIST"])
os.sched_setaffinity(0, {cpus[rank]})
if os.sched_getaffinity(0) != {cpus[rank]}:
    raise RuntimeError(f"Rank {rank} was not pinned to CPU {cpus[rank]}")
os.execv(sys.argv[1], sys.argv[1:])
