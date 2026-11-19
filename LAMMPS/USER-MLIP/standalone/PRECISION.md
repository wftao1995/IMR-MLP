# Standalone GPU inference precision

@tableofcontents

[中文](PRECISION_zh.md)

`pair_style mlip/gpudirect device cuda|hip precision MODE` selects a mode at
initialization. The default is `fp64`; all modes are in the same binary. CPU,
OpenMP, LAMMPS coordinates/integration/communication and public results use
FP64. `mlip/native` still accepts only FP64. Model files and master parameters
are unchanged. Restart files retain pair arguments, including precision;
reloading rebuilds device parameter copies and invalidates workspaces.

| Mode | Short-range geometry/cutoff | Local arithmetic | Moments / adjoints | Accumulation |
|---|---|---|---|---|
| `fp64` | FP64 | FP64 | FP64 / FP64 | FP64 |
| `mixed` | FP64 | FP64 | FP32 / FP64 | FP64 |
| `mixed-aggressive` | FP64 | FP64 | FP32 / FP32 | FP64 |
| `mixed-compute` | FP64 | FP32 | FP32 / FP32 | FP64 |
| `fp32` | FP32 | FP32 | FP32 / FP32 | FP32 |

Both new modes are experimental pending per-model, per-backend acceptance.
`mixed-compute` rounds individual products and nonlinear operations to float,
then accumulates reductions in double. `mixed` retains the historical classic
MTP kernels where applicable and uses double arithmetic with float moments
for dense heads and family execution. `mixed-aggressive` retains its classic
MTP support restrictions. Unsupported modes fail explicitly.

Typed inference covers the seven radial representations, configurable
transform/cutoff combinations, ordered element pairs, LI/Q2/FS/N1/N2 heads,
legacy NN normalization and activations, HMTP, sums, ZBL and scale-weight
responses (`w*dE + E*dw`). Master coefficients remain double; new arithmetic
modes create float copies. No global fast-math is enabled. Training, loss
adjoints and Hessians are outside this interface's reduced-precision contract.

LES/SOG constructs charge and latent values using the selected short-range
precision. Structure factors, electrostatics and response corrections use FP64. Response seeds are converted at the descriptor-backward
boundary. In FP32, short-range results and their totals are accumulated in
float before conversion and combination with FP64 long-range results.
Separate FP64 coordinates/displacements remain available to long-range work.
Boundary/conversion buffers may remain double and are included in allocation
accounting; the precision label does not describe every allocation's type.

FP32 short-range vectors subtract **converted absolute coordinates**. They do
not cast a double displacement after subtraction. The explicit-displacement
core API instead converts the supplied displacements; callers of that API own
candidate-neighbor coverage. LAMMPS expands the search cutoff conservatively
using a coordinate envelope, float conversion, subtraction, norm and cutoff
rounding. The envelope is recalculated during pair initialization and checked
after Verlet integration. When coordinates or the box require a larger bound,
the interface expands the cutoff, updates communication and bin/stencil bounds,
and forces neighbor rebuilding before evaluating forces. Automatic expansion
supports a direct pair with `nsq` or `bin` neighbors; an expansion in other
neighbor/pair configurations fails explicitly. FP32 dynamics requires Verlet.
Coordinates outside the verified envelope still fail before force evaluation.
Nonfinite parameters/results and coordinates that collapse to zero separation
in FP32 are errors.

Moment views carry their element type and precision identity. Cross-precision
reuse is rejected. Owned moments are recomputed when chunking or a memory-budget
resize invalidates a view. Budgets count parameter copies, typed workspaces,
conversion buffers, both geometry paths and long-range storage. Initialization
and first evaluation print precision policy and a memory breakdown. These are
tracked allocations, not a measurement of driver-inclusive peak memory.

`deterministic yes` is supported for individual short-range heads. Reduced
precision composite/long-range execution rejects that option. Reproducibility
is restricted to fixed hardware, rank count and options. Ordinary MPI runs
allow reduction-order variation; long trajectories are compared by energy
drift rather than pointwise coordinates.
`tests/precision_determinism.py` checks the supported individual heads using
two independent processes at each requested rank count and compares finite
global and per-atom E/F/virial values exactly.

Classic linear MTP can opt into layered AOT for `mixed` with a matching generated
header and `MTP_GPU_AOT_MIXED=ON` (off by default). Moments and basic neighbor
partials remain FP32; geometry, radial arithmetic, graph products/reductions,
adjoints and force/virial reductions remain FP64. Temporary basic inputs reuse
the double adjoint buffer. Other reduced modes and unsupported calls retain their
existing dispatch. `mtp_gpu.py tune --precision mixed` requires an independent
FP64 reference and, by default, no tracked-array memory growth. See the
[GPU tuner guide](experiments/GPU_TUNER_zh.md); short trajectory checks do not
replace the acceptance criteria below.

## Reproducible acceptance

Export with `python3 package.py --output /path/to/new-package`. Build its
standalone directory with `MTP_BACKEND=CUDA` or `HIP`,
`MTP_BUILD_GPU_TESTS=ON` and Catch2 3, then run CTest on an allocated device.
The GPU test fails, rather than skips, if its required device is missing.
Build `standalone/lammps` for standard `lmp`, or load the plugin into a matching
plain LAMMPS build. CUDA H100 uses architecture 90; choose HIP architecture for
the allocated DCU.

`tests/precision_acceptance.py --help` describes the frozen-corpus runner. It
requires explicit standard/plugin LAMMPS binaries, frozen static/radial/stable
model directories and an MPI launcher/rank wrapper. It saves hashes, commands,
raw logs, exit codes and separate model/mode/rank results. It does not submit
jobs or choose devices outside the allocation. Frozen CPU/native oracles and
same-backend FP64 must both be retained. Missing suites are not passing suites.
The radial suite first runs its own same-backend FP64 reference, then compares
each candidate against both that reference and the frozen CPU results.
`--jobs` can run independent correctness suites concurrently within an existing
allocation; reserve resources for all MPI processes. The default is one. This
option does not apply to formal performance samples. `completion.json` is written
only after every selected suite and final input-hash verification have finished;
it lists any failed suites and does not itself certify a model.

For `mixed`, policy version 3 limits the force RMS error to
`1e-4 eV/Å + 1e-4 × RMS(reference force)` and each force component error to
1e-3 eV/Å. The global pair pressure RMS error must be at most
`1 bar + 1e-4 × RMS(reference pair pressure)`. Each atomic virial component is
converted to equivalent pressure using `V/N`, with a limit of
`1 bar + 1e-4 × abs(reference component in bar)`. The independent sum check
uses `V` and the candidate global pair pressure. Energy error per atom must
stay within 1e-5 eV. Reports also retain the relative L2 diagnostics.

`mixed-compute` uses the relative L2 limits of 1e-4 for force and stress,
with floors of 1e-12 eV/Å and 1e-10 bar, and the same energy and maximum force
limits. `mixed-aggressive` uses a stress limit of 5e-4. FP32 uses ten times
the `mixed-compute` limits. Latent limits are `1e-6 + 1e-4 × abs(reference)`
(ten times for FP32).

Finite differences scan larger steps in reduced precision and retain the full
roundoff plateau. Stable-model NVE runs 10 ps at 0.001 and 0.0005 ps steps.
Both new modes must satisfy `D <= min(1e-4,max(2*D_fp64,1e-5))` eV/atom.
Cross-rank restarts use the same drift gate, not long-term trajectory equality.
No nonfinite output, lost atoms or dangerous neighbor builds are accepted.
`tests/precision_bulk_dynamics.py` adds the same two-timestep drift checks for
a supplied real model and periodic bulk data file, with explicit type mapping,
masses, temperature and replication. It freezes its inputs and preserves failed
runs independently; it supplements the manufactured stable family corpus.

Production candidacy additionally requires at least five alternating warmed
FP64/candidate pairs, ≥15% pair speedup or ≥25% measured peak-memory reduction,
and all numerical/dynamics gates. FP32 remains experimental even when these
pass. Report model hashes and support status separately; historical classic
mixed-precision results do not certify the newly covered families.

## Performance and evidence tools

`benchmarks/precision_benchmark.py` consumes an explicit dataset/point manifest.
It freezes binaries, models, structures and scripts; checks CPU and same-backend
FP64; then runs separate pilots and at least five alternating warmed pairs.
It retains Pair/Neigh/Comm/Modify/Other and whole-loop timings, tracked allocation
logs, and actual process VRAM samples. A sampled VRAM maximum is a lower bound,
so it cannot by itself certify a 25% peak-memory reduction. Runs shorter than
one second are flagged as invalid timing windows. A failed numerical check is
retained even if the performance run completes. A balanced point design must
be described explicitly and must not be presented as a full Cartesian sweep.
The default workload keeps coordinates fixed and does not include integration.
For actual MD timings, a configuration can specify
`"dynamics": {"masses": [26.9815385, 58.6934], "timestep": 0.001,
"temperature": 300, "seed": 20261026}`. This enables NVE, checks the final
finite atom state and zero dangerous neighbor rebuilds, and records the timing
scope explicitly. Paired MD runs use identical warmup and measurement step
counts so their simulated durations match. Static accuracy still uses the
initial configuration; separate 10 ps drift acceptance remains required.

`benchmarks/precision_profile.py` replays frozen pilots under Nsight Systems
or hipprof outside formal timing. `--include-fp64` adds the matching FP64 pilot
for stage and allocation comparisons. CUDA also records disassembly and FP32/FP64
instruction counts for the typed kernels. Kernel names alone do not prove
instruction precision. Some stages are fused: radial/basic moments and
propagation/head/backpropagation are reported at their actual kernel boundaries.
`benchmarks/precision_trace.py` audits allocation/free events in those profiler
databases and can extract every HIP code object for FP32/FP64 instruction counts.
It checks allocation lifetime consistency; its peak covers explicit device
allocations and excludes driver/context memory. Keep that distinction from
sampled process VRAM in reports.
`benchmarks/precision_mpi.py` replays frozen pilots at explicit rank counts with
the blocking-Allreduce diagnostic interposer. It records per-rank calls, payload
bytes and time separately from formal timings. Other MPI calls are not
intercepted; retain the LAMMPS Comm timing and this scope distinction.
`tests/precision_report.py` combines available static, geometry, NVE and paired
performance evidence; it leaves absent suites unverified and never automatically
certifies a model from average results.
