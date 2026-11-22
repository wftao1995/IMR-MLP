# Independent MTP-M inference for LAMMPS

This source package builds `mlip/opt`, optional `mlip/opt/omp`, and optional
`mlip/gpudirect` without linking IMR-MLP. The runtime uses C++17 and the standard
library, with bundled Eigen headers used privately for PolyB initialization.
The LAMMPS adapters also require the matching LAMMPS headers and MPI interface.
CUDA/HIP builds require their respective compiler and runtime. No system Eigen
installation is required. CMake 3.22+ is required. MKL,
Python and the training library are not deployment dependencies. Python 3 is
used only by packaging and optional regression/benchmark scripts.

Standalone GPM inference covers classic MTP, the five MTP-M heads
(`li/q2/fs/n1/n2`), legacy NNMTP, HMTP, supported additive and scaled hybrids,
and LES/SOG. CPU, OpenMP, CUDA and HIP default to FP64.
Short-range text models retain their existing readers and classic CPU execution
path. Use self-contained GPM for long-range and composite models.
For Zstandard-compressed GPM blocks,
configure `-DMTP_ZSTD=ON` and install the libzstd development package; uncompressed
GPM blocks do not need it.

[中文](README_zh.md)

## Export and build

From the repository root, export an immutable source snapshot to a new path:

```sh
python3 LAMMPS/USER-MLIP/standalone/package.py --output /tmp/mtp-source
cmake -S /tmp/mtp-source/standalone -B /tmp/mtp-cpu \
  -DMTP_BACKEND=CPU -DCMAKE_BUILD_TYPE=Release \
  -DLAMMPS_SOURCE_DIR=/path/to/matching/lammps
cmake --build /tmp/mtp-cpu --parallel
```

The manifest explicitly lists each copied source, including the standalone
metadata parser and picojson with its embedded license. `source-record.json`
records the source revision and actual file hashes, including uncommitted edits.
The destination must not already exist. The same CMake entry point also works
inside this checkout. All build output belongs outside the source package.

For a CPU runtime without LAMMPS or MPI, add `-DMTP_BUILD_ADAPTERS=OFF`.
The CPU branch does not enable a GPU language or search for a GPU toolkit.
`-DMTP_OPENMP=ON` additionally builds `mlip/opt/omp`; the target LAMMPS executable
must have its OPENMP package enabled. Architecture options are explicit through
`MTP_ARCH_FLAGS`; the build does not enable fast-math.

GPU configurations use exactly one backend per build directory:

```sh
cmake -S /tmp/mtp-source/standalone -B /tmp/mtp-cuda \
  -DMTP_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DLAMMPS_SOURCE_DIR=/path/to/matching/lammps
cmake --build /tmp/mtp-cuda --parallel

cmake -S /tmp/mtp-source/standalone -B /tmp/mtp-hip \
  -DMTP_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DLAMMPS_SOURCE_DIR=/path/to/matching/lammps
cmake --build /tmp/mtp-hip --parallel
```

Select architectures and the CUDA host compiler to match the actual machine.
GPU builds retain the CPU styles, so the same binary can run either backend.
Linux HIP plugins use `-z nodelete` to keep runtime thread-destructor callbacks
valid after LAMMPS unloads a plugin. Module mappings remain until process exit;
Pair destruction still frees its device arrays.

## Build the standard LAMMPS `lmp` executable

The `standalone/lammps` CMake entry point builds upstream LAMMPS's own library
and `main.cpp`, embedding the pair sources through its normal `PairStyle`
factory and generated `style_pair.h`. It produces an ordinary `lmp`, with no
`plugin load`, PLUGIN package, custom runner, or explicit registration call.
It works both in this checkout and in the exported source snapshot:

```sh
cmake -S /tmp/mtp-source/standalone/lammps -B /tmp/lmp-mtp-cpu \
  -DLAMMPS_SOURCE_DIR=/path/to/clean/lammps \
  -DMTP_BACKEND=CPU -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MPI=ON -DBUILD_OMP=OFF -DPKG_PLUGIN=OFF
cmake --build /tmp/lmp-mtp-cpu --parallel
/tmp/lmp-mtp-cpu/lmp -h
mpirun -np 4 /tmp/lmp-mtp-cpu/lmp -in in.lammps
```

Inside this repository replace the `-S` path with
`LAMMPS/USER-MLIP/standalone/lammps`. `LAMMPS_SOURCE_DIR` accepts the upstream
root or its `src` directory. Use a clean upstream source tree: old installed
copies of these styles are rejected. This entry point writes only to the build
directory, leaves upstream sources and `main.cpp` unchanged, and does not build
`mtp_standalone_plugin.so` or `mtp_lammps`. The standard LAMMPS options remain
available, including `PKG_*`, `BUILD_SHARED_LIBS`, `CMAKE_INSTALL_PREFIX` and
`LAMMPS_SIZES`; adapters inherit the target's MPI and integer-size definitions.
`BUILD_MPI=OFF` selects LAMMPS's serial MPI stubs without requiring an MPI
installation. Do not set `LAMMPS_LIBRARY` or `MTP_LAMMPS_DEFINITIONS` for this
entry point. Install normally with `cmake --install /tmp/lmp-mtp-cpu`.

Build each backend in a separate directory. All configurations include
`mlip/opt`; `MTP_OPENMP=ON` adds `mlip/opt/omp`, and CUDA/HIP add
`mlip/gpudirect`:

```sh
# CPU + OpenMP. MTP_OPENMP enables PKG_OPENMP unless explicitly conflicting.
cmake -S /tmp/mtp-source/standalone/lammps -B /tmp/lmp-mtp-omp \
  -DLAMMPS_SOURCE_DIR=/path/to/clean/lammps \
  -DMTP_BACKEND=CPU -DMTP_OPENMP=ON -DPKG_OPENMP=ON -DBUILD_OMP=ON \
  -DCMAKE_BUILD_TYPE=Release

# NVIDIA CUDA; choose architecture and host compiler for the target machine.
cmake -S /tmp/mtp-source/standalone/lammps -B /tmp/lmp-mtp-cuda \
  -DLAMMPS_SOURCE_DIR=/path/to/clean/lammps \
  -DMTP_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_BUILD_TYPE=Release

# AMD HIP/DCU; choose the actual target architecture.
cmake -S /tmp/mtp-source/standalone/lammps -B /tmp/lmp-mtp-hip \
  -DLAMMPS_SOURCE_DIR=/path/to/clean/lammps \
  -DMTP_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_BUILD_TYPE=Release
```

Run `cmake --build BUILD --parallel` after each configure command; the executable
is `BUILD/lmp` (or the normal LAMMPS machine-suffixed name if configured).
OpenMP can also be enabled in CUDA/HIP builds. These GPU backends do not require
LAMMPS's GPU or KOKKOS packages. A CPU build never searches for a GPU toolkit.

Use the same input as below, omitting `plugin load`:

```lammps
units metal
atom_style atomic
newton on
read_data structure.data
# Set masses to match the LAMMPS atom types.
pair_style mlip/opt
pair_coeff * * model.mtp Al Ni
run 0
```

For OpenMP insert `package omp N` before `read_data` and select
`pair_style mlip/opt/omp`, where `N` is the number of threads per MPI rank (see
the [interface guide](../../README.md#21-openmp) for the command-line forms and
thread planning). For CUDA select
`pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto`; HIP uses
`device hip`. All model restrictions and runtime options below apply unchanged.

With tests enabled (the default), build all targets and run:

```sh
ctest --test-dir /tmp/lmp-mtp-cpu --output-on-failure
python3 /tmp/mtp-source/standalone/tests/run_regression.py \
  --lmp /tmp/lmp-mtp-cpu/lmp --ranks 1 2 4 --work /tmp/lmp-regression
```

CTest includes five-head CPU comparisons for the embedded styles, and two-thread
OpenMP comparisons when enabled. It does not launch GPU work automatically;
on allocated devices run the regression with `--device cuda` or `--device hip`
and the corresponding `lmp`. Add `--lifecycle` for the lifecycle suite, with
`-DPKG_MOLECULE=ON` for its molecular rejection check. The independent core and
reader tests remain available. `MTP_BUILD_TESTS=OFF` disables these tests and
their optional Python discovery; Python is never needed to build or run `lmp`.

## LAMMPS plugin and explicit static registration

Load `mtp_standalone_plugin.so` into a LAMMPS executable built with PLUGIN.
Use the same LAMMPS version, MPI ABI, integer sizes and compatible compiler ABI
for the plugin and executable; `MTP_LAMMPS_DEFINITIONS` defaults to
`LAMMPS_SMALLBIG`. A plugin is not a version-independent binary distribution.

```lammps
plugin load /tmp/mtp-cpu/mtp_standalone_plugin.so
units metal
atom_style atomic
newton on
# Define box, atoms and masses before pair_coeff.
pair_style mlip/opt
pair_coeff * * model.mtp Al Ni
```

For OpenMP, select `mlip/opt/omp` and configure `package omp N`. For CUDA/HIP:

```lammps
pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto
pair_coeff * * model.mtp Al Ni
```

For embedding in a custom application, link CMake target `MTP::lammps_adapters` and call
`register_mtp_standalone(lmp)` after creating a LAMMPS instance, before reading
input. This registers the same style names without PLUGIN or editing generated
LAMMPS style headers. Setting `LAMMPS_LIBRARY` builds the example `mtp_lammps`
runner. A static liblammps may require explicit `LAMMPS_EXTRA_LIBRARIES`, matching
its own link command (for example JPEG, PNG, zlib, OpenMP and platform libraries).
No mutation of the supplied LAMMPS source/build is performed.

For MTP-M, restart files preserve the pair settings, species mapping and model
text. `read_restart` restores the pair automatically and checks the external
model against the saved text; a changed model is rejected. Keep the model at its
saved path when restarting. Relative model paths are interpreted from the
working directory, so restart in the same directory or initially supply an
absolute model path. Device buffers and thread workspaces are rebuilt.

### GPM deployment and observables

Convert a legacy model using the existing application command, supplying its
original settings when its model type needs additional configuration:

```sh
imrmlp model_convert --input model.mtp --type mtp --profile inference model.gpm
# For configured NN/composite models:
imrmlp model_convert --settings model.ini --profile inference model.gpm
```

Conversion runs in the full IMR-MLP build. The deployment package reads the
resulting GPM and retains its existing `.mtp` readers.
Newly converted PolyB and PolyBCos models include their prepared FP64
orthogonalization matrices and normalizations as numeric blocks. Native and
standalone readers preserve these values across platforms. Older GPM files
without these blocks retain the initialization fallback; convert the original
model again to freeze its radial numerics for strict cross-platform comparison.

The `standalone/examples` directory contains standard `lmp` inputs for
short-range or composite models (`in.gpm`) and SOG latent channels (`in.sog`).
Run `lmp -in in.sog -var model /absolute/path/model.gpm` with the species
mapping and masses for your model. A self-contained GPM stores the child models
and numeric blocks. The examples use `run 0` to inspect model outputs.

For single-channel Coulomb LES, use `compute predicted_q all mlip/standalone/charge`.
For SOG, use `compute latent all mlip/standalone/latent`. One channel gives a
per-atom vector. Multiple channels give a per-atom array accessed as
`c_latent[1]`, etc. Computes check model compatibility at initialization and
honor their LAMMPS group.

LES/SOG uses distributed owned centers and packed structure-factor reductions.
Family GPU evaluators share device
geometry and accumulate child outputs and weight responses on the device.
Ordinary MPI stages communication buffers through host memory. No complete
atom-by-wave phase matrix is stored. A family device memory budget includes all
child contexts and long-range device buffers. After a conservative first pass,
the remaining budget selects a fixed chunk size for each head, accounting for
both forward and reverse storage. Complete resident moments can be reused for
the response pass; chunked work falls back to recomputation. CPU family inference
uses thread-private workspaces and caches forward moments only when the aggregate
budget permits it. Identical radial definitions, coefficients and moment graphs
share forward work across child heads; different cutoffs or coefficients remain
separate. Forward-moment values are scoped to one evaluation and never survive
a coordinate or topology update; storage capacity and valid topology buffers
can be reused across evaluations.

For a separate CUDA profiling build, set `MTP_PROFILE_RANGES=ON`. NVTX ranges mark
host geometry preparation, upload, long-range work, structure communication and
output reduction/download, alongside the existing moment/head/force ranges.
Formal timings use the default build with these ranges disabled.

## Runtime options and supported inputs {#runtime-options-and-supported-inputs}

Use space-separated option/value pairs in `pair_style`:

```lammps
pair_style mlip/opt/omp derivative_mode auto
pair_coeff * * model.mtp Al Ni

# Alternative GPU configuration, with a cap on tracked runtime allocations:
pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto neighbor_mode auto centers_per_chunk 1024 memory_budget_mib 4096
pair_coeff * * model.mtp Al Ni
```

| Option | Meaning |
| --- | --- |
| CPU `derivative_mode auto` | Default: cache the basic-moment Jacobian when its per-thread capacity is at most 256 KiB; otherwise recompute it during force accumulation. |
| CPU `derivative_mode cached` / `recompute` | Override the policy for measured workloads. Recompute releases an existing Jacobian buffer. |
| GPU `neighbor_mode host/auto/resident/tiled` | The default `host` consumes a LAMMPS CPU full list. `resident` builds and caches a device CSR. `tiled` generates one neighbor block at a time. `auto` selects a mode from the actual edge count and memory available. |
| GPU `centers_per_chunk N` | Upper bound on owned centers per inference call. Device tiles also respect actual edge counts, 32-bit local offsets and workspace capacity. Zero lets the runtime plan the chunk. |
| GPU `memory_budget_mib N` | Per-rank cap on tracked model, atom, bin, sort/scan scratch, neighbor and inference allocations. With zero, device builders reserve 10% of available device memory. The default host builder retains its uncapped behavior. Driver, LAMMPS and external allocations are accounted for separately. |
| CPU/OpenMP `memory_budget_mib N` | Limit tracked resident model, compiled plans, all child/thread workspaces, outputs and long-range storage. Select full forward-moment caching when it fits, otherwise use two passes. If necessary retry with recomputed radial derivatives and direct phases. Zero disables the cap (the automatic moment-cache planning limit is 128 MiB). Allocator metadata, transient reallocation peaks, LAMMPS/MPI storage and process RSS are separate measurements. |
| GPU `force_kernel auto`, `basic-tile`, `center-neighbors` | Existing force-kernel choices for controlled comparisons; chunking works with either explicit kernel. |
| GPU `model_specialization yes` / `no` | Opt-in load-time terminal coefficient folding for classic linear FP64 inference; default `no`. Adds a model-specific reverse schedule, accounted for in the GPU memory budget. |

Device builders support 3D atomic systems with `newton pair on`, orthogonal and triclinic boxes, and FP64/mixed short-range inference for classic MTP and all five standalone MTP-M heads (`li`, `q2`, `fs`, `n1`, `n2`), including matching AOT kernels. Both text and single-head GPM models use this path. Composite and long-range models use `neighbor_mode host`. LAMMPS manages migration, sorting and periodic ghosts. At each rebuild, the device captures coordinates for the search including the skin. On every subsequent step, `tiled` regenerates neighbors from that snapshot and evaluates forces at current positions. Coordinates, types and forces for the rank's owned and ghost atoms must fit. Use more MPI subdomains with one rank per device if these fixed allocations exceed device capacity. All standalone styles require complete neighborhoods. Exclusions, `neigh_modify include` and nontrivial molecular special-bond scaling are rejected in every neighbor mode. Use `host` for `hybrid/overlay` and assign the MLIP sub-style to every type pair. Removing a center type or a type pair from its list stops the run before force evaluation. Device builders index only occupied cells when a dense bin table exceeds the budget or costs more memory than a sparse index. Restart files preserve the selection and rebuild the topology on load.

Per-rank logs record the actual mode, owned and ghost counts, edges, rebuilds and peak tracked bytes. For validation, `GPML_VERIFY_DEVICE_NEIGHBORS=1` adds a LAMMPS full list and checks every local neighbor index and its multiplicity. Leave this variable unset for timings.


Measure both CPU derivative modes for large models. Account for Jacobian storage,
all threads and their force buffers when selecting the mode.

For classic linear `.mtp` models, normal FP64 `mlip/gpudirect` inference skips
terminal moment forward groups when neither global nor per-atom energy is
requested. The complete reverse graph still supplies forces and virials.
Energy requests, deterministic reductions, nonlinear heads, family/GPM paths,
and other precisions use the complete forward graph. This requires at least 32
propagation threads and the default propagation variants 1/2, retains the full
moment workspace, and adds a small model schedule; performance depends on the
model, energy-output frequency and device.

For an individual classic linear model, add `model_specialization yes` to
`pair_style mlip/gpudirect` to precompute terminal adjoint times integer-rule
coefficients. Each reverse entry and its reduction position are retained;
no terms are merged, no coefficients are pruned, and no model-specific compiler
is needed. Both energy-output and force/virial-only steps can use this schedule.
Coefficient updates rebuild the weights; a failed update or nonfinite folded
weight disables it until a successful finite update. The log reports the number
of folded entries available. The optimization requires FP64, propagation variant
1/2 and at least 32 propagation threads. Ordered/deterministic, training, HVP,
descriptor, weighted, device-moment reuse, SOG and other model/precision requests
use the generic graph. Family adapters and CPU mode reject this option.
The moment and adjoint workspaces retain their original sizes; benchmark the
switch on the intended model and GPU before enabling it in production.

Experimental layered CUDA/HIP AOT is a separate, model-specific build. From an
exported source package root:

```sh
python standalone/experiments/generate_mtp_gpu_aot.py --model model.mtp --output /tmp/mtp-aot.h
cmake -S standalone -B /tmp/mtp-cuda-aot -DMTP_BACKEND=CUDA \
  -DLAMMPS_SOURCE_DIR=/path/to/lammps -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMTP_GPU_AOT_HEADER=/tmp/mtp-aot.h -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mtp-cuda-aot --parallel
```

Select the CUDA architecture for your GPU and retain `model_specialization yes`
at runtime. The basic/declared moment counts, every product rule and scalar
mapping must match exactly; the log reports `AOT graph matched yes`. Other
topologies fall back to the current generic schedule. Coefficients remain runtime
data and may be updated. Ordinary builds without `MTP_GPU_AOT_HEADER` do not use
AOT. Generated headers contain model topology and belong in private/build storage.

The generator emits bounded code tiles per dependency level, transposes moment
storage across centers, and folds scalar seeds into the first reverse write.
After tiled energy evaluation, dead terminal-value storage holds reverse
adjoints. A separate compact buffer holds basic pair data and energy partials.
For M active moments, R retained slots (product operands plus all basics), B basic
moments and E energy tiles, the two allocations require `max(M, 2*R) + B + E`
doubles per center, instead of the first AOT implementation's `4*M`. Rows fully
initialize their outputs, eliminating full-graph clearing. Both allocations count
against the GPU budget and support chunking. Regenerate headers when updating the
generator/core together. Long-row and energy sums still have a different FP64
addition order from the generic graph and require numerical validation. Compiled
device code/module loading is outside the dynamic-array accounting. This path
requires inference callers to discard reusable moment views, including energy
steps; the LAMMPS adapter already does so. Speedups depend on model, size and GPU.
For device regression, generate with `--test-fixture`, enable
`MTP_BUILD_GPU_TESTS`, and run `IMRMLP_REQUIRE_GPU_AOT=1 ctest --test-dir BUILD
-R '^mtp_gpu$' --output-on-failure` to require a matching compiled fixture.

AOT builds default to `MTP_GPU_AOT_RADIAL_DIRECT=ON`. For ordinary Chebyshev
bases with 2–64 terms and a supported generated radial shape (up to 64 channels),
the matching model uses a fixed-size Clenshaw recurrence for each channel and its
radial derivative. Intermediate values reuse existing shared memory; no dynamic
GPU arrays are added. Other bases/shapes use the original radial path. Coefficients,
pair intervals and scaling remain runtime data. The FP64 summation order changes;
validate the intended model. The GPU allocation log reports the radial-direct dispatch count. Set this option OFF to time the same graph with ordinary radial evaluation.

To compare plugins on a full MD step, run `experiments/check_radial_specialization.py`
with `--lmp`, `--model`, `--data`, `--mapping`, `--backend`, `--reference`,
`--candidate` and `--work`. For CUDA/HIP, build both plugins from the same
AOT header with radial direct OFF and ON respectively. On CPU, compare a
generic plugin with a matching forward-tile plugin. The script checks runtime
dispatch, energy, forces and both global and per-atom virials, then reports
individual NVE loop timings and their medians in milliseconds per step.

`MTP_GPU_AOT_RADIAL_CACHE` is an optional experiment, default OFF. It computes
radial values/derivatives once per edge per call/chunk for basic and force kernels.
It uses `2 * channels * max_neighbors * chunk_centers * sizeof(double)` additional
bytes, accounted in `neural_cache_bytes`. Budgeted requests, mismatched/unsupported
shapes (dimensions above 64), and overflowing indexing use the original path.
Enabling this option disables direct recurrence for an independent comparison.
With the matching fixture, set `IMRMLP_REQUIRE_GPU_RADIAL_DIRECT=1` or
`IMRMLP_REQUIRE_GPU_RADIAL_CACHE=1` to require the corresponding dispatch.

For paired timing and 101-frame E/F/stress checks, use `standalone/experiments/compare_mtp_gpu.py --help`. Supply both plugins, the same LAMMPS executable/model, timing and validation configurations, element names and masses. `--validate-only` runs the numerical comparison alone.

The five short-range heads accept the same validated model text on CPU and GPU.
NN1 supports TANH/RELU/SIGMOID/LINEAR; NN2 supports TANH/RELU/SIGMOID.
Radial families are RBChebyshev, RBChebyCos, RBChebyshevPoly4,
RBChebyshevPoly5, RBPolyB, RBPolyBCos and RBChebyshevConfigurable, including
all 120 combinations of its 12 cutoffs, five transforms and two polynomial forms,
and ordered species-pair blocks. A radial basis size of one is supported. Each block must have the same radial basis size. Unsupported families,
malformed dimensions and conflicting metadata fail at load. Long-range models
must use GPM. The CPU styles support dynamic type mappings beyond ten LAMMPS types.

The pair requires `units metal`, three dimensions, `newton on` and complete
many-body neighborhoods. Neighbor exclusions and nontrivial molecular
special-bonds scaling are rejected. Centroid stress and pairwise
`single()` are unavailable. GPU MTP-M inference defaults to FP64 and supports
the reduced-precision modes described in [PRECISION.md](PRECISION.md).
`mixed-aggressive` and the gpudirect CPU fallback do not support these nonlinear models.

## Fixed PolyB deployment matrices

A model can carry a `standalone_radial_v1` JSON comment containing fixed PolyB
orthogonalization matrices and normalization arrays. Preserve this footer when
copying the model or moving restart files. It records ordered species pairs,
basis definitions and FP64 matrix values. The reader rejects malformed,
duplicate, incompatible or nonfinite cache data.

Retain the original model and record the tool and build that supplied its
footer. Regenerate the footer for a newly trained or saved model rather than
transplanting it between models. Ordinary native Save operations do not preserve
these standalone comments.

A model without this footer remains loadable. Its PolyB matrices are initialized
at load time with the bundled Eigen version (see `vendor/eigen3/SOURCE.txt`),
without BLAS/LAPACK/MKL. This compatibility path does not promise agreement with
an independently initialized high-order native PolyB basis. Fixed matrices avoid
that solver difference and are copied to resident GPU storage at initialization.
No Eigen object or matrix decomposition enters the neighbor loop or device code.

Configurable and parameterized Poly4/5 bases are zero below their pair minimum.
Chebyshev, ChebyCos, PolyB and PolyBCos continue below that minimum. Every pair
uses its own upper cutoff, including heterogeneous and asymmetric split blocks.
Standalone inference exposes values and first derivatives for energy, force and
virial; this does not add Hessian or third-derivative interfaces.

## Correctness checks

```sh
ctest --test-dir /tmp/mtp-cpu --output-on-failure
python3 /tmp/mtp-source/standalone/tests/run_regression.py \
  --lmp /path/to/lmp --plugin /tmp/mtp-cpu/mtp_standalone_plugin.so \
  --ranks 1 2 4 --work /tmp/mtp-regression
```

The C++ core tests are standalone executables. `mtp_radial` checks all six
dedicated families, all configurable combinations, all six heads, single bases,
asymmetric split blocks, fixed matrices, and coordinate/strain finite differences.
The Python regression creates
five small analytic head fixtures with ordered species-pair radial coefficients,
duplicate scalar mapping and a repeated square rule. Its independent energy
implementation checks E/site-E, force finite differences and all six symmetric
strain derivatives at three step sizes. It exercises force-only, global energy,
global virial, site energy, site virial and combined requests. These synthetic
fixtures supplement, rather than replace, IMR-MLP oracle comparisons on real
trained potentials. JSON results and every input/log/dump remain in `--work`.

GPU runs add `--device cuda` or `--device hip`. OpenMP runs add
`--style mlip/opt/omp --threads 2`, or another positive thread count. Explicit GPU
selection must fail when no GPU
is available; a CPU fallback is not a passing GPU test. To test chunks, pass
`--pair-options 'centers_per_chunk 3'`. Only run MPI/GPU checks on resources
allocated by the caller.

Configure `-DMTP_BUILD_GPU_TESTS=ON` with CUDA/HIP and a separately installed
Catch2 3 package to build `test_standalone_gpu`. Its CTest sets
`IMRMLP_REQUIRE_GPU=1`, so missing devices fail instead of skipping. Catch2 is
optional test tooling and never a plugin/runtime dependency. Pure CPU builds do
not discover Catch2 or GPU toolkits.

Add `--lifecycle` for sorting, neighbor rebuild/reuse, atom type/count changes,
migration, empty MPI ranks, model reload, hybrid/overlay accumulation and
automatic restart, including changed-model rejection. Restart reads rotate
through `--ranks`, or use `--restart-ranks N`. Rejection checks cover neighbor
exclusions, centroid stress and molecular `special_bonds`; build LAMMPS with
MOLECULE for the latter. Add `--nve` for 10 ps NVE at 1 fs and 0.5 fs,
energy-drift checks and automatic restart continuity for each selected
head/rank count. The recorded `--duration` must remain in acceptance reports.
The fixture tolerance is not a universal production-model stability guarantee.
Use `--heads`, `--modes` and `--ranks` to select a small development check.

Pass `--oracle-plugin /path/to/native.so` and optional `--oracle-lmp /path/to/lmp`
to compare every requested E/F/W flag combination with `mlip/native` on the same
files. Native output is also checked against the independent formula. The oracle
requires IMR-MLP separately; it never enters the candidate runtime/plugin link.
The optional `tests/radial_lammps.py` oracle additionally requires an external
`--gpmain` executable providing `mtp-export-standalone`. It compares all six
heads with an independent native plugin across the six dedicated radial families, a flipped
configurable basis, mixed ordered pairs, one-term bases and eight-term PolyB.
Supply `--gpmain`, `--native-lmp`, `--native-plugin`, `--cpu-lmp`, optional
`--omp-lmp`/`--gpu-lmp`, and a new `--work` directory. `--modes` selects the
energy/force/virial request combinations. Put both the exporter's build directory
and the native plugin's matching MPI IMR-MLP build directory before installed
libraries in `LD_LIBRARY_PATH`. These are oracle tools, not deployment dependencies.

Reader corpus checks use `test_reader.py --probe BUILD/mtp_model_probe
--compatibility-root /path/to/fixtures --report scan.json`; the report records
accepted/rejected models and diagnostics, while crashes/timeouts fail the scan.
These smoke checks cover their selected fixtures.

The benchmark scripts under `benchmarks/` are documented in
[benchmarks/README.md](benchmarks/README.md); they are maintenance tooling for
validating the runtime, not part of deployment.

## CPU tuning

Use `experiments/mtp_cpu.py` to inspect text MTP or GPM models and tune compatible
CPU kernels against a baseline. See the [CPU tuning commands](experiments/CPU_ENTRY_zh.md)
and [search-space guide](experiments/CPU_TUNER_zh.md).

Classic linear FP64 MTP folds terminal moments on energy steps in `mlip/opt`
and `mlip/opt/omp`. Force-only and virial-only steps keep their existing kernels.
Use `-DMTP_FOLD_TERMINAL_ENERGY=OFF` to build an unfolded reference or
`mtp_cpu.py tune --terminal-energy paired` to compare both builds.

## GPU AOT strategy tuning

Use `experiments/mtp_gpu.py inspect --model MODEL --output NEW_DIRECTORY` to see
available strategies without an accelerator. `build` compiles candidates, and
`tune` checks accuracy and confirms timings. Use `generate` to produce an AOT
header and `compare` to check two existing plugins. Classic MTP and supported
single-head MTP-M models can be tuned in FP64 or mixed precision on CUDA and HIP.

For classic FP64 MTP, `experiments/tune_mtp_gpu.py` builds and scans model-specific CUDA/HIP strategies,
gates each candidate on full-energy and mixed-frequency E/F/virial comparisons,
then alternates timings against a fixed current plugin. The default scan has
16 CUDA or 14 HIP candidates, including basic-moment specialization and reverse
reduction variants. It also covers angular grouping and pair-thread layouts. A JSON
grid can also scan graph tile size, graph threads and radial strategies. The
winner needs an independent confirmation; no plugin is installed automatically.
See [GPU AOT tuning](experiments/GPU_TUNER_zh.md) for commands and result files.
Use `--backend CUDA|HIP` and `--gpu-arch auto` to query the process-visible
device and select the compilation architecture. Results identify the device,
model and data used; recommendations apply only to the scanned configurations.

`MTP_GPU_AOT_ANGULAR=ON` combines radial channels sharing an angular monomial
before evaluating its spatial derivatives. It checks all compiled basic indices
and nu values separately from graph matching, and adds no global GPU arrays.
`MTP_GPU_AOT_WARP_REDUCTION=ON` enables the 8-neighbor × 16-basic-lane force
reduction for matched CUDA AOT graphs; HIP rejects this force strategy.
`MTP_GPU_AOT_BASIC=ON` uses generated basic indices, register accumulation and
independent logical 32-lane reductions, including on HIP wave64.
These options are experimental and default OFF;
other thread layouts retain shared-memory reduction. Re-generate the AOT header
before enabling angular specialization. `generate_mtp_gpu_aot.py --threads` accepts
64, 128 or 256 threads for the layered graph (default 128).

## Precision modes

The standalone CUDA/HIP interface provides `fp64` (default), `mixed`,
`mixed-aggressive`, `mixed-compute` and experimental short-range `fp32`.
See [PRECISION.md](PRECISION.md) for arithmetic/storage boundaries, restrictions,
neighbor coverage, restart behavior and the frozen acceptance runner.
Historical classic-MTP mixed results do not certify the newly covered families.

## IMR-MLP public source layout

In this checkout the shared core is `runtime/mtp`, and metadata/GPM headers
are under `tools`. The exporter retains `mlip-core` inside the standalone
archive. CMake supports both layouts. GPM retains the `GPMLMODL` magic and `gpml.model` schema; these identifiers
belong to the file format.

The adapters follow the LAMMPS GPL-2.0 license; the independent runtime and
format helpers retain their MIT notices. The archive includes the GPL text,
MIT license, picojson notice and pinned Eigen notices. Preserve them when
redistributing the source package.
