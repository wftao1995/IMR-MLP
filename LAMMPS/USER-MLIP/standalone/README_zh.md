# LAMMPS 独立 MTP 家族推理

@tableofcontents

[English](README.md)

本源码包构建 `mlip/opt`、可选 `mlip/opt/omp`、`mlip/gpudirect`，不链接 IMR-MLP。运行库使用 C++17/标准库，PolyB 初始化私有使用固定版本 Eigen 头（附许可，无需系统安装）。LAMMPS 适配器要求匹配头文件及 MPI，CUDA/HIP 需要各自编译器/运行库。部署不依赖 MKL、Python 或训练库；Python 3 仅用于打包和可选测试/基准脚本。

GPM reader 支持经典 MTP、五种 MTP-M (`li/q2/fs/n1/n2`)、旧一/二层 NNMTP、HMTP、加性 MTP/固定 ZBL、纯 MTP `hybrid_scale`、LES/SOG。CPU/OpenMP/CUDA/HIP 家族默认 FP64。现有短程 `.mtp` 和专用经典路径保留，新增家族使用自包含 GPM。不支持的组合/能力在加载时失败。实现支持不等于平台性能验收；三平台验收矩阵仍有独立状态记录。

## 导出与构建

从仓库根目录导出不可变源码快照到新路径：

```sh
python LAMMPS/USER-MLIP/standalone/package.py --output /tmp/mtp-source
cmake -S /tmp/mtp-source/standalone -B /tmp/mtp-cpu \
  -DMTP_BACKEND=CPU -DCMAKE_BUILD_TYPE=Release \
  -DLAMMPS_SOURCE_DIR=/path/to/matching/lammps
cmake --build /tmp/mtp-cpu --parallel
```


Manifest 显式列出每份源码，包括独立元数据 parser 和带许可的 picojson。`source-record.json` 记录版本及实际文件哈希，含未提交修改。目标不得存在。CMake 也可在本仓库使用，构建输出放在源码包之外。

不需 LAMMPS/MPI 的 CPU runtime 加 `-DMTP_BUILD_ADAPTERS=OFF`，该分支不启用 GPU 语言/查工具链。`-DMTP_OPENMP=ON` 增加 `mlip/opt/omp`，目标 LAMMPS 必须启用 OPENMP。通过 `MTP_ARCH_FLAGS` 显式设架构，不开启 fast-math。


插件仅导出注册入口，隐藏内部适配器/数值符号，可覆盖旧内置 MLIP 而不误调用旧实现。独立 native/plugin 对照应使用无内置 MLIP 的匹配 LAMMPS，以隔离 native 库。

独立分配/容量诊断设 `-DMTP_BUILD_ALLOCATION_PROBE=ON`，运行 `family_allocations cpu|gpu MODEL.gpm [THREADS [FCC_CELLS [BUDGET_MIB [CALLS [--check-requests]]]]]`。0 cells 为小周期夹具，4/8/16 为 256/2048/16384 FCC 原子。预算按 executor 限制 CPU 驻留或 GPU 存储。预热后计应用 C++ 分配、设备缓冲增长，报告设备字节和进程峰值 RSS；直接调用方为 CUDA/HIP 库的 C++ 分配单列，不覆盖 driver malloc。`--check-requests` 对照 CPU 完整输出检查独立请求。诊断与计时分离。

每个 GPU 构建目录仅一个后端：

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
```


架构/CUDA host 编译器按机器选择；GPU 构建仍保留 CPU style。

## 构建标准 LAMMPS lmp

`standalone/lammps` 构建上游自己的库和 `main.cpp`，通过标准 PairStyle factory/生成的 `style_pair.h` 嵌入源码。得到普通 `lmp`，无需 plugin load、PLUGIN、自定义 runner 或显式注册。仓库和导出包均可：

```sh
cmake -S /tmp/mtp-source/standalone/lammps -B /tmp/lmp-mtp-cpu \
  -DLAMMPS_SOURCE_DIR=/path/to/clean/lammps \
  -DMTP_BACKEND=CPU -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MPI=ON -DBUILD_OMP=OFF -DPKG_PLUGIN=OFF
cmake --build /tmp/lmp-mtp-cpu --parallel
/tmp/lmp-mtp-cpu/lmp -h
mpirun -np 4 /tmp/lmp-mtp-cpu/lmp -in in.lammps
```


仓库内 `-S` 改为 `LAMMPS/USER-MLIP/standalone/lammps`。`LAMMPS_SOURCE_DIR` 接受上游根或 src。必须使用干净树，旧安装副本会被拒绝；仅写构建目录，不修改上游源码/main.cpp，不构建插件或 `mtp_lammps`。保留标准 `PKG_*`、`BUILD_SHARED_LIBS`、`CMAKE_INSTALL_PREFIX`、`LAMMPS_SIZES`，继承 MPI/整数定义。`BUILD_MPI=OFF` 使用串行 stubs，无需 MPI 安装。本入口不设置 `LAMMPS_LIBRARY`、`MTP_LAMMPS_DEFINITIONS`；正常 `cmake --install /tmp/lmp-mtp-cpu`。

各后端独立目录，均含 `mlip/opt`，OpenMP 增加 omp，CUDA/HIP 增加 gpudirect：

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


每次 configure 后运行 `cmake --build BUILD --parallel`，程序在 `BUILD/lmp`（或配置的标准机器后缀名）。GPU 构建可同时启用 OpenMP，不需要 LAMMPS GPU/KOKKOS 包；CPU 不查 GPU 工具链。

使用下列输入，不含 plugin load：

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


OpenMP 在 read_data 前加 `package omp 8` 并选 omp style；CUDA 选 `pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto`，HIP 用 hip。后述限制/选项不变。

默认启用测试，构建全部目标后：

```sh
ctest --test-dir /tmp/lmp-mtp-cpu --output-on-failure
python /tmp/mtp-source/standalone/tests/run_regression.py \
  --lmp /tmp/lmp-mtp-cpu/lmp --ranks 1 2 4 --work /tmp/lmp-regression
```


CTest 比较内嵌五 head CPU，启用时还有两线程 OpenMP，不自动启动 GPU。分配设备后使用对应 lmp 及 `--device cuda/hip`。`--lifecycle` 增加生命周期检查，分子拒绝项需 `-DPKG_MOLECULE=ON`。核心/reader 测试独立保留；`MTP_BUILD_TESTS=OFF` 禁用测试及可选 Python 发现，构建/运行 lmp 始终不需要 Python。

## 插件与显式静态注册

向启用 PLUGIN 的程序加载 `mtp_standalone_plugin.so`，必须匹配 LAMMPS 版本、MPI ABI、整数尺寸和编译器 ABI；`MTP_LAMMPS_DEFINITIONS` 默认 `LAMMPS_SMALLBIG`。插件不是跨版本二进制包。

```lammps
plugin load /tmp/mtp-cpu/mtp_standalone_plugin.so
units metal
atom_style atomic
newton on
# Define box, atoms and masses before pair_coeff.
pair_style mlip/opt
pair_coeff * * model.mtp Al Ni
```


OpenMP 选择 omp style 并 `package omp N`；CUDA/HIP：

```lammps
pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto
pair_coeff * * model.mtp Al Ni
```


嵌入自定义应用时链接 `MTP::lammps_adapters`，创建 LAMMPS 实例后、读取输入前调用 `register_mtp_standalone(lmp)`。无需 PLUGIN 或改生成头。设置 `LAMMPS_LIBRARY` 可构建示例 runner `mtp_lammps`；静态库可能需 `LAMMPS_EXTRA_LIBRARIES` 与原链接命令一致（JPEG/PNG/zlib/OpenMP/系统库等），不会修改提供的 LAMMPS。

Restart 保存 pair 设置、映射和原模型字节，自动恢复并核对外部模型，改变模型会拒绝。模型保留于保存路径；相对路径依赖工作目录，因此同目录重启或开始就用绝对路径。设备/线程工作区重建，允许改变 MPI rank 数。

### GPM 部署与 observable

用现有命令转换旧模型，需要额外配置的类型应提供原 settings：

```sh
imrmlp model_convert --input model.mtp --type mtp --profile inference model.gpm
# For configured NN/composite models:
imrmlp model_convert --settings model.ini --profile inference model.gpm
```


转换在完整 IMR-MLP 构建中完成，部署读 GPM 并保留旧 `.mtp` reader。新转换的 PolyB/PolyBCos 含准备好的 FP64 正交化矩阵和归一化数值块，原生/独立 reader 跨平台保留；旧 GPM 无数值块仍回退初始化。严格跨平台比较应重新转换以冻结径向数值。

`standalone/examples` 提供标准 `lmp` 输入。`in.gpm` 用于短程或组合模型，`in.sog`
用于检查 SOG 的隐变量。运行 `lmp -in in.sog -var model /absolute/path/model.gpm` 时，
按模型调整物种映射和质量。示例通过 `run 0` 检查输出，自包含 GPM 存储子模型与数值块。

单通道 Coulomb LES 可用 `compute predicted_q all mlip/standalone/charge`。SOG 可用
`compute latent all mlip/standalone/latent`，单通道返回逐原子向量，多通道返回逐原子数组，
例如 `c_latent[1]`。Compute 在初始化时检查模型兼容性，并遵循 LAMMPS group。

LES/SOG 使用各 rank 的 owned 原子和打包的结构因子归约。GPU 家族共享几何，在设备累加子输出/权重响应；普通 MPI 经 host staging，不存完整原子×波矢相位矩阵。预算含全部子 context 和长程存储；首遍保守规划后按剩余预算给各 head 固定 chunk，含 forward/reverse。完整驻留 moments 可复用响应，分块则重算。CPU 使用线程独立工作区，总预算允许才缓存。相同径向定义/系数/矩图跨子 head 共享 forward，不同 cutoff/系数分开。值仅在单次求值有效，不跨坐标/拓扑更新；容量及有效拓扑缓冲可复用。

独立 CUDA profiling 构建设 `MTP_PROFILE_RANGES=ON`，NVTX 标出 host 几何、上传、长程、结构通信、归约/下载及原有矩/head/force。正式计时关闭这些范围。

## 运行选项与输入范围 {#runtime-options-and-supported-inputs}

`pair_style` 使用空格分隔选项/值：

```lammps
pair_style mlip/opt/omp derivative_mode auto
pair_coeff * * model.mtp Al Ni

# Alternative GPU configuration, with a cap on tracked runtime allocations:
pair_style mlip/gpudirect device cuda precision fp64 gpu_id auto neighbor_mode auto centers_per_chunk 1024 memory_budget_mib 4096
pair_coeff * * model.mtp Al Ni
```


| 选项 | 含义 |
| --- | --- |
| CPU `derivative_mode auto` | 默认：每线程基本矩 Jacobian 容量≤256 KiB 时缓存，否则力累加时重算 |
| CPU `derivative_mode cached` / `recompute` | 显式覆盖；recompute 释放已有 Jacobian |
| GPU `neighbor_mode host/auto/resident/tiled` | 默认 `host` 使用 LAMMPS 的 CPU full list。`resident` 在设备上构建并复用完整 CSR。`tiled` 逐块生成邻居并立即计算。`auto` 按实际边数和显存选择路径。 |
| GPU `centers_per_chunk N` | 每次推理的 owned 中心数上限。设备分块还按实际边数、32 位局部索引及推理工作区缩小块。0 由运行时规划。 |
| GPU `memory_budget_mib N` | 每个 rank 的插件显存上限，计入模型、原子、分箱、排序和扫描临时区、邻居及推理工作区。0 时设备建表按可用显存预留 10%，主机建表维持原有不限额行为。驱动、LAMMPS 和其他进程另计。 |
| CPU/OpenMP `memory_budget_mib N` | 限模型、编译 plan、所有子/线程工作区、输出、长程存储。能容纳则全 forward 缓存，否则两遍；必要时重算径向导数/直接相位。0 不限制，自动矩缓存规划上限 128 MiB。分配器元数据、临时重分配峰值、LAMMPS/MPI 和 RSS 另计 |
| GPU `force_kernel auto`, `basic-tile`, `center-neighbors` | 控制比较用力内核；显式内核均支持 chunk |
| GPU `model_specialization yes` / `no` | 经典线性 FP64 推理的模型系数特化，默认 `no`。加载时折叠末端反向系数，新增调度存储计入 GPU 内存预算 |

设备建表支持三维 atomic 体系、`newton pair on`、正交和三斜盒，以及经典 MTP 和五种独立短程 MTP-M 头（`li`、`q2`、`fs`、`n1`、`n2`）的 FP64/mixed 推理，包括匹配的 AOT 核。文本势和单头 GPM 均可使用。组合势和长程模型使用 `neighbor_mode host`。LAMMPS 负责迁移、排序、周期镜像及 ghost 更新。在每个重建步，设备保存包含 skin 的坐标快照。`tiled` 在后续每一步从该快照重现邻居，用当前坐标求力。坐标、类型及力始终需要容纳该 rank 的 owned/ghost 原子；这些固定数据超过单卡容量时，可增加 MPI 分域，每卡一个 rank。所有 standalone 接口均要求完整邻域。各建表模式都会拒绝邻居排除、`neigh_modify include` 和分子体系的非平凡特殊键缩放。`hybrid/overlay` 使用 `host`，MLIP 子势须覆盖所有类型对。从其邻表移除中心类型或类型对时，运行会在求力前报错。稠密格表超出预算或比稀疏索引占用更多内存时，设备仅索引已占据格点。Restart 保存建表选项，读取后重新建表。

日志逐 rank 给出实际模式、owned/ghost 数、边数、建表次数和插件跟踪的峰值字节。测试时设置 `GPML_VERIFY_DEVICE_NEIGHBORS=1` 可同时请求 LAMMPS full list，按中心逐行核验邻居索引及其重复次数。正式计时关闭该选项。


大模型应实测两种 CPU 导数模式；选择时须计入 Jacobian、全部线程及力缓冲的存储。

经典线性 `.mtp` 的 `mlip/gpudirect` FP64 常规推理，在不请求总能量或逐原子能量的步上，跳过不作为其他规则输入的末端矩前向计算；完整反向图仍用于力和 virial。能量步、确定性归约、非线性 head、家族/GPM 路径和其他精度保留完整前向图。该优化要求传播线程数至少为 32、使用默认的传播变体 1/2，不缩小矩工作区，并增加少量模型调度存储；收益取决于模型、能量输出频率和设备。

独立经典线性模型可以在 `pair_style mlip/gpudirect` 后加 `model_specialization yes`，加载时预计算“末端伴随量 × 整数规则系数”，减少每步反向传播的间接访存和乘法。保留每一条贡献及其归约位置，不合并项、不删小系数，也不需要为模型单独编译；能量输出步和纯力/virial 步都可使用。更新系数时重建权重；更新失败或折叠值非有限时停用，后续成功的有限值更新可恢复。日志中的 `folded reverse entries` 是可用的折叠条目数。要求 FP64、传播变体 1/2、至少 32 个传播线程；确定性、训练、HVP、描述符、外部权重、设备矩复用、SOG、其他模型/精度请求回退通用图。家族适配器和 CPU 模式拒绝该选项。矩及伴随工作区大小不变，建议先对目标模型与 GPU 实测开关效果。

实验性的 CUDA/HIP 分层 AOT 需要为模型生成拓扑代码，并使用独立构建目录：

```sh
python standalone/experiments/generate_mtp_gpu_aot.py --model model.mtp --output /tmp/mtp-aot.h
cmake -S standalone -B /tmp/mtp-cuda-aot -DMTP_BACKEND=CUDA \
  -DLAMMPS_SOURCE_DIR=/path/to/lammps -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMTP_GPU_AOT_HEADER=/tmp/mtp-aot.h -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mtp-cuda-aot --parallel
```

上述命令从导出源码包根目录执行；架构号按设备设置。运行时继续设置 `model_specialization yes`。只有基本矩数、声明矩数、全部乘积规则及标量映射完全匹配时才可使用，日志显示 `AOT graph matched yes`；不匹配自动走当前通用路径，系数更新仍有效。普通构建未指定 `MTP_GPU_AOT_HEADER` 时完全不启用 AOT。生成的头文件含模型拓扑，应放在构建/私有目录，不提交到通用源码包。

AOT 按层和有限代码块展开固定索引，线程沿原子维度排列，把梯度种子合入反向首次写入；分块能量计算后，末端矩空间复用于伴随量。独立的小缓冲区存基本矩/基本伴随量和能量部分和。若有效矩数为 M、保留槽数（乘积操作数与全部基本矩的并集）为 R、基本矩数为 B、能量块数为 E，两份分配每原子合计 `max(M, 2*R) + B + E` 个 double，取代首版 AOT 的 `4*M`。各行覆盖写入初值，不再清零整图。空间计入 GPU 预算并支持 chunk；更新生成器和核心后需重新生成头文件。长归约组与能量归约仍保持 FP64，但加法顺序与通用路径不同，需要对目标模型验算。编译后的设备代码和 CUDA 模块加载内存不在动态数组预算内。AOT 仅用于放弃可复用矩视图的普通推理，适配器已满足此条件；能量步也不返回可复用矩缓存。小体系、不同模型或 GPU 不保证提速。GPU fixture 验证可用生成器的 `--test-fixture` 替代 `--model`，构建时启用 `MTP_BUILD_GPU_TESTS`，运行 `IMRMLP_REQUIRE_GPU_AOT=1 ctest --test-dir BUILD -R '^mtp_gpu$' --output-on-failure`，确保实际执行匹配的 AOT 图。

AOT 默认启用 `MTP_GPU_AOT_RADIAL_DIRECT=ON`：生成头记录径向尺寸，在生成的径向形状受支持（最多 64 个通道）且与模型项数匹配时，对 2–64 项普通 Chebyshev 基逐通道使用固定尺寸 Clenshaw 递推，同时求值和导数。中间量复用现有共享内存，不增加动态 GPU 数组；其他径向基与不匹配尺寸走原路径。系数和逐元素对区间/缩放仍在运行时读取。该重排保持 FP64，但需按目标模型验证误差。显存分配日志中的 `radial-direct` 给出分派次数。设置 `MTP_GPU_AOT_RADIAL_DIRECT=OFF` 可在同一张 AOT 图上对照径向核耗时。

用 `experiments/check_radial_specialization.py` 测量完整 MD 步，传入 `--lmp`、`--model`、`--data`、`--mapping`、`--backend`、`--reference`、`--candidate` 和 `--work`。CUDA/HIP 对照使用同一 AOT 头，将径向直接递推分别编译为 OFF、ON。CPU 对照使用通用插件和命中前向邻居核的插件。脚本检查运行时分派、能量、力、全局及逐原子 virial，并记录各轮 NVE 耗时和每步中位数。

实验性的 `MTP_GPU_AOT_RADIAL_CACHE` 默认 OFF：按边预计算 FP64 径向函数值和导数，每次调用、每个 chunk 重算，不跨坐标或系数更新保留。额外容量为 `2 * 通道数 * 最大邻居数 * chunk原子数 * sizeof(double)`，归入现有 `neural_cache_bytes` 统计。请求显存预算、尺寸不匹配、尺寸超过支持范围（各 64）或缓存索引可能溢出时回退。启用缓存时不启用直接递推，便于独立对照。匹配 fixture 可设置 `IMRMLP_REQUIRE_GPU_RADIAL_DIRECT=1` 或 `IMRMLP_REQUIRE_GPU_RADIAL_CACHE=1`，确认相应构建的调度路径。


分层 AOT 对照驱动：`standalone/experiments/compare_mtp_gpu.py --help`。分别传入基线与 AOT 插件、同一个 LAMMPS 程序、模型、合成计时/验证构型和元素质量，可保存五对交替计时以及 101 帧能量/力/应力误差；`--validate-only` 可只做数值对照。


五种短程 head 的 CPU/GPU 读相同验证文本。NN1 支持 TANH/RELU/SIGMOID/LINEAR，NN2 支持前三种。径向为 RBChebyshev、RBChebyCos、RBChebyshevPoly4/5、RBPolyB、RBPolyBCos、RBChebyshevConfigurable，包含 12 cutoff×5 transform×2 polynomial 的 120 组合和有序 pair。支持基组大小 1，各块大小须一致；未知家族、错误尺寸、冲突元数据加载失败。长程用 GPM，CPU 映射支持超过十种 LAMMPS 类型。

要求 units metal、三维、newton on、完整多体邻域；拒绝 neighbor exclusions 和非平凡 molecular special-bonds 缩放。不提供 centroid stress 或 pairwise single()。GPU MTP-M 默认 FP64，其他模式见[精度说明](PRECISION_zh.md)；mixed-aggressive 和 gpudirect CPU fallback 不支持这些非线性模型。

## 固定 PolyB 部署矩阵

PolyB overlap 病态，高阶同一旧模型在不同 Eigen/MKL 求解器下可能不同。为匹配训练原生模型，在加载原模型的机器或 IMR-MLP 构建导出：

```sh
imrmlp mtp-export-standalone --input model.mtp --output deploy.mtp
# Add --overwrite to replace an existing output; input and output must differ.
```


导出保留文本/系数、去除二进制 MVS，追加 `standalone_radial_v1` JSON 注释，记录有序 PolyB pair 的类型、区间、大小、scale、列主序正交矩阵及归一化，17 位有效数字往返 FP64。经典/五种短程 MTP-M 共用命令，再导出保留有效缓存。重复/未知版本、缺 pair、不一致非 split 副本、定义不匹配、错误维度、非有限数据均拒绝。移动/restart 须保留注释；原生 Save 不保留独立注释，保存/重训后重新导出。

无 footer 仍可加载，通过 bundled Eigen（`vendor/eigen3/SOURCE.txt`）初始化，不依赖 BLAS/LAPACK/MKL；不保证与独立初始化的高阶原生 PolyB 一致。固定矩阵消除求解器差异，初始化时复制 GPU，不在邻居循环/设备执行 Eigen 分解。

Host Chebyshev 将 envelope/导数带入三项递推，局部保存前两项，configurable chebyshev 同样；one_minus_chebyshev 保留独立公式，避免零附近相减。预先计算 2*x、2*dx 缩短依赖链。专用 cosine 在三角函数后计算坐标，避免递推临时量跨调用；区间倒数/频率在加载时准备。经典 CPU/OMP 先做相同 pair 区间检查后用 unchecked evaluator；直接调用仍 clipping。专用 envelope 跳过 configurable dispatch。PolyB 每个归一化幂仅算一次，按连续矩阵列遍历保留每结果原求和顺序，首列播种避免清零，1/2 维用寄存器点积；矩阵收缩与 Chebyshev 指令体分离。径向求值均不分配内存。

Configurable 和参数化 Poly4/5 在 pair 最小距离以下为零；Chebyshev/ChebyCos/PolyB/PolyBCos 继续延伸。每 pair 使用自身上 cutoff，含异质/非对称 split。接口只提供 E/F/virial 所需值和一阶导数，不增加 Hessian/三阶接口。

## 正确性检查

```sh
ctest --test-dir /tmp/mtp-cpu --output-on-failure
python /tmp/mtp-source/standalone/tests/run_regression.py \
  --lmp /path/to/lmp --plugin /tmp/mtp-cpu/mtp_standalone_plugin.so \
  --ranks 1 2 4 --work /tmp/mtp-regression
```


独立 C++ 核心测试中，`mtp_radial` 覆盖六种专用径向、全部 configurable、六种 head、单基、非对称 split、固定矩阵及坐标/应变差分。Python 生成五个解析 head、小型 ordered pair、重复 scalar 映射和重复平方规则，用独立能量实现检查 E/site-E、力和六个应变分量的三步长差分，覆盖 force-only/global E/global virial/site E/site virial/组合请求。合成夹具补充真实训练模型的 IMR-MLP oracle，不替代它；JSON/输入/日志/dump 留在 work。

GPU 加 `--device cuda/hip`，OMP 加 `--style mlip/opt/omp --threads N`。显式 GPU 无设备须失败，CPU fallback 不算通过。Chunk 可传 `--pair-options 'centers_per_chunk 3'`。只在已分配资源运行 MPI/GPU。

CUDA/HIP 下 `-DMTP_BUILD_GPU_TESTS=ON` 配合单独安装 Catch2 3 构建 test_standalone_gpu，CTest 强制 IMRMLP_REQUIRE_GPU=1。Catch2 仅测试依赖，CPU 不查 Catch2/GPU。

`--lifecycle` 覆盖排序、邻表重建/复用、类型/数量变化、迁移、空 rank、模型重载、hybrid/overlay、自动重启及变更模型拒绝。读取 rank 轮换 `--ranks` 或显式 `--restart-ranks N`。拒绝测试包括 exclusions、centroid stress、molecular special_bonds（需 MOLECULE）。`--nve` 对 head/rank 以 1/0.5 fs 跑 10 ps，检查漂移/重启，验收保留 duration；夹具容差不是通用生产稳定性保证。开发可缩小 heads/modes/ranks。

`--oracle-plugin` 和可选 `--oracle-lmp` 将同文件全部 E/F/W 请求与 native 对照，native 也与独立公式比较。Oracle 单独需要 IMR-MLP，不进入候选链接。`tests/radial_lammps.py` 比较六 head、六专用径向、flipped configurable、mixed pair、单项及八项 PolyB。提供 --gpmain（指向 imrmlp）、--native-lmp、--native-plugin 和 --cpu-lmp，可选 omp-lmp/gpu-lmp 和新 work；modes 选输出组合。LD_LIBRARY_PATH 中导出器构建及 native MPI 构建均先于安装库。这些是 oracle 工具，不是部署依赖。


## CPU 调优

用 `experiments/mtp_cpu.py` 检查文本 MTP 或 GPM 模型，并针对基线调优兼容的 CPU
内核。命令见 [CPU 调优命令](experiments/CPU_ENTRY_zh.md)，搜索空间见[调优空间指南](experiments/CPU_TUNER_zh.md)。

`mlip/opt` 和 `mlip/opt/omp` 默认在经典线性 FP64 MTP 的能量步折叠终端矩。仅计算力或
virial 时仍使用原有计算路径。构建时可用 `-DMTP_FOLD_TERMINAL_ENERGY=OFF` 关闭，也可用
`mtp_cpu.py` 子命令的 `--terminal-energy paired` 成对比较。

## GPU AOT 自动调参

用 `experiments/mtp_gpu.py inspect --model MODEL --output NEW_DIRECTORY` 查看可用策略，
这一步无需 GPU。`build` 编译候选插件，`tune` 验证精度并复测耗时，`generate` 生成 AOT
头文件，`compare` 比较已有插件。经典 MTP 和受支持的单头 MTP-M 模型可在 CUDA/HIP 上调优
FP64 或混合精度。

对经典 FP64 MTP，`experiments/tune_mtp_gpu.py` 自动生成并编译 CUDA/HIP 候选，先检查完整能量和混合频率
E/F/virial，再与固定当前插件交替计时。默认扫描角向分组、warp 归约和线程布局的
策略，以及基本矩特化、径向基复用和反向归约：CUDA 16 组、HIP 14 组。
也支持 JSON 扫描图 tile 大小、图线程数和径向策略。胜者单独复测，不自动
安装插件。命令、筛选标准和结果文件见 [GPU AOT 调参指南](experiments/GPU_TUNER_zh.md)。
`--backend CUDA|HIP --gpu-arch auto` 按进程可见设备探测编译架构，结果记录设备、
模型和数据；推荐只适用于本次扫描参数空间。
Linux HIP 插件使用 `-z nodelete` 保留模块映射到进程退出，避免 LAMMPS 卸载后
运行时线程析构回调访问失效地址；Pair 销毁仍释放自身设备数组。旧 HIP 基线应
加相同链接选项后比较，详见调参指南。

`MTP_GPU_AOT_ANGULAR=ON` 先合并共享角向单项式的径向通道，再计算空间导数；除图
匹配外，单独精确检查基本矩索引和 nu 值，不新增全局 GPU 数组。
`MTP_GPU_AOT_WARP_REDUCTION=ON` 为匹配的 CUDA AOT 图启用 `8×16` 布局下的力归约，
HIP 会拒绝此策略。`MTP_GPU_AOT_BASIC=ON` 使用生成的基本矩索引、寄存器累加和逻辑
32-lane 归约，在 HIP wave64 中保持两组独立。上述实验开关默认关闭，其他力核布局
保留共享内存归约。启用角向特化前需重新生成头文件。
生成器新增 `--threads 64|128|256`，控制分层图线程数，默认 128。

## 精度模式

独立 CUDA/HIP 提供默认 fp64、mixed、mixed-aggressive、mixed-compute 和实验性短程 fp32。运算/存储边界、限制、邻居覆盖、重启及冻结验收见 [PRECISION](PRECISION_zh.md)。历史经典 MTP 结果不认证新家族。

## IMR-MLP 公共源码布局

本检出中共享核心位于 `runtime/mtp`，元数据与 GPM 头文件位于 `tools`。导出器在独立
归档中保留 `mlip-core`；CMake 同时支持两种布局。GPM 保留 `GPMLMODL` magic 与
`gpml.model` schema，这些标识属于文件格式。

适配器遵循 LAMMPS GPL-2.0 许可；独立运行时与格式辅助代码保留各自的 MIT 声明。
归档包含 GPL 文本、MIT 许可、picojson 声明和固定版本的 Eigen 声明；重新分发源码包时
需一并保留。
