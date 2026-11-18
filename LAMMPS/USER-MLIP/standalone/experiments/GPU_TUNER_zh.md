# GPU 分层 AOT 自动调参

统一入口为 `mtp_gpu.py`，与 CPU 的 `mtp_cpu.py` 对应：

```bash
python3 standalone/experiments/mtp_gpu.py tune --help
python3 standalone/experiments/mtp_gpu.py generate --help
python3 standalone/experiments/mtp_gpu.py compare --help
```

入口只转发参数和退出码，三个子命令也可直接调用对应脚本。当前能力仍是经典线性
MTP 的 CUDA/HIP FP64 和实验性 `mixed` AOT，不包含 CPU 入口的全部子命令或模型支持范围。

旧文件名已替换，已有作业脚本需相应更新，参数不变。

| 旧文件名 | 当前文件名 | 统一入口 |
|---|---|---|
| `tune_gpu_aot.py` | `tune_mtp_gpu.py` | `mtp_gpu.py tune` |
| `generate_gpu_aot.py` | `generate_mtp_gpu_aot.py` | `mtp_gpu.py generate` |
| `compare_gpu_aot.py` | `compare_mtp_gpu.py` | `mtp_gpu.py compare` |

`tune_mtp_gpu.py` 为一个固定模型、一个 CUDA/HIP 设备和一个体系扫描策略。它生成 AOT
头文件、按编译参数复用构建、逐个运行候选插件，并与指定的当前插件比较。
支持独立导出包，不依赖 IMR-MLP 主库。需要 Python 3.10+、CMake、CUDA 或 HIP、MPI，以及与
目标 LAMMPS ABI 一致的源码和可加载插件的 LAMMPS 可执行文件。

在集群中先申请一张 GPU，再在分配内运行；脚本不申请节点，也不修改调度器或 GPU
设置。所有性能运行串行进行。建议绑定一个 CPU 核进行测量，避免同时在同一 GPU
上运行其他任务。`--gpu-id` 是进程可见设备编号，通常为 `0`。

性能目录优先放在节点本地暂存盘，结束后再归档到共享目录。每步 thermo 会写日志，
共享文件系统停顿可能显著增加 LAMMPS 的 `Output` 和总 Loop 时间；脚本保留所有
样本、不自动删除异常值。发现离群样本时，应结合日志的 Pair/Output 分项复查并独立
重测，而不能只看中位数或把异常当作核函数性能变化。

```bash
python3 standalone/experiments/mtp_gpu.py tune \
  --source /path/to/package/standalone \
  --lammps-source /path/to/lammps \
  --lammps /path/to/lmp \
  --baseline /path/to/current/mtp_standalone_plugin.so \
  --model /path/to/model.mtp \
  --data /path/to/benchmark.data \
  --validation-data /path/to/small-validation.data \
  --elements Nb O --masses 92.906 15.999 \
  --cuda-arch 90 --jobs 8 \
  --cmake-arg=-DMPI_CXX_COMPILER=/path/to/mpicxx \
  --mpi-launcher /path/to/mpirun \
  --output /path/to/new-run-directory
```

默认 `--backend CUDA --gpu-arch auto`。脚本编译一个小型运行时探针，通过
`--gpu-id` 指定的进程可见序号获取设备名称、架构、warp/wave 大小及显存；遵守
Slurm 的可见设备环境，不把物理序号和进程序号混用。H100/A100 通常自动得到
90/80；也可显式指定。旧 `--cuda-arch` 是 `--gpu-arch` 的兼容别名。
`--backend HIP` 选择 HIP 编译器和 LAMMPS 的 `device hip`，DCU 的架构同样自动探测。
`--mpi-launcher` 可省略以
直接运行单进程 LAMMPS。输出目录必须不存在；已有结果不会被覆盖。加
`--plan-only` 读取模型并输出计算图统计和扫描计划，不调用编译器或 GPU。
模型文件必须存在；此模式不要求其它构建输入已经可用。

初始网格默认 CUDA 16 个、HIP 14 个候选，覆盖当前策略、单独 warp 归约、单独角向分组、两者组合，以及
`8×16`、`16×8`、`32×4` 邻居/基本矩线程布局和两种力核，还包含基本矩特化、径向基
共享、反向四路累加及 32 项分段。HIP 排除两个 CUDA warp 力归约候选；显式在 HIP
网格中启用该策略会报错，不会静默回退。相同编译配置只构建一次。
初始网格之后默认执行有预算上限的逐层搜索，见下文；使用 `--layer-search off`
可以只运行原始网格，复现历史扫描范围。
角向分组把同一 `(b1,b2,b3,nu)` 的径向加权值和导数先合并，再计算角向导数；仅在
基本矩元数据精确匹配时启用。所有系数仍是运行时数据，不增加全局 GPU 数组。
warp 力归约目前只支持 CUDA 的 `8×16` 布局。其他布局使用共享内存归约。
基本矩归约通过运行时封装使用逻辑 32 lane，HIP wave64 中的两组保持独立。

可用 `--grid grid.json` 扩展扫描，JSON 支持两种格式：

```json
{
  "tile_terms": [128, 256, 512],
  "threads": [64, 128, 256],
  "angular": [true],
  "neighbor_lanes": [32],
  "basic_lanes": [4]
}
```

这是笛卡尔积，共 9 个候选。省略的参数使用默认值。需要条件组合时使用对象列表：

```json
[
  {"angular": true, "warp_reduction": true},
  {"angular": true, "neighbor_lanes": 32, "basic_lanes": 4},
  {"radial_direct": false, "radial_cache": true}
]
```

支持参数：`tile_terms`（16–2048）、`threads`（64/128/256）、`radial_direct`、
`radial_cache`、`angular`、`warp_reduction`、`neighbor_lanes`、`basic_lanes`、
`basic_tile`、`force_kernel`（auto/basic-tile/center-neighbors），以及以下实验参数。
默认径向 direct
开启、cache 关闭；两者互斥。默认最多 64 个候选，超出时拒绝执行，可显式设置
`--max-candidates`。cache 可能明显增加显存，默认显存筛选会拒绝这种候选。

普通构建的基本矩与反向图实验开关默认关闭；调参器会显式扫描以下选项：

| 参数 | 默认值与可选值 | 用途 |
|---|---|---|
| `basic` | `false` / `true` | 固定基本矩索引、共享角向因子、寄存器邻居累加和 warp 归约；CMake 为 `MTP_GPU_AOT_BASIC=ON` |
| `basic_radial` | `inherit` / `shared` | `inherit` 沿用径向 direct/cache 设置；`shared` 在基本矩核内计算一次径向基，各径向通道用固定大小点积复用，需要 `basic=true` |
| `reverse_accumulators` | `1` / `2` / `4` / `8` | 分散长归约行的 FP64 依赖链，会改变浮点求和顺序 |
| `reverse_chunk` | `0` / `32` / `64` / `128` | `0` 不拆行；其他值把长反向行拆成有界设备函数，传递累加值，不增加 kernel 或全局工作区；累加器为 1 时保持项顺序 |

另外支持以下独立实验选项。初始网格的工作区和转置选项默认关闭，逐层参数继承全局设置：

| 参数 | 默认值 | 用途 |
|---|---|---|
| `mixed_overlay` | `false` | 仅 `mixed`；能量计算结束后，将 FP64 伴随量放入已失效的终端矩区域，保留参与反传的 FP32 矩。按中心保留偶数个 float 槽，保证奇数分块时 double 对齐 |
| `basic_transpose` | `false` | 需要 `basic=true`；基本矩核直接写图的转置布局，省略 `prepare`。模型或共享内存条件不满足时，通用基本矩仍写旧布局并执行转换 |
| `reverse_levels` | `{}` | 任意反向层 ID 到策略的映射，例如 `{"1":{"threads":64},"6":{"chunk":64}}`；字段为 `tile_terms`、`threads`、`accumulators`、`chunk`，省略字段继承全局设置；不改变前向层 |
| `reverse_level2` / `reverse_level3` | `null` | 兼容旧网格，规范化为 `reverse_levels`；与新映射指定同一层时必须一致，否则报错 |
| `parameter_mode` | `value` | `const` 将基本矩及力核的势参数声明为只读；CUDA 12+/SM70+ 另支持 `grid-constant`，避免参数取地址时的逐线程局部副本。与 `basic_radial=shared` 互斥；HIP 显式请求 `grid-constant` 会报错 |
| `basic_warps` | `4` | 基本矩核的逻辑 32-lane 线程组数，可选 2/4/8；改变时需要 `basic=true`，与力核的 `basic_lanes` 分开控制 |
| `basic_balance` | `false` | 按每组累加器数量及角向工作量分配完整角向组，需要 `basic=true`；每个基本矩的邻居累加顺序不变 |
| `angular_grouped` | `false` | 需要 `angular=true`；对完整基本矩 tile、四个基本矩线程组展开力核，显式复用径向值、导数和坐标幂；其它布局和部分 tile 使用原角向函数 |
| `reverse_row_order` | `original` | `length` 按行长排列同层独立反传目标，保留每行内部项的顺序；不增加工作区 |
| `reverse_reuse_level` | `0` | 正整数指定一个实际存在的反传层。在原 tile 内为相邻两行复用至多 4 个相同的前向矩操作数，分段 helper 的行沿用原实现。生成报告的 `reused_operand_count` 为各行对共享槽位数之和。 |
| `force_radial_transpose` | `false` | 将两种直接力核内的径向值和导数按通道、邻居 lane 排列，使用与原布局等量的共享内存。完整和部分角向 tile，以及通用角向回退，均从该布局读取。 |

任意层初始候选可以写成如下对象列表（该示例要求模型至少六层）：

```json
[
  {"reverse_levels":{}},
  {"reverse_levels":{"1":{"threads":64},"5":{"chunk":32},"6":{"threads":256}}}
]
```

例如显式扫描工作区、转置和指定反向策略的全部组合：

```json
{
  "angular": [true], "basic": [true],
  "neighbor_lanes": [32], "basic_lanes": [4],
  "mixed_overlay": [false, true], "basic_transpose": [false, true],
  "reverse_level2": [null, {"tile_terms": 128, "threads": 64, "chunk": 32}],
  "reverse_level3": [null, {"tile_terms": 128, "threads": 64, "chunk": 32}]
}
```

上述初始网格有 16 个候选，应使用 `--precision mixed`；每个设备单独测量。
若只测列出的 16 个组合，增加 `--layer-search off`。
直接生成时使用 `--mixed-overlay`、`--basic-transpose`、
`--reverse-levels '{"5":{"tile_terms":128,"threads":64,"chunk":32},"6":{"chunk":64}}'`
等参数。生成器也保留旧的 `--reverse-level2` / `--reverse-level3`。
层号从 1 开始，表示前向依赖深度；反向按层号递减执行。层数由模型决定，没有固定
第 2/3 层限制。不存在的层、非法层号及未知字段在编译前拒绝；完整策略规范化后
参与去重和构建缓存键，不因 JSON 键顺序或兼容别名重复构建。
生成报告记录最终每层策略及工作区大小；运行日志中的 `transposed` / `overlay`
计数用于核实实际执行。工作区复用后，名为 moment 的分配也包含 FP64 伴随区，
显存比较应看总字节数，不能仅看该分项是否增大。

工作区复用可减少显存；性能收益取决于设备、模型和体系规模。

## 自动识别和搜索重点层

默认 `--layer-search auto` 会读取实际模型的乘积规则和标量映射，用生成器相同的
依赖调度识别全部层。`graph-analysis.json` 记录每层前/反向项数、目标行数、最长/
平均归约行、超过 128 项的行数、反传读取的矩槽数和终端输出数。

静态优先分数为“反向项数 + 最长反向归约行项数”，兼顾总工作量与串行归约。
按分数递减选层，默认达到总分的 80% 或最多 3 层时停止；实际覆盖率及是否达标
写入计划。它是跨设备的候选筛选依据，不是实测耗时或硬件瓶颈证明。

搜索从初始网格中通过精度/显存门槛的最快配置开始，先试重点层统一策略的联合
配置，再按优先次序逐层试探。默认保留一个候选并扫描一轮，搜索共用
`--max-layer-candidates` 的总预算。各候选仍与同一个冻结基线
交替配对，失败候选不参与选择；重复配置复用已有结果。最后胜者仍需独立复测，
才能获得推荐。该方法是有界搜索，不是各层策略的全笛卡尔积，也不保证全局最优。

| 命令参数 | 默认值 | 含义 |
|---|---|---|
| `--layer-search` | `auto` | `off` 关闭额外逐层搜索；显式 `--grid` 也默认继续逐层搜索 |
| `--layer-top-k` | `3` | 自动选择层数上限，可随深层模型增大 |
| `--layer-coverage` | `0.8` | 目标分数覆盖率，有 profile 时为实测耗时覆盖率，范围 `(0,1]` |
| `--focus-levels` | 自动 | 如 `--focus-levels 1 5 8`，指定存在且不重复的层，替代自动选择 |
| `--max-layer-candidates` | `12` | 初始网格之外，最多新增评测的配置数；与 `--max-candidates` 分开计数，0 表示不新增 |
| `--layer-policies` | 三种策略 | JSON 策略对象列表，用于联合试探和逐层调整 |
| `--layer-profile` | 无 | 导入同一模型、同一后端的逐层累计耗时，覆盖全部反向层 |
| `--layer-beam-width` | `1` | 每步保留的合格配置数，范围 1–16 |
| `--layer-rounds` | `1` | 逐层扫描轮数上限，范围 1–16 |

`--layer-profile` 接收含 `source_sha256`、`backend` 和 `layer_time_us` 的 JSON。
`layer_time_us` 将反向层 ID 映射到代表性负载中该层的累计微秒数。
模型哈希、后端和层号须匹配。显式指定 `--focus-levels` 可覆盖自动选层。

默认策略为 `(tile_terms, threads, chunk)` 的 `(128,64,32)`、 `(128,128,64)` 和
`(256,256,128)`，累加器数继承当前种子配置，不自动改变精度模式。用户策略省略的
字段继承该层当前的有效策略；显式改 `accumulators` 仍会改变求和顺序，需通过精度门槛。
自定义例子：

```json
[
  {"tile_terms":128,"threads":64,"chunk":32},
  {"tile_terms":256,"threads":128,"chunk":64},
  {"tile_terms":512,"threads":256,"chunk":128}
]
```

在原有 `tune` 命令中增加以下参数即可扩大深层模型的搜索范围：

```bash
--layer-top-k 5 --layer-coverage 0.9 --max-layer-candidates 18 \
--layer-policies /path/to/layer-policies.json --strict-baseline
```

`plan.json` 初始记录重点层、候选策略和预算。因后续配置依赖实测胜者，`--plan-only`
不预测所有最终组合；运行时的 `adaptive_configs` 记录实际试探配置及父配置。
`summary.json` 保存初始胜者、逐层搜索轨迹、缓存命中、预算用量、最终胜者和确认结果。
静态分析及搜索不增加设备工作区，候选执行时仍按现有精度和显存门槛验收。

## 构建、验证与输出

基本矩特化独立使用 `32×4` 布局，运行时布局参数仍控制力核。必须精确匹配基本矩
索引和 `nu`；基本矩超过 256、任一 warp 需要超过 64 个累加器或共享几何区超过
设备默认块限制时回退。径向 `shared` 的固定点积还检查运行时基大小及通道数，
不匹配时使用通用点积。训练、确定性归约和非 AOT 路径保持原有分派。
这些方案不增加全局数组，但寄存器压力、设备栈和性能仍需实测，不能只依据
tracked bytes 判断进程显存。调参器会检查 `basic` 实际启动计数，防止静默回退
被当作有效候选。

与现有基线比较时，按实际基线配置设置参数，例如
`--baseline-options 'neighbor_lanes 32 basic_lanes 4 basic_tile 128 force_kernel auto'`。
以下对象列表可分别检查新增策略，所有候选保留角向力核优化：

```json
[
  {"angular": true, "basic": true, "neighbor_lanes": 32, "basic_lanes": 4},
  {"angular": true, "basic": true, "basic_radial": "shared", "neighbor_lanes": 32, "basic_lanes": 4},
  {"angular": true, "basic": true, "reverse_accumulators": 4, "neighbor_lanes": 32, "basic_lanes": 4},
  {"angular": true, "basic": true, "reverse_chunk": 32, "neighbor_lanes": 32, "basic_lanes": 4},
  {"angular": true, "basic": true, "reverse_chunk": 64, "neighbor_lanes": 32, "basic_lanes": 4}
]
```

直接生成头文件时，对应选项为 `mtp_gpu.py generate --basic-radial shared
--reverse-accumulators 4 --reverse-chunk 32`；是否启用基本矩核由 CMake 开关控制。

HIP/DTK 示例额外参数：

```bash
--backend HIP --gpu-arch auto \
--cmake-arg="-DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++" \
--cmake-arg="-DCMAKE_HIP_FLAGS=$HIP_CXXFLAGS"
```

基线插件也必须为目标设备及相同 LAMMPS ABI 构建。不能把仅含 H100 sm90 的插件
直接用于 A100，也不能将 CUDA 插件用作 HIP 基线。`metadata.json` 与 `summary.json`
记录后端和设备特征；推荐只适用于这次设备、模型、体系和扫描参数空间，不能保证
其它规模或未扫描策略的全局最优。`--plan-only` 不探测设备，适合准备尚未分配设备的作业。

Linux HIP 插件链接时启用 `-z nodelete`，使插件及其运行时依赖保留映射到进程退出，
避免 DTK 的线程析构回调在 LAMMPS 卸载动态库后访问失效地址。Pair 对象仍正常释放
设备数组；同进程卸载插件不会回收该模块映射。旧版 HIP 基线可用
`-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-z,nodelete` 重新链接后比较，计算代码不变。

默认 `--precision fp64`，每个候选先做两次 100 步、时间步长 `1e-6 ps` 的 FP64 NVE 对比：一次每步输出
能量、力、原子能量和应力，一次在能量步之间触发图剪枝。第二次不检查原子能量，
但仍检查力、应力、全局能量/压力和坐标。分别检查全部 101 帧；非有限值、缺失帧
或超限都会拒绝候选。默认绝对误差门槛：力和能量 `1e-8`，应力/压力 `1e-5`，坐标
`1e-10`，单位沿用 LAMMPS `metal` 输出。短轨迹是实现一致性检查，不能证明长时间
动力学稳定性；验证数据应选用户关心的元素、构型和邻居分布。

`--precision mixed` 同时用于 `tune` 和 `compare`：基线与候选都运行 `mixed`，
另用基线插件的 FP64 路径独立验证候选。调参器自动设置 `MTP_GPU_AOT_MIXED=ON`，
默认扫描 14 个候选，排除尚未适配 `mixed` 的 warp 力归约；显式启用会报错。
普通 CMake 构建该开关默认关闭。矩存储及基本矩邻居部分和为 FP32，几何、径向、
图乘法/归约、伴随量及力/virial 归约保留 FP64；不启用 fast-math。

混合精度沿用 `tests/precision_policy.py` 的冻结门槛：E/N `1e-5 eV`、力相对 L2
`1e-4`、最大力分量误差 `1e-3 eV/Å`、virial 相对 L2 `1e-4`，同时检查原子量及求和
一致性。压力使用纯 pair 项并按体积转为 virial，独立全局能量/virial 有 11 个记录，
原子力/virial 覆盖 101 帧；非 thermo 帧由原子量求和。坐标仍要求 `1e-10 Å` 内一致。
`max_absolute_errors` 保留 LAMMPS 原始单位，判定使用 `max_metrics` 和 `checks`；
`fp64_validation` 保存基线及候选分别对 FP64 的结果。历史字段 `mixed_validation`
表示能量输出频率混合的工作负载，不表示所选精度。缺失或未通过独立 FP64 检查
不会得到调参推荐，FP64 原有门槛不变。

`mixed` 默认分配独立的 FP32 矩和 FP64 伴随区，临时基本矩复用伴随缓冲；
启用 `mixed_overlay` 时，已失效的终端矩存储改为容纳 FP64 伴随量，仍保持类型
对齐和有效操作数不重叠。生成报告给出 `mixed_workspace_bytes_per_center`。相对旧通用 `mixed` 是否省显存
取决于图结构，小模型也可能增加；仍执行默认的已跟踪数组零增长门槛。
其它降精度模式保持原有路径。这些短轨迹检查不替代
[精度契约](../PRECISION_zh.md) 中的 CPU oracle 和双时间步 10 ps 动力学验收。

保持精度的布局或调度优化建议加 `--strict-baseline`，在上述 mixed 与独立 FP64
门槛之外，再要求候选与同精度基线满足原有 FP64 绝对误差门槛。额外结果保存为
`strict_validation`，任何一项失败都会拒绝候选；不会放宽 mixed 本身的精度门槛。

通过后，在固定坐标下预热 5 步，分别以 `thermo=1000` 测量 300 步、`thermo=1`
测量 150 步。默认 3 组交替顺序的 baseline/candidate 配对。评分为两个频率下
候选/基线时间中位数比值的几何平均，越小越好；这是两种工作负载的折中，仍应检查
各项单独的结果。扫描胜者还需通过独立的 5 组配对复测，综合耗时降幅超过默认
`1%` 才会推荐。可用 `--repeats`、`--confirmation-repeats` 和
`--minimum-gain-percent` 调整。没有可信收益时保留 baseline；不会自动安装插件
或修改项目默认配置。

胜者复测验证它相对 baseline 的收益，并不证明它显著优于所有相近候选。排名接近时，
可用 `mtp_gpu.py compare --repeats 7` 直接对比这两个插件。

默认要求 LAMMPS 报告的已跟踪 GPU 数组字节数不增加；可通过
`--max-memory-growth-percent` 放宽。这里不包含 CUDA 上下文、模块、寄存器溢出
和驱动开销，不等价于进程显存峰值。部署前应另测进程显存和实际生产体系。

输出包含：

- `graph-analysis.json`：实际模型全部依赖层的统计、静态优先分数和层号定义。
- `plan.json`：初始候选、自动筛层、搜索预算、实际追加配置、目标函数和阈值；
  `metadata.json`：模型/数据/基线/源码及图分析文件的
  SHA-256、主机、GPU 分配和环境信息；`device-probe.json`、编译器及 CMake 版本。
- `commands.json`、每次构建日志、生成头文件及报告、各次 LAMMPS 输入/日志/轨迹。
- `candidate-*/result.json`：原始配对时间、两类精度误差及门槛、已跟踪数组显存。
- `summary.json`：所有候选的配置、通过或拒绝原因、评分、逐层搜索轨迹、胜者复测和推荐插件路径/
  `pair_style` 参数。编译或运行失败的候选会保留日志并继续扫描；没有候选通过时
  脚本以非零状态退出。

可单独使用 `compare_mtp_gpu.py` 对两个已有插件配对验证；它支持
`--baseline-options`、`--candidate-options` 和 `--validate-only`，允许当前插件
为通用路径。`--require-aot` 要求候选模型命中 AOT。模型特化仅支持当前生成器
接受的经典线性 MTP CUDA/HIP FP64 或 `mixed` 路径；GPU 测试应使用匹配的 `--test-fixture` 头。

主机测试：

```bash
python3 -m unittest discover -s standalone/experiments -p 'test_*mtp_gpu*.py'
```
