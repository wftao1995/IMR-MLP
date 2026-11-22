# `mlip/opt` CPU 自动调参工具

**统一入口：** 新任务优先使用 [`mtp_cpu.py`](mtp_cpu.py)，支持经典 MTP 与 MTP-M 的 `.mtp`/`.gpm`，新建任务 RSS 默认门槛为 10%。模型边界、单模型/多模型命令和复测流程见 [CPU_ENTRY_zh.md](CPU_ENTRY_zh.md)。

[`tune_mtp_cpu.py`](tune_mtp_cpu.py) 针对经典线性 `.mtp` 势，在当前计算节点编译多个独立插件，对指定 LAMMPS 构型和 MPI 配置比较 FP64、混合 FP32、高阶矩批宽以及基本矩实现。它先用 FP64 参考插件逐构型比较能量、力和压力，再交错重复计时，记录实际 rank 绑定、耗时波动、MPI 阶段占比与邻居表重建次数。输出的最佳选项仅针对实际搜索过的候选及输入，建议在目标计算节点、目标资源分配和代表性构型上运行。

这个工具生成模型专用的基本矩 C++ 并提前编译；它不是运行时 JIT。原子坐标和势系数仍在运行时读取。混合 FP32 只用于高阶矩计算图及其反向伴随，坐标、径向函数、基本矩、邻居雅可比以及最终累加仍是 FP64。

## 性能测试前的基组检查

历史势文件可能包含错误的标量收缩。新增的只读检查工具逐个检查标量基函数，
不使用拟合后的线性权重，避免零权重暂时掩盖错误：

```bash
python3 audit_mtp_invariance.py /path/to/model.mtp --output invariance.json
python3 test_mtp_invariance.py
```

需要 NumPy。检查使用固定种子的非对称合成邻域、独立径向权重和多次三维旋转（det=+1）；
JSON 保存势文件 SHA256、容差、失败标量的零起始索引及误差。失败时返回非零状态，
不修改势文件。它是数值筛查，不是符号证明，也不验证径向函数、力或周期邻居处理。
正式加入性能语料前，还应在真实构型上同时旋转坐标和晶胞，检查能量不变性、力及
virial 协变性。速度比较不能替代这些检查；同样，旋转检查通过不代表拟合精度合格。

## 当前直接收缩路径与分阶段搜索（2026-11-10）

默认 `--search-space legacy` 保留原候选范围。`--search-space current` 使用生成基本矩、直接收缩、几何缓存、运行时连续 SIMD 图、末端裁剪和压缩力图；先固定反向邻居宽 8 筛中心批宽，再对每个 rank 配置、每种精度最快的两个中心批宽测试 `--neighbor-widths 0 2 4 8`，并保留可分离标量和旧分组收缩对照。如果邻居候选不含 8，则以最大所选宽度为首轮锚点。每个新阶段同时重测参考和入选父配置，与新候选交错计时；按阶段保存日志和完整样本，最终排名仅比较最后一个阶段内交错重测的候选，早期已淘汰候选不会凭旧时间重新进入排名。

`--search-space forward` 在上述搜索后，为最快的两个可分离组合测试 `--forward-widths 2 4 8` 和原缓存/共享块缓存。前向内核按模型的实际径向项数生成，支持各类型对一致的 1–64 项普通 `RBChebyshev`。运行时检查径向类型、项数和基本矩索引。线性模型的独立图和角向候选仍可用于其他径向类型。自动候选在 12 项以内比较 Horner，阶数更高时用打包的 Chebyshev 递推。前向候选的混合精度误差还必须不超过同宽度旧混合路径误差的 1.1 倍，以 FP64 限值作为比较下限。这个工程检查不替代用户给出的生产精度阈值。

每个候选使用独立 `builds/<候选名>`，所有实验开关显式配置。可选 `--build-cache <目录>` 缓存已编译插件：键包括源码和生成头内容、编译器、CPU 指令集、编译选项、LAMMPS 头文件/可执行文件与动态依赖。加载前核对内容哈希；文件锁和原子发布防止多个任务读取半成品。缓存命中后仍检查实际运行标记，回退/不匹配不进入对应优化的排名。缓存只省编译，性能和精度每次重测。

报告同时记录中心/反向/前向宽度、实际路径标记、每轮计时中全部 rank 的峰值 RSS、首帧有效邻居和前后向标量尾部比例。RSS 由每 rank 的独立子进程资源统计取得，包含共享页和运行库；不能把各 rank RSS 之和当作节点独占内存。理论数组估算、首个 compute 调用结束后的末批逻辑持有字节及向量容量另列。`logical_live_workspace_bytes` 排除原始只读模型、LAMMPS 自身内存与栈临时量，但本轮新增的派生径向系数缓存和 lane 部分和按保留的逻辑大小计入，即使本 rank 的最后一批没有用到全部条目。因此它是缓冲区范围的估算上界，不是实际活跃字节或硬件缓存占用的测量。报告标明该调用是否请求能量；末批可能不满，也不等于整步最大活跃集。统计在计算循环结束后由独立函数执行，避免扩大热循环的寄存器活跃范围。现有 `--profile` 仍是独立 rank 0 硬件计数，不参与排名。

## 前向内核与独立复测

三个宽度彼此独立：中心 `MTP_LAB_BATCH_WIDTH`，反向邻居 `MTP_LAB_NEIGHBOR_WIDTH`，前向邻居 `MTP_LAB_FORWARD_NEIGHBOR_WIDTH=0/2/4/8`。前向默认关闭，启用时需直接收缩、几何缓存及重新生成的 `--direct-separable` 头；旧生成头缺少前向接口时保留原路径并输出 `reason=header_version`。前向始终 FP64。完整块沿邻居计算径向递推、系数收缩、几何幂和基本矩贡献，系数求和及每个基本矩的邻居累加保持原顺序，尾部逐邻居处理。

`MTP_LAB_SHARED_NEIGHBOR_CACHE=ON` 用 `[块][字段][邻居]` 替代原径向/几何缓存。前后向宽度相同时反向直接读取；不同时只打包当前小块。共享缓存不与 `FP32_NEIGHBOR` 组合；现有 `FP32_GRAPH` 可独立启用。所有新开关默认关闭。

诊断需单独构建 `MTP_LAB_PROFILE_STAGES=ON`。`MTP_OPT_LAB_PROFILE_RANKS=0,24,48,72` 选择多个 rank；再设置 `MTP_OPT_LAB_PROFILE_DETAIL=1` 输出邻居筛选、径向基、系数、几何、基本矩和缓存写入的细分计时。细分时钟本身有开销，前向标量与块路径的时钟调用次数不同，因此它只用于定位成本；整步排名必须使用不含诊断的构建。

[`run_mtp_ablation.py`](run_mtp_ablation.py) 接收含 `lmp/reference_plugin/cases/configs` 的 JSON 矩阵，复用调参工具的候选字典、数值检查、输入生成和逐 rank 绑定/RSS。`--mode standard|energy|rebuild|nve|profile` 分别测常规能量频率、每步请求能量且不逐步写盘、每 10 步重建邻居、独立 NVE 和诊断。每个 config 用 `case` 指定构型、`parent` 指定旧混合路径用于 1.1 倍误差检查；显式 `expected_forward_fallback` 仅记录回退对照，不作为对应前向优化的成功结果。

`verify_mtp_confirmation.py` 明确拒绝 `--mode profile` 和 MPI 插桩结果，即使它们满足正式步数、轮数和独立分配条件，也不能作为采用证据。

调参工具的推荐是本次筛选结果，不代表新增路径通过采用门槛。新路径仍须在两次独立节点分配各做五轮、200 步预热和 2000 步计时，每次中位耗时降低至少 3%、至少四轮更快，且峰值 RSS 中位增长不超过矩阵冻结的门槛（新任务默认 10%，无此字段的历史任务保持 5%）。原始日志、每次输入哈希、插件哈希、工作量和每轮 RSS 都保留；缺失、失败或回退不能作为该路径的有效样本。

## 矩图反向加载期计划（2026-11-11）

`MTP_LAB_GRAPH_REVERSE_PLAN=0/1/2` 分别为关闭、连续输出分组、额外共同输入复用；`MTP_LAB_GRAPH_REVERSE_BLOCK=2/4/8/16` 指定块上限，默认 8。启用需要 `GRAPH_VECTOR`，与旧 `GRAPH_REVERSE_PAIR` 互斥。完整能量图和压缩力图分别建立只读计划，保持每个 SIMD lane 的原规则顺序。跟踪标记必须包含请求的模式、块上限和 `MTP_OPT_LAB_REVERSE_SCHEDULE=packed`；回退候选不能列为对应优化的有效结果。

当前 `legacy/current/forward` 自动候选生成保持原范围，**不自动枚举反向计划**。对照实验通过 `build_plugins` 候选字典的 `reverse_plan`、`reverse_block` 字段构建，再用 `run_mtp_ablation.py` 的显式 JSON 矩阵运行；`forward_width`、`shared_cache` 与反向选项独立。构建缓存包含新头文件和全部开关。实验混合候选必须提供有效旧混合 `parent`。

连续多轮实验可显式填写 `comparison_role="baseline"|"candidate"`：已通过前一轮验证的优化可以作为新一轮已有基线，新实验仍按该分配最快同精度基线判定。若不填写，保持原有启用前向/反向即视为实验候选的规则，同时识别新增角向选项。角色字段只声明本轮比较关系，不代替误差、路径标记或性能验证；不能把新候选标为基线绕过采用门槛。

计划保留容量由加载标记的 `schedule_bytes` 报告；它是只读元数据，不计入末批临时数组工作区，峰值 RSS 仍独立测量。

## 角向可分离收缩（2026-11-11）

`MTP_LAB_ANGULAR_CONTRACTION=0/1/2` 分别使用旧径向优先、角向单项式和角向 Horner 收缩，默认 0。启用需要直接收缩、几何缓存、新版 `--direct-separable` 生成头，以及 FP64 邻居运算；与 FP32 矩图兼容。普通缓存和前向共享缓存均可用，不改变邻居或力归集顺序。生成头版本或基本索引不匹配时明确回退，不能把回退样本作为角向优化的有效性能。

候选字典增加 `angular_mode`，`build_plugins` 显式设置开关、构建缓存记录其身份。`validate_markers` 要求 `MTP_OPT_LAB_ANGULAR_CONTRACTION` 与请求一致，并在启用时要求 `MTP_OPT_LAB_ANGULAR=generated`。`latest` 搜索与批量工具已纳入角向方案；旧 `legacy/current/forward` 范围不变。

## 运行示例

在已获得计算节点资源的作业里，设置自己的路径。编译器、MPI、LAMMPS 可执行文件和源码必须 ABI 匹配；`--compiler` 可指定 `mpicxx` 或集群要求的编译器。默认整数 ABI 宏为 `LAMMPS_SMALLBIG`，如目标 LAMMPS 不同，须用 `--lammps-definitions` 指定匹配的宏。`--mapping` 按 LAMMPS atom type 顺序给出势文件的零起始 species 索引。

```bash
python3 LAMMPS/USER-MLIP/standalone/experiments/tune_mtp_cpu.py \
  --search-space current \
  --widths 2 4 8 16 --neighbor-widths 0 2 4 8 \
  --build-cache /path/to/build-cache \
  --lmp /path/to/lmp \
  --lammps-src /path/to/matching/lammps-source \
  --model /path/to/model.mtp \
  --data /path/to/frame1.data /path/to/frame2.data \
  --mapping 0 1 2 \
  --ranks 16 72 \
  --launcher 'mpirun --bind-to core' \
  --output /path/to/new-tuning-result \
  --steps 300 --repeats 3 \
  --max-force-error 1e-4 \
  --max-energy-error 1e-5 \
  --max-pressure-error 0.01 \
  --profile
```

上面的 FP32 容差仅是命令格式示例，并非生产精度建议。单位依次为 eV/Å、eV/atom、GPa，用户应根据任务确定；必须同时给出三项，FP32 才能成为自动推荐。未给出时工具仍测试 FP32 并报告偏差和最快测得选项，但推荐仅从通过 FP64 对照的候选中选择。FP64 默认限值为 `1e-8 eV/Å`、`1e-10 eV/atom`、`1e-8 GPa`，也可用 `--fp64-max-force-error`、`--fp64-max-energy-error`、`--fp64-max-pressure-error` 调整。

工具默认比较批宽 2/4/8/16，基本矩通用和模型专用两种实现；原有的批宽 0 通用路径始终是候选。可用 `--widths 2 4 8` 或 `--basic generated` 缩小搜索，也可加入 `--basic generic generated simd`。`--prefer-512` 另测批宽 8 和 16、使用 `-mprefer-vector-width=512` 的候选，是否支持取决于编译器。默认 FP64 参考是本实验版本的批宽 0 通用插件；如需比较当前已使用的原版插件，可指定 `--reference-plugin /path/to/plugin.so`。不使用 `fast-math`。

`--launcher` 为 MPI 启动命令及绑定参数，工具在其后追加 `-n <ranks>`；不经 shell 执行。它不会申请集群资源，须由用户的 Slurm/PBS 作业预先分配。默认保留启动器的绑定；如果要显式按指定顺序逐 rank 绑定，可使用例如 `--launcher 'mpirun --bind-to none' --cpu-list 0-15`，并确保所列 CPU 位于作业允许的亲和性掩码内。`--cpu-list` 是单节点、每 rank 一个 CPU 的模式，要求 `--threads 1`。工具通过各 rank 启动时的记录保存实际主机和 CPU 掩码；若多次运行出现不同绑定布局，报告会提示。当前调参工具只支持单节点，多节点性能应另行测试。

默认输入使用 `units metal`、周期边界、`atom_style atomic`、300 K 初速度、NVE、0.0001 ps 步长和 2 Å 邻居 skin。可用 `--replicate`、`--temperature`、`--timestep`、`--skin`、`--warmup`、`--steps` 调整。多个 `--data` 构型按同样步数测试，排名使用各构型单步耗时中位数的算术平均；每个 rank 数单独选出最佳项，并给出已测试 rank 数中的总体最快合格项。如果候选差距接近重复波动，报告会建议增加步数和重复次数。

## 使用实际任务的设置

可提供 `--input-template /path/to/template.in`，它是运行 `run` 之前的初始化前缀，须明确设置 `units metal`，且五个占位符各出现一次：

```lammps
plugin load @MTP_PLUGIN@
units metal
atom_style atomic
boundary p p p
read_data @MTP_DATA@
pair_style mlip/opt @MTP_MODEL@ @MTP_MAPPING@
pair_coeff * *
neighbor 2.0 bin
velocity all create 300.0 4928459 mom yes rot yes dist gaussian loop geom
fix integrator all nve
timestep 0.0005
@MTP_TASK@
```

`@MTP_TASK@` 必须是最后一个命令，由工具插入单帧对照或预热与计时；结构、模型、插件路径和类型映射由其他四个占位符提供。自定义模板控制自己的边界、系综及步长，默认输入相关选项不再重写它。模板会被重复执行，建议复制并去掉生产任务的输出操作；程序在独立结果目录运行，但模板中的绝对路径、`include` 或 `fix` 仍可能写入模板指定的位置。

## 输出和硬件计数

`--output` 必须是不存在的新目录。`report.md` 汇总各候选误差、耗时、波动和推荐插件；`results.json` 保存逐构型逐次结果、MPI rank 绑定、输入及二进制哈希、编译选项与机器信息；`plugins/` 中是各个独立插件，`runs/` 和构建日志可用于复核。单帧力 dump 对照成功后默认删除，可加 `--keep-dumps` 保留；工具不会修改原势文件、数据文件或原 LAMMPS 输入。

`--profile` 在独立运行中采样每种精度最快和最慢候选的 rank 0 主线程，不参与排名；默认采样第一个结构，可用 `--profile-frame` 指定索引。默认使用 Linux x86-64 用户态通用 cycles、instructions、cache references/misses；`--profile-events l1` 改用通用 L1 数据读事件，`--profile-steps` 和 `--profile-repeats` 可调整采样长度。计数包含进程启动、初始化和预热，事件语义依 CPU/内核而异；权限不足时会记录错误，计时推荐仍可使用。它不能独立证明某一级缓存是唯一瓶颈。

数值检查只比较已提供的初始构型，无法代替对更多构型、稳定性和长时间动力学的检验。尤其默认 200 步可能没有发生邻居表重建，不代表真实生产任务的综合吞吐。较大的搜索空间、多个 rank 数和性能计数会显著增加编译与运行时间。

## 终端常量权重实验

`build_plugins` 和消融矩阵支持 `terminal_weights: 0|1|2`，对应默认关闭的
`MTP_LAB_GRAPH_TERMINAL_WEIGHTS`。要求 `reverse_plan: 1` 与压缩力图；模式 1
缓存权重，模式 2 额外压缩终端规则流。仍可独立组合 `forward_width`、
`shared_cache` 和邻居批宽。自动搜索空间暂不加入未通过独立复测的变体。
运行时必须同时出现匹配的 `GRAPH_TERMINAL_WEIGHTS` 和
`TERMINAL_WEIGHTS=prepared` 标记；回退、误用其他模式或残留开启状态均拒绝排名。

消融运行器现在在能量快照之后，显式删除 `thermo_pe`，固定坐标执行两个真实仅力步，另存
`force_errors`。仅力压力检查仍请求 virial，但不请求能量；能量和仅力数据分别
应用 FP64 限值及混合父路径误差包络。`verify_mtp_confirmation.py` 对终端候选
额外核验这组结果及 `force_probe=no-energy-compute-v1` 标记，不能用只执行 `run 0` 的能量快照，或仍保留能量 compute 的旧快照代替。

## 径向通道 SIMD 与邻居 lane 累加

显式候选字典支持 `radial_kernel: 0|1|2` 和 `forward_accumulation: true|false`，
对应默认关闭的 `MTP_LAB_RADIAL_KERNEL` 与 `MTP_LAB_FORWARD_ACCUMULATION`。
两项都要求非零前向邻居宽度，邻居计算保持 FP64，可独立组合现有 FP32 矩图。
自动 `legacy/current/forward` 候选枚举尚未加入这两个维度；本轮通过
`build_plugins` 和 `run_mtp_ablation.py` 的显式矩阵比较，不应把自动搜索的最佳结果
解释为已经包含这些新路径。

径向模式 1 在加载时将普通 Chebyshev 的全部径向系数转为连续通道布局；模式 2 进一步转为
归一化坐标的幂多项式，使用 Horner 同时计算值和导数。通道数补齐至 8 的倍数，
不支持条件保留原始回退；尾邻居仍逐个处理，径向使用所选内核的宽 1 版本。
新的累加选项复用相同角向单项式，为每个基本矩保留
邻居 lane 部分和，每中心只归并一次。模式 2 与 lane 累加允许浮点运算次序变化；
它们不启用 fast-math，也不改变势函数或数学表达式。

构建缓存身份包含这两个开关和实现头。启用时必须核验 `RADIAL_KERNEL`、
`RADIAL_PATH=packed`、`FORWARD_ACCUMULATION`、`FORWARD_ACCUMULATOR=generated`
中对应请求的标记；旧生成头、径向类型/长度或基本矩索引不匹配会明确回退，不能进入
该优化的有效排名。确认工具同时核验新配置字段及真正的仅力数值检查，混合精度仍以
已验证的父配置误差作为工程筛选包络。

模型系数缓存和每 rank 复用的部分和缓冲计入逻辑持有字节与分配容量，不能等同于
实际缓存工作集；进程峰值 RSS 仍逐 rank 独立采样。细分诊断中 Horner 不再单独生成
径向基数组，`basis_ns=0`，归一化和 Horner 成本计入 `coefficients_ns`；应比较两项
之和，不能将零基递推时间解释为整个径向计算免费。

`MTP_TUNER_WORK` 记录模型准备后的第一次计算调用，`workspace_sample=last_batch`
表示该调用的末批，而不是计时末态；请同时检查 `energy_requested`，不能把能量调用的
逻辑缓冲大小解释为力步的活跃缓存工作集。

五种 NbOCl 基组、两种体系大小和生产输入的独立确认、逐次样本及选择边界见

## MPI 等待诊断与执行身份

`run_mtp_ablation.py` 的显式候选允许指定 `launcher` 和 OpenMPI 专用的
`mpi_yield_when_idle: 0|1`，均不改变默认行为。每次采样记录实际启动命令和该环境变量；
独立确认要求候选设置及采样中的执行策略一致。`0` 表示忙等，不能对真实超额订阅或
共享 CPU 的任务直接套用；优先正确申请 MPI task 数，每 rank 绑定一个已分配物理核。
例如单节点 96 核任务使用 Slurm `--ntasks=96 --cpus-per-task=1`，配合
`--launcher 'mpirun --nooversubscribe --bind-to none'`，由原 rank 包装器完成物理核绑定。
不要把 `--ntasks=1 --cpus-per-task=96` 自动等同于 OpenMPI 有 96 个 rank slot。

`profile_mpi_waits.c` 是独立的 Linux、单线程 MPI 诊断插桩；不改动 MTP 数值内核。
使用目标 MPI 的 `mpicc -std=c11 -O2 -fPIC -shared profile_mpi_waits.c -ldl -o profile.so`
编译，通过 `run_mtp_ablation.py --mpi-profile /absolute/path/profile.so` 启用。
它逐 rank 记录 barrier 间的 MPI 调用次数/耗时、CPU 时间、让出 CPU 次数、上下文切换和
缺页；无逐调用写盘。时间包括 MPI 等待，不等于网络传输时间；进程 CPU 也不是硬件周期。
`analyze_mpi_waits.py DIRECTORY --output profile.json` 按调用数及 loop time 核验计时区间，
保留完整逐 rank 记录及哈希，并读取最终 Pair/Comm/Other 表（含 rank 最大值）。
汇总同时提供均值和中位数；平均 Pair 稳定不能排除单个 rank 停顿。识别不了唯一计时区间
或缺少计时表时直接失败，不猜测。
工具适用于本轮每步做邻居位移检查的标准模板，其它模板需要另行确定区间。

诊断库会扰动时序，`verify_mtp_confirmation.py` 明确拒绝这类报告进入采用排名。
OpenMPI 实际等待模式通过其可选导出符号读取；其它 MPI 或符号不可用时记为 `-1`，
不能把环境请求当成已经核实的运行模式。`Other` 还包含未归类的工作，不能直接视作 MPI。

诊断同时区分 `user_cpu`、`system_cpu` 和两者之和 `cpu`。本轮 LAMMPS 的
`CPU use` 来自 `ru_utime`，只计用户态；频繁 yield 的内核态时间也会使该百分比降低。
因此先检查 `(user_cpu + system_cpu) / wall`，再结合通信调用和上下文切换判断，
不能仅凭低 `CPU use` 推断进程被抢占或睡眠。CPU 占用高也不能排除忙等。

5323 / 9216 原子的两次独立复测、等待模式增量与完整归档见

### 核绑定、MPI 网格与 NUMA 对照

显式矩阵的每个配置还可以指定以下字段；省略时保持原有行为：

- `cpu_indices`：在本次分配所得物理核列表中的索引，可重排或取子集，不是任意机器的
  绝对 CPU 编号。索引必须唯一且在分配范围内；实际 rank 数等于选中核数。
- `processors: [px, py, pz]`：LAMMPS 的 MPI 网格，三者为正整数且乘积等于该配置的 rank 数。
- `numa_policy: "default" | "local" | "interleave"`：默认不增加内存策略；后两者分别通过
  `numactl --localalloc` 和 `numactl --interleave=all` 启动已绑定核的 LAMMPS。

每次采样记录选中核列表、实际逐 rank 绑定、rank 数、请求和日志中的实际 MPI 网格、
内存策略及逐 rank 峰值 RSS。网格或绑定不符合请求即失败，不能作为该选项的有效样本。
确认工具允许同一矩阵比较不同 rank 数，但同一候选在两次独立分配中必须保持这些设置一致。
变更 rank 数后仍重新检查 E/F/压力；不能直接继承 96 ranks 的误差或时间。

### 单 rank 调度停顿诊断

PMPI 记录新增线程 CPU 时间、`/proc/self/schedstat` 的执行/可运行排队时间与调度次数。
读取失败记为 `-1`，不能当作零等待。使用前应以无争用忙循环、睡眠及同核争用探针校准
排队计数；全局 `sched_schedstats` 开关的值不能替代实际可用性检查。

可选环境变量 `MTP_MPI_TRACE_GAPS=1` 在 MPI 调用边界增加线程 CPU 时钟读取，记录
wall 减线程 CPU 超过 5 ms 的区间，包括 MPI 内部和两次被包装调用之间；保存绝对单调
时钟、PID、实际 CPU 和区间号。固定容量为 4096 条，`gap_overflow` 非零表示轨迹不完整。
它不能定位两个 MPI 边界之间具体哪一行暂停，也不能仅由排队时间识别抢占者。
进程总 CPU 与线程 CPU 口径不同；`wall - thread_cpu - runqueue_wait` 只称未解释时间，
不自动解释为阻塞或 I/O。详细记录仅在结束时写盘，且整个诊断构建不进入性能排名。

这里要求只有一个应用线程调用 MPI；MPI 实现仍可能创建内部辅助线程。`OMP_NUM_THREADS=1`
不表示整个进程只有一个线程。进程 CPU 包含这些辅助线程，线程 CPU 和 schedstat 则对应
调用诊断区间的应用线程。调度等待、核绑定和通信层的实际复测见

## 最新组合与多模型批量调参（2026-11-12）

`--search-space latest` 增加一个固定候选集合：保留直接收缩和旧 F8 共享缓存，
枚举指定的中心批宽、反向邻居宽、前向邻居宽和角向模式；最新组合使用反向计划
1/block16、径向 Horner 2 和 lane 基本矩累加。默认角向模式为 `--angular-modes 0 2`。
它与 `current/forward` 的分阶段搜索不同：所有指定候选在同一轮中交错重测。
默认 `legacy` 不变。建议先限 `--neighbor-widths 8 --forward-widths 4 8`，再扩大搜索；
逻辑批宽不等于编译器实际使用的 SIMD 指令宽度。

所有单模型搜索现在同时检查 E/F/压力快照和删除能量 compute 后的真正仅力步。
混合精度对这两种调用分别使用父路径误差的 1.1 倍工程上限；缺失、失败或不支持
的路径不能进入对应排名。指定 `--cpu-list` 时必须与实际逐 rank 绑定一致，
跨节点启动直接拒绝。单节点内未显式指定绑定的旧调用仍保留启动器的默认绑定。

新增 [`tune_mtp_suite.py`](tune_mtp_suite.py) 用 JSON 描述多个独立测试案例。
模型/数据路径相对于 JSON 文件，可提供 `model_sha256`/`data_sha256` 强制核验。
每个案例独立保留排名，模型相同而复制大小不同的案例复用插件；不同模型不共用性能排名。
默认 FP64 中心宽 8、混合中心宽 16，反向 N8，前向 F4/F8，角向 0/2，并保留两个旧对照。
以下是格式示例，路径和复制倍数须替换成实际数据：

```json
{
  "lmp": "/path/to/lmp",
  "lammps_src": "/path/to/matching/lammps-source",
  "compiler": "mpicxx",
  "widths": {"fp64": [4, 8], "fp32": [8, 16]},
  "neighbor_widths": [8],
  "forward_widths": [4, 8],
  "angular_modes": [0, 2],
  "cases": [
    {"name": "model-small", "model": "model.mtp", "data": "frame.data",
     "mapping": [0, 1, 2], "replicate": [1, 1, 1], "timestep": 0.00001},
    {"name": "model-large", "model": "model.mtp", "data": "frame.data",
     "mapping": [0, 1, 2], "replicate": [2, 2, 3], "timestep": 0.00001}
  ]
}
```

```bash
# 在目标 CPU 上构建；并行编译占用上限为 build-jobs × model-jobs。
python3 tune_mtp_suite.py build --spec suite.json --output suite-build \
  --build-cache /path/to/cache --build-jobs 8 --model-jobs 4
# 在单节点资源分配中测试，自动选每个允许物理核的一个逻辑 CPU。
python3 tune_mtp_suite.py screen --matrix suite-build/matrix.json --output screen-1 \
  --ranks 32 64 --warmup 200 --steps 1000 --repeats 3
# 在另外两次独立节点分配中运行同一份、筛选后冻结的矩阵。
python3 run_mtp_ablation.py --matrix screen-1/confirmation-r64.json --output confirm-1 \
  --ranks 64 --warmup 200 --steps 2000 --repeats 5
python3 run_mtp_ablation.py --matrix screen-1/confirmation-r64.json --output confirm-2 \
  --ranks 64 --warmup 200 --steps 2000 --repeats 5
python3 verify_mtp_confirmation.py confirm-1/results.json confirm-2/results.json \
  --output confirmation.json
```

`screen` 的 `summary.json` 输出逐案例/布局的最佳 FP64、最快实测混合精度、
筛选推荐及每个淘汰原因。`confirmation-rN.json` 只将筛选整步收益至少 3%、RSS 增长不超过冻结门槛（新任务默认 10%）的新候选
送入独立确认，同时保留最快已有对照及完整混合精度校准父链。其余情况明确记录
停止原因；已有对照最快时不重新宣称新优化收益。筛选门槛不能替代独立复测。模型哈希是配置名称的一部分，防止多模型插件身份互相覆盖。
`reference_plugin` 可显式提供匹配 ABI 的原始插件，否则独立构建通用 FP64 参考。
每个输出目录必须不存在；新搜索总是重测性能，缓存只复用构建。
案例可用 `frozen_prefix: {"atoms_per_cell": 21, "frozen_atoms": 9}` 冻结每个母胞 ID 最前面的 9 个原子，
并用 `no_virial: true` 只比较能量和力。两项设置都会纳入复测验收。

既有 F8 路径作为保守的性能对照；案例可用 `baseline_variants` 列出本次应保留的
已有配置名称，或在 `variants` 中提供完整候选字典。采用门槛仍由独立验证器判断：
两次分配均整步中位耗时降低至少 3%、至少四轮更快、RSS 增长不超过冻结门槛（新任务默认 10%）。
若要检验相对当前生产最佳的新增收益，应在 `baseline_variants` 中列入该案例所有已采用组合；
默认 F8 对照池用于统一比较，不会自动推断其它报告中的历史选择。
筛选排名不等于通过此门槛，也不保证穷尽所有批宽、反向计划、MPI 网格或 NUMA 放置。
未提供 `--mixed-limits limits.json`（三项与单模型工具相同的字段和单位）时，
混合精度只报告实测，不进入生产精度推荐。

没有调度器的工作站可给 `run_mtp_ablation.py` 传 `--session-id`，结果明确记录为
`unmanaged_session`，并保留起止 UTC 时间；它不能覆盖 Slurm/PBS 分配编号。
这种会话没有集群独占保证，应结合后台负载、温度和重复波动解释，不能冒充独占节点证据。

MPI 启动器可能交错拼接不同 rank 的 stderr，即使每个 rank 用一次写入输出完整 JSON，
也不能保证转发后的长行完整。调参和消融工具现在将各 rank 的 stdout/stderr 分别保存，
进程退出后按 rank 顺序合并为原有总日志；亲和性、工作量和路径标记仍严格核验。
缺失日志直接失败，不尝试猜测或修补破损 JSON。结果标记 `rank_output_protocol=rank-files-v1`；
独立确认要求两次分配使用相同记录协议，不能把旧合流记录和新逐 rank 记录混成一组。
失败的旧样本应保留并退出排名，修复后按案例完整重测所有候选，不只补跑缺失的快样本。

`latest` 的 `--prefer-512`（批量 JSON 的 `prefer_512: true`）还可加入中心宽 8/16 的
编译器 512 位向量偏好候选。每个混合候选保留其精度父链；这只是编译偏好，
并不证明实际使用 ZMM 指令。旧 `current/forward` 若同时指定该选项会明确报错，避免静默忽略。

### 检查不稳定的初筛排名

批量 `screen` 的 `timing_quality` 按案例、精度列出每个有效候选的 min/median/max、
最大/最小时间比及相对 MAD。同一配置的最大时间达到最小时间的两倍，或少于三轮，
会标记该精度的排名为 `needs_review`；这只是诊断阈值，不是新的采用门槛。
单个慢轮可能令 MAD 仍为零，因此同时保留完整跨度。无警告不等于证明性能稳定。

原有 `recommended` 保持兼容的初筛含义；`screening_recommendation_without_timing_warning`
在其所属精度存在计时警告时为 null。诊断不删样本、不改排名、不改变冻结确认矩阵，
也不把 Comm/Other 增长直接归因为计算核或某个系统服务。采用仍需独立确认和精度限制。
独立确认只检验冻结配对，不重新搜索未入围路径；有初筛警告时，即使配对通过，
也不能自动认定全候选排名可靠。
对旧报告也可只读检查，输出必须是新文件：

```bash
python3 tune_mtp_suite.py audit --results screen-1/r64/results.json --output timing-quality.json
```
