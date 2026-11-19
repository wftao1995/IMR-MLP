# 独立 GPU 推理精度

[English](PRECISION.md)

`pair_style mlip/gpudirect device cuda|hip precision MODE` 在初始化时选模式，默认 `fp64`，所有模式位于同一程序。CPU、OpenMP、LAMMPS 坐标/积分/通信及公开输出使用 FP64；`mlip/native` 仍仅 FP64。模型文件和主参数不变。Restart 保存含 precision 的 pair 参数，重载重建设备参数副本并使工作区失效。

| 模式 | 短程几何/cutoff | 局部运算 | 矩 / 伴随 | 累加 |
|---|---|---|---|---|
| `fp64` | FP64 | FP64 | FP64 / FP64 | FP64 |
| `mixed` | FP64 | FP64 | FP32 / FP64 | FP64 |
| `mixed-aggressive` | FP64 | FP64 | FP32 / FP32 | FP64 |
| `mixed-compute` | FP64 | FP32 | FP32 / FP32 | FP64 |
| `fp32` | FP32 | FP32 | FP32 / FP32 | FP32 |

两个新模式仍需逐模型/后端验收。`mixed-compute` 将单项乘法/非线性操作舍入为 float，再以 double 归约。`mixed` 在适用处保留经典 MTP 内核，对 dense head/家族使用 double 运算与 float 矩；`mixed-aggressive` 保留经典 MTP 限制。未支持组合明确报错。

类型化推理覆盖七种径向表示、configurable 组合、有序元素对、LI/Q2/FS/N1/N2、旧 NN 归一化/激活、HMTP、求和、ZBL 和 `w*dE + E*dw` 权重响应。主系数保持 double，新运算模式创建 float 副本，不启用全局 fast-math。训练、loss adjoint 和 Hessian 不属于降精度契约。

LES/SOG 按所选短程精度构造 charge/latent；结构因子、静电及响应修正仍 FP64，在描述符反向边界转换 seed。FP32 短程输出和总和先在 float 累加，再转换并合并 FP64 长程结果；长程保留独立 FP64 坐标/位移。边界/转换缓冲可能仍为 double，计入分配账本；模式名不代表每项分配的类型。

FP32 短程向量先转换**绝对坐标再相减**，不是将 double 位移强转。显式位移 API 则转换调用方传入的位移，邻居候选覆盖由调用方负责。LAMMPS 根据坐标包络、float 转换、减法、范数及 cutoff 舍入保守扩展搜索半径，在 pair 初始化重算并于 Verlet 积分后检查。坐标/盒子需要更大界限时，先扩展 cutoff、通信及 bin/stencil，强制重建邻表再求力。自动扩展仅支持直接 pair 的 `nsq`/`bin` 邻表；其他组合需要扩展时明确失败。FP32 动力学要求 Verlet；超出验证包络、非有限参数/输出或 FP32 中坍缩为零距离均在求力前报错。

矩视图带元素类型和精度标识，拒绝跨精度复用。分块/预算调整使视图失效时重算 owned moments。预算包含参数副本、类型化工作区、转换缓冲、两套几何和长程存储。初始化及首次求值打印策略/内存分项；这是跟踪分配，不是含 driver 的峰值显存。

`deterministic yes` 支持单独短程 head；降精度复合/长程拒绝此选项。复现范围限固定硬件、rank 数和选项。普通 MPI 允许归约次序差异；长轨迹比较漂移而非逐点坐标。`tests/precision_determinism.py` 在每个 rank 数用两个独立进程，对支持 head 的有限全局/site E/F/virial 做精确比较。

经典线性 MTP 可额外试用 `MTP_GPU_AOT_MIXED=ON` 与匹配的生成头文件。
该开关默认关闭，只扩展 `mixed`，不改变其它精度模式。图保持 FP32 矩、FP64 乘法/
归约和伴随；基本矩保持既有 FP32 邻居部分和、FP64 最终归约。FP32 基本矩输入临时
复用 FP64 伴随缓冲。模型拓扑或调用条件不匹配时回退，完整矩视图、确定性归约、
训练及仅能量调用继续原有路径。使用
[`mtp_gpu.py tune --precision mixed`](experiments/GPU_TUNER_zh.md) 扫描策略，
候选需同时通过独立 FP64 精度及默认数组显存零增长门槛，不能仅与旧 `mixed` 比较。

## 可复现验收

用 `python3 package.py --output /path/to/new-package` 导出，在 standalone 目录选择 `MTP_BACKEND=CUDA/HIP`、`MTP_BUILD_GPU_TESTS=ON` 及 Catch2 3 构建，获得设备分配后运行 CTest。缺少必需设备视为失败，不跳过。标准 `lmp` 从 `standalone/lammps` 构建，或将插件加载到匹配的干净 LAMMPS。H100 CUDA 架构为 90，HIP 按分配的 DCU 选择。

`tests/precision_acceptance.py --help` 说明冻结语料 runner。必须显式提供标准/插件 LAMMPS、静态/径向/稳定模型目录和 MPI launcher/rank wrapper。保留哈希、命令、原日志、退出码及独立模型/模式/rank 结果，不提交作业或使用分配外设备。冻结 CPU/native oracle 和同后端 FP64 都需保留，缺失套件不能算通过。径向套件先运行同后端 FP64，再同时对照它和冻结 CPU。`--jobs` 可在既有分配内并行独立正确性套件，须预留所有 MPI 资源，默认 1，不用于正式性能。全部选定套件及末尾哈希检查完成才写 `completion.json`，其中列出失败；文件存在不代表模型认证。

`mixed` 采用第 3 版静态精度门槛。力的 RMS 误差不超过 `1e-4 eV/Å + 1e-4 × 参考力的 RMS`，
单分量误差不超过 1e-3 eV/Å。整体 pair 压力的 RMS 误差不超过 `1 bar + 1e-4 × 参考压力的 RMS`。
逐原子 virial 用 `V/N` 转换到等效压力，各分量门槛为 `1 bar + 1e-4 × 参考分量的绝对值`；
独立求和检查使用 `V` 和候选的整体 pair 压力。每原子能量误差不超过 1e-5 eV。报告仍保留相对 L2 诊断。

`mixed-compute` 的力和应力沿用相对 L2 门槛 1e-4，以及与 `mixed` 相同的能量和最大力误差门槛。
相对 L2 的分量下限为 1e-12 eV/Å 和 1e-10 bar。`mixed-aggressive` 的应力门槛为 5e-4。
FP32 使用 `mixed-compute` 门槛的十倍。latent 容差为 `1e-6 + 1e-4 × abs(reference)`，FP32 十倍。

降精度有限差分扫描更大步长并保留整个舍入平台。稳定模型 NVE 以 0.001/0.0005 ps 跑 10 ps；两个新模式均须满足 `D <= min(1e-4,max(2*D_fp64,1e-5))` eV/atom。跨 rank restart 用同一漂移门禁，不要求长时轨迹逐点相同。非有限、丢原子或危险邻表重建均不接受。`tests/precision_bulk_dynamics.py` 对给定真实模型和周期 bulk 数据补充同样的双时间步检查，显式指定映射、质量、温度、复制，冻结输入并独立保留失败；它补充人工稳定语料。

生产候选还要求至少五组交替预热 FP64/候选配对、pair 加速≥15% 或测得峰值显存降低≥25%，以及全部数值/动力学通过。FP32 即使通过仍属实验性。逐模型报告哈希及支持状态，历史经典 MTP 结果不认证新家族。

## 性能与证据工具

`benchmarks/precision_benchmark.py` 读取显式 dataset/point manifest，冻结程序、模型、结构、脚本，检查 CPU/同后端 FP64，独立 pilot 后至少五组交替预热配对。保留 Pair/Neigh/Comm/Modify/Other、整 Loop、分配日志及实际进程显存采样。采样最大值是下界，不能单独认证 25% 峰值降低；小于一秒的窗口标为无效。数值失败即使性能完成也保留。均衡选点设计须明确，不能冒充全笛卡尔积扫描。默认固定坐标、不积分；实际 MD 可配置 `"dynamics": {"masses": [26.9815385, 58.6934], "timestep": 0.001, "temperature": 300, "seed": 20261026}`，启用 NVE、检查有限末态和零危险重建，并记录边界。配对 MD 使用相同预热/测量步数，保证模拟时长相同。静态精度仍在初始构型检查；独立 10 ps 漂移验收不可省略。

`benchmarks/precision_profile.py` 在正式计时外用 Nsight Systems/hipprof 重放冻结 pilot；`--include-fp64` 加匹配 FP64，比较阶段/分配。CUDA 还记录类型化内核反汇编与 FP32/FP64 指令数，内核名本身不能证明指令精度。融合阶段按实际内核边界报告，例如径向/基本矩和传播/head/反传。

`benchmarks/precision_trace.py` 审计 profiler 数据库的分配/释放，可提取每个 HIP code object 统计指令。检查生命周期一致性；峰值只含显式设备分配，不含 driver/context，须与进程显存采样区分。

`benchmarks/precision_mpi.py` 在显式 rank 数下通过阻塞 Allreduce 诊断拦截器重放冻结 pilot，单列每 rank 调用数、payload 和耗时，不混入正式计时。其他 MPI 调用不被拦截，须同时保留 LAMMPS Comm 口径。

`tests/precision_report.py` 合并已有静态、几何、NVE 和配对性能证据；缺失项保留未验证，不凭平均结果自动认证模型。
