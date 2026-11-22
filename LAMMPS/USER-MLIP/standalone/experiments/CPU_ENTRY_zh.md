# MTP / MTP-M CPU 统一入口

`mtp_cpu.py` 将模型识别、独立插件构建、筛选、复测和审计接在同一个入口下。
支持单个短程经典 MTP 与 MTP-M 的 `.mtp`、`.gpm`；直接运行原势文件，不转换、
截取或重新保存模型。文件类型按内容识别。模型解析由部署端 C++ reader 完成，
Python 不另写 GPM 解码器。

新任务的 RSS 增长门槛默认 **10%**，使用 `--max-rss-growth 0.10` 或 spec 中的
`"max_rss_growth": 0.10` 覆盖。此值写入构建矩阵、筛选及独立确认报告。
旧报告若没有该字段，继续使用当时的 5% 门槛；审计不会重新解释历史结论。
增长量是候选相对同精度最快实测基线的逐 rank 峰值 RSS 中位数变化，
不是仅计算内核工作区大小。

## 模型与精度边界

| 模型 | 原文件 | 默认候选 | 优化图 |
| --- | --- | --- | --- |
| 经典线性 MTP | `.mtp` / `.gpm` | FP64、混合矩图 | 原有裁剪与压缩路径 |
| MTP-M LI | `.mtp` / `.gpm` | FP64、混合矩图 | 两种格式均使用线性优化路径 |
| MTP-M Q2 / FS / N1 / N2 | `.mtp` / `.gpm` | 通用 FP64、批处理 FP64 | 保留完整图，核验头类型 |

前向优化要求所有元素对使用普通 8 项 Chebyshev 径向基，且不启用 scalar-gather。
不满足时报告原因，只测通用 FP64。非线性默认搜索不包含混合精度，显式研究配置见下文；
工具核验实际前向与伴随精度，避免将 FP64 回退当成混合加速。经典模型的原混合路径仍只改变矩图。
非线性候选以 C8/F4/N8、径向 Horner、lane 累加、反向计划 1/块 16、角向模式 0
作为现有优化基线，并保留通用 FP64 对照。它们不启用线性末端裁剪。
其它批宽与角向组合只是待测候选。

显式 `variants` 现在可以研究以下三个默认关闭的开关：

- `terminal_projection: true`：将安全终端矩的计算推迟到描述符投影，保持投影求和顺序。
  仅融合单个完整赋值组、无后续使用者且输入不再修改的输出；其它规则保留旧路径。
  首版保留数组容量与 FP64 伴随，减少的是终端值写入/重读，没有压缩整个矩图。
- `forward_graph_fp32: true`：设 `precision: "fp32"`，前向矩值/运算使用 FP32，
  描述符投影、非线性头、反向伴随和邻居计算仍为 FP64。需要完整运行时 SIMD 图和反向计划；
  与原来的全 FP32 矩图是不同路径，不同时开启。
- `forward_graph_promote: true`：在上述前向 FP32 基础上，反向开始前一次性生成 FP64
  矩值副本；否则在反向读取时转换。前者多占一份缓冲区，是否划算由整步与 RSS 实测决定。

非线性默认搜索仍为 FP64。研究混合候选需显式设置 `precisions: ["fp64", "fp32"]`，
并给候选提供 `study_limits`（力、每原子能量、压力三个字段，名称同 `mixed-limits`）。
该限值仅作实验筛选，不构成用户的生产精度授权。首次混合路径可设置
`comparison_precision: "fp64"`，明确对照既有 FP64；组合变体还可以用 `parent` 约束
相对单独混合路径的 1.1 倍误差包络。两次复测必须保持这些配置和限值相同。
混合生产导出仍须另外提供 `--mixed-limits`。

复合模型及长程 GPM 不在本入口的候选范围内，明确拒绝，不抽取其中短程项。
独立 LAMMPS 家族接口对这些模型的支持不受影响。
压缩 GPM 使用 `--zstd`，需要编译器可找到 libzstd；该选项同时用于检查器和所有插件。

## 单模型用法

在目标机器的计算资源分配内运行。下例从仓库根目录执行；替换模型、数据与
LAMMPS 路径。`--mapping` 按 LAMMPS 原子类型顺序填写模型元素索引或元素名。
模型没有明确、唯一的元素名时使用索引。每 rank 一线程，默认按物理核绑定。

```bash
# 只检查模型；首次自动编译小型 reader，无需 LAMMPS。
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py inspect \
  --model /path/model.gpm --output /scratch/inspect-model

# 构建并实测；输出目录必须是新目录。
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py tune \
  --model /path/model.gpm --data /path/atoms.data --mapping Nb O Cl \
  --lmp /path/lmp --lammps-src /path/matching-lammps-source \
  --output /scratch/tune-model --ranks 48 96 \
  --build-cache /scratch/mtp-build-cache --build-jobs 8 \
  --steps 1000 --warmup 200 --repeats 3 --max-rss-growth 0.10
```

`--precision auto` 为默认值：线性测 FP64 和混合，非线性仅测 FP64。
`--precision fp64` 限制为 FP64；`--precision both` 要求模型支持两者。
通过 `--widths`、`--neighbor-widths`、`--forward-widths`、`--angular-modes` 缩放搜索。
独立构建缓存按源码、生成头、编译器、架构、ABI 与开关识别；复用缓存仍逐次核验
运行时标记，跨节点分配的性能样本不复用。基本矩索引相同、编译开关相同的模型共享
生成头与插件缓存；势系数、文件格式和头类型仍分别检查，原势文件哈希分别保留。
同一次构建默认也使用输出目录下的缓存，`--build-cache` 可跨构建复用。
模型检查器可执行文件同样缓存，检查结果本身不缓存，原文件每次重新读取并核验哈希。
并行构建优先启动不同的基本矩结构，避免重复模型在同一缓存锁上占满构建 worker。
`--variant-jobs N`（默认 1）控制每个模型同时编译的插件变体数。
每个变体最多使用 `--build-jobs` 个编译任务，峰值并发为三个参数
`--model-jobs × --variant-jobs × --build-jobs` 的乘积。

`tune` 默认分别生成 `screen-md` 与 `screen-force`：

- `md`：NVE 积分，thermo 每 20 步；包含能量、压力请求、积分及通信。
- `force`：固定坐标，无积分，不请求能量或 virial。另跑短诊断检查所有 rank 的
  `eflag=0/vflag=0`，诊断不参与计时。
- `standard`：原工具的标准 NVE 模板，thermo 间隔 1000000。
- `energy`：每步计算能量、不逐步输出；`rebuild`：固定每十步重建邻居表。

可用 `--modes md` 仅测 MD。两类任务各自排名，纯力结果不能替代 MD 整步收益。
每个候选另做能量/力/压力与不请求能量的力数值对照。FP64 限值沿用
`1e-8 eV/Å`、`1e-10 eV/atom`、`1e-8 GPa`。
混合精度须通过旧混合父路径的 1.1 倍误差包络；若要进入生产推荐，另提供
`--mixed-limits limits.json`，字段为：

```json
{"force_max_eV_A": 0.0001, "energy_per_atom_eV": 0.00001, "pressure_max_GPa": 0.0001}
```

以上数值仅展示格式，实际限值由使用者确定。

## 多模型、多机器与复测

多模型沿用 [CPU_TUNER_zh.md](CPU_TUNER_zh.md) 的 suite JSON，模型可混合两种格式及
不同头；省略 `precisions` 时逐模型自动决定。元素映射可使用索引或名字。
各机器分别构建，以本机 LAMMPS/MPI ABI 和指令集为准，不拷贝 `-march=native` 插件
到不同 CPU。支持 h2、t6s、ptliu、ptliu2、ThinkPad 原有执行方式；入口本身不申请队列。

```bash
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py build \
  --spec /path/suite.json --output /scratch/suite-build --max-rss-growth 0.10
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py screen \
  --matrix /scratch/suite-build/build/matrix.json --output /scratch/screen \
  --ranks 96 --mode md
```

`screen` 输出逐样本时间、误差、逐 rank 峰值 RSS、实际内核标记、工作量与 Pair/Comm
统计；输入和软件身份保存在 JSON。未完成、回退、标记冲突和数值失败不能进入排名。
筛选中的推荐只是当前样本最快合格项；新优化仍需确认门槛。
`confirmation-r96.json` 冻结初筛达到整步降低 3%、RSS 门槛的候选与同精度最快基线，
保留必要的混合父路径。空清单表示没有新候选入围，不应提交空复测。

在两次独立节点分配中分别运行：

```bash
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py confirm \
  --matrix /scratch/screen/confirmation-r96.json \
  --output /scratch/confirm-A --ranks 96 --mode md
# 第二次分配同样执行，输出改为 confirm-B。
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py verify \
  /scratch/confirm-A/results.json /scratch/confirm-B/results.json \
  --output /scratch/verified.json
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py audit \
  --results /scratch/confirm-A/results.json --output /scratch/timing-audit.json
```

`confirm` 默认 200 步预热、2000 步计时、五轮交错。无调度器机器需显式传不同的
`--session-id` 并自行保证实验独立；该标签不会使并行或重复使用的测量变独立。
两次各需中位整步耗时降低至少 3%、至少四轮更快、RSS 增长不超过冻结门槛。
复测间的 RSS 策略、模型、软件、精度、头类型、完整图策略及并行设置必须一致。
`verify` 成功退出表示证据完整，是否采用看 `accepted`，不保证有候选通过。


## 减少调参开销

`--portfolio compact` 仅缩减筛选范围，不放宽精度、RSS 或正式复测门槛。
保留当前径向/累加组合的 F4、F8；最高角向次数小于 4 时默认只试角向模式 0。
保留混合路径所需的父配置。显式给出的批宽、角向选项和 `variants` 优先。
这是有限候选集，不能保证覆盖被省略的路径；需要全面消融时继续使用默认 `full`。

非线性头的 `full` 默认计时通用执行器，`compact` 默认省略其慢速 MD 计时。
spec 中 `"include_generic": true/false` 可显式控制。无论是否计时通用执行器，
每个模型都仍使用通用 FP64 做能量、力、压力以及实际仅力步的数值参考。
参考插件、映射、并行设置和环境完全相同时，复用通用候选与参考的同一次数值快照。
`confirm --fresh-snapshots` 可关闭此项，用于工具开销消融。

`screen`、`tune`、`confirm` 支持 `--scratch-root /tmp`，**仅用于单节点**、所有 rank
可访问的节点本地目录。逐 rank RSS 与日志在本地收集，每次运行后压成一个
`rank-records.tar.gz`；失败记录也保留。压缩或发布失败时不删除本地暂存目录。
不指定该选项时保持原共享目录行为。日志处理发生在 LAMMPS Loop 计时之外，
只能将它的收益记为调参端到端耗时降低。

`confirm --resume` 可继续已有输出目录。工具对分配编号、CPU 绑定、模型/结构、
插件、LAMMPS、脚本和运行选项核验身份，并锁住输出目录；只有完全相同的一次
分配才能复用带完整校验和的已完成记录。未完成尝试移入 `.incomplete-N` 留档。
新分配必须用新目录重新测量。没有调度器时需要原先设置的 `--session-id`。
`screen`/`tune` 的多任务编排层目前不自动恢复，可以用日志记录的 runner 命令继续单项。

## 导出与使用已验证配置

```bash
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py export \
  --reports /scratch/confirm-A/results.json /scratch/confirm-B/results.json \
  --case model-case --output /scratch/deploy-model
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py check \
  --bundle /scratch/deploy-model --lmp /path/validated-lmp --write-input
```

导出首先执行独立复测验证。在同精度现有基线和两次均通过采用门槛的候选中选择；
每次分配内归一化计时后再合并，避免慢节点支配选择。也可用 `--config` 指定
已合格的配置。未通过独立门槛的实验项拒绝导出，混合配置另需显式 `--mixed-limits`。
既有基线导出标记为 `validated_existing_baseline`，不会声称本轮新增收益。

输出包含原模型字节、插件、`manifest.json`、精简验证证据和 `pair_style.in`。
在 `read_data` 之后 `include /absolute/path/pair_style.in`；原子类型顺序必须与证据中的
映射一致。移动目录后重新执行 `check --write-input` 修正绝对路径。
`check` 核验内容哈希、LAMMPS 二进制和 CPU 型号/架构；它不执行动力学，
也不能替代相同 MPI/动态库环境要求。生产性能结论只覆盖报告中的模型、结构、
任务和并行设置。导出文件不是跨 CPU 通用二进制。

## 非线性阶段剖析

spec 的诊断 variant 设 `"profile_stages": true`，使用 `confirm --mode profile`
单独运行；带诊断标记的插件不能混入性能排名或导出证据。
设置 `MTP_OPT_LAB_PROFILE_DETAIL=1` 可细分邻居前向，并用 `--profile-ranks`
记录多个 rank。解析指定累计调用窗口：

```bash
python3 LAMMPS/USER-MLIP/standalone/experiments/mtp_cpu.py profile-report \
  --log /scratch/profile/.../output.log --start 200 --stop 1200 \
  --output /scratch/profile-stages.json
```

`MTP_STAGE.graph_forward_ns` 包含投影、非线性头和伴随量种子。
新增 `MTP_HEAD` 分别计数，报告将三项从包含它们的图前向中扣除，避免重复计数。
阶段比例只针对被采样计算区间，不能代替整步、Pair 或 MPI 时间比例。

## 筛选 FP64 反向计划

`mtp_cpu.py inspect --model model.gpm --portfolio fp64-reverse --output inspect-fp64`
会检查定长规则块的覆盖率。`mtp_cpu.py tune` 使用同一 `--portfolio` 和
`--precision fp64` 时，配对比较现有反向计划 1 与定长块计划 3。
筛选结果可通过 `confirm` 和 `verify` 独立复测。

CMake 的反向计划 4、5、6 分别测试共享输入、延迟伴随写回和两者组合，
要求紧凑 FP64 力图。`mtp_cpu.py reverse-access` 可分析反向访存与复用情况。
