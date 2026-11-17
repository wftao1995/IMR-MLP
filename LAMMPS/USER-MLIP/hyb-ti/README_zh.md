# 有限温谐波参考势

[English](README.md) · [LAMMPS 指南](../../README_zh.md)

先准备已拟合模型和通过验证的谐波参考。以下命令均为模板，结构、力常数和模型
需自行提供，每次运行使用独立目录。混合势示例保留仍受支持的旧数字映射；
元素名映射见 LAMMPS 指南。

当前接口为 `pair_style harmonic/reference`，读取以下命令写出的单个带版本文件：

```sh
gpmain ti_fit_fc ... --output-prefix TI_FC
```

通过 `hybrid/scaled` 与目标势组合：

```lammps
variable lambda equal 0.5
variable one equal 1.0-v_lambda
pair_style hybrid/scaled v_one \
    harmonic/reference TI_FC_LAMMPS_REFERENCE \
    v_lambda mlip/opt potential.mtp 0 1
pair_coeff * * harmonic/reference
pair_coeff * * mlip/opt
```

该 pair style 要求 `units metal`、周期性固定晶胞、与导出参考对应的 1..N 原子 ID、
匹配的原子类型及正质量。它计算 E0 + 1/2 u^T Phi u 和 -Phi u，去除整体平移自由度，
不使用邻居表。力常数拟合与自洽系综优化仍由离线 `gpmain` 命令执行。

参考文件名后可指定存储模式：

```lammps
pair_style harmonic/reference TI_FC_LAMMPS_REFERENCE replicated
pair_style harmonic/reference TI_FC_LAMMPS_REFERENCE distributed
```

`replicated` 在每个 MPI rank 保存全部力常数行，每次力计算进行一次 3N 位移的
all-reduction，通常适合中小体系。`distributed` 在每个 rank 保存连续的行分区，
将每个 rank 的 O(N²) 力常数内存约降至原来的 MPI 进程数分之一，并额外通过一次
3N `MPI_Allgatherv` 组装力。默认 `auto` 在复制存储的力常数块超过每 rank 256 MiB
时选择分布式模式。两种模式都复制参考位置、原子元数据和 O(N) 通信缓冲。
版本 1 参考文件的力常数块必须严格按 `(i,j)` 递增排列，因此分布式分区可以流式读取，
并用常量临时内存检查重复。

导出文件采用块稀疏格式，只保存和计算非零 3×3 力常数块。可离线截断参考，同时
重建声学和规则，并按需施加正频率稳定化，例如：

```sh
gpmain ti_fit_fc --workflow export --input REFERENCE.xyz \
    --initial-fc FORCE_CONSTANTS --index index.map \
    --lammps-fc-source initial --lammps-fc-block-threshold 0.01 \
    --lammps-fc-min-frequency-thz 0.5 \
    --write-validation-ensemble false --output-prefix TI_SPARSE
```

距离截断使用 `--lammps-fc-cutoff`。检查 `<prefix>_REPORT.dat` 中的保留比例、
Hessian 相对变化、稳定化前后的最低频率及 ASR 误差。即使原始力常数是局域的，
全局投影或系综拟合也可能产生较大的长程块，此时截断 `fitted` 会明显改变参考。
若预期使用原始局域模型，应选 `--lammps-fc-source initial`；否则在 TI 生产计算前
定量验证拟合后截断的影响。报告的 `lammps_*` 字段和 `# lammps_mode` 表使用实际
存入 LAMMPS 参考文件的 Hessian（包括截断和稳定化），计算解析谐波自由能时必须使用它们。

LAMMPS 启用 OpenMP 时，行计算内核也支持 OpenMP。设置 `OMP_NUM_THREADS`，
混合 MPI+OpenMP 运行时为每个 rank 分配相应核数。例如 Open MPI：

```sh
mpirun -np 2 --map-by slot:PE=2 --bind-to core \
    env OMP_NUM_THREADS=2 OMP_PROC_BIND=close OMP_PLACES=cores lmp_mpi -in in.ti
```

单 MPI rank 使用多线程时，不要把该 rank 绑定到一个 CPU；可用 `--bind-to none`
或启动器等效映射。稀疏短行能提供的线程并行度较少，应基于实际力常数测量 MPI/线程
配比，不能直接套用稠密矩阵结果。

实现：`pair_harmonic_reference.cpp`；参考构建与 TI 流程见
[有限温示例](../../../examples/ti-free-energy-inse/README_zh.md)。
