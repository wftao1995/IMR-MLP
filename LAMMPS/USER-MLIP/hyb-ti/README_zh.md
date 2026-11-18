# 有限温谐波参考势

[English](README.md) · [LAMMPS 指南](../../README_zh.md)

`pair_style harmonic/reference` 从版本 1 的 `TI_HARMONIC_REFERENCE` 文件计算
`E0 + 1/2 u^T Phi u` 和 `-Phi u`，为热力学积分提供固定简谐参考。目标势需另行拟合与
验证。

## 安装与使用

在仓库根目录用 [CPU 安装脚本](../install.py) 安装：

```sh
python3 LAMMPS/USER-MLIP/install.py /path/to/lammps/src
```

也可以把 `pair_harmonic_reference.cpp` 和 `.h` 复制到干净的 LAMMPS `src` 目录，再重新
配置并编译 LAMMPS；不需要链接 `libimrmlp`。

```text
units metal
# 先创建/读取模拟盒子、原子和质量。
pair_style harmonic/reference TI_FC_LAMMPS_REFERENCE auto
pair_coeff * *
```

要求：周期性边界、固定晶胞、与参考一致的原子 ID `1..N`、匹配的原子类型及正的每类
质量（`atom_style atomic`）。该 style 去除质量加权的整体平移位移，不使用邻居表。
不支持 restart 序列化；读取 restart 后需重新指定 pair style 和参考文件。

与目标 MTP 做热力学积分：

```text
variable lambda equal 0.5
variable one equal 1.0-v_lambda
pair_style hybrid/scaled v_one harmonic/reference TI_FC_LAMMPS_REFERENCE &
                         v_lambda mlip/opt
pair_coeff * * harmonic/reference
pair_coeff * * mlip/opt potential.mtp Al Ni
```

存储参数可选 `auto`（默认）、`replicated` 或 `distributed`。`replicated` 在每个 MPI
rank 保存全部 FC 行；`distributed` 按行分区并汇总力响应。`auto` 在多 rank 且估计的
稠密 FC 块超过每 rank 256 MiB 时选择分布式模式。两种模式都在每个 rank 保存位置和位移
缓冲。启用 OpenMP 时行内核使用 OpenMP；将 `OMP_NUM_THREADS` 设为分配的核数。

单 MPI rank 使用多线程时，不要把该 rank 绑定到单个 CPU，可用 `--bind-to none` 或
启动器的等效映射。稀疏短行可提供的线程并行度有限，应按实际力常数测量 MPI/线程配比，
不能直接套用稠密矩阵结果。

## 参考文件

用本仓库的 `imrmlp ti_fit_fc` 命令生成参考文件。已有力常数且参考结构带有限能量时：

```sh
imrmlp ti_fit_fc --workflow export --input REFERENCE.xyz --input-format extxyz \
  --initial-fc FORCE_CONSTANTS --index index.map \
  --write-validation-ensemble false --output-prefix TI_FC
```

`ti_fit_fc` 的 MD 拟合与自洽系综流程见[命令参考](../../../docs/reference/commands_zh.md)，
方法定义与验收见[简谐参考势与热力学积分](../../../docs/advanced/harmonic-ti_zh.md)。使用
下述版本 1 格式的旧文件仍然兼容。文本格式为：

```text
TI_HARMONIC_REFERENCE 1
units metal
natoms 2
energy0 -1
cell 10 0 0 0 10 0 0 0 10
atoms
1 1 2 2 2
2 1 7 2 2
blocks 3
1 1 2 0 0 0 2 0 0 0 2
1 2 -2 0 0 0 -2 0 0 0 -2
2 2 2 0 0 0 2 0 0 0 2
end
```

晶胞向量和每个 3x3 FC 块按行主序；晶胞向量遵循 LAMMPS 的受限三斜约定。原子行包含
`id type x y z`。块使用从 1 开始的下标 `(i,j)`，满足 `i <= j` 且严格升序；下三角块由
转置重建。只需保存非零块。长度单位为 angstrom、能量为 eV（FC：eV/angstrom²）。参考应
满足声学求和规则，且非平移模式稳定；适配器不拟合也不稳定化 Hessian。

导出文件采用块稀疏格式，只保存和计算非零 3×3 力常数块。可离线截断参考，同时重建声学
和规则，并按需施加正频率稳定化，例如：

```sh
imrmlp ti_fit_fc --workflow export --input REFERENCE.xyz \
    --initial-fc FORCE_CONSTANTS --index index.map \
    --lammps-fc-source initial --lammps-fc-block-threshold 0.01 \
    --lammps-fc-min-frequency-thz 0.5 \
    --write-validation-ensemble false --output-prefix TI_SPARSE
```

距离截断使用 `--lammps-fc-cutoff`。检查 `<prefix>_REPORT.dat` 中的保留比例、Hessian
相对变化、稳定化前后的最低频率及 ASR 误差。即使原始力常数是局域的，全局投影或系综拟合
也可能产生较大的长程块，此时截断 `fitted` 会明显改变参考。若预期使用原始局域模型，应选
`--lammps-fc-source initial`；否则在 TI 生产计算前定量验证拟合后截断的影响。报告的
`lammps_*` 字段和 `# lammps_mode` 表使用实际存入 LAMMPS 参考文件的 Hessian（包括截断和
稳定化），计算解析谐波自由能时必须使用它们。

## 回归测试

对包含该 style 的 LAMMPS 可执行文件运行：

```sh
python3 LAMMPS/USER-MLIP/hyb-ti/tests/run_regression.py /path/to/lmp
python3 LAMMPS/USER-MLIP/hyb-ti/tests/run_regression.py /path/to/lmp --ranks 2
```

测试检查解析双原子弹簧的能量、力与每原子能量、周期性平移、所有存储模式、
`hybrid/scaled` 以及非法 FC 输入。`tests/lammps_runner.cpp` 可与 pair 源码和匹配的上游
LAMMPS 库链接，在不修改上游源码的情况下注册该 style。
