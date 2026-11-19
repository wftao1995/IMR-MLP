# 物理性质训练

[English](property-training.md)

`trainmtp` 和 `trainnlpot` 可以在能量、力、virial 等训练损失之外加入物理性质目标。通过 `fit:properties` 指定 JSON 文件，`fit:property_weight` 设置整体权重。当前性质训练使用 CPU；观测可使用固定结构的能量、力、应力或几何量及其组合，也可引用弛豫后的结构。`fit_properties` 和 `eval_properties` 提供独立的性质拟合与评估入口。

例如，下列文件将两个已有结构的能量差作为一个训练目标；结构文件路径相对 JSON 文件解析：

```json
{
  "schema_version": 1,
  "states": [
    {"id": "a", "file": "a.cfg", "format": "mlpcfg"},
    {"id": "b", "file": "b.cfg", "format": "mlpcfg"}
  ],
  "observations": [{
    "id": "energy_difference", "unit": "eV", "scale": 0.01,
    "target": [0.15],
    "components": [{"sum": [
      {"coefficient": 1, "value": {"state": "b", "quantity": "energy"}},
      {"coefficient": -1, "value": {"state": "a", "quantity": "energy"}}
    ]}]
  }]
}
```

在训练配置中设置 `fit:properties properties.json`、`fit:property_weight 1`，并为模型输出指定 `.gpm` 路径。常规训练接收软目标；需要硬上限或保护条件时使用独立的 `fit_properties`。性质项可参与条件线性精修；精修的选定参数必须与该性质目标满足仿射条件。

原子松弛（`"relax": {"mode": "atoms"}`）省略 `movable` 时，所有笛卡尔分量均可移动；
`"movable": []` 则固定所有分量。若指定线性约束，初始结构仍须满足约束。
应力标签和预测都要求正的晶胞体积。`fit_properties` 仍会报告权重为零的拟合项，并执行为它设置的显式约束。
使用 `--do-lbfgs` 时，两种训练器均支持 `fit:scaled_step_max`，用于限制优化器坐标中的步长。
默认值 `0` 表示不设置用户上限；若恢复重试也限制步长，取两者中较小的正值。

Python 可以用 `PropertyProblem(specification, states={...})` 提供内存中的结构，再调用 `NonlinearTrainer.train(potential, training_set, properties=problem, optimizer="bfgs")`。优化器还支持 `lbfgs`、`cg`、`sgd` 和 `varpro`。`evaluate_properties(potential, problem)` 独立计算性质。`NonlinearTrainResult.properties` 包含训练后的性质报告。
