# Training with physical properties

[中文](property-training_zh.md)

`trainmtp` and `trainnlpot` can add physical-property objectives to their energy, force and virial losses. Set `fit:properties` to a JSON specification and `fit:property_weight` to the overall weight. Property training currently runs on CPU. The separate `fit_properties` and `eval_properties` commands fit or evaluate properties independently.

A specification can, for example, fit the difference in energy between two structures. Paths are relative to the JSON file:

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

Use a `.gpm` model output. Regular training accepts soft objectives; use `fit_properties` for hard bounds and guards. Conditional linear refinement can include a property objective when it is affine in the selected parameters.

For an atomic relaxation (`"relax": {"mode": "atoms"}`), omitting `movable` lets
all Cartesian components move. Setting `"movable": []` fixes them all. Any
explicit linear constraint must still be satisfied by the initial geometry.
Stress targets and predictions require a positive cell volume. In `fit_properties`,
a zero-weight fit observation is still reported and any explicit bounds still apply.
For `--do-lbfgs`, `fit:scaled_step_max` caps the step in optimizer coordinates
for both trainers. It defaults to `0` (no user cap). If recovery also sets a
step cap, the tighter limit applies.

In Python, pass `PropertyProblem(specification, states={...})` as `properties` to `NonlinearTrainer.train`. The `optimizer` argument accepts `bfgs`, `lbfgs`, `cg`, `sgd` or `varpro`. Use `evaluate_properties(potential, problem)` for independent evaluation; the training result includes a `properties` report.
