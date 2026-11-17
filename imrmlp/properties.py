"""Composable fixed and relaxed 0 K properties, evaluated and fitted by C++."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from ._imrmlp import _property_problem


class PropertyProblem:
    """Version-1 property specification with owned copies of optional Atoms states.

    All dimensional targets/scales use the declared observation unit. JSON paths
    resolve relative to ``base_directory``. ``from_file`` uses the JSON directory.
    A supplied state is referenced by an entry containing its ``id`` and optional
    ``relax`` controls, without ``file`` or ``geometry``.
    """

    def __init__(self, specification, *, states=None, base_directory="."):
        self.specification = copy.deepcopy(specification)
        self.base_directory = str(Path(base_directory).resolve())
        self.states = {key: value.copy() for key, value in (states or {}).items()}

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        return cls(json.loads(path.read_text()), base_directory=path.parent)

    def to_json(self):
        return json.dumps(self.specification, allow_nan=False)


def evaluate_properties(potential, problem: PropertyProblem):
    """Evaluate every role with fresh relaxations; return the native JSON report."""
    report = _property_problem(
        potential.inner,
        problem.to_json(),
        problem.base_directory,
        {key: value._impl for key, value in problem.states.items()},
        False,
        "",
    )
    return None if report is None else json.loads(report)


def _scipy_reduced(objective_h, objective_b, objective_c, constraints, iterations, tolerance):
    """Solve one reduced convex problem; native code certifies every candidate."""
    import numpy as np

    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError("The scipy property backend requires scipy") from exc

    def value(h, b, c, x):
        return float(x @ h @ x + 2 * b @ x + c)

    def objective(x):
        return value(objective_h, objective_b, objective_c, x)

    def gradient(x):
        return 2 * (objective_h @ x + objective_b)

    def margins(x):
        return np.array([-value(h, b, c, x) for h, b, c in constraints])

    def margin_jacobian(x):
        return np.array([-2 * (h @ x + b) for h, b, _ in constraints])

    x0 = np.zeros(len(objective_b))
    best = None
    best_value = float("inf")

    def record(x):
        nonlocal best, best_value
        if np.isfinite(x).all() and (not constraints or np.min(margins(x)) >= -tolerance):
            score = objective(x)
            if np.isfinite(score) and score < best_value:
                best, best_value = x.copy(), score

    record(x0)
    scipy_constraints = (
        [{"type": "ineq", "fun": margins, "jac": margin_jacobian}] if constraints else []
    )
    result = minimize(
        objective,
        x0,
        jac=gradient,
        constraints=scipy_constraints,
        method="SLSQP",
        callback=record,
        options={"maxiter": iterations, "ftol": min(1e-9, tolerance * 0.1)},
    )
    record(result.x)
    return {"best": best, "terminal": result.x, "iterations": int(result.nit)}


def fit_properties(potential, problem: PropertyProblem, *, output=None, backend="native"):
    """Fit in place and independently reload/verify before publishing a new .gpm.

    Failures restore the input coefficients. A feasible budget-limited result is
    reported separately from convergence. Existing output paths are never replaced.
    Even in-memory fits perform an isolated serialization/reload verification.
    ``backend="scipy"`` uses SciPy for reduced subspace solves, with native
    assembly, feasibility checks and independent model verification.
    """
    if backend not in {"native", "scipy"}:
        raise ValueError("backend must be 'native' or 'scipy'")
    specification = copy.deepcopy(problem.specification)
    optimizer = None
    if backend == "scipy":
        options = specification.setdefault("options", {})
        if options.get("solver", "auto") not in {"auto", "subspace", "subspace_cached"}:
            raise ValueError(
                "scipy backend requires solver='subspace', 'subspace_cached' or 'auto'"
            )
        if options.get("solver", "auto") == "auto":
            options["solver"] = "subspace"
        optimizer = _scipy_reduced
    report = _property_problem(
        potential.inner,
        json.dumps(specification, allow_nan=False),
        problem.base_directory,
        {key: value._impl for key, value in problem.states.items()},
        True,
        "" if output is None else str(output),
        optimizer,
    )
    return None if report is None else json.loads(report)


def quantity(state, name, *, atom=None, component=0):
    """Build a primitive; tensor components use row-major full 3x3 ordering."""
    result = {"state": state, "quantity": name, "component": component}
    if atom is not None:
        result["atom"] = atom
    return result


def linear_combination(*terms):
    """Build a sum from ``(coefficient, expression)`` pairs."""
    return {"sum": [{"coefficient": c, "value": e} for c, e in terms]}


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator}


def force_difference_states(atoms, direction, *, prefix="hvp", step=1e-4):
    """Create fixed ±displacement states and H*v component expressions.

    ``direction`` is dimensionless with shape (N,3). ``step`` bounds the maximum
    per-atom displacement in Angstrom. Targets use eV/Angstrom^2; choosing a unit
    direction produces a force-constant column. These states are fixed, not relaxed.
    """
    import numpy as np

    v = np.asarray(direction, dtype=float)
    if v.shape != (len(atoms), 3) or not np.isfinite(v).all():
        raise ValueError("direction must be a finite (N,3) array")
    largest = np.linalg.norm(v, axis=1).max()
    if not np.isfinite(step) or step <= 0 or largest == 0:
        raise ValueError("step and direction norm must be positive")
    epsilon = step / largest
    plus, minus = atoms.copy(), atoms.copy()
    plus.to_cartesian()
    minus.to_cartesian()
    plus.positions += epsilon * v
    minus.positions -= epsilon * v
    ids = [f"{prefix}_plus", f"{prefix}_minus"]
    # Division by a dimensional displacement turns a force difference into H*v.
    components = [
        ratio(
            linear_combination(
                (-1, quantity(ids[0], "force", atom=i, component=k)),
                (1, quantity(ids[1], "force", atom=i, component=k)),
            ),
            {"constant": 2 * epsilon, "unit": "Angstrom"},
        )
        for i in range(len(atoms))
        for k in range(3)
    ]
    return dict(zip(ids, [plus, minus])), components
