"""Fold-specific monotone calibration for the additive comparator."""
import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import csr_matrix, eye, hstack, vstack


def apply_scale(scores, center, factor, maximum=24.):
    return np.clip(scores + .1 * (factor - 1.) * (scores - center), 0., maximum)


def agreement(score, y):
    numerator = 2. * np.mean((y - y.mean()) * score)
    denominator = np.square(score - y.mean()).mean() + y.var()
    return numerator / denominator, denominator


def design(knots, scores):
    return np.stack([np.interp(scores, knots, e) for e in np.eye(len(knots))], axis=1)


def calibration_polytope(knots, base, y, budget_groups):
    n, size = len(y), len(knots)
    x = design(knots, base)
    monotone = -np.diff(np.eye(size), axis=0)
    error = y - base
    weights = np.stack(budget_groups)
    budget = weights @ np.abs(error)
    constraints = vstack((hstack((x, -eye(n))), hstack((-x, -eye(n))),
                          hstack((csr_matrix((len(weights), size)), weights)),
                          hstack((monotone, csr_matrix((size - 1, n))))), format="csr")
    upper = np.r_[error, -error, budget, np.diff(knots)]
    maximum = knots[-1]
    bounds = [(max(-1., -k), min(1., maximum - k)) for k in knots] + [(0., None)] * n
    return x, constraints, upper, bounds, weights, budget


def solve_map(knots, base, y, budget_groups, *, high_threshold=10.):
    n, size = len(y), len(knots)
    x, constraints, upper, bounds, weights, budget = calibration_polytope(knots, base, y, budget_groups)
    theta = np.zeros(size)
    diagnostics = {}
    for step in range(150):
        prediction = base + x @ theta
        ccc, denominator = agreement(prediction, y)
        gradient = 2. * (x.T @ ((y - y.mean()) - ccc * (prediction - y.mean()))) / (n * denominator)
        lp = linprog(np.r_[-gradient, np.zeros(n)], A_ub=constraints, b_ub=upper, bounds=bounds, method="highs")
        if not lp.success:
            raise RuntimeError(lp.message)
        direction = lp.x[:size] - theta
        gap = float(gradient @ direction)
        if gap < 1e-7:
            break
        change = x @ direction

        def objective(gamma):
            return -agreement(prediction + gamma * change, y)[0]

        search = minimize_scalar(objective, bounds=(0., 1.), method="bounded", options={"xatol": 1e-9})
        gamma = min((0., 1., search.x), key=objective)
        theta += gamma * direction
    final = base + x @ theta
    assert np.all(weights @ np.abs(y - final) <= budget + 1e-7)
    assert np.all(np.diff(knots + theta) >= -1e-8)
    diagnostics.update(ccc=agreement(final, y)[0], gap=gap, iterations=step + 1,
                       mae=np.abs(y - final).mean(),
                       high_mae=np.abs(y[y >= high_threshold] - final[y >= high_threshold]).mean(),
                       budget_counts=weights.sum(axis=1).tolist(),
                       budget_remaining=(budget - weights @ np.abs(y - final)).tolist())
    return theta, diagnostics


def make_map(inner, y, maximum, threshold):
    center = inner.mean()
    relative_scale = y.std() / max(inner.std(), 1e-8)
    reference = apply_scale(inner, center, relative_scale, maximum)
    knots = np.unique(np.r_[0., np.quantile(reference, [.25, .75]), maximum])
    groups = np.ones(len(y), dtype=bool), y >= threshold
    theta, _ = solve_map(knots, reference, y, groups, high_threshold=threshold)

    def apply(scores):
        scaled = apply_scale(scores, center, relative_scale, maximum)
        return np.clip(scaled + design(knots, scaled) @ theta, 0., maximum)

    return apply
