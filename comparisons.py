"""Fixed-total controls, paired inference and agreement measures (Methods 3.4 and 3.6)."""

from functools import lru_cache

import numpy as np

POLARITY = "negated_polarity"
OWNERSHIP = "rotated_item_channels"
NOLOCAL = "shared_only_at_same_total"


DRAWS = 19999


def pair_statistics(values):
    n = len(values)
    result = {"estimate": values.mean(), "ci_low": np.nan, "ci_high": np.nan,
              "swap_p_two_sided": np.nan, "positive": (values > 1e-12).sum(),
              "negative": (values < -1e-12).sum(), "tied": (np.abs(values) <= 1e-12).sum()}
    if n < 2:
        return result
    rng = np.random.default_rng(20261130)
    resample = values[rng.integers(n, size=(DRAWS, n))].mean(axis=1)
    result["ci_low"], result["ci_high"] = np.quantile(resample, [.025, .975])
    observed = abs(values.sum())
    if n <= 16:
        bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        sums = (1 - 2 * bits) @ values
        p = np.mean(np.abs(sums) >= observed - 1e-12)
    else:
        signs = 1 - 2 * rng.integers(0, 2, size=(DRAWS, n))
        p = (1 + (np.abs(signs @ values) >= observed - 1e-12).sum()) / (DRAWS + 1)
    result["swap_p_two_sided"] = p
    return result


def exact_pairs(actual, predicted, protocol, caliper, *, groups=None):
    """Maximize disjoint pair count, then minimize predicted-score distance."""
    matched = []
    strata = np.column_stack((actual, protocol)) if groups is None else np.column_stack((actual, protocol, groups))
    for key in np.unique(strata, axis=0):
        cases = np.flatnonzero((strata == key).all(axis=1))
        order = cases[np.argsort(predicted[cases], kind="stable")]

        @lru_cache(maxsize=None)
        def solve(j):
            if j + 1 >= len(order):
                return 0, 0., ()
            skip = solve(j + 1)
            a, b = order[j:j + 2]
            gap = abs(predicted[a] - predicted[b])
            if gap > caliper:
                return skip
            n, cost, pairs = solve(j + 2)
            use = (n + 1, cost - gap, ((a, b),) + pairs)
            return use if use[:2] >= skip[:2] else skip

        matched.extend(solve(0)[2])
    result = np.asarray(matched, dtype=int).reshape(-1, 2)
    assert len(np.unique(result)) == result.size
    np.testing.assert_array_equal(actual[result[:, 0]], actual[result[:, 1]])
    np.testing.assert_array_equal(protocol[result[:, 0]], protocol[result[:, 1]])
    assert (np.abs(np.diff(predicted[result], axis=1)) <= caliper).all()
    return result


def match_projected(base, own, placebo, *, limits=3.):
    """Interpolate both bounded outputs to the largest equal feasible radius on their rays."""
    left, right = own - base, placebo - base
    size_l, size_r = (np.linalg.norm(d, axis=-1, keepdims=True) for d in (left, right))
    radius = np.minimum(size_l, size_r)
    match = lambda x, r: base + x * np.divide(radius, r, out=np.zeros_like(r), where=r > 1e-12)
    matched_l, matched_r = match(left, size_l), match(right, size_r)
    np.testing.assert_allclose(np.linalg.norm(matched_l - base, axis=-1),
                               np.linalg.norm(matched_r - base, axis=-1), rtol=0., atol=2e-12)
    for score in (matched_l, matched_r):
        np.testing.assert_allclose(score.sum(axis=-1), base.sum(axis=-1), atol=1e-10, rtol=0.)
        assert ((score >= -1e-10) & (score <= limits + 1e-10)).all()
    return matched_l, matched_r, radius.ravel()


def compare(predictions, observed):
    own, base, flip, *rotated = predictions
    base_loss = np.square(base - observed).mean(axis=1)
    original_loss = np.square(own - observed).mean(axis=1)

    def losses(arms):
        a, b, norms = zip(*(match_projected(base, own, control) for control in arms), strict=True)
        correct = np.square(np.stack(a) - observed).mean(axis=(0, 2))
        negative = np.square(np.stack(b) - observed).mean(axis=(0, 2))
        return correct, negative, np.mean(norms, axis=0)

    return {NOLOCAL: (original_loss, base_loss, np.linalg.norm(own - base, axis=1)),
            POLARITY: losses([flip]), OWNERSHIP: losses(rotated)}


def ccc_across_rows(y, pred):
    mean_y = y.mean(axis=-1, keepdims=True)
    mean_p = pred.mean(axis=-1, keepdims=True)
    dy, dp = y - mean_y, pred - mean_p
    return 2 * np.mean(dy * dp, axis=-1) / (
        np.mean(dy**2 + dp**2, axis=-1) + ((mean_y - mean_p)**2).squeeze(-1))


def macro_ccc(actual, predicted):
    return np.mean([ccc_across_rows(actual[..., j], predicted[..., j]).mean(axis=0)
                    for j in range(actual.shape[-1])], axis=0)


def score_metrics(observed, total, items):
    """Return aggregate metrics without participant-level predictions."""
    true_total = observed.sum(axis=1)
    errors = total - true_total
    return {
        "n": len(observed),
        "total_mae": float(np.abs(errors).mean()),
        "total_rmse": float(np.sqrt(np.square(errors).mean())),
        "total_ccc": float(ccc_across_rows(true_total, total)),
        "item_mean_ccc": float(macro_ccc(observed, items[None, :, :])),
        "item_mse": float(np.square(items - observed).mean()),
    }
