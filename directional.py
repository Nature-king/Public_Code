"""Direction-constrained item updates and bounded reconciliation (Methods 3.3)."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def separated_sum(magnitude, positions):
    separated = np.abs(positions[..., :, None] - positions[..., None, :]) > 2
    sums = magnitude[..., :, None] + magnitude[..., None, :]
    return np.maximum(magnitude.max(axis=-1), np.where(separated, sums, 0).max(axis=(-2, -1)))


def directional_channels(direction, times):
    support = np.maximum(direction, 0.)
    denial = np.maximum(-direction, 0.)
    positive = np.stack((support.mean(axis=2), 0.5 * separated_sum(support, times)), axis=-1)
    negative = np.stack((denial.mean(axis=2), 0.5 * separated_sum(denial, times)), axis=-1)
    return np.concatenate((positive, -negative), axis=2)


def correction_design(shared, own, train, test, item):
    common_scaler = StandardScaler().fit(shared[train, item])
    own_scaler = StandardScaler(with_mean=False).fit(own[train, item])
    common = [common_scaler.transform(shared[idx, item]) for idx in (train, test)]
    local = [own_scaler.transform(own[idx, item]) / np.sqrt(own.shape[2]) for idx in (train, test)]
    return tuple(np.column_stack((np.ones(len(a)), a / np.sqrt(2), b))
                 for a, b in zip(common, local, strict=True))


def fit_correction(shared, own, train, test, residual, *, monotone=True):
    _, width = residual.shape
    correction = np.empty((len(test), width))
    floors, deltas, by_channel = [], [], []
    for j in range(width):
        x, z = correction_design(shared, own, train, test, j)
        penalty = 2 * np.eye(x.shape[1])[1:]
        lower = np.r_[np.full(3, -np.inf), np.zeros(own.shape[2]) if monotone else np.full(own.shape[2], -np.inf)]
        result = lsq_linear(np.vstack((x, penalty)), np.r_[residual[:, j], np.zeros(len(penalty))],
                            bounds=(lower, np.inf), tol=1e-9)
        if not result.success:
            raise RuntimeError(result.message)
        center = result.x[0] + z[:, 1:3] @ result.x[1:3]
        own_test = z[:, 3:]
        contributions = own_test * result.x[3:]
        local = own_test @ result.x[3:]
        correction[:, j] = center + local
        floors.append(center)
        deltas.append(local)
        by_channel.append(contributions)
        if monotone:
            assert (result.x[3:] >= 0).all()
        np.testing.assert_array_equal(local[(own_test == 0).all(axis=1)], 0.)
    return correction, np.stack(floors, axis=1), np.stack(deltas, axis=1), np.stack(by_channel, axis=1)


def prediction(total, items, correction):
    entries = np.clip(items + correction, 0, 3)
    sum_change = (entries - np.clip(items, 0, 3)).sum(axis=1)
    return np.clip(total + sum_change, 0, 24), entries


def reconcile(items, total, weights, *, limits=3.):
    """Project onto the box and exact row sums with positive diagonal adjustment weights."""
    items = np.asarray(items, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    limits = np.broadcast_to(np.asarray(limits, dtype=np.float64), (items.shape[1],))
    total = np.clip(total, 0, limits.sum())
    lower = (-items / weights).min(axis=1)
    upper = ((limits - items) / weights).max(axis=1)
    for _ in range(45):
        center = (lower + upper) / 2
        candidate = np.clip(items + center[:, None] * weights, 0, limits)
        increase = candidate.sum(axis=1) < total
        lower = np.where(increase, center, lower)
        upper = np.where(increase, upper, center)
    projected = np.clip(items + ((lower + upper) / 2)[:, None] * weights, 0, limits)
    np.testing.assert_allclose(projected.sum(axis=1), total, atol=1e-10, rtol=0)
    return projected


def blend_margins(full, focal, neighbors):
    """Combine the full-window, focal-only and neighbor-only margins."""
    explained = np.clip(np.sign(full) * neighbors, 0, np.abs(full))
    return focal + expit(2 * (np.abs(full) - np.abs(focal) - explained)) * (full - focal)


def evidence_features(margins, positions):
    """Return other-item shared features and four local channels for each item."""
    if margins.ndim != 3 or margins.shape != positions.shape or margins.shape[1:] != (8, 6):
        raise ValueError("Expected matching arrays with shape (interviews, 8 items, 6 candidates).")
    positive, negative = np.maximum(margins, 0), np.maximum(-margins, 0)
    separated = 0.5 * (separated_sum(positive, positions) - separated_sum(negative, positions))
    signed = np.stack((margins.mean(axis=2), separated), axis=-1)
    shared = (signed.sum(axis=1, keepdims=True) - signed) / (margins.shape[1] - 1)
    return shared, directional_channels(margins, positions)


def projection_weights(observed, oof_items):
    """Estimate the positive diagonal adjustment weights from training residuals."""
    covariance = np.cov(observed - np.clip(oof_items, 0, 3), rowvar=False)
    variance = covariance.diagonal()
    weights = np.maximum(.5 * (covariance.sum(axis=1) + variance), .1 * variance.mean())
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Projection weights require training item residuals with positive variance.")
    return weights


class FoldPrediction(NamedTuple):
    total: np.ndarray
    additive_items: np.ndarray
    projected_profiles: np.ndarray


def predict_fold(observed, oof_items, base_total, base_items,
                 shared_train, shared_held, local_train, local_held, *, controls=()):
    """Fit on training residuals and project the original and control profiles at one total.

    Each control replaces only the held local channels. Its item scores are
    projected to the original prediction's updated total.
    """
    weights = projection_weights(observed, oof_items)
    variants = (local_held, *controls)
    stacked_local = np.concatenate((local_train, *variants))
    stacked_shared = np.concatenate((shared_train, *([shared_held] * len(variants))))
    train = np.arange(len(observed))
    held = np.arange(len(train), len(stacked_local))
    correction, *_ = fit_correction(stacked_shared, stacked_local, train, held, observed - oof_items)
    estimates = [prediction(base_total, base_items, update)
                 for update in correction.reshape(len(variants), *base_items.shape)]
    total, additive_items = estimates[0]
    projected = np.stack([reconcile(items, total, weights) for _, items in estimates])
    return FoldPrediction(total, additive_items, projected)
