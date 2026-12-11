"""Exercise the core scoring and matched controls with synthetic inputs."""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from comparisons import compare, score_metrics
from directional import blend_margins, evidence_features, predict_fold
from global_scores import predict_global_from_design
from run_edaic import controls_for


def main():
    rng = np.random.default_rng(42)
    n_train, n_held = 48, 12
    n = n_train + n_held
    features = rng.normal(size=(n, 24))
    truth = rng.integers(0, 4, size=(n, 8)).astype(float)
    directions = tuple(rng.uniform(-1, 1, (n, 8, 6)) for _ in range(3))
    positions = np.broadcast_to(np.arange(0, 12, 2), directions[0].shape)
    blended = blend_margins(*directions)
    shared, channels = evidence_features(blended, positions)
    variants = controls_for(blended, positions, channels)
    train, held = np.arange(n_train), np.arange(n_train, n)

    def global_fold(fit, evaluate):
        scaler = StandardScaler().fit(features[fit])
        return predict_global_from_design(scaler.transform(features[fit]), scaler.transform(features[evaluate]),
                                          truth[fit], truth[fit].sum(axis=1))

    with threadpool_limits(limits=1):
        oof = np.empty_like(truth[train])
        for fit, check in KFold(5, shuffle=True, random_state=42).split(train):
            _, oof[check] = global_fold(fit, check)
        total, initial = global_fold(train, held)
        result = predict_fold(truth[train], oof, total, initial,
                              shared[train], shared[held], channels[train], channels[held],
                              controls=tuple(view[held] for view in variants))
    profiles = result.projected_profiles
    expected = np.broadcast_to(result.total, profiles.shape[:2])
    np.testing.assert_allclose(profiles.sum(axis=2), expected, atol=1e-10, rtol=0)
    assert profiles.shape == (10, n_held, 8) and np.all((profiles >= 0) & (profiles <= 3))
    effects = compare(profiles, truth[held])
    assert len(effects) == 3
    assert all(np.isfinite(values).all() for values in effects.values())
    print("Synthetic example passed: eight bounded scores and an exact total in each control.")
    for metric, value in score_metrics(truth[held], result.total, profiles[0]).items():
        print(f"{metric}: {value:.6g}")


if __name__ == "__main__":
    main()
