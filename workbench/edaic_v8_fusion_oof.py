"""Stress-test the fixed V8 fusion variants in paired repeated five-fold CV."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from edaic_evidence_context import OUT as CONTEXT_OUT
from edaic_item_evidence_prototype import OUT as EVIDENCE_OUT, Corpus, GlobalFeatures, metrics
from edaic_v8_evidence_fusion import OUT as FUSION_OUT, V8Features, predict_folds


OUT = FUSION_OUT / "repeated_oof"
SEEDS = (2024, 42, 7)
BOOTSTRAPS = 5000
PAIRS = (
    ("v8_plus_signed", "v8_clipped"),
    ("v8_plus_context", "v8_clipped"),
    ("v8_plus_context", "v8_plus_signed"),
    ("v8_plus_signed", "v8_plus_unsigned"),
    ("v8_plus_context", "mean_plus_context"),
    ("mean_plus_context", "reweighted_mean"),
)


def read_fixed_features(corpus):
    dev = np.flatnonzero(corpus.split != "test")
    test = np.flatnonzero(corpus.split == "test")
    with np.load(EVIDENCE_OUT / "nli_features.npz") as saved:
        np.testing.assert_array_equal(saved["pids"], corpus.pids)
        direction, unsigned = saved["signed"], saved["unsigned"]
    with np.load(CONTEXT_OUT / "context_features.npz") as saved:
        np.testing.assert_array_equal(saved["pids"], corpus.pids[dev])
        on_dev = saved["adjacent_context"]
    with np.load(FUSION_OUT / "test_context_features.npz") as saved:
        np.testing.assert_array_equal(saved["pids"], corpus.pids[test])
        on_test = saved["context"]
    context = np.empty(direction.shape, dtype=direction.dtype)
    context[dev], context[test] = on_dev, on_test
    return direction, unsigned, context


def ccc_across_rows(y, pred):
    mean_y = y.mean(axis=-1, keepdims=True)
    mean_p = pred.mean(axis=-1, keepdims=True)
    dy, dp = y - mean_y, pred - mean_p
    return 2 * np.mean(dy * dp, axis=-1) / (
        np.mean(dy**2 + dp**2, axis=-1) + ((mean_y - mean_p)**2).squeeze(-1))


def compare_repeats(corpus, predictions, pairs=PAIRS):
    indices = np.random.default_rng(2024).integers(
        0, len(corpus.pids), size=(BOOTSTRAPS, len(corpus.pids)))
    by_model = {}
    target_bootstrap = corpus.total[indices]
    for name, (score, item) in predictions.items():
        total_error = np.abs(score - corpus.total)
        item_error = np.abs(item - corpus.items).mean(axis=2)
        # Draw each participant once per resample and carry all repeat predictions together.
        by_model[name] = {
            "total_mae": (total_error.mean(), total_error.mean(axis=0)[indices].mean(axis=1)),
            "item_macro_mae": (item_error.mean(), item_error.mean(axis=0)[indices].mean(axis=1)),
            "total_ccc": (ccc_across_rows(corpus.total, score).mean(),
                          ccc_across_rows(target_bootstrap, score[:, indices]).mean(axis=0)),
        }
    output = []
    for method, control in pairs:
        for metric in by_model[method]:
            score, bs = by_model[method][metric]
            ref, bs_ref = by_model[control][metric]
            lo, hi = np.quantile(bs - bs_ref, (0.025, 0.975))
            output.append(dict(method=method, control=control, metric=metric,
                               difference=score - ref, ci_low=lo, ci_high=hi))
    return pd.DataFrame(output)


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    features, v8 = GlobalFeatures(corpus), V8Features(corpus)
    direction, unsigned, context = read_fixed_features(corpus)
    pool = np.arange(len(corpus.total))
    assert len(pool) == 274
    repeats, scores = [], []
    for seed in SEEDS:
        folds = list(KFold(5, shuffle=True, random_state=seed).split(pool))
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in folds])), pool)
        pred = predict_folds(corpus, features, v8, direction, context, f"full_cohort_seed_{seed}", pool, folds,
                             extra_v8={"v8_plus_unsigned": unsigned})
        repeats.append(pred)
        rows = [dict(seed=seed, model=name, n=len(pool), **metrics(corpus.total, corpus.items, *p))
                for name, p in pred.items()]
        scores.extend(rows)
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
        pd.DataFrame(scores).to_csv(OUT / "by_split_seed.csv", index=False)
    merged = {name: (np.stack([p[name][0] for p in repeats]), np.stack([p[name][1] for p in repeats]))
              for name in repeats[0]}
    summary = pd.DataFrame(scores).drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    contrasts = compare_repeats(corpus, merged)
    summary.to_csv(OUT / "summary.csv", index=False)
    contrasts.to_csv(OUT / "paired_differences.csv", index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "outer_fold_seeds": SEEDS, "outer_folds": 5, "participants": len(pool),
        "fixed_variants": "No selection among the evaluated models or fold seeds.",
        "unsigned_control": "Same four NLI feature columns as the signed arm; direction converted to absolute magnitude.",
        "summary": "Average of three protocol-specific metrics, not pooled predictions from 822 different people.",
        "bootstrap": "5000 paired participant resamples carrying all repeat predictions for each drawn participant.",
        "intervals_condition_on": "Fitted fold models and the three split assignments.",
        "overlap": "All E-DAIC participants; includes the prior official-test participants. Internal validation only.",
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)
    print(contrasts.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
