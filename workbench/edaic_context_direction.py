"""Matched context-polarity ablation and directional constraint on E-DAIC."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from transformers import AutoTokenizer

from edaic_evidence_context import MAX_PAIR_TOKENS, recent_hypothesis, retrieval_inputs, signed_features
from edaic_item_evidence_prototype import (
    HYPOTHESES, NLI, OUT as EVIDENCE_OUT, Corpus, GlobalFeatures, encode_anchors,
    fit_fold, metrics, nli_probabilities,
)
from edaic_v8_fusion_oof import SEEDS, compare_repeats


OUT = EVIDENCE_OUT.parent / "context_direction"
MODELS = ("reweighted_mean", "context_unsigned", "context_signed", "context_monotone")
PAIRS = (
    ("context_signed", "context_unsigned"),
    ("context_signed", "reweighted_mean"),
    ("context_monotone", "context_signed"),
    ("context_monotone", "context_unsigned"),
    ("context_monotone", "reweighted_mean"),
)
CONSTRAINED = ("context_monotone", "monotone_affirm", "monotone_deny")


def paired_features(corpus):
    path = OUT / "paired_features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            np.testing.assert_array_equal(corpus.pids, cached["pids"])
            return cached["signed"], cached["unsigned"]
    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES))
    max_hypothesis = max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget = MAX_PAIR_TOKENS - max_hypothesis - tokenizer.num_special_tokens_to_add(pair=True)
    pool = np.arange(len(corpus.pids))
    _, spans, items, groups = retrieval_inputs(corpus, pool, encode_anchors(), tokenizer, budget)
    raw = nli_probabilities(spans, [HYPOTHESES[j] for j in items])
    signed = signed_features(raw, groups)
    absolute = raw.copy()
    absolute[:, :2] = np.sort(raw[:, :2], axis=1)
    unsigned = signed_features(absolute, groups)
    np.testing.assert_array_equal(signed[:, :, :2], unsigned[:, :, :2])
    np.testing.assert_array_equal(np.abs(signed[:, :, 3]), unsigned[:, :, 3])
    np.savez_compressed(path, pids=corpus.pids, signed=signed, unsigned=unsigned)
    return signed, unsigned


def fold_variants(signed, unsigned, test):
    # Intervene only on the two directional features in held-out rows.
    affirmation, denial = signed.copy(), signed.copy()
    affirmation[test, :, 2:] = np.abs(signed[test, :, 2:])
    denial[test, :, 2:] = -affirmation[test, :, 2:]
    return {
        "context_unsigned": unsigned, "context_signed": signed, "context_monotone": signed,
        "signed_affirm": affirmation, "signed_deny": denial,
        "monotone_affirm": affirmation, "monotone_deny": denial,
    }


def evaluate_seed(corpus, features, signed, unsigned, seed):
    n = len(corpus.pids)
    pool = np.arange(n)
    folds = list(KFold(5, shuffle=True, random_state=seed).split(pool))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in folds])), pool)
    rows = {}
    for fold, (train, test) in enumerate(folds, 1):
        print(f"seed={seed}, fold {fold}: train={len(train)}, evaluate={len(test)}", flush=True)
        predictions = fit_fold(features, corpus, fold_variants(signed, unsigned, test), train, test,
                               direction_constrained=CONSTRAINED)
        for name, (total, item) in predictions.items():
            ts, it = rows.setdefault(name, (np.full(n, np.nan), np.full_like(corpus.items, np.nan)))
            ts[test], it[test] = total, item
    assert all(np.isfinite(t).all() and np.isfinite(q).all() for t, q in rows.values())
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    features = GlobalFeatures(corpus)
    signed, unsigned = paired_features(corpus)
    by_seed, predictions, checks = [], [], []
    present = (np.abs(signed[:, :, 2:]) > 1e-8).any(axis=-1)
    for seed in SEEDS:
        runs = evaluate_seed(corpus, features, signed, unsigned, seed)
        predictions.append({k: runs[k] for k in MODELS})
        rows = [dict(seed=seed, model=name, n=len(corpus.pids), **metrics(corpus.total, corpus.items, *runs[name]))
                for name in MODELS]
        by_seed.extend(rows)
        for arm in ("signed", "monotone"):
            difference = (runs[arm + "_affirm"][1] - runs[arm + "_deny"][1])[present]
            lower = int((difference < -1e-8).sum())
            if arm == "monotone":
                assert lower == 0, "A direction-constrained score moved in the opposite direction"
            checks.append(dict(seed=seed, model=arm, pairs=len(difference), lower=lower,
                               equal=int((np.abs(difference) <= 1e-8).sum()),
                               higher=int((difference > 1e-8).sum()), mean_difference=difference.mean()))
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
        pd.DataFrame(by_seed).to_csv(OUT / "by_seed.csv", index=False)
    stacked = {k: (np.stack([p[k][0] for p in predictions]), np.stack([p[k][1] for p in predictions]))
               for k in MODELS}
    report = pd.DataFrame(by_seed).drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    deltas = compare_repeats(corpus, stacked, PAIRS)
    pd.DataFrame(checks).to_csv(OUT / "polarity_intervention.csv", index=False)
    report.to_csv(OUT / "summary.csv", index=False)
    deltas.to_csv(OUT / "paired_differences.csv", index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "n": len(corpus.pids), "seeds": SEEDS, "folds": 5,
        "ablation": "Same contextual NLI probabilities and feature width. Unsigned uses the absolute value of direction.",
        "constraint": "Only the coefficients on signed mean and signed strongest evidence are constrained nonnegative.",
        "intervention": "Compare positive versus negative direction at matching absolute magnitude and mention features, within fitted folds.",
        "scope": "The intervention tests model behavior at the feature level, not NLI accuracy or a causal symptom effect.",
        "bootstrap": "Paired participant bootstrap conditional on fitted models and split assignments.",
    }, indent=2), encoding="utf-8")
    print(report.round(4).to_string(index=False), flush=True)
    print(deltas.round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(checks).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
