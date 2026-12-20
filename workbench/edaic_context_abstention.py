"""Same-fold comparison of polarity-aware corrections with a zero-evidence fallback."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from transformers import AutoTokenizer

from edaic_context_direction import OUT as DIRECTION_OUT, paired_features
from edaic_evidence_context import (
    MAX_PAIR_TOKENS, contextual_premise, recent_hypothesis, retrieval_inputs, signed_features,
    synthetic_inputs,
)
from edaic_item_evidence_prototype import (
    HYPOTHESES, NLI, TOP_K, Corpus, GlobalFeatures, encode_anchors, fit_fold, metrics,
    nli_probabilities,
)
from edaic_v8_fusion_oof import SEEDS, compare_repeats


OUT = DIRECTION_OUT.parent / "context_abstention"
BASE = "reweighted_mean"
REFERENCE = "context_monotone"
ARMS = ("zero_anchored", "neutral_margin", "balanced_margin")
PAIRS = (
    ("zero_anchored", REFERENCE), ("neutral_margin", "zero_anchored"),
    ("balanced_margin", "neutral_margin"), ("balanced_margin", REFERENCE),
    ("balanced_margin", BASE),
)


def neutral_margin(probs):
    denial, support, neutral = probs.T
    # A turn supplies directional evidence only when support or denial wins over neutral.
    return np.maximum(support - np.maximum(denial, neutral), 0.0) - np.maximum(
        denial - np.maximum(support, neutral), 0.0)


def summarize(margins, balanced):
    if balanced:
        strongest = np.maximum(margins.max(axis=-1), 0) + np.minimum(margins.min(axis=-1), 0)
    else:
        index = np.abs(margins).argmax(axis=-1, keepdims=True)
        strongest = np.take_along_axis(margins, index, axis=-1).squeeze(-1)
    return np.stack([margins.mean(axis=-1), strongest], axis=-1)


def read_posteriors(corpus):
    cache = OUT / "context_probabilities.npz"
    if cache.exists():
        with np.load(cache) as saved:
            np.testing.assert_array_equal(saved["pids"], corpus.pids)
            return saved["context"], saved["probes"]
    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES))
    max_hypothesis = max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget = MAX_PAIR_TOKENS - max_hypothesis - tokenizer.num_special_tokens_to_add(pair=True)
    pool = np.arange(len(corpus.pids))
    _, spans, items, groups = retrieval_inputs(corpus, pool, encode_anchors(), tokenizer, budget)
    assert all(group.stop - group.start == TOP_K for group in groups)
    context = nli_probabilities(spans, [HYPOTHESES[j] for j in items])
    prior, _ = paired_features(corpus)
    np.testing.assert_allclose(signed_features(context, groups), prior, atol=1e-9, rtol=0)
    inputs = synthetic_inputs()
    probes = nli_probabilities(
        [contextual_premise(tokenizer, text, before, after, budget) for _, _, text, before, after, _ in inputs],
        [HYPOTHESES[j] for j, *_ in inputs],
    )
    np.savez_compressed(cache, pids=corpus.pids, context=context, probes=probes)
    return context, probes


def evaluate_seed(corpus, features, variants, seed):
    pool = np.arange(len(corpus.pids))
    predicted = {}
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(pool), 1):
        print(f"seed={seed}, fold {fold}", flush=True)
        runs = fit_fold(features, corpus, variants, train, test, direction_constrained=(REFERENCE,),
                        zero_anchored=ARMS)
        for name, (total, items) in runs.items():
            scores, entries = predicted.setdefault(name, (np.full(len(pool), np.nan),
                                                           np.full_like(corpus.items, np.nan)))
            scores[test], entries[test] = total, items
    assert all(np.isfinite(t).all() and np.isfinite(q).all() for t, q in predicted.values())
    return predicted


def audit_rows(variants, predictions, margins, seed):
    neutral = (margins == 0).all(axis=-1)
    support = (margins >= 0).all(axis=-1) & ~neutral
    denial = (margins <= 0).all(axis=-1) & ~neutral
    masks = {"no_decisive_turn": neutral, "support_only": support, "denial_only": denial,
             "mixed_evidence": ~(neutral | support | denial)}
    rows = []
    for name, (_, items) in predictions.items():
        if name == BASE:
            continue
        correction = items - predictions[BASE][1]
        if name == "balanced_margin":
            zero = (variants[name] == 0).all(axis=-1)
            np.testing.assert_array_equal(correction[zero], 0.0)
            assert (correction[support] >= -1e-10).all() and (correction[denial] <= 1e-10).all()
        for evidence, mask in masks.items():
            delta = correction[mask]
            rows.append(dict(seed=seed, model=name, evidence=evidence, pairs=len(delta),
                             lowered=(delta < -1e-10).sum(), unchanged=(np.abs(delta) <= 1e-10).sum(),
                             raised=(delta > 1e-10).sum(), mean_absolute_change=np.abs(delta).mean()))
    return rows


def probe_audit(probas):
    # This tests the frozen NLI front end on authored examples, not on labeled interviews.
    expected_direction = (-1, 1, 0)
    rows = []
    for (item, kind, _, _, _, label), margin in zip(synthetic_inputs(), neutral_margin(probas)):
        rows.append(dict(item=item + 1, case_type=kind, expected=expected_direction[label],
                         margin=margin, correct=int(np.sign(margin) == expected_direction[label])))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    features = GlobalFeatures(corpus)
    reference, _ = paired_features(corpus)
    probabilities, probes = read_posteriors(corpus)
    margins = neutral_margin(probabilities).reshape(len(corpus.pids), len(HYPOTHESES), TOP_K)
    np.testing.assert_array_equal(summarize(np.array([[0.5, -0.5, 0.0]]), balanced=True), [[0.0, 0.0]])
    variants = {
        REFERENCE: reference, "zero_anchored": reference[:, :, 2:],
        "neutral_margin": summarize(margins, balanced=False),
        "balanced_margin": summarize(margins, balanced=True),
    }
    all_scores, audit, all_predictions = [], [], []
    for seed in SEEDS:
        predictions = evaluate_seed(corpus, features, variants, seed)
        all_predictions.append(predictions)
        scores = [dict(seed=seed, model=k, n=len(corpus.pids), **metrics(corpus.total, corpus.items, *v))
                  for k, v in predictions.items()]
        print(pd.DataFrame(scores).round(4).to_string(index=False), flush=True)
        all_scores.extend(scores)
        audit.extend(audit_rows(variants, predictions, margins, seed))
    by_seed = pd.DataFrame(all_scores)
    reference_results = pd.read_csv(DIRECTION_OUT / "by_seed.csv")
    reference_results = reference_results[reference_results.model.isin((BASE, REFERENCE))]
    reference_results = reference_results.set_index(["seed", "model"])
    reproduced = by_seed.set_index(["seed", "model"]).loc[reference_results.index]
    np.testing.assert_allclose(reproduced, reference_results, rtol=0, atol=1e-9)
    stacked = {k: tuple(np.stack([p[k][i] for p in all_predictions]) for i in range(2))
               for k in (BASE, *variants)}
    summary = by_seed.drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    comparisons = compare_repeats(corpus, stacked, PAIRS)
    audit = pd.DataFrame(audit)
    probe = probe_audit(probes)
    for name, table in (("by_seed", by_seed), ("summary", summary), ("paired_differences", comparisons),
                        ("item_correction_audit", audit), ("synthetic_probes", probe)):
        table.to_csv(OUT / (name + ".csv"), index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "n": len(corpus.pids), "folds": 5, "seeds": SEEDS, "top_k": TOP_K,
        "reference": "Same two unrestricted mention coefficients and two nonnegative directional coefficients.",
        "zero_anchor": "Two directional inputs, nonnegative coefficients, no intercept; two evidence summaries were removed.",
        "neutral_margin": "Zero if neutral wins, otherwise the signed gap from the winning class to the runner-up.",
        "balanced_margin": "Mean signed margin and difference between strongest support and strongest denial.",
        "evidence_audit": "Categories defined only by the frozen model's margins, without human labels.",
        "synthetic_probes": "Pre-existing authored examples for the NLI front end; no manual interview annotations used.",
        "bootstrap": "Paired participant bootstrap conditional on fitted models and split assignments.",
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)
    print(comparisons.round(4).to_string(index=False), flush=True)
    print(audit.groupby(["model", "evidence"], sort=False).mean(numeric_only=True).round(4).to_string(), flush=True)
    print(probe.groupby(["case_type", "expected"]).correct.agg(["sum", "count"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
