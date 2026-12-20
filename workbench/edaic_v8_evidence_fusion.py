"""Add signed item-evidence corrections to the original V8 score estimator."""

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from edaic_evidence_context import (
    MAX_PAIR_TOKENS,
    OUT as CONTEXT_OUT,
    recent_hypothesis,
    retrieval_inputs,
    signed_features,
)
from edaic_item_evidence_prototype import (
    HYPOTHESES,
    NLI,
    OUT as PREVIOUS_OUT,
    ROOT,
    Corpus,
    GlobalFeatures,
    encode_anchors,
    evaluation_protocols,
    fit_fold,
    load,
    nli_probabilities,
    summarize_predictions,
)


OUT = PREVIOUS_OUT.parent / "v8_evidence_fusion"
COMPARISONS = [
    ("v8_clipped", "v8_raw"),
    ("v8_plus_signed", "v8_clipped"),
    ("v8_plus_context", "v8_clipped"),
    ("v8_plus_context", "v8_plus_signed"),
    ("mean_plus_context", "reweighted_mean"),
    ("v8_plus_context", "mean_plus_context"),
]


class V8Features(GlobalFeatures):
    def __init__(self, corpus):
        super().__init__(corpus)
        snapshot = load("edaic_symptom")
        np.testing.assert_array_equal(snapshot["pids"], corpus.pids)
        self.symptoms = np.column_stack([snapshot["item_soft"].reshape(len(corpus.pids), -1), snapshot["aux"]])
        self.cached_tfidf = load("edaic_large_pool")["tfidf"]
        self.official_train = np.flatnonzero(corpus.split != "test")
        self.official_test = np.flatnonzero(corpus.split == "test")

    def for_fold(self, train, evaluate):
        indices = np.r_[train, evaluate]
        is_official = np.array_equal(train, self.official_train) and np.array_equal(evaluate, self.official_test)
        tfidf = self.cached_tfidf[indices] if is_official else self.tfidf_view(train, indices)
        # Centering leaves at most n-1 independent training directions. A null direction
        # can have tiny training variance and amplify held scores during standardization.
        components = min(128, len(train)-1, self.audio.shape[1])
        audio_pca = PCA(n_components=components, random_state=0).fit(self.audio[train])
        pca_scores = audio_pca.transform(self.audio[indices])
        negligible = audio_pca.singular_values_ <= audio_pca.singular_values_[0]*1e-12
        pca_scores[:, negligible] = 0.
        if components < 128:
            pca_scores = np.pad(pca_scores, ((0, 0), (0, 128-components)))
        a, b = self.before_tfidf, self.before_symptoms
        values = np.column_stack([
            self.fixed[indices, :a], tfidf, self.fixed[indices, a:b],
            self.symptoms[indices], self.fixed[indices, b:], pca_scores,
        ])
        assert values.shape[1] == 31070
        scaled = StandardScaler().fit(values[:len(train)]).transform(values)
        return scaled[:len(train)], scaled[len(train):]


def test_context_features(corpus, test):
    cache = OUT / "test_context_features.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as feature:
            np.testing.assert_array_equal(feature["pids"], corpus.pids[test])
            return feature["context"]
    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    # Use the same context budget as the earlier four-arm development experiment.
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES))
    max_hypothesis = max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget = MAX_PAIR_TOKENS - max_hypothesis - tokenizer.num_special_tokens_to_add(pair=True)
    _, contexts, items, groups = retrieval_inputs(corpus, test, encode_anchors(), tokenizer, budget)
    scores = nli_probabilities(contexts, [HYPOTHESES[j] for j in items])
    features = signed_features(scores, groups)
    np.savez_compressed(cache, pids=corpus.pids[test], context=features)
    return features


def predict_folds(corpus, mean_features, v8_features, direction, context, name, pool, folds, *, extra_v8=None):
    collected = {}
    frozen_total = None
    if name == "official_test":
        with np.load(ROOT / "workbench" / "edaic_v8_frozen.npz") as frozen:
            np.testing.assert_array_equal(corpus.total[pool], frozen["y"])
            frozen_total = frozen["pred"]
    for fold, (train, evaluate_rows) in enumerate(folds, 1):
        print(f"{name}, fold {fold}: train={len(train)}, evaluate={len(evaluate_rows)}", flush=True)
        if frozen_total is not None:
            np.testing.assert_array_equal(evaluate_rows, pool)
        variants = {"v8_plus_signed": direction, "v8_plus_context": context}
        if extra_v8 is not None:
            variants.update(extra_v8)
        v8 = fit_fold(v8_features, corpus, variants,
                      train, evaluate_rows, include_raw_base=True, frozen_total=frozen_total)
        v8["v8_clipped"] = v8.pop("reweighted_mean")
        v8["v8_raw"] = v8.pop("raw_base")
        mean = fit_fold(mean_features, corpus, {"mean_plus_context": context}, train, evaluate_rows)
        for key, (total, items) in {**v8, **mean}.items():
            tp, ip = collected.setdefault(key, (np.full(len(corpus.total), np.nan), np.full_like(corpus.items, np.nan)))
            tp[evaluate_rows], ip[evaluate_rows] = total, items
    scores = {key: (total[pool], items[pool]) for key, (total, items) in collected.items()}
    assert all(np.isfinite(total).all() and np.isfinite(items).all() for total, items in scores.values())
    if frozen_total is not None:
        np.testing.assert_array_equal(scores["v8_raw"][0], frozen_total)
    return scores


def evaluate(corpus, mean_features, v8_features, direction, context, name, pool, folds):
    scores = predict_folds(corpus, mean_features, v8_features, direction, context, name, pool, folds)
    return summarize_predictions(corpus, name, pool, scores, COMPARISONS)


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    mean_features = GlobalFeatures(corpus)
    v8_features = V8Features(corpus)
    (dev_name, dev, dev_folds), (test_name, test, test_folds), _ = evaluation_protocols(corpus)
    with np.load(PREVIOUS_OUT / "nli_features.npz") as previous:
        np.testing.assert_array_equal(corpus.pids, previous["pids"])
        direction = previous["signed"]
    with np.load(CONTEXT_OUT / "context_features.npz") as previous:
        np.testing.assert_array_equal(corpus.pids[dev], previous["pids"])
        dev_context = previous["adjacent_context"]
    context = np.full(direction.shape, np.nan, dtype=dev_context.dtype)
    context[dev] = dev_context
    rows, differences, items = [], [], []
    for name, pool, folds in ((dev_name, dev, dev_folds), (test_name, test, test_folds)):
        if name == test_name:
            context[test] = test_context_features(corpus, test)
        m, d, i = evaluate(corpus, mean_features, v8_features, direction, context, name, pool, folds)
        rows.extend(m)
        differences.extend(d)
        items.extend(i)
        pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
        pd.DataFrame(differences).to_csv(OUT / "paired_differences.csv", index=False)
        pd.DataFrame(items).to_csv(OUT / "item_mae.csv", index=False)
        print(pd.DataFrame(m).round(4).to_string(index=False), flush=True)
        print(pd.DataFrame(d).round(4).to_string(index=False), flush=True)
    (OUT / "run_details.json").write_text(json.dumps({
        "base": "Use stored frozen V8 total predictions on the official test after verifying re-fit agreement within 1e-5.",
        "development": "Paired five-fold on train+dev. TF-IDF, audio PCA and scaling fit within training subsets.",
        "fusion": "Add the sum of eight clipped item-prediction corrections to the original V8 total prediction.",
        "range_control": "Compare fusion to V8 with the same [0, 24] output bounds.",
        "intervals": "5000 paired participant bootstrap resamples conditional on fitted models.",
        "test": "Previously inspected official holdout, exploratory evaluation with fixed configurations.",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
