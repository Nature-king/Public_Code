"""Compare centered symptom pooling and signed evidence on E-DAIC.

Fit TF-IDF, audio PCA, scaling, and regressions on training subsets only.
The two-stage residual fit uses inner out-of-fold item predictions. Model
settings are fixed up front. All transcript inference runs locally.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "workbench" / "ext_cache"
DATA = Path(r"F:\dataset\AVEC2019-EDAIC")
OUT = ROOT / "workbench" / "item_evidence_prototype"
BGE = (ROOT / "hf_cache" / "models--BAAI--bge-m3" / "snapshots"
       / "5617a9f61b028005a4858fdac845db406aefb181")
NLI = (ROOT / "hf_cache" / "models--cross-encoder--nli-deberta-v3-small"
       / "snapshots" / "fa2804872c3b4bd748f38c0185cc85775361e735")
ITEM_COLUMNS = (
    "PHQ8_1_NoInterest", "PHQ8_2_Depressed", "PHQ8_3_Sleep", "PHQ8_4_Tired",
    "PHQ8_5_Appetite", "PHQ8_6_Failure", "PHQ8_7_Concentration", "PHQ8_8_Psychomotor",
)
ANCHORS = (
    "little interest or pleasure in doing things", "feeling down depressed or hopeless",
    "trouble falling or staying asleep or sleeping too much",
    "feeling tired or having little energy", "poor appetite or overeating",
    "feeling bad about yourself or that you are a failure or have let your family down",
    "trouble concentrating on things such as reading or watching television",
    "moving or speaking so slowly that other people could have noticed, or being fidgety or restless",
)
HYPOTHESES = (
    "I have lost interest or pleasure in things I usually enjoy.",
    "I feel depressed, down, or hopeless.",
    "I have trouble sleeping or sleep too much.",
    "I feel unusually tired or have little energy.",
    "My appetite or amount of eating has changed in a way that bothers me.",
    "I think badly of myself or feel that I have failed.",
    "I have difficulty concentrating.",
    "I am unusually slow or have difficulty sitting still.",
)
CHECKS = (
    ("I used to love my hobbies, but I don't enjoy any of them now.",
     "I still enjoy my hobbies and have not lost interest in them."),
    ("I've been feeling down and hopeless lately.", "I don't feel down or hopeless at all."),
    ("I keep waking up and can't get back to sleep.", "I sleep well and have no problems sleeping."),
    ("I'm exhausted all the time and I have no energy.", "I'm not tired and I have plenty of energy."),
    ("I've lost my appetite and barely eat lately.", "My appetite is fine and my eating has not changed."),
    ("I think I'm a failure and that I've let my family down.", "I don't feel like a failure or think badly of myself."),
    ("I can't focus long enough to read a page.", "I can concentrate fine and have no trouble focusing."),
    ("Lately I'm so restless I can't sit still.", "I'm not restless or slow. I move and sit normally."),
)
TOP_K = 6
RANDOM_SEEDS = tuple(range(5))
BOOT_SEED = 2024


def load(name):
    with np.load(CACHE / (name + ".npz"), allow_pickle=True) as data:
        return dict(data)


class Corpus:
    def __init__(self):
        meta = load("edaic_m3")
        utterances = load("edaic_utt_m3")
        self.pids = meta["pids"].astype(int)
        self.split = meta["split"]
        self.total = meta["y"].astype(float)
        labels = pd.read_csv(DATA / "labels" / "detailed_lables.csv")
        labels.columns = labels.columns.str.strip()
        self.items = labels.set_index("Participant").loc[self.pids, list(ITEM_COLUMNS)].to_numpy(float)
        np.testing.assert_array_equal(self.items.sum(axis=1), self.total)
        np.testing.assert_array_equal(utterances["pids"], self.pids)
        assert np.isin(self.items, [0, 1, 2, 3]).all()
        offsets = utterances["off"]
        self.embeddings = [
            utterances["flat"][start:end].astype(np.float32)
            for start, end in zip(offsets[:-1], offsets[1:])
        ]
        self.texts = []
        for pid, embedding in zip(self.pids, self.embeddings):
            transcript = pd.read_csv(DATA / "data" / f"{pid}_P" / f"{pid}_Transcript.csv")
            text = [str(t).strip() for t in transcript["Text"] if str(t).strip()]
            assert len(embedding) == len(text) and text, f"Embedding/text mismatch for {pid}"
            self.texts.append(text)
        self.documents = [" ".join(text) for text in self.texts]
        self.mean = np.stack([u.mean(axis=0) for u in self.embeddings])


def pool_centered(corpus, anchors):
    result = []
    for u, mean in zip(corpus.embeddings, corpus.mean):
        logits = 8.0 * (u @ anchors.T)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        weights /= weights.sum(axis=0, keepdims=True)
        result.append(weights.T @ (u - mean))
    return np.stack(result)


def encode_anchors():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BGE, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    encoder = AutoModel.from_pretrained(BGE, local_files_only=True, dtype=dtype).eval().to(device)
    with torch.inference_mode():
        inputs = tokenizer(list(ANCHORS), padding=True, truncation=True, max_length=64, return_tensors="pt")
        vectors = encoder(**inputs.to(device)).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def nli_probabilities(premises, hypotheses):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        NLI, local_files_only=True, dtype=dtype).eval().to(device)
    assert model.config.id2label == {0: "contradiction", 1: "entailment", 2: "neutral"}
    # Group similar premise lengths to reduce padding. Keep original row order in the score array.
    ordering = sorted(range(len(premises)), key=lambda i: len(premises[i]))
    scores = np.empty((len(ordering), 3), dtype=np.float32)
    bs = 64 if device.type == "cuda" else 32
    print(f"NLI on {device}: {len(ordering)} pairs", flush=True)
    with torch.inference_mode():
        for start in range(0, len(ordering), bs):
            indices = ordering[start:start + bs]
            batch = tokenizer([premises[k] for k in indices], [hypotheses[k] for k in indices],
                              padding=True, truncation="only_first", max_length=112, return_tensors="pt")
            logits = model(**batch.to(device)).logits.float()
            scores[indices] = logits.softmax(dim=1).cpu().numpy()
            if (start // bs + 1) % 60 == 0:
                print(f"  scored {min(start + bs, len(ordering))}/{len(ordering)}", flush=True)
    assert np.isfinite(scores).all()
    return scores


def evidence_features(corpus, anchors, *, cache_path=None, include_margins=False):
    if cache_path is None:
        cache_path = OUT / "nli_features.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as old:
            np.testing.assert_array_equal(corpus.pids, old["pids"])
            if not include_margins or "margins" in old:
                result = (old["unsigned"], old["signed"], old["checks"])
                return (*result, old["margins"]) if include_margins else result

    premises, hypotheses, groups = [], [], []
    for texts, embedding in zip(corpus.texts, corpus.embeddings):
        sim = embedding @ anchors.T
        retrieved = np.argsort(-sim, axis=0, kind="stable")[:TOP_K]
        for j, hypothesis in enumerate(HYPOTHESES):
            start = len(premises)
            premises.extend(texts[k] for k in retrieved[:, j])
            hypotheses.extend([hypothesis] * len(retrieved))
            groups.append(slice(start, len(premises)))
    check_start = len(premises)
    check_targets = np.tile([1, 0, 2], len(HYPOTHESES))
    for (positive, negative), hypothesis in zip(CHECKS, HYPOTHESES):
        premises.extend([positive, negative, "I took the bus to the appointment today."])
        hypotheses.extend([hypothesis] * 3)

    scores = nli_probabilities(premises, hypotheses)

    unsigned, signed, margins = [], [], []
    for group in groups:
        contrad, entails, neutral = scores[group].T
        mention = 1.0 - neutral
        direction = entails - contrad
        largest = np.argmax(np.abs(direction))
        common = [mention.mean(), mention.max()]
        unsigned.append(common + [np.abs(direction).mean(), np.abs(direction[largest])])
        signed.append(common + [direction.mean(), direction[largest]])
        if include_margins:
            support = np.maximum(entails - np.maximum(contrad, neutral), 0.0)
            denial = np.maximum(contrad - np.maximum(entails, neutral), 0.0)
            margins.append([support.max(), denial.max()])
    shape = (len(corpus.total), len(ANCHORS), 4)
    unsigned = np.array(unsigned).reshape(shape)
    signed = np.array(signed).reshape(shape)
    checks = np.column_stack([check_targets, scores[check_start:].argmax(axis=1)])
    result = (unsigned, signed, checks)
    saved = dict(pids=corpus.pids, unsigned=unsigned, signed=signed, checks=checks)
    if include_margins:
        margins = np.array(margins).reshape(len(corpus.total), len(ANCHORS), 2)
        saved["margins"] = margins
        result = (*result, margins)
    np.savez_compressed(cache_path, **saved)
    return result


class GlobalFeatures:
    def __init__(self, corpus):
        self.corpus = corpus
        n = len(corpus.total)
        large = load("edaic_large")
        extra = load("edaic_large_extra")
        chunks = load("edaic_large_chunks")
        long = load("edaic_large_long")
        pooled = load("edaic_large_pool")
        av = load("edaic_av")
        self.audio = load("edaic_w2v")["w2v"]
        utt = load("edaic_utt")
        self.text_embeddings = [v[valid > 0.5] for v, valid in zip(utt["U"], utt["mask"])]
        multiscale = [
            large["GP"], extra["c4"].reshape(n, -1), chunks["c10"].reshape(n, -1), chunks["tm"],
            long["GP"], long["chunk"].reshape(n, -1),
        ]
        self.before_tfidf = sum(x.shape[1] for x in multiscale)
        self.before_symptoms = self.before_tfidf + pooled["maxp"].shape[1] + pooled["topic"].shape[1]
        self.fixed = np.hstack([
            *multiscale, pooled["maxp"], pooled["topic"],
            load("edaic_m3")["ST"], av["audio"], av["visual"], load("edaic_stats_rich")["stats"],
        ]).astype(np.float64)

    def tfidf_view(self, train, indices):
        vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
        vectorizer.fit([self.corpus.documents[i] for i in train])
        tfidf = []
        for i in indices:
            embedding = self.text_embeddings[i]
            texts = self.corpus.texts[i][:len(embedding)]
            assert len(texts) == len(embedding)
            mass = np.asarray(vectorizer.transform(texts).sum(axis=1)).ravel()
            vector = mass @ embedding if mass.sum() > 1e-9 else np.zeros(1024)
            norm = np.linalg.norm(vector)
            tfidf.append(vector / norm if norm > 0.0 else vector)
        return np.stack(tfidf)

    def for_fold(self, train, evaluate):
        indices = np.r_[train, evaluate]
        tfidf = self.tfidf_view(train, indices)
        pca = PCA(n_components=128, random_state=0).fit(self.audio[train])
        values = np.column_stack([
            self.fixed[indices], tfidf, pca.transform(self.audio[indices]), self.corpus.mean[indices],
        ])
        scaled = StandardScaler().fit(values[:len(train)]).transform(values)
        scaled[:, -1024:] *= np.sqrt(8.0)
        return scaled[:len(train)], scaled[len(train):]


def global_predictions(features, corpus, train, evaluate, include_total=True):
    x, z = features.for_fold(train, evaluate)
    return predict_global_from_design(x, z, corpus.items[train], corpus.total[train], include_total)


def predict_global_from_design(x, z, observed_items, outcome, include_total=True):
    item_model = Ridge(alpha=1e4).fit(x, observed_items)
    item_pred = item_model.predict(z)
    if not include_total:
        return item_pred
    models = (PLSRegression(3, scale=False), PLSRegression(4, scale=False), Ridge(alpha=1e4))
    total = np.mean([m.fit(x, outcome).predict(z).ravel() for m in models], axis=0)
    return total, item_pred


def fit_gated_ridge(x, z, y, train_gate, evaluation_gate):
    """Fit g * (intercept + x @ coefficients), penalizing the slopes only."""
    gate_norm = train_gate @ train_gate
    if gate_norm == 0.0:
        return np.zeros(len(z))
    weighted = train_gate[:, None] * x
    weighted_mean = (train_gate @ weighted) / gate_norm
    target_mean = (train_gate @ y) / gate_norm
    model = Ridge(alpha=4.0, fit_intercept=False).fit(
        weighted - train_gate[:, None] * weighted_mean,
        y - train_gate * target_mean,
    )
    intercept = target_mean - weighted_mean @ model.coef_
    return evaluation_gate * (model.predict(z) + intercept)


def fit_direction_constrained_ridge(x, z, y):
    """Constrain the last two coefficients to preserve evidence direction."""
    from scipy.optimize import lsq_linear

    mean_x = x.mean(axis=0)
    mean_y = y.mean()
    width = x.shape[1]
    augmented_x = np.vstack([x - mean_x, 2.0 * np.eye(width)])
    augmented_y = np.r_[y - mean_y, np.zeros(width)]
    lower = np.full(width, -np.inf)
    lower[-2:] = 0.0
    result = lsq_linear(augmented_x, augmented_y, bounds=(lower, np.inf))
    if not result.success:
        raise RuntimeError(result.message)
    return mean_y + (z - mean_x) @ result.x


def corrected_items(features, train, evaluate, residual, gate=None, *, constrain_direction=False,
                    zero_anchored=False, sample_weight=None):
    assert residual.shape == (len(train), features.shape[1])
    if sample_weight is not None:
        assert sample_weight.shape == (len(train),) and gate is None and not constrain_direction and not zero_anchored
    correction = np.zeros((len(evaluate), features.shape[1]))
    for j in range(features.shape[1]):
        x, z = features[train, j], features[evaluate, j]
        scale = StandardScaler(with_mean=not zero_anchored).fit(x)
        norm = np.sqrt(x.shape[1])
        x, z = scale.transform(x) / norm, scale.transform(z) / norm
        if zero_anchored:
            assert gate is None and x.shape[1] == 2
            correction[:, j] = Ridge(alpha=4.0, fit_intercept=False, positive=True, tol=1e-9).fit(
                x, residual[:, j]).predict(z)
        elif constrain_direction:
            assert gate is None and x.shape[1] == 4
            correction[:, j] = fit_direction_constrained_ridge(x, z, residual[:, j])
        elif gate is None:
            correction[:, j] = Ridge(alpha=4.0).fit(x, residual[:, j], sample_weight=sample_weight).predict(z)
        else:
            correction[:, j] = fit_gated_ridge(x, z, residual[:, j], gate[train, j], gate[evaluate, j])
    return correction


def fit_fold(features, corpus, variants, train, evaluate, gates=None, *, include_raw_base=False,
             frozen_total=None, direction_constrained=(), zero_anchored=()):
    assert not np.intersect1d(train, evaluate).size
    oof = np.zeros_like(corpus.items[train])
    for a, b in KFold(5, shuffle=True, random_state=42).split(train):
        oof[b] = global_predictions(features, corpus, train[a], train[b], include_total=False)
    residual = corpus.items[train] - oof
    total, items = global_predictions(features, corpus, train, evaluate)
    if frozen_total is not None:
        maximum_difference = np.max(np.abs(total - frozen_total))
        np.testing.assert_allclose(total, frozen_total, atol=1e-5, rtol=0)
        print(f"Refitted versus frozen total prediction maximum absolute difference: {maximum_difference:.3g}",
              flush=True)
        total = frozen_total
    base_items = np.clip(items, 0, 3)
    predictions = {"reweighted_mean": (np.clip(total, 0, 24), base_items)}
    if include_raw_base:
        predictions["raw_base"] = (total, base_items)
    for name, x in variants.items():
        gate = None if gates is None else gates.get(name)
        correction = corrected_items(x, train, evaluate, residual, gate,
                                     constrain_direction=name in direction_constrained,
                                     zero_anchored=name in zero_anchored)
        pred = np.clip(items + correction, 0, 3)
        if gate is not None:
            fallback = gate[evaluate] == 0.0
            np.testing.assert_array_equal(pred[fallback], base_items[fallback])
        corrected_total = np.clip(total + (pred - base_items).sum(axis=1), 0, 24)
        predictions[name] = (corrected_total, pred)
    return predictions


def metrics(y, items, total_pred, item_pred):
    dy, dp = y - y.mean(), total_pred - total_pred.mean()
    ccc = 2 * np.mean(dy * dp) / (np.mean(dy**2 + dp**2) + (y.mean() - total_pred.mean())**2)
    return {
        "total_mae": float(np.abs(y - total_pred).mean()),
        "total_rmse": float(np.sqrt(np.mean((y - total_pred) ** 2))),
        "total_ccc": float(ccc),
        "item_macro_mae": float(np.abs(items - item_pred).mean()),
        "bias_phq8_ge10": float((total_pred - y)[y >= 10].mean()),
    }


def score_protocol(corpus, features, variants, name, pool, folds, *, gates=None, comparisons=None):
    predictions = {k: (np.full(len(corpus.total), np.nan), np.full_like(corpus.items, np.nan))
                   for k in ("reweighted_mean", *variants)}
    for i, (train, evaluate) in enumerate(folds, 1):
        print(f"{name}, fold {i}: train={len(train)}, evaluate={len(evaluate)}", flush=True)
        result = fit_fold(features, corpus, variants, train, evaluate, gates)
        for key, (total, item) in result.items():
            predictions[key][0][evaluate] = total
            predictions[key][1][evaluate] = item
    scores = {k: (total[pool], item[pool]) for k, (total, item) in predictions.items()}
    return summarize_predictions(corpus, name, pool, scores, comparisons)


def summarize_predictions(corpus, name, pool, scores, comparisons=None):
    y, items = corpus.total[pool], corpus.items[pool]
    assert all(np.isfinite(t).all() and np.isfinite(q).all() for t, q in scores.values())
    rows = [dict(protocol=name, model=k, n=len(pool), **metrics(y, items, *v)) for k, v in scores.items()]
    rng = np.random.default_rng(BOOT_SEED)
    bootstrap = rng.integers(0, len(pool), size=(5000, len(pool)))
    if comparisons is None:
        comparisons = [
            ("phq_centered", "reweighted_mean"), ("phq_centered", "misrouted_centered"),
            ("phq_centered", "random_centered_seed_mean"),
            ("nli_signed", "reweighted_mean"), ("nli_signed", "nli_unsigned"),
            ("combined", "reweighted_mean"),
        ]
    deltas = []
    for method, control in comparisons:
        p, q = scores[method]
        e = np.abs(y - p)
        ei = np.abs(items - q).mean(axis=1)
        controls = [scores[k] for k in scores if k.startswith("random_")] if control.startswith("random_") else [scores[control]]
        ce = np.mean([np.abs(y - total) for total, item in controls], axis=0)
        cei = np.mean([np.abs(items - item).mean(axis=1) for total, item in controls], axis=0)
        for metric, difference in (("total_mae", e - ce), ("item_macro_mae", ei - cei)):
            lo, hi = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975])
            deltas.append(dict(protocol=name, method=method, control=control, metric=metric,
                               difference=float(difference.mean()), ci_low=float(lo), ci_high=float(hi)))
    by_item = [
        dict(protocol=name, model=k, item=j + 1, mae=float(v))
        for k, (_, estimate) in scores.items() for j, v in enumerate(np.abs(items - estimate).mean(axis=0))
    ]
    return rows, deltas, by_item


def evaluation_protocols(corpus):
    dev = np.flatnonzero(corpus.split != "test")
    test = np.flatnonzero(corpus.split == "test")
    all_rows = np.arange(len(corpus.total))
    return [
        ("development_oof", dev, [(dev[a], dev[b]) for a, b in KFold(5, shuffle=True, random_state=2024).split(dev)]),
        ("official_test", test, [(dev, test)]),
        ("full_cohort_oof", all_rows, list(KFold(5, shuffle=True, random_state=2024).split(all_rows))),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-only", action="store_true", help="Precompute local NLI features.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    anchors = encode_anchors()
    unsigned, signed, checks = evidence_features(corpus, anchors)
    check_report = {
        str(label): {"correct": int(np.sum((checks[:, 0] == i) & (checks[:, 1] == i))),
                     "total": int(np.sum(checks[:, 0] == i))}
        for i, label in enumerate(("denial", "affirmation", "neutral"))
    }
    print("Synthetic sanity checks (not gold transcript annotations):", check_report, flush=True)
    if args.features_only:
        return
    centered = pool_centered(corpus, anchors)
    variants = {
        "phq_centered": centered, "misrouted_centered": np.roll(centered, 1, axis=1),
        "nli_unsigned": unsigned, "nli_signed": signed,
        "combined": np.concatenate([centered, signed], axis=2),
    }
    for seed in RANDOM_SEEDS:
        random = np.random.default_rng(seed).normal(size=anchors.shape).astype(np.float32)
        random /= np.linalg.norm(random, axis=1, keepdims=True)
        variants[f"random_{seed}"] = pool_centered(corpus, random)
    assert np.max(np.abs(pool_centered(corpus, np.zeros_like(anchors)))) < 2e-7

    features = GlobalFeatures(corpus)
    rows, deltas, by_item = [], [], []
    for name, pool, folds in evaluation_protocols(corpus):
        table, comparisons, items = score_protocol(corpus, features, variants, name, pool, folds)
        random_rows = pd.DataFrame(table).loc[lambda df: df["model"].str.startswith("random_")]
        mean = random_rows.mean(numeric_only=True).to_dict()
        table.append(dict(protocol=name, model="random_centered_seed_mean", **mean))
        rows.extend(table)
        deltas.extend(comparisons)
        by_item.extend(items)
        print(pd.DataFrame(table).round(4).to_string(index=False), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
        pd.DataFrame(deltas).to_csv(OUT / "paired_differences.csv", index=False)
        pd.DataFrame(by_item).to_csv(OUT / "item_mae.csv", index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "nli_top_k": TOP_K,
        "synthetic_checks": check_report,
        "loss_difference_sign": "candidate minus reference",
        "intervals": "5000 paired participant bootstrap resamples conditional on fitted models",
        "random_baseline": "mean participant-level absolute errors across five seeds",
        "cohort_overlap": "The full-cohort OOF protocol includes the official subset.",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
