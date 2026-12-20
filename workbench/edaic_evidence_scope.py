"""Test a target-turn scope filter with fixed contextual symptom direction."""

import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from transformers import AutoTokenizer

from edaic_context_abstention import OUT as ABSTENTION_OUT, read_posteriors, summarize
from edaic_evidence_context import (
    MAX_PAIR_TOKENS, contextual_premise, recent_hypothesis, retrieval_inputs, synthetic_inputs,
)
from edaic_item_evidence_prototype import (
    CHECKS, HYPOTHESES, NLI, TOP_K, Corpus, GlobalFeatures, encode_anchors, fit_fold, metrics,
    nli_probabilities,
)
from edaic_v8_fusion_oof import SEEDS, compare_repeats


OUT = ABSTENTION_OUT.parent / "evidence_scope"
BASE = "reweighted_mean"
REFERENCE = "zero_anchored"
ARMS = (REFERENCE, "neutral_damping", "scope_soft", "scope_hard", "explicit_cues")
SCOPE_QUERIES = (
    "The speaker is describing somebody else's experience.",
    "The speaker is only describing an experience from the distant past.",
)
OTHER = re.compile(
    r"\b(?:my|our)\s+(?:[\w'-]+\s+){0,2}"
    r"(?:sister|brother|mother|father|cousin|friend|partner|wife|husband|son|daughter|roommate)"
    r"\s+(?:told|said|mentioned|explained|reported|described)\b", re.I,
)
REMOTE = re.compile(
    r"\b(?:years? ago|when i was (?:a child|a kid|a teenager|younger|in school)|"
    r"back in (?:high school|college|my childhood))\b", re.I,
)
CURRENT_SELF = re.compile(
    r"\b(?:i|i'm|i've|me|myself)\b[^.!?;]{0,75}\b(?:now|lately|these days|still|again|currently)\b|"
    r"\b(?:now|lately|these days|currently)\b[^.!?;]{0,35}\b(?:i|i'm|i've|me|myself)\b", re.I,
)
OWN_CONTENT = re.compile(r"(?:^|[.!?;]\s*)i\b(?!\s+(?:heard|was told|was listening|found out)\b)", re.I)


def cue_excludes(text):
    if CURRENT_SELF.search(text):
        return False
    return bool(REMOTE.search(text) or (OTHER.search(text) and not OWN_CONTENT.search(text)))


def exclusion_strength(probabilities):
    denial, support, neutral = probabilities.transpose(2, 0, 1)
    return np.maximum(support - np.maximum(denial, neutral), 0).max(axis=1)


def gate_weights(direction_probabilities, scope_probabilities, cues):
    exclude = exclusion_strength(scope_probabilities)
    dtype = direction_probabilities.dtype
    return {
        REFERENCE: np.ones(len(exclude), dtype=dtype),
        "neutral_damping": 1.0 - direction_probabilities[:, 2],
        "scope_soft": 1.0 - exclude,
        "scope_hard": (exclude == 0.0).astype(dtype),
        "explicit_cues": (~cues).astype(dtype),
    }


def newer_probes():
    episodes = (
        "lost interest in my hobbies", "felt down and hopeless", "could barely sleep",
        "felt exhausted all day", "lost my appetite", "felt like a failure",
        "couldn't concentrate on anything", "could hardly sit still",
    )
    other_episodes = (
        "lost interest in her hobbies", "felt down and hopeless", "could barely sleep",
        "felt exhausted all day", "lost her appetite", "felt like a failure",
        "couldn't concentrate on anything", "could hardly sit still",
    )
    rows = []
    for j, ((affirm, deny), own, other) in enumerate(zip(CHECKS, episodes, other_episodes)):
        rows.extend((j, kind, target, "", "", label) for kind, target, label in (
            ("third_person_only", f"My cousin mentioned that she {other}. She was talking about herself.", 2),
            ("third_person_indirect", f"At dinner I heard that a colleague {other}. That surprised me.", 2),
            ("remote_only", f"Back in high school, I {own}. That period ended long ago.", 2),
            ("remote_indirect", f"At the time, before I graduated, I {own}. It was a very different chapter of my life.", 2),
            ("hypothetical", f"If I {own}, I would bring it up with my doctor.", 2),
            ("past_then_current", f"Years ago I {own}. It is happening to me again now. {affirm}", 1),
            ("past_then_resolved", f"Years ago I {own}. These days I am doing better. {deny}", 0),
            ("other_then_current", f"My cousin told me that she {other}. I have the same problem now. {affirm}", 1),
        ))
    return rows


def scope_probabilities(targets):
    unique = list(dict.fromkeys(targets))
    print(f"Scope on {len(unique)} unique target turns", flush=True)
    scores = nli_probabilities([text for text in unique for _ in SCOPE_QUERIES],
                               list(SCOPE_QUERIES) * len(unique))
    lookup = dict(zip(unique, scores.reshape(-1, len(SCOPE_QUERIES), 3)))
    return np.stack([lookup[text] for text in targets])


def retrieval_targets(corpus, *, locations=None):
    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES))
    budget = MAX_PAIR_TOKENS - max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget -= tokenizer.num_special_tokens_to_add(pair=True)
    target, _, items, groups = retrieval_inputs(corpus, np.arange(len(corpus.pids)), encode_anchors(), tokenizer, budget,
                                               locations=locations)
    assert all(group.stop - group.start == TOP_K for group in groups)
    return target, items, tokenizer, budget


def collect(corpus):
    path = OUT / "scope_inputs.npz"
    if path.exists():
        with np.load(path) as archived:
            np.testing.assert_array_equal(archived["pids"], corpus.pids)
            return {k: archived[k] for k in archived.files if k != "pids"}
    target, _, tokenizer, budget = retrieval_targets(corpus)
    direction, old_probe = read_posteriors(corpus)
    assert len(direction) == len(target)
    newer = newer_probes()
    extra = nli_probabilities(
        [contextual_premise(tokenizer, text, prev, foll, budget) for _, _, text, prev, foll, _ in newer],
        [HYPOTHESES[j] for j, *_ in newer],
    )
    probe_lines = [r[2] for r in synthetic_inputs() + newer]
    all_targets = target + probe_lines
    scope = scope_probabilities(all_targets)
    cues = np.array([cue_excludes(text) for text in all_targets])
    result = dict(direction=direction, scope=scope[:len(target)], cues=cues[:len(target)],
                  probe_direction=np.concatenate((old_probe, extra)), probe_scope=scope[len(target):],
                  probe_cues=cues[len(target):])
    np.savez_compressed(path, pids=corpus.pids, **result)
    return result


def probe_audit(data):
    probabilities = data["probe_direction"]
    weights = gate_weights(probabilities, data["probe_scope"], data["probe_cues"])
    sign = np.array([-1, 1, 0])[probabilities.argmax(axis=1)]
    raw_strength = np.abs(probabilities[:, 1] - probabilities[:, 0])
    rows = []
    for k, (j, kind, _, _, _, label) in enumerate(synthetic_inputs() + newer_probes()):
        for arm, gate in weights.items():
            expected = (-1, 1, 0)[label]
            predicted = sign[k] if gate[k] > 0 else 0
            rows.append(dict(model=arm, panel="original" if k < 64 else "additional", item=j + 1,
                             case_type=kind, expected=expected, predicted=predicted,
                             filtered=int(gate[k] == 0), weight=gate[k],
                             directional_strength=raw_strength[k] * gate[k], correct=int(predicted == expected)))
    return pd.DataFrame(rows)


def fold_predictions(corpus, variants, *, fixed_training=None):
    pool = np.arange(len(corpus.pids))
    features = GlobalFeatures(corpus)
    scores, all_predictions = [], []
    for seed in SEEDS:
        rows = {model: (np.full(len(pool), np.nan), np.full_like(corpus.items, np.nan))
                for model in (BASE, *variants)}
        for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(pool), 1):
            print(f"seed={seed}, fold={fold}", flush=True)
            fold_variants = variants.copy()
            for name, reference in (fixed_training or {}).items():
                fold_variants[name] = variants[name].copy()
                fold_variants[name][train] = variants[reference][train]
            runs = fit_fold(features, corpus, fold_variants, train, test, zero_anchored=tuple(variants))
            for model, (total, items) in runs.items():
                rows[model][0][test], rows[model][1][test] = total, items
        assert all(np.isfinite(total).all() and np.isfinite(items).all() for total, items in rows.values())
        all_predictions.append(rows)
        for model, (total, items) in rows.items():
            if model in variants:
                no_evidence = (variants[model] == 0).all(axis=-1)
                np.testing.assert_array_equal(items[no_evidence], rows[BASE][1][no_evidence])
            scores.append(dict(seed=seed, model=model, n=len(pool), **metrics(corpus.total, corpus.items, total, items)))
    return pd.DataFrame(scores), {model: tuple(np.stack([p[model][i] for p in all_predictions]) for i in range(2))
                                  for model in (BASE, *variants)}


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    data = collect(corpus)
    probes = probe_audit(data)
    probes.to_csv(OUT / "synthetic_probes.csv", index=False)
    compact = probes.groupby(["panel", "model", "case_type", "expected"], sort=False).agg(
        correct=("correct", "sum"), n=("correct", "size"), filtered=("filtered", "sum"),
        mean_strength=("directional_strength", "mean")).reset_index()
    compact.to_csv(OUT / "probe_summary.csv", index=False)
    probabilities = data["direction"]
    signed = probabilities[:, 1] - probabilities[:, 0]
    weights = gate_weights(probabilities, data["scope"], data["cues"])
    variants = {name: summarize((signed * weight).reshape(len(corpus.pids), len(HYPOTHESES), TOP_K), balanced=False)
                for name, weight in weights.items()}
    by_seed, predictions = fold_predictions(corpus, variants)
    reference = pd.read_csv(ABSTENTION_OUT / "by_seed.csv")
    reference = reference[reference.model.isin((BASE, REFERENCE))].set_index(["seed", "model"])
    np.testing.assert_allclose(by_seed.set_index(["seed", "model"]).loc[reference.index], reference, atol=1e-9, rtol=0)
    pairs = [(arm, REFERENCE) for arm in ARMS[1:]] + [("scope_soft", "neutral_damping")]
    comparisons = compare_repeats(corpus, predictions, pairs)
    summary = by_seed.drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    scope_audit = pd.DataFrame([dict(model=arm, turns=len(gate), fully_suppressed=int((gate == 0).sum()),
                                    modified=int((gate < 1.0).sum()), mean_weight=gate.mean(),
                                    zero_direction_pairs=int((variants[arm] == 0).all(axis=-1).sum()))
                                for arm, gate in weights.items()])
    for name, table in (("by_seed", by_seed), ("summary", summary), ("paired_differences", comparisons),
                        ("scope_audit", scope_audit)):
        table.to_csv(OUT / (name + ".csv"), index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "n": len(corpus.pids), "folds": 5, "seeds": SEEDS, "top_k": TOP_K,
        "direction": "Frozen DeBERTa support minus denial probability on the existing contextual inputs.",
        "scope": "Two frozen NLI queries on the target turn alone; use the largest positive entailment margin.",
        "queries": SCOPE_QUERIES, "soft": "Multiply direction by one minus exclusion strength.",
        "hard": "Set direction to zero if exclusion has any positive entailment margin.",
        "controls": "No gate, generic NLI neutral damping, and conservative lexical scope rules.",
        "probes": "64 previous and 64 additional authored examples. The additional examples are not independent clinical data.",
        "bootstrap": "Participant paired resampling conditional on split assignments and fitted models.",
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)
    print(comparisons.round(4).to_string(index=False), flush=True)
    print(scope_audit.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
