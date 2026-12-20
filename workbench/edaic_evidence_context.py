"""Compare context windows and PHQ-8 temporal scope using development folds only."""

import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from edaic_item_evidence_prototype import (
    CHECKS,
    HYPOTHESES,
    NLI,
    OUT as PREVIOUS_OUT,
    TOP_K,
    Corpus,
    GlobalFeatures,
    encode_anchors,
    evaluation_protocols,
    nli_probabilities,
    score_protocol,
)


OUT = PREVIOUS_OUT.parent / "evidence_context"
NEIGHBOR_TOKENS = 16
MAX_PAIR_TOKENS = 112
ARMS = {
    "nli_signed": (False, False),
    "adjacent_context": (True, False),
    "two_week_hypothesis": (False, True),
    "context_and_two_weeks": (True, True),
}
COMPARISONS = [
    ("nli_signed", "reweighted_mean"),
    ("adjacent_context", "nli_signed"),
    ("adjacent_context", "reweighted_mean"),  # Exploratory follow-up contrast.
    ("two_week_hypothesis", "nli_signed"),
    ("context_and_two_weeks", "nli_signed"),
    ("context_and_two_weeks", "adjacent_context"),
    ("context_and_two_weeks", "two_week_hypothesis"),
]
HISTORICAL = (
    "Years ago I stopped enjoying my hobbies.",
    "When I was much younger, I felt down and hopeless.",
    "Many years ago I often woke up and could not get back to sleep.",
    "Years ago I used to feel exhausted and had no energy.",
    "During an illness years ago, I lost my appetite.",
    "As a teenager, I considered myself a failure.",
    "Years ago I had trouble focusing when I read.",
    "When I was a child, I could hardly sit still.",
)


def recent_hypothesis(text):
    return "In the past two weeks, " + text


def contextual_premise(tokenizer, target, previous, following, budget):
    """Fit neighbors around the intact target, in chronological order."""
    return "\n".join(part for part in contextual_parts(tokenizer, target, previous, following, budget) if part)


def contextual_parts(tokenizer, target, previous, following, budget):
    """Return the retained neighbors separately for matched context ablations."""
    target_tokens = len(tokenizer.encode(target, add_special_tokens=False))
    if target_tokens >= budget:
        return "", target, ""
    before = tokenizer.encode(previous, add_special_tokens=False)[-NEIGHBOR_TOKENS:] if previous else []
    after = tokenizer.encode(following, add_special_tokens=False)[:NEIGHBOR_TOKENS] if following else []
    while before or after:
        parts = (tokenizer.decode(before, skip_special_tokens=True), target,
                 tokenizer.decode(after, skip_special_tokens=True))
        premise = "\n".join(p for p in parts if p)
        if len(tokenizer.encode(premise, add_special_tokens=False)) <= budget:
            assert target in premise
            return parts
        if len(before) >= len(after):
            before = before[1:]
        else:
            after = after[:-1]
    return "", target, ""


def retrieval_inputs(corpus, dev, anchors, tokenizer, budget, *, locations=None):
    short, with_context, items, groups = [], [], [], []
    for i in dev:
        texts = corpus.texts[i]
        similarity = corpus.embeddings[i] @ anchors.T
        ranked = np.argsort(-similarity, axis=0, kind="stable")[:TOP_K]
        windows = {
            int(t): contextual_premise(tokenizer, texts[t], texts[t - 1] if t > 0 else "",
                                       texts[t + 1] if t + 1 < len(texts) else "", budget)
            for t in np.unique(ranked)
        }
        for j in range(len(HYPOTHESES)):
            start = len(short)
            turns = ranked[:, j]
            short.extend(texts[t] for t in turns)
            with_context.extend(windows[t] for t in turns)
            items.extend([j] * len(turns))
            if locations is not None:
                locations.extend((int(i), int(t)) for t in turns)
            groups.append(slice(start, len(short)))
    return short, with_context, items, groups


def synthetic_inputs():
    probes = []
    for j, ((affirm, deny), historical) in enumerate(zip(CHECKS, HISTORICAL)):
        prompt = f"Consider this statement about the last two weeks: {HYPOTHESES[j]}"
        probes.extend([
            (j, "direct", affirm, "", "", 1),
            (j, "direct", deny, "", "", 0),
            (j, "direct", "I took the bus to the appointment today.", "", "", 2),
            (j, "context_affirm", "Yes, that's been happening nearly every day.", prompt, "", 1),
            (j, "context_deny", "No, that hasn't been happening to me.", prompt, "", 0),
            (j, "history_only", historical, "", "", 2),
            (j, "resolved", deny, historical, "", 0),
            (j, "other_person", f'My sister told me, "{affirm}"', "", "", 2),
        ])
    return probes


def signed_features(probabilities, groups):
    rows = []
    for group in groups:
        contradiction, entailment, neutral = probabilities[group].T
        mention = 1.0 - neutral
        direction = entailment - contradiction
        rows.append([mention.mean(), mention.max(), direction.mean(), direction[np.abs(direction).argmax()]])
    return np.array(rows).reshape(-1, len(HYPOTHESES), 4)


def build_features(corpus, dev, anchors):
    cache = OUT / "context_features.npz"
    if cache.exists():
        with np.load(cache) as stored:
            np.testing.assert_array_equal(stored["pids"], corpus.pids[dev])
            return {k: stored[k] for k in ARMS}

    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    recent = tuple(map(recent_hypothesis, HYPOTHESES))
    max_hypothesis = max(len(tokenizer.encode(h, add_special_tokens=False)) for h in (*HYPOTHESES, *recent))
    budget = MAX_PAIR_TOKENS - max_hypothesis - tokenizer.num_special_tokens_to_add(pair=True)
    short, context, retrieval_items, groups = retrieval_inputs(corpus, dev, anchors, tokenizer, budget)
    print(f"{len(short)} identical retrieved pairs per variant", flush=True)
    probes = synthetic_inputs()
    premises, hypotheses, sections = [], [], {}
    for name, (use_context, use_recent) in ARMS.items():
        start = len(premises)
        templates = recent if use_recent else HYPOTHESES
        if name != "nli_signed":
            premises.extend(context if use_context else short)
            hypotheses.extend(templates[j] for j in retrieval_items)
        stop = len(premises)
        for j, _, target, previous, following, _ in probes:
            premise = contextual_premise(tokenizer, target, previous, following, budget) if use_context else target
            premises.append(premise)
            hypotheses.append(templates[j])
        sections[name] = (slice(start, stop), slice(stop, len(premises)))
    scores = nli_probabilities(premises, hypotheses)
    with np.load(PREVIOUS_OUT / "nli_features.npz") as previous:
        np.testing.assert_array_equal(previous["pids"], corpus.pids)
        features = {"nli_signed": previous["signed"][dev]}
    labels = ("deny", "affirm", "neutral")
    columns = []
    for name, (features_slice, probe_slice) in sections.items():
        if name != "nli_signed":
            features[name] = signed_features(scores[features_slice], groups)
        for (j, kind, target, _, _, label), prediction in zip(probes, scores[probe_slice].argmax(axis=1)):
            columns.append(dict(model=name, item=j + 1, case_type=kind, expected=labels[label],
                                predicted=labels[prediction], correct=int(label == prediction)))
    probe_table = pd.DataFrame(columns)
    probe_table.to_csv(OUT / "synthetic_probes.csv", index=False)
    print(probe_table.groupby(["model", "case_type"]).correct.agg(["sum", "count"]).to_string(), flush=True)
    (OUT / "settings.json").write_text(json.dumps({
        "pairs_per_arm": len(short), "target_turn_unchanged_when_context_added": True,
        "context_tokens_per_neighbor": NEIGHBOR_TOKENS,
        "pairs_with_neighbor_context": sum(a != b for a, b in zip(short, context)),
        "same_top_k_retrieval": TOP_K,
        "inference_scope": "Development participants only. Temporal scope is modified in the hypothesis.",
        "synthetic_cases": len(probes),
    }, indent=2), encoding="utf-8")
    np.savez_compressed(cache, pids=corpus.pids[dev], **features)
    return features


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    protocol, dev, folds = evaluation_protocols(corpus)[0]
    assert protocol == "development_oof" and np.all(corpus.split[dev] != "test")
    subset = build_features(corpus, dev, encode_anchors())
    variants = {}
    for key, x in subset.items():
        values = np.full((len(corpus.total), *x.shape[1:]), np.nan, dtype=x.dtype)
        values[dev] = x
        variants[key] = values
    scores, deltas, items = score_protocol(
        corpus, GlobalFeatures(corpus), variants, protocol, dev, folds, comparisons=COMPARISONS)
    prior = pd.read_csv(PREVIOUS_OUT / "metrics.csv").set_index(["protocol", "model"])
    for row in scores:
        if row["model"] in {"reweighted_mean", "nli_signed"}:
            for metric in ("total_mae", "total_ccc", "item_macro_mae"):
                np.testing.assert_allclose(row[metric], prior.loc[protocol, row["model"]][metric], rtol=0, atol=1e-10)
    for name, values in (("metrics", scores), ("paired_differences", deltas), ("item_mae", items)):
        pd.DataFrame(values).to_csv(OUT / (name + ".csv"), index=False)
    print(pd.DataFrame(scores).round(4).to_string(index=False))
    print(pd.DataFrame(deltas).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
