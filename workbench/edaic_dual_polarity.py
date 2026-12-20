"""Compare explicit support/absence hypotheses with matched two-prompt controls."""

import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from edaic_context_abstention import OUT as ABSTENTION_OUT, neutral_margin, read_posteriors, summarize
from edaic_evidence_context import MAX_PAIR_TOKENS, contextual_premise, recent_hypothesis, retrieval_inputs, synthetic_inputs
from edaic_evidence_order import CURRENT
from edaic_evidence_scope import BASE, fold_predictions
from edaic_item_evidence_prototype import HYPOTHESES, NLI, TOP_K, Corpus, encode_anchors, nli_probabilities
from edaic_v8_fusion_oof import SEEDS, compare_repeats


OUT = ABSTENTION_OUT.parent / "dual_polarity"
LEGACY = "zero_anchored"
BASELINE = "matched_single_positive"
POSITIVE = (
    "I enjoy my usual activities less than before.",
    "I have been feeling sad or hopeless.",
    "I have problems with my sleep.",
    "I feel exhausted or low in energy.",
    "I have an unusually poor appetite or eat much more than usual.",
    "I think I am a failure or have let others down.",
    "It is hard for me to stay focused.",
    "I have been unusually slowed down or restless.",
)
ABSENCE = (
    "I still enjoy and take interest in my usual activities.",
    "I have not been feeling down or hopeless.",
    "I sleep normally and have no trouble sleeping.",
    "I have my usual energy and do not feel unusually tired.",
    "My appetite and eating habits are normal for me.",
    "I feel okay about myself and do not see myself as a failure.",
    "I can concentrate without difficulty.",
    "I move at my normal pace and do not feel restless.",
)
PROBE_CUES = (
    ("Nothing I used to look forward to feels fun anymore.", "I am just as eager to do my hobbies as before."),
    ("Most days I feel low and see no hope for things getting better.", "My mood has been good and I feel hopeful."),
    ("I wake up repeatedly at night and then lie awake for hours.", "I have been falling asleep easily and staying asleep."),
    ("Even before lunch I feel worn out and have no energy left.", "I have felt rested and had enough energy for my usual day."),
    ("I hardly want to eat anything now, even when it is time for dinner.", "I am eating as usual and my appetite has been fine."),
    ("I keep blaming myself and thinking that I have let everyone down.", "I feel good about myself and do not blame myself or feel like a failure."),
    ("I keep losing track of what I am reading after a sentence or two.", "I can read and work without losing my focus."),
    ("I have felt so restless lately that I pace instead of being able to sit still.", "I have been able to sit quietly and move at my normal speed."),
)


def probes():
    known = [("previous", *r) for r in synthetic_inputs()]
    for item, ((deny, affirm), (implicit_affirm, implicit_deny)) in enumerate(zip(CURRENT, PROBE_CUES)):
        known.extend(("additional", item, name, text, prev, "", expected)
                     for name, text, prev, expected in (
            ("independent_direct", affirm, "", 1),
            ("independent_direct", deny, "", 0),
            ("paraphrased_current", implicit_affirm, "", 1),
            ("paraphrased_current", implicit_deny, "", 0),
            ("context_short_affirm", "Yes, quite a lot lately.", f"You asked about this statement: {HYPOTHESES[item]}", 1),
            ("context_short_deny", "No, not at all these days.", f"You asked about this statement: {HYPOTHESES[item]}", 0),
            ("hypothetical", f'If someone said "{affirm}" then they might need some help.', "", 2),
            ("personal_history", f'Years ago I told my doctor, "{affirm}". That was a different period of my life.', "", 2),
            ("third_person", f'My friend said, "{affirm}". That was how my friend felt.', "", 2),
            ("topic_without_claim", f'I saw the sentence "{affirm}" in a questionnaire. I have not answered it yet.', "", 2),
            ("uncertainty", "I am not sure whether that applies to me right now.", f"You asked about this statement: {HYPOTHESES[item]}", 2),
        ))
    return known


def trim_shared(tokenizer, text, budget):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= budget:
        return text
    limit = budget
    shortened = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
    while len(tokenizer.encode(shortened, add_special_tokens=False)) > budget:
        limit -= 1
        shortened = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
    return shortened


def posteriors(corpus):
    cache = OUT / "posterior_inputs.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["pids"], corpus.pids)
            return {k: stored[k] for k in stored.files if k != "pids"}
    tokenizer = AutoTokenizer.from_pretrained(NLI, local_files_only=True)
    templates = (*HYPOTHESES, *map(recent_hypothesis, HYPOTHESES), *POSITIVE, *ABSENCE)
    budget = MAX_PAIR_TOKENS - max(len(tokenizer.encode(h, add_special_tokens=False)) for h in templates)
    budget -= tokenizer.num_special_tokens_to_add(pair=True)
    _, context, items, groups = retrieval_inputs(corpus, np.arange(len(corpus.pids)), encode_anchors(), tokenizer, budget)
    assert all(group.stop - group.start == TOP_K for group in groups)
    examples = probes()
    probe_texts = [contextual_premise(tokenizer, text, before, after, budget)
                   for _, _, _, text, before, after, _ in examples]
    source_text = context + probe_texts
    premises = [trim_shared(tokenizer, text, budget) for text in source_text]
    ids = items + [j for _, j, *_ in examples]
    scores = {label: nli_probabilities(premises, [hypotheses[j] for j in ids])
              for label, hypotheses in (("positive", HYPOTHESES), ("paraphrase", POSITIVE), ("absence", ABSENCE))}
    scores.update(budget=budget, real_rows=len(context), truncated_real=sum(
        a != b for a, b in zip(context, premises[:len(context)])))
    np.savez_compressed(cache, pids=corpus.pids, **scores)
    return scores


def signed_direction(probs):
    return probs[:, 1] - probs[:, 0]


def entailment_gap(probs):
    return np.maximum(probs[:, 1] - np.maximum(probs[:, 0], probs[:, 2]), 0)


def variants(scores):
    affirmative, paraphrase, absence = (scores[k] for k in ("positive", "paraphrase", "absence"))
    two_positive = 0.5 * (affirmative + paraphrase)
    mirrored = 0.5 * (affirmative + absence[:, (1, 0, 2)])
    contrast = entailment_gap(affirmative) - entailment_gap(absence)
    continuous = {
        BASELINE: signed_direction(affirmative),
        "two_positive_paraphrases": signed_direction(two_positive),
        "dual_polarity_mirror": signed_direction(mirrored),
        "dual_polarity_entailment": contrast,
        "two_positive_abstaining": neutral_margin(two_positive),
    }
    discrete = {k: np.sign(v).astype(int) for k, v in (
        (BASELINE, neutral_margin(affirmative)), ("two_positive_paraphrases", neutral_margin(two_positive)),
        ("dual_polarity_mirror", neutral_margin(mirrored)), ("dual_polarity_entailment", contrast),
        ("two_positive_abstaining", neutral_margin(two_positive)),
    )}
    return continuous, discrete


def audit_probes(decisions, first_probe):
    rows = []
    for name, estimates in decisions.items():
        for probe_index, ((panel, item, kind, _, _, _, category), predicted) in enumerate(
                zip(probes(), estimates[first_probe:])):
            gold = (-1, 1, 0)[category]
            rows.append(dict(model=name, panel=panel, item=item + 1, probe=probe_index + 1, case_type=kind,
                             expected=gold, predicted=int(predicted), correct=int(gold == predicted)))
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["model", "panel", "expected"], sort=False).agg(
        correct=("correct", "sum"), n=("correct", "size")).reset_index()
    return frame, summary


def main():
    OUT.mkdir(exist_ok=True)
    corpus = Corpus()
    data = posteriors(corpus)
    first_probe = int(data["real_rows"])
    continuous, decisions = variants(data)
    frame, grouped = audit_probes(decisions, first_probe)
    frame.to_csv(OUT / "synthetic_probes.csv", index=False)
    grouped.to_csv(OUT / "probe_summary.csv", index=False)
    print(grouped.to_string(index=False), flush=True)
    original, _ = read_posteriors(corpus)
    continuous[LEGACY] = signed_direction(original)
    shape = (len(corpus.pids), len(HYPOTHESES), TOP_K)
    features = {name: summarize(scores[:first_probe].reshape(shape), balanced=False)
                for name, scores in continuous.items()}
    by_seed, predictions = fold_predictions(corpus, features)
    reference = pd.read_csv(ABSTENTION_OUT / "by_seed.csv")
    reference = reference[reference.model.isin((BASE, LEGACY))].set_index(["seed", "model"])
    np.testing.assert_allclose(by_seed.set_index(["seed", "model"]).loc[reference.index], reference, atol=1e-9, rtol=0)
    comparisons = compare_repeats(corpus, predictions, [
        (BASELINE, LEGACY), ("two_positive_paraphrases", BASELINE),
        ("dual_polarity_mirror", BASELINE), ("dual_polarity_mirror", "two_positive_paraphrases"),
        ("dual_polarity_entailment", BASELINE), ("dual_polarity_entailment", "two_positive_abstaining"),
    ])
    summary = by_seed.drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    for name, table in (("by_seed", by_seed), ("summary", summary), ("paired_differences", comparisons)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "participants": len(corpus.pids), "folds": 5, "seeds": SEEDS, "retrieved_pairs": first_probe,
        "budget": int(data["budget"]), "overlong_real_premises_truncated": int(data["truncated_real"]),
        "hypotheses": {"symptom": HYPOTHESES, "positive_paraphrase": POSITIVE, "explicit_absence": ABSENCE},
        "mirrored": "Average the direct posterior and the absence posterior with entailment and contradiction exchanged.",
        "entailment": "Positive entailment margin for the symptom minus positive entailment margin for explicit absence.",
        "comparison": "Identical retrieved segments, context budget, and two downstream item features. Two-prompt arms have equal inference counts.",
        "scope": "Existing cohort and authored diagnostics. No human evidence annotations and no new independent cohort.",
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)
    print(comparisons.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
