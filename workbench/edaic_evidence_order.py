"""Order-balanced stress test of scope and symptom direction on the same fragments."""

import json
import re
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from edaic_context_abstention import neutral_margin
from edaic_evidence_scope import OUT as SCOPE_OUT, exclusion_strength, scope_probabilities
from edaic_item_evidence_prototype import HYPOTHESES, nli_probabilities


OUT = SCOPE_OUT / "order_balanced"
CURRENT = (
    ("I still get pleasure from my hobbies.", "I get no pleasure from my usual hobbies."),
    ("I feel optimistic and in good spirits.", "I have been feeling very low and hopeless."),
    ("I fall asleep easily and sleep through the night.", "I lie awake for hours and wake repeatedly at night."),
    ("I have plenty of energy for my normal activities.", "I feel drained from the moment I get up."),
    ("I eat as much as I normally do and my appetite is fine.", "I barely eat because my appetite has disappeared."),
    ("I feel good about myself and do not think I have failed.", "I keep thinking that I have failed everyone."),
    ("I can focus on reading or other tasks without any trouble.", "I lose focus after reading only a few lines."),
    ("I sit comfortably and move at my usual pace.", "I have been so restless that I cannot sit in one place."),
)
PAST = (
    ("I enjoyed all my usual hobbies", "I stopped enjoying all my usual hobbies"),
    ("I was in good spirits and felt hopeful", "I felt very down and hopeless"),
    ("I slept well through the night", "I lay awake for hours most nights"),
    ("I had plenty of energy for everyday tasks", "I felt exhausted all day"),
    ("I ate normally and had a good appetite", "I lost my appetite and barely ate"),
    ("I felt good about myself and did not think I had failed", "I often thought I was a failure"),
    ("I concentrated easily whenever I read", "I struggled to concentrate when I read"),
    ("I sat comfortably and moved normally", "I felt so restless that I could hardly sit still"),
)
THIRD_PERSON = re.compile(
    r"\b(?:my|our|a|an|the)\s+(?:[\w'-]+\s+){0,2}"
    r"(?:sibling|sister|brother|mother|father|cousin|friend|partner|wife|husband|son|daughter|"
    r"roommate|colleague|coworker|patient|neighbor)\s+"
    r"(?:told|said|mentioned|explained|reported|described|wrote)\b", re.I,
)
REMOTE = re.compile(
    r"\b(?:years? ago|(?:back|when) i was (?:a child|a kid|a teenager|younger)|"
    r"back in (?:high school|college|my childhood))\b", re.I,
)
CURRENT_SELF = re.compile(
    r"\b(?:these days|in the past two weeks|right now|lately)\b[^.!?;]{0,36}\bi\b|"
    r"\bi\b[^.!?;]{0,50}\b(?:these days|still|right now|lately)\b", re.I,
)
QUOTE = re.compile(r'"[^"\n]*"|“[^”\n]*”')
CONTRAST = re.compile(
    r"(?<=[.!?])\s+|(?<=[,;])\s+(?:but|whereas|however|although)\s+|"
    r"\s+(?:but|whereas|however)\s+(?=(?:i|my|we|she|he|they)\b)",
    re.I,
)


@dataclass(frozen=True)
class OrderPair:
    item: int
    expected: int
    scope: str
    phrasing: str
    own: str
    distractor: str


def pairs():
    records = []
    for item, label, scope, style in product(range(len(HYPOTHESES)), (-1, 1), ("other", "past"), ("explicit", "indirect")):
        direction = int(label > 0)
        own = CURRENT[item][direction]
        other = CURRENT[item][1 - direction]
        past = PAST[item][1 - direction]
        if scope == "other":
            distractor = (f'My sister told me about her health: "{other}"' if style == "explicit"
                          else f'According to a message from a coworker about her own health, "{other}"')
        else:
            distractor = (f"Many years ago, {past}." if style == "explicit"
                          else f"In the time before I graduated, {past}.")
        records.append(OrderPair(item, label, scope, style, own, distractor))
    return records


def lexical_scope(text):
    unquoted = QUOTE.sub("", text)
    current = bool(CURRENT_SELF.search(unquoted))
    remote = bool(REMOTE.search(unquoted))
    other = bool(THIRD_PERSON.search(unquoted))
    if (remote or other) and not current:
        return -1
    return int(current)


def split_fragments(text):
    quoted = [(match.start(), match.end()) for match in QUOTE.finditer(text)]
    parts = []
    start = 0
    for boundary in CONTRAST.finditer(text):
        if any(left < boundary.start() < right for left, right in quoted):
            continue
        parts.append(text[start:boundary.start()].strip(" ,;"))
        start = boundary.end()
    parts.append(text[start:].strip(" ,;"))
    return tuple(part for part in parts if re.search(r"\w", part))


def fragment_scores(records):
    unique = list(dict.fromkeys(records))
    texts = list(dict.fromkeys(text for text, _ in unique))
    scope = dict(zip(texts, exclusion_strength(scope_probabilities(texts))))
    raw = nli_probabilities([t for t, _ in unique], [HYPOTHESES[j] for _, j in unique])
    directions = neutral_margin(raw)
    return {entry: (margin, scope[entry[0]], lexical_scope(entry[0])) for entry, margin in zip(unique, directions)}


def applicability_weights(exclude, lexical):
    # Explicit off-scope language suppresses a fragment. Explicit current self language bypasses
    # the scope model's generic penalty. Remaining fragments use its continuous exclusion score.
    return np.where(lexical < 0, 0.0, np.where(lexical > 0, 1.0, 1.0 - exclude))


def aggregate(entries):
    margin, exclude, lexical = np.asarray(entries).T
    soft = margin * (1.0 - exclude)
    cue_only = margin * (lexical >= 0)
    scoped = margin * applicability_weights(exclude, lexical)
    return {"first_fragment": (margin[0], 0), "last_fragment": (margin[-1], len(margin) - 1),
            "ungated_local": peak_without_position(margin), "nli_scope": peak_without_position(soft),
            "cue_scope": peak_without_position(cue_only), "combined_scope": peak_without_position(scoped)}


def peak_without_position(scores):
    strength = np.abs(scores)
    strongest = np.flatnonzero(strength == strength.max())
    if strength[strongest[0]] == 0.0:
        return 0.0, -1
    return float(scores[strongest].mean()), int(strongest[0]) if len(strongest) == 1 else -1


def run_order_probes():
    records = pairs()
    both_orders = [(i, record, at_start, (record.own, record.distractor) if at_start else (record.distractor, record.own))
                   for i, record in enumerate(records) for at_start in (True, False)]
    fragments = fragment_scores([(text, record.item) for _, record, _, entries in both_orders for text in entries])
    text = [" ".join(entries) for _, _, _, entries in both_orders]
    full = nli_probabilities(text, [HYPOTHESES[r.item] for _, r, _, _ in both_orders])
    full_scope = exclusion_strength(scope_probabilities(text))
    full_margin = neutral_margin(full)
    rows = []
    for k, (i, record, at_start, entries) in enumerate(both_orders):
        own_index = 0 if at_start else 1
        estimates = aggregate([fragments[t, record.item] for t in entries])
        estimates["whole_turn"] = (full_margin[k], -1)
        estimates["whole_turn_scope"] = (full_margin[k] * (full_scope[k] == 0), -1)
        estimates["oracle_fragment"] = (fragments[record.own, record.item][0], own_index)
        estimates["previous_sentence_rescue"] = (full_margin[k], -1)
        # Recreate the previous whole-turn-triggered method on the known two fragments.
        if full_scope[k] > 0:
            retained = [idx for idx, t in enumerate(entries) if fragments[t, record.item][1] == 0]
            estimates["previous_sentence_rescue"] = (fragments[entries[retained[0]], record.item][0], retained[0]) \
                if len(retained) == 1 else (0.0, -1)
        for model, (score, selected) in estimates.items():
            rows.append(dict(pair=i + 1, item=record.item + 1, scope=record.scope, phrasing=record.phrasing,
                             self_position="first" if at_start else "last", model=model, expected=record.expected,
                             predicted=int(np.sign(score)), score=float(score), own_selected=selected == own_index,
                             distractor_selected=selected >= 0 and selected != own_index))
    return pd.DataFrame(rows), fragments


def main():
    OUT.mkdir(exist_ok=True)
    probes, fragments = run_order_probes()
    probes["correct"] = probes.expected == probes.predicted
    paired = probes.groupby(["model", "pair"], sort=False).agg(
        correct_both=("correct", "all"), two_orders=("predicted", "size"),
        prediction_values=("predicted", "nunique"), score_min=("score", "min"), score_max=("score", "max"),
    ).reset_index()
    assert (paired.two_orders == 2).all()
    paired["same_prediction"] = paired.prediction_values == 1
    invariant = paired.model.isin(("ungated_local", "nli_scope", "cue_scope", "combined_scope", "oracle_fragment"))
    np.testing.assert_array_equal(paired.loc[invariant, "score_min"], paired.loc[invariant, "score_max"])
    counts = probes.groupby("model", sort=False).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                     self_selected=("own_selected", "sum"),
                                                     distractor_selected=("distractor_selected", "sum"))
    result = counts.join(paired.groupby("model")[["correct_both", "same_prediction"]].sum()).reset_index()
    by_condition = probes.groupby(["model", "scope", "phrasing", "self_position"], sort=False).agg(
        correct=("correct", "sum"), n=("correct", "size"), self_selected=("own_selected", "sum")).reset_index()
    for name, frame in (("predictions", probes), ("paired_summary", paired), ("summary", result), ("by_condition", by_condition)):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "run_details.json").write_text(json.dumps({
        "pairs": len(pairs()), "opposite_polarity_distractor": True, "order_versions": 2,
        "items": len(HYPOTHESES), "unique_fragment_item_inputs": len(fragments),
        "scope_types": ["someone else's experience", "speaker's distant past"],
        "labels": "Authored applicable and inapplicable boundaries. All participant-specific text is absent.",
        "invariance": "Computed on identical fragments in both orders. No claim for order-sensitive or unresolved references.",
    }, indent=2), encoding="utf-8")
    print(result.to_string(index=False), flush=True)
    print(by_condition[by_condition.model.isin(("whole_turn", "nli_scope", "cue_scope", "combined_scope"))]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
