"""Reproduce the speaker-masking sensitivity analysis in Supplementary Table S3B."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

TOKENS = re.compile(r"[a-z0-9]+")
CONDITIONS = ("unmasked", "exclude_interviewer_matches", "participant_matches_only")


def original_clean(value):
    if not isinstance(value, str):
        return " "
    value = re.sub("<.*>", "", value.replace("((", "<").replace("))", ">"))
    if "(" in value and ")" in value:
        value = value[value.index("(") + 1:value.index(")")]
    return value


def role_projection(pid, expected_text, dataset, transcripts):
    old = pd.read_csv(transcripts / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv", sep="\t")
    old = old[old.speaker.isin(("Ellie", "Participant"))].dropna(subset=["start_time", "stop_time"])
    now = pd.read_csv(dataset / "data" / f"{pid}_P" / f"{pid}_Transcript.csv")
    now = now[now.Text.astype(str).str.strip().ne("")]
    assert now.Text.astype(str).str.strip().tolist() == expected_text
    start, end = now[["Start_Time", "End_Time"]].to_numpy(float).T
    a, b = old[["start_time", "stop_time"]].to_numpy(float).T
    overlap = np.maximum(0., np.minimum(end[:, None], b) - np.maximum(start[:, None], a))
    best = overlap.argmax(axis=1)
    length = overlap[np.arange(len(now)), best]
    match = (end > start) & (length >= .25) & (length >= .5 * (end - start))
    corroborated = []
    for left, right in zip(expected_text, old.value.to_numpy()[best]):
        x = set(TOKENS.findall(left.lower()))
        y = set(TOKENS.findall(original_clean(right).lower()))
        corroborated.append(len(x & y) >= .5 * max(1, min(len(x), len(y))))
    role = np.select([old.speaker.to_numpy()[best] == "Participant",
                      old.speaker.to_numpy()[best] == "Ellie"], [1, -1])
    return np.where(match & np.array(corroborated), role, 0)


def candidate_roles(corpus, dev, turns, dataset, transcripts):
    """Only the 188 Wizard-of-Oz interviews overlap with the speaker-labelled corpus."""
    included = np.flatnonzero(corpus.pids[dev] < 600)
    if len(dev) != 218 or len(included) != 188:
        raise ValueError("Expected 218 development interviews including 188 Wizard-of-Oz interviews.")
    roles = np.zeros_like(turns, dtype=np.int8)
    for row in dev[included]:
        labels = role_projection(corpus.pids[row], corpus.texts[row], dataset, transcripts)
        roles[row] = labels[turns[row]]
    slots = roles[dev[included]]
    counts = [int(np.count_nonzero(slots == role)) for role in (1, -1, 0)]
    print("Candidate slots (participant, interviewer, unresolved):", counts)
    if sum(counts) != 9024:
        raise ValueError("Expected 188 interviews with 8 items and 6 candidates per item.")
    return included, roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("workbench", "public_code", "edaic_root", "daic_woz_root"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--output", type=Path, default=Path("rerun_speaker.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.public_code.resolve()))
    from comparisons import POLARITY, OWNERSHIP, compare
    from directional import blend_margins, directional_channels, evidence_features
    from evidence import load_original_evidence
    from global_scores import Corpus, MeanReplacementFeatures
    from run_edaic import controls_for, evaluate_fold, summarize_controls

    corpus = Corpus(args.edaic_root, args.workbench / "ext_cache")
    design = MeanReplacementFeatures(corpus)
    full, focal, neighbors, turns = load_original_evidence(corpus, args.workbench)
    dev = np.flatnonzero(corpus.split != "test")
    included, roles = candidate_roles(corpus, dev, turns, args.edaic_root, args.daic_woz_root)
    margins = blend_margins(full, focal, neighbors)
    shared, local = evidence_features(margins, turns)

    # Each arm uses the same trained model, shared-only reference and updated total.
    # evaluate_fold prepends the original predictions to the controls below.
    controls = list(controls_for(margins, turns, local))
    arms = [[0, 1, *range(2, len(controls) + 1)]]
    rows = dev[included]
    for keep in (roles != -1, roles == 1):
        masked = margins.copy()
        masked[rows] *= keep[rows]
        channels = directional_channels(masked, turns)
        start = len(controls) + 1
        controls.append(channels)
        controls.extend(controls_for(masked, turns, channels)[1:])
        arms.append([start, 1, *range(start + 1, len(controls) + 1)])
    # compare expects original, shared-only, reversal and seven circular shifts.
    if any(len(arm) != 10 for arm in arms):
        raise ValueError("Unexpected control order. Check the Public_Code revision.")
    repeats = [[] for _ in arms]
    for seed in (2024, 42, 7):
        scores = np.empty((1 + len(controls), len(dev), 8))
        for train, held in KFold(5, shuffle=True, random_state=seed).split(dev):
            fit = evaluate_fold(corpus, design, shared, local, dev[train], dev[held], controls)
            scores[:, held] = fit.projected_profiles
        for estimates, arm in zip(repeats, arms):
            estimates.append(compare(scores[arm][:, included], corpus.items[rows]))

    summaries = [summarize_controls(block) for block in repeats]
    for name, summary in zip(CONDITIONS, summaries):
        for key in (POLARITY, OWNERSHIP):
            values = summary[key]
            print(name, key, *(f"{values[k]:.4f}" for k in ("estimate", "ci_low", "ci_high")))
    args.output.write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
