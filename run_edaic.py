"""Run the paper's E-DAIC model and fixed-total controls on local inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from comparisons import compare, pair_statistics, score_metrics
from directional import blend_margins, directional_channels, evidence_features, predict_fold
from evidence import load_original_evidence, score_passages
from global_scores import Corpus, MeanReplacementFeatures, fold_baselines

SEEDS = (2024, 42, 7)


def controls_for(margins, turns, channels):
    return (
        np.zeros_like(channels),
        directional_channels(-margins, turns),
        *(np.roll(channels, shift, axis=1) for shift in range(1, channels.shape[1])),
    )


def evaluate_fold(corpus, design, shared, channels, train, held, controls=()):
    if np.intersect1d(train, held).size:
        raise ValueError("Training and held indices must be disjoint.")
    oof, _, base_items, base_total = fold_baselines(corpus, design, train, held)
    return predict_fold(corpus.items[train], oof, base_total, base_items,
                        shared[train], shared[held], channels[train], channels[held],
                        controls=tuple(view[held] for view in controls))


def summarize_controls(repeats):
    summary = {}
    for control in repeats[0]:
        original, changed, radii = np.mean([view[control] for view in repeats], axis=0)
        summary[control] = {
            "n": len(original),
            "method_mse": float(original.mean()),
            "control_mse": float(changed.mean()),
            "mean_update_norm": float(radii.mean()),
            **{key: (float(number) if np.isfinite(number) else None)
               for key, number in pair_statistics(changed - original).items()},
        }
    return summary


def evaluate(corpus, design, margins, turns, split):
    dev = np.flatnonzero(corpus.split != "test")
    official = np.flatnonzero(corpus.split == "test")
    if (len(dev), len(official)) != (218, 56):
        raise ValueError("This runner expects the paper's 218 development and 56 official E-DAIC interviews.")
    shared, channels = evidence_features(margins, turns)
    if split == "official":
        result = evaluate_fold(corpus, design, shared, channels, dev, official)
        observed = corpus.items[official]
        return {
            "split": "official_retrospective",
            "before_projection": score_metrics(observed, result.total, result.additive_items),
            "after_projection": score_metrics(observed, result.total, result.projected_profiles[0]),
        }

    controls = controls_for(margins, turns, channels)
    if split == "holdout":
        train, held = dev[corpus.pids[dev] < 600], dev[corpus.pids[dev] >= 600]
        if (len(train), len(held)) != (188, 30):
            raise ValueError("The paper's interview-protocol holdout expects 188 training and 30 held interviews.")
        result = evaluate_fold(corpus, design, shared, channels, train, held, controls)
        comparisons = compare(result.projected_profiles, corpus.items[held])
        return {"split": "wizard_to_autonomous", "comparisons": summarize_controls([comparisons])}

    repeats = []
    for seed in SEEDS:
        predictions = np.empty((1 + len(controls), len(dev), corpus.items.shape[1]))
        for train, held in KFold(5, shuffle=True, random_state=seed).split(dev):
            result = evaluate_fold(corpus, design, shared, channels, dev[train], dev[held], controls)
            predictions[:, held] = result.projected_profiles
        repeats.append(compare(predictions, corpus.items[dev]))
    return {"split": "development_3x5", "comparisons": summarize_controls(repeats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Authorized local E-DAIC release.")
    parser.add_argument("--feature-cache-dir", type=Path, required=True, help="Directory with aligned feature NPZ files.")
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--evidence-dir", type=Path, help="Directory with the original three NLI cache subfolders.")
    evidence.add_argument("--nli-checkpoint", type=Path, help="Local DeBERTa NLI checkpoint for rescoring passages.")
    parser.add_argument("--bge-checkpoint", type=Path, help="Required with --nli-checkpoint.")
    parser.add_argument("--split", choices=("official", "holdout", "development"), default="official")
    args = parser.parse_args()
    if args.nli_checkpoint is not None and args.bge_checkpoint is None:
        parser.error("--nli-checkpoint requires --bge-checkpoint")
    with threadpool_limits(limits=3):
        corpus = Corpus(args.dataset_dir, args.feature_cache_dir)
        design = MeanReplacementFeatures(corpus)
        if args.evidence_dir is not None:
            full, focal, neighbors, turns = load_original_evidence(corpus, args.evidence_dir)
        else:
            full, focal, neighbors, turns = score_passages(corpus, args.bge_checkpoint, args.nli_checkpoint)
        summary = evaluate(corpus, design, blend_margins(full, focal, neighbors), turns, args.split)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
