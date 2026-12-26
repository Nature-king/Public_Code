"""Refit the calibrated additive comparator using authorized E-DAIC inputs."""
import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
for base in (HERE / "base", HERE.parents[1], HERE.parents[1] / "Public_Code"):
    if all((base / name).is_file() for name in ("global_scores.py", "directional.py", "evidence.py")):
        sys.path[:0] = [str(HERE), str(base)]
        break
else:
    raise ImportError("Use the repository layout or unpack the complete supplement.")

from calibration import make_map
from directional import blend_margins, prediction, reconcile, separated_sum
from evidence import load_original_evidence
from global_scores import Corpus, MeanReplacementFeatures, fold_baselines


def additive_features(corpus, directory):
    full, focal, neighbors, turns = load_original_evidence(corpus, directory)
    margins = blend_margins(full, focal, neighbors)
    separated = 0.5 * (separated_sum(np.maximum(margins, 0), turns)
                       - separated_sum(np.maximum(-margins, 0), turns))
    pooled = np.stack((margins.mean(axis=2), separated), axis=-1)
    # This comparator uses the mean across all eight items.
    mean = pooled.mean(axis=1, keepdims=True)
    return np.concatenate((np.broadcast_to(mean, pooled.shape), pooled - mean), axis=2)


def fit(args):
    corpus = Corpus(args.dataset_dir, args.feature_cache_dir)
    design = MeanReplacementFeatures(corpus)
    features = additive_features(corpus, args.evidence_dir)
    dev = np.flatnonzero(corpus.split != "test")
    official = np.flatnonzero(corpus.split == "test")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def raw(train, held):
        oof, _, items, totals = fold_baselines(corpus, design, train, held)
        residual = corpus.items[train] - oof
        updates = np.empty_like(items)
        for j in range(8):
            x, z = features[train, j], features[held, j]
            scale = StandardScaler().fit(x)
            norm = np.sqrt(x.shape[1])
            model = Ridge(alpha=4.).fit(scale.transform(x) / norm, residual[:, j])
            updates[:, j] = model.predict(scale.transform(z) / norm)
        return prediction(totals, items, updates)

    def run(train, held, tag):
        target = args.output_dir / f"cal_{tag}.npz"
        if target.exists():
            raise FileExistsError(f"Choose a fresh private output directory: {target}")
        inner = np.full(len(train), np.nan)
        for a, b in KFold(5, shuffle=True, random_state=42).split(train):
            inner[b] = raw(train[a], train[b])[0]
        totals, items = raw(train, held)
        u = make_map(inner, corpus.total[train], 24., 10.)(totals)
        q = reconcile(items, u, np.ones(8))
        np.testing.assert_allclose(q.sum(axis=1), u, atol=1e-7)
        with target.open("xb") as handle:
            np.savez(handle, pid=corpus.pids[held], y=corpus.items[held], u=u, q=q)
        print(tag, "MAE", np.mean(abs(u - corpus.total[held])),
              "item MSE", np.mean((q - corpus.items[held]) ** 2), flush=True)

    if args.split != "development":
        run(dev, official, "off")
    if args.split != "official":
        for seed in ([args.seed] if args.seed is not None else (2024, 42, 7)):
            for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(dev)):
                run(dev[a], dev[b], f"{seed}_{i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataset-dir", "feature-cache-dir", "evidence-dir", "output-dir"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--split", choices=("development", "official", "all"), default="all")
    parser.add_argument("--seed", choices=(2024, 42, 7), type=int, help="Restrict development to one repeat.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        fit(args)
