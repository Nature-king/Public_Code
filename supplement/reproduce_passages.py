"""Recompute the development-only passage comparisons in Section 4.2.3 and Table S3B."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import check_passages as check

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "Public_Code" if (root / "Public_Code").is_dir() else root))
from global_scores import Corpus, MeanReplacementFeatures, fold_baselines
from directional import blend_margins, directional_channels, evidence_features, predict_fold
from evidence import signed_direction

TOKENS = re.compile(r"[a-z0-9]+")


def align(pid, text, spans, original_dir, dataset_dir):
    # Reconstruct character offsets in the format of Agarwal et al. (2024).
    path = original_dir / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv"
    old = pd.read_csv(path, sep="\t")
    cursor = len("Participant ID: 000\n\n")
    marked, clean = [], []
    for row in old.itertuples(index=False):
        s = row.value if isinstance(row.value, str) else " "
        s = re.sub("<.*>", "", s.replace("((", "<").replace("))", ">"))
        if "(" in s and ")" in s:
            s = s[s.index("(") + 1:s.index(")")]
        start = cursor + len(row.speaker) + 3
        end = start + len(s)
        marked.append(any(max(start, lo) < min(end, hi) for lo, hi, _ in spans))
        clean.append(s)
        cursor = end + 2
    old = old.assign(highlight=marked, clean=clean)
    old = old[old.speaker == "Participant"]
    new = pd.read_csv(dataset_dir / "data" / f"{pid}_P" / f"{pid}_Transcript.csv")
    new = new[new.Text.astype(str).str.strip() != ""]
    assert new.Text.astype(str).str.strip().tolist() == text
    t0, t1 = new.Start_Time.to_numpy(), new.End_Time.to_numpy()
    duration = (np.minimum(t1[:, None], old.stop_time.to_numpy()) -
                np.maximum(t0[:, None], old.start_time.to_numpy()))
    best = duration.argmax(axis=1)
    overlap = duration[np.arange(len(text)), best]
    valid = (overlap >= .25) & (overlap >= .5 * (t1 - t0))
    for i, j in enumerate(best):
        a = set(TOKENS.findall(text[i].lower()))
        b = set(TOKENS.findall(old.clean.iloc[j].lower()))
        valid[i] &= len(a & b) >= .5 * max(1, min(len(a), len(b)))
    return np.where(valid, old.highlight.to_numpy()[best].astype(int), -1)


def development_inputs(corpus, cache, dev):
    with np.load(cache / "dual_polarity/posterior_inputs.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["pids"], corpus.pids)
        n = int(f["real_rows"])
        full = signed_direction(.5 * (f["positive"][:n] + f["paraphrase"][:n]))
        full = full.reshape(len(corpus.pids), 8, 6)[dev]
    with np.load(cache / "edaic_target_context_attribution/development_directions.npz",
                 allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], corpus.pids[dev])
        pos = f["turns"]
        margins = blend_margins(full, f["target"].reshape(pos.shape), f["neighbors"].reshape(pos.shape))
    return pos, margins


def interventions(labels, words, positions, margins):
    flags = np.stack([g[p] for g, p in zip(labels, positions)])
    h, u = (np.zeros_like(flags, dtype=bool) for _ in range(2))
    dh, du = (np.zeros_like(margins) for _ in range(2))
    for i, pos in enumerate(positions):
        length = np.log1p(words[i])
        for j, turns in enumerate(pos):
            q = margins[i, j]
            for sign in (-1, 1):
                usable = sign * q > 1e-8
                a, b = (np.flatnonzero(usable & (flags[i, j] == k)) for k in (1, 0))
                if not len(a) or not len(b):
                    continue
                gap = abs(abs(q[a, None]) - abs(q[None, b]))
                order = abs(turns[a, None] - turns[None, b]) / len(length)
                size = abs(length[turns[a, None]] - length[turns[None, b]])
                x, y = linear_sum_assignment(gap + .2 * order + .2 * size)
                dose = sign * np.minimum(abs(q[a[x]]), abs(q[b[y]]))
                h[i, j, a[x]] = u[i, j, b[y]] = True
                dh[i, j, a[x]] = du[i, j, b[y]] = dose
    keep = h.any(axis=(1, 2))
    assert keep.sum() == 178 and h.sum() == u.sum() == 1299
    d = margins
    return keep, dict(weaken_H=d-dh, weaken_U=d-du, drop_H=d*~h, drop_U=d*~u,
                      only_H=d*h, only_U=d*u, equal_keep_H=dh, equal_keep_U=du,
                      drop_all_H=d*(flags != 1), drop_all_U=d*(flags != 0),
                      all_H_only=d*(flags == 1), all_U_only=d*(flags == 0), zero=d*0)


def run(args):
    retrieval, scores = check.check_aggregates()
    c = Corpus(args.dataset_dir, args.feature_cache_dir)
    dev = np.flatnonzero(c.split != "test")
    pos, margins = development_inputs(c, args.evidence_dir, dev)
    released = json.loads(args.annotations.read_text(encoding="utf-8"))
    spans = {int(row["id"]): row["label"] for row in released}
    use = np.isin(c.pids[dev], list(spans))
    assert len(dev) == 218 and use.sum() == 188
    labels, words = [], []
    for idx in dev:
        pid, text = c.pids[idx], c.texts[idx]
        labels.append(align(pid, text, spans[pid], args.original_dir, args.dataset_dir)
                      if pid in spans else np.full(len(text), -1))
        words.append(np.array([len(s.split()) for s in text]))
    check.retrieval_check(dict(offsets=np.r_[0, np.cumsum(list(map(len, labels)))],
                               marked=np.concatenate(labels), words=np.concatenate(words),
                               positions=pos, margins=margins), retrieval)
    print("Retrieval statistics reproduced.", flush=True)
    keep, arms = interventions(labels, words, pos, margins)
    design = MeanReplacementFeatures(c)
    shared, local = evidence_features(margins, pos)
    names = ["intact", *arms]
    controls = [directional_channels(d, pos) for d in arms.values()]
    repeats = []
    for seed in (42, 2024, 7):
        losses = np.full((len(names), len(dev)), np.nan)
        for fit, held in KFold(5, shuffle=True, random_state=seed).split(dev):
            oof, _, items, total = fold_baselines(c, design, dev[fit], dev[held])
            result = predict_fold(c.items[dev[fit]], oof, total, items, shared[fit], shared[held],
                                  local[fit], local[held], controls=tuple(x[held] for x in controls))
            scores_by_arm = result.projected_profiles
            np.testing.assert_allclose(scores_by_arm.sum(axis=2),
                                       np.broadcast_to(result.total, scores_by_arm.shape[:2]), atol=1e-9)
            losses[:, held] = ((scores_by_arm - c.items[dev[held]]) ** 2).mean(axis=2)
        repeats.append(np.stack([losses[names.index(k), keep] for k in check.ARMS]))
        print("Completed five folds with seed", seed, flush=True)
    check.intervention_check(dict(losses=np.stack(repeats)), scores)
    print("Table S3B statistics reproduced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset-dir", "original-dir", "feature-cache-dir", "evidence-dir", "annotations"):
        parser.add_argument("--" + option, required=True, type=Path)
    with threadpool_limits(limits=3):
        run(parser.parse_args())
