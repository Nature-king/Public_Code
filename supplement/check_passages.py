"""Check the aggregate release or reproduce Section 4.2.3 and Table S3B from authorized inputs."""
from pathlib import Path
import argparse
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent / "aggregate"
ARMS = ("weaken_H", "weaken_U", "drop_H", "drop_U", "only_H", "only_U",
        "equal_keep_H", "equal_keep_U", "drop_all_H", "drop_all_U",
        "all_H_only", "all_U_only", "intact", "zero")


def read_table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check_rows(rows):
    for row in rows:
        a, b, delta, lo, hi, p = [float(row[k]) for k in
            ("mean_A", "mean_B", "estimate", "ci_low", "ci_high", "swap_p_two_sided")]
        np.testing.assert_allclose(a - b, delta, atol=1e-10)
        assert lo <= hi and 0 <= p <= 1 and int(row["n"]) > 0


def check_aggregates():
    retrieval = read_table("retrieval.csv")
    scores = read_table("S3B.csv")
    check_rows(retrieval + scores)
    assert len(retrieval) == 3 and len(scores) == 68
    for row in scores:
        if row["split"] != "repeat_mean":
            continue
        reps = [r for r in scores if r["split"] != "repeat_mean" and
                (r["A"], r["B"]) == (row["A"], row["B"])]
        assert {r["split"] for r in reps} == {"42", "2024", "7"} and len(reps) == 3
        for field in ("mean_A", "mean_B", "estimate"):
            np.testing.assert_allclose(float(row[field]), np.mean([float(r[field]) for r in reps]), atol=1e-10)
    for a, b in zip(ARMS[:12:2], ARMS[1:12:2]):
        r = next(r for r in scores if (r["A"], r["B"], r["split"]) == (a, b, "repeat_mean"))
        print(a, b, *(f"{float(r[k]):.6f}" for k in ("mean_A","mean_B","estimate","ci_low","ci_high")),
              f"{float(r['swap_p_two_sided']):.5f}")
    return retrieval, scores


def paired(x, y, row):
    d = x - y
    assert len(d) == int(row["n"]) and np.isfinite(d).all()
    rng = np.random.default_rng(20261130)
    draws = rng.integers(len(d), size=(19999, len(d)))
    lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
    signs = 1 - 2 * rng.integers(0, 2, size=draws.shape)
    p = (1 + (np.abs(signs @ d) >= abs(d.sum()) - 1e-12).sum()) / 20000
    fields = ("mean_A","mean_B","estimate","ci_low","ci_high","swap_p_two_sided")
    np.testing.assert_allclose([x.mean(),y.mean(),d.mean(),lo,hi,p],
                               [float(row[k]) for k in fields], atol=1e-8, rtol=0)


def retrieval_check(arr, rows):
    values = {row["B"]: [] for row in rows}
    counts = dict.fromkeys(values, 0)
    off = arr["offsets"]
    assert off[0] == 0 and off[-1] == len(arr["marked"]) == len(arr["words"])
    assert len(off) == len(arr["positions"]) + 1 == len(arr["margins"]) + 1
    for i, (l, r) in enumerate(zip(off[:-1], off[1:])):
        marks, words = arr["marked"][l:r], arr["words"][l:r]
        pos, margins = arr["positions"][i], arr["margins"][i]
        assert pos.shape == margins.shape == (8, 6) and pos.min() >= 0 and pos.max() < len(marks)
        valid = marks >= 0
        chosen = np.isin(np.arange(len(words)), pos)
        quarter = 4 * np.arange(len(words)) // len(words)
        for group in values:
            group_pairs = []
            if group == "semantic_top1":
                for q, s in zip(pos, margins):
                    a, b = q[np.argmax(abs(s))], q[0]
                    if valid[a] and valid[b]:
                        group_pairs.append((marks[a], marks[b]))
            else:
                for q in np.flatnonzero(valid & chosen):
                    controls = valid & ~chosen & (words == words[q])
                    if group == "same_words_quarter":
                        controls &= quarter == quarter[q]
                    if controls.any():
                        group_pairs.append((marks[q], marks[controls].mean()))
            if group_pairs:
                counts[group] += len(group_pairs)
                values[group].append(np.mean(group_pairs, axis=0))
    for row in rows:
        assert counts[row["B"]] == int(row["slots"])
        paired(*np.asarray(values[row["B"]]).T, row)


def intervention_check(arr, rows):
    losses = arr["losses"]
    assert losses.shape == (3, len(ARMS), 178) and np.isfinite(losses).all()
    groups = dict(zip(("42","2024","7"), losses))
    groups["repeat_mean"] = losses.mean(axis=0)
    for row in rows:
        m = groups[row["split"]]
        paired(m[ARMS.index(row["A"])], m[ARMS.index(row["B"])], row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=Path)
    parser.add_argument("--losses", type=Path)
    args = parser.parse_args()
    retrieval, scores = check_aggregates()
    print("Aggregate checks passed.")
    if args.turns:
        with np.load(args.turns, allow_pickle=False) as arr:
            retrieval_check(arr, retrieval)
        print("Retrieval checks passed.")
    if args.losses:
        with np.load(args.losses, allow_pickle=False) as arr:
            intervention_check(arr, scores)
        print("Intervention checks passed.")
