"""Check the published speaker contrasts, optionally against a new aggregate run."""
import argparse
import json
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "aggregate" / "speaker_summary.json"
CONDITIONS = ("unmasked", "exclude_interviewer_matches", "participant_matches_only")
CONTROLS = ("negated_polarity", "rotated_item_channels")
TABLE = (
    ((0.0451, 0.0267, 0.0637), (0.0244, 0.0137, 0.0352)),
    ((0.0451, 0.0271, 0.0631), (0.0242, 0.0137, 0.0348)),
    ((0.0328, 0.0188, 0.0471), (0.0186, 0.0105, 0.0271)),
)


def check(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != len(CONDITIONS):
        raise ValueError("Expected three speaker conditions.")
    for name, row, expected in zip(CONDITIONS, rows, TABLE):
        for key, target in zip(CONTROLS, expected):
            cell = row[key]
            if cell["n"] != 188 or sum(cell[k] for k in ("positive", "negative", "tied")) != 188:
                raise ValueError(f"{name} {key}: inconsistent sample counts")
            effect = cell["control_mse"] - cell["method_mse"]
            if not math.isclose(effect, cell["estimate"], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{name} {key}: inconsistent paired difference")
            values = tuple(round(cell[k], 4) for k in ("estimate", "ci_low", "ci_high"))
            if values != target:
                raise ValueError(f"{name} {key}: {values} differs from {target}")
            print(name, key, *(f"{x:.4f}" for x in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=REFERENCE)
    check(parser.parse_args().summary)
    print("Six speaker contrasts agree with Table S3B at four decimal places.")
