"""Check the Table 3 and S1 aggregate files using only the standard library."""
import csv
from pathlib import Path
from math import isclose

HERE = Path(__file__).resolve().parent
FOLDER = HERE if (HERE / "base").is_dir() else HERE.parents[1] / "supplement" / "aggregate" / "sensitivity"


def read(name):
    with (FOLDER / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = read("metrics")
    values = {(r["sample"], r["model"]): r for r in rows}
    assert len(values) == len(rows) == 48
    expected = {
        "development": {"base": "0.7048", "calibrated": "0.7144", "refined": "0.6570",
                        "nested_pair": "0.6703", "nested_both": "0.6676", "uniform_refined": "0.6571",
                        "flat_role": "0.6566", "no_encoder": "0.6614"},
        "official": {"base": "0.6503", "calibrated": "0.6508", "refined": "0.6281",
                     "uniform_refined": "0.6288"},
    }
    for sample, models in expected.items():
        for model, expected_mse in models.items():
            assert format(float(values[sample, model]["item_MSE"]), ".4f") == expected_mse
    official = values["official", "refined"]
    columns = ("total_MAE", "total_RMSE", "total_CCC", "item_CCC", "F1", "AUROC")
    assert [format(float(official[c]), ".3f") for c in columns] == [
        "3.216", "4.063", "0.757", "0.561", "0.703", "0.906"]
    pairs = read("paired")
    assert len(pairs) == 117
    for row in pairs:
        name, metric = row["sample"], row["outcome"]
        a = float(values[name, row["first"]][metric])
        b = float(values[name, row["second"]][metric])
        assert isclose(a - b, float(row["delta"]), abs_tol=2e-9)
        assert float(row["lower"]) <= float(row["upper"])
    folds = read("inner_choices")
    assert len(folds) == 15 and {int(r["fold"]) for r in folds} == set(range(15))
    assert all(r["first"] != r["second"] for r in folds)
    print("Verified Table 3 and S1 values, 117 contrasts and 15 outer folds.")


if __name__ == "__main__":
    main()
