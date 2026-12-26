# Table 3 and Supplementary Table S1

Run `python workbench/sensitivity/verify.py` from the repository root to check the published values and paired differences without any interview data. This compares the aggregate files and does not recompute predictions or intervals.

The calibrated additive comparator uses the scoring modules in the repository root and the calibration functions in this directory.

The [aggregate files](../../supplement/aggregate/sensitivity/) accompany the scripts here. The original predictions and the selection used in the paper are unchanged. The official split was used during development. These analyses do not create an independent test set.

- metrics.csv gives point estimates by dataset and model. Total and item CCC are averaged over repeats. Item CCC also averages over symptoms. RMSE pools squared errors before taking the square root. Screening uses a threshold of 10 inclusive.
- paired.csv gives additional paired contrasts, first model minus second. Positive error differences favor the second model. The intervals use 9,999 participant draws with seed 42, averaging repeated losses within participant. This file omits the original base-to-refined intervals, which retain their original sampling settings in the article.
- inner_choices.csv gives two choices per outer fold. Each choice names the evidence source, interest–concentration correction, sleep weight and starting allocation.

### Model keys

calibrated uses additive predictions with equal projection weights. nested_single and nested_pair use the best allocation or the mean of the two highest-ranked allocations at the base total. nested_both adds separately nested total selection. The post hoc criterion sums ranks for autonomous fatigue MSE and MAE in five inner folds (seed 42). Ties use three-item MSE across modes, then the configuration name. The upstream model family was fixed.

no_encoder removes the additional acoustic channels, including the joint timing correction. flat_role equalizes the speaker weights for eligible long-segment summaries only. no_sleep, no_direct and no_ia omit the redistribution linked to sleep, direct fatigue input and the interest–concentration adjustment, respectively. The suffix _fixed retains the base total. uniform_base and uniform_refined standardize waveform processing and use development text pooling throughout.

### Recalculation with authorized predictions

In a clean output directory, run python /path/to/sensitivity/checks.py /path/to/private_checks.npz with Python and NumPy. This writes metrics.csv and paired.csv in that directory. Keys use the sample name (development, holdout or official), two underscores and truth or a model key. Truth has shape (participants, 8). Predictions have shape (repeats, participants, 8). The sample sizes are 218, 30 and 56, with 3, 1 and 1 repeats. Align participant and item order before exporting. The full local output includes the original comparison and aggregate single-deletion diagnostics, omitted from the additional contrast file.

### Calibrated additive comparator

Run from the root of a fresh copy with authorized E-DAIC interviews, aligned feature caches and the three original evidence caches. Use a private output directory outside version control. None of these inputs or individual predictions are distributed.

```sh
python -m pip install -r requirements.txt
python workbench/sensitivity/cal.py --dataset-dir path/to/EDAIC --feature-cache-dir path/to/features --evidence-dir path/to/evidence --output-dir path/to/private_results
```

The default run produces `cal_off.npz` and 15 development files named `cal_SEED_FOLD.npz`. To run a single repeat, append `--split development --seed 2024`. Use `--split official` for the retrospective comparison alone. Each file contains participant identifiers, observed items, predicted totals and reconciled items. Existing files are protected against overwrite.

The comparator learns a monotone map from out-of-fold training totals before applying equal-weight projection. Its output is separate from the base and refined predictions. The reported development and official item MSEs are 0.7144 and 0.6508.

See the [input layout](../../README.md#feature-caches) for the required NPZ arrays and evidence files.

### Other research drivers

The remaining ablation and selection scripts require the original research workspace, including saved folds, earlier modules and restricted intermediate predictions. In a trusted private working copy, place the comparator outputs beside `assemble_checks.py` under `workbench/sensitivity`. Include the workspace root, `workbench` and the scoring module directory in `PYTHONPATH`. Set `EDAIC_ROOT` to the authorized corpus directory. Run `component.py`, `fold.py`, `mono.py`, `uniform.py`, `uniform_dev.py` and `assemble_checks.py` in order. The audio driver requires a local wav2vec2 checkpoint and CUDA. Keep all intermediate files private.
