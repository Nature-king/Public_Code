# Table 3 and Supplementary Table S1

Run `python workbench/sensitivity/verify.py` from the repository root to check the published values and paired differences without any interview data. This compares the aggregate files and does not recompute predictions or intervals.

The eight analysis scripts and three CSV files match the sensitivity directory in the submission archive. The full fitting workflow also requires legacy modules such as `edaic_conditional_profile_reconciliation` for calibration and authorized intermediate inputs.

The [aggregate files](../../supplement/aggregate/sensitivity/) accompany the scripts here. The original predictions and the selection used in the paper are unchanged. The official split was used during development. These analyses do not create an independent test set.

- metrics.csv gives point estimates by dataset and model. Total and item CCC are averaged over repeats. Item CCC also averages over symptoms. RMSE pools squared errors before taking the square root. Screening uses a threshold of 10 inclusive.
- paired.csv gives additional paired contrasts, first model minus second. Positive error differences favor the second model. The intervals use 9,999 participant draws with seed 42, averaging repeated losses within participant. This file omits the original base-to-refined intervals, which retain their original sampling settings in the article.
- inner_choices.csv gives two choices per outer fold. Each choice names the evidence source, interest–concentration correction, sleep weight and starting allocation.

### Model keys

calibrated uses additive predictions with equal projection weights. nested_single and nested_pair use the best allocation or the mean of the two highest-ranked allocations at the base total. nested_both adds separately nested total selection. The post hoc criterion sums ranks for autonomous fatigue MSE and MAE in five inner folds (seed 42). Ties use three-item MSE across modes, then the configuration name. The upstream model family was fixed.

no_encoder removes the additional acoustic channels, including the joint timing correction. flat_role equalizes the speaker weights for eligible long-segment summaries only. no_sleep, no_direct and no_ia omit the redistribution linked to sleep, direct fatigue input and the interest–concentration adjustment, respectively. The suffix _fixed retains the base total. uniform_base and uniform_refined standardize waveform processing and use development text pooling throughout.

### Recalculation with authorized predictions

In a clean output directory, run python /path/to/sensitivity/checks.py /path/to/private_checks.npz with Python and NumPy. This writes metrics.csv and paired.csv in that directory. Keys use the sample name (development, holdout or official), two underscores and truth or a model key. Truth has shape (participants, 8). Predictions have shape (repeats, participants, 8). The sample sizes are 218, 30 and 56, with 3, 1 and 1 repeats. Align participant and item order before exporting. The full local output includes the original comparison and aggregate single-deletion diagnostics, omitted from the additional contrast file.

### Fitting environment

The other scripts document the fitting steps and depend on the original research workspace, including earlier research modules, restricted interviews, cached representations, saved folds and intermediate predictions. They are not standalone entry points for the public repository. With those inputs available, keep this directory under workbench, include workbench, the repository root and Public_Code (if present) in PYTHONPATH, and set EDAIC_ROOT to the authorized corpus directory. Use only trusted local caches. Run cal.py, component.py, fold.py, mono.py, uniform.py, uniform_dev.py and assemble_checks.py in order in a fresh working copy. The audio driver uses the local wav2vec2 checkpoint and a CUDA device. Intermediate files include restricted arrays and should remain local.
