# Direction-constrained item updates and bounded projection for PHQ-8 symptom profiles from multimodal interviews

[简体中文](README.zh-CN.md)

Two interviews can have the same PHQ-8 total and point to different symptoms. This repository contains the E-DAIC model used in the paper and the comparisons that test where the model assigns evidence when the total is held fixed.

## Files

| File | Purpose |
| --- | --- |
| [run_edaic.py](run_edaic.py) | Run an E-DAIC evaluation split. |
| [directional.py](directional.py) | Fit signed item corrections and project scores to a fixed total. |
| [global_scores.py](global_scores.py) | Build fold-local features and estimate initial total and item scores. |
| [evidence.py](evidence.py) | Retrieve passages, score evidence margins, or read cached margins. |
| [comparisons.py](comparisons.py) | Match adjustments and compute paired comparisons and metrics. |
| [demo.py](demo.py) | Exercise the pipeline on synthetic inputs. |

## Quick start

Run these commands from the repository root. The pinned dependencies were tested with Python 3.13.

```sh
python -m pip install -r requirements.txt
python demo.py
```

The demo uses synthetic inputs and checks that all eight projected scores stay in bounds and sum to the target.

## E-DAIC reproduction

Use a locally authorized copy of the E-DAIC release. The runner requires `labels/detailed_lables.csv` and `data/<id>_P/<id>_Transcript.csv` with a `Text` column. It also requires the aligned feature caches described below. The runner prints aggregate results to standard output.

```sh
python run_edaic.py --dataset-dir path/to/EDAIC --feature-cache-dir path/to/feature_caches --evidence-dir path/to/evidence_caches --split official
```

Use `--split development` for repeated five-fold evaluation and `--split holdout` for the interview-protocol holdout. On the authorized local inputs, the official split reproduced the archived predictions within `2e-6`. The corresponding total MAE and mean item CCC were 3.2437 and 0.5556. The development reductions in item MSE for preserving direction and assignment were 0.0478 and 0.0276. In the protocol holdout they were 0.0533 and 0.0451.

### Feature caches

Provide standard NPZ arrays with rows in the same participant order as `edaic_m3.npz`. Existing caches with participant IDs are checked for alignment. The paper describes the feature extraction in Methods 3.2.

| NPZ file | Required arrays |
| --- | --- |
| `edaic_m3.npz` | `pids`, `split`, `y`, `ST` |
| `edaic_utt_m3.npz` | `pids`, `flat`, `off` |
| `edaic_large.npz` | `GP` |
| `edaic_large_extra.npz` | `c4` |
| `edaic_large_chunks.npz` | `c10`, `tm` |
| `edaic_large_long.npz` | `GP`, `chunk` |
| `edaic_large_pool.npz` | `maxp`, `topic`, `tfidf` |
| `edaic_av.npz` | `audio`, `visual` |
| `edaic_w2v.npz` | `w2v` |
| `edaic_utt.npz` | `U`, `mask` |
| `edaic_stats_rich.npz` | `stats` |

### Evidence inputs

The original cache option expects three paths relative to `--evidence-dir`.

- `dual_polarity/posterior_inputs.npz` contains `pids`, `real_rows`, `budget`, `positive`, and `paraphrase`.
- `edaic_target_context_attribution/development_directions.npz` contains `ids`, `budget`, `turns`, `target`, and `neighbors` for the development set.
- `edaic_bounded_official_evaluation/heldout_directions.npz` contains the same fields for the official split.

To score the passages locally, install PyTorch and Transformers and pass `--bge-checkpoint` and `--nli-checkpoint` in place of `--evidence-dir`. The model names and snapshot revisions are in `evidence.py`. Align the BGE-M3 segment embeddings with the transcript rows before running. Exact reproduction was checked with the original feature and evidence caches.

Keep participant files, derived features, prediction archives, and model weights in local data directories. The source and demo can be shared on their own. The CMDC and PDCH experiments require their own cohort-specific data preparation. The matching and paired-inference routines can also be used with those inputs.

## Source correspondence

| Public file | Original implementation |
| --- | --- |
| `global_scores.py` | Global feature design from `edaic_item_evidence_prototype.py`, `edaic_v8_evidence_fusion.py`, and `edaic_item_routing_v8.py`. Inner out-of-fold baselines from `edaic_joint_item_correction.py`. |
| `evidence.py` | Interview retrieval and NLI templates from `edaic_item_evidence_prototype.py`, `edaic_evidence_context.py`, `edaic_dual_polarity.py`, and `edaic_target_context_attribution.py`. |
| `directional.py` | Context blending from `edaic_qualified_severity_evidence.py`, recurrence from `edaic_evidence_recurrence.py`, constrained residual fit from `edaic_asymmetric_signed_evidence.py`, additive update from `edaic_joint_item_correction.py`, and reconciliation from `edaic_reconciled_concordance.py`. |
| `comparisons.py` | Fixed-total matching and loss contrasts from `frozen_directional_inference_controls.py`, paired inference and participant matching from `edaic_equal_score_mechanism.py`, and concordance from `edaic_v8_fusion_oof.py` and `edaic_reconciled_concordance.py`. |
| `run_edaic.py` | Portable runner for the official evaluation and fixed-total experiments. |
