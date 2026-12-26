# Passage analyses in Section 4.2.3 and Table S3B

For the speaker masks in the first part of Table S3B, see [speaker sensitivity](speaker.md).

From the supplement directory, run `python check_passages.py` with NumPy to verify aggregate arithmetic and print the six table rows in order. This mode does not regenerate intervals from group means. The optional checks below use restricted inputs in the original participant order. No transcripts, participant records, individual losses or predictions are distributed.

- `aggregate/retrieval.csv` records participant means on the 0–1 scale. Multiply paired differences and confidence limits by 100 for percentage points. The first two comparisons count distinct retrieved turns against unretrieved controls with equal word counts within the same interview, with and without a quarter constraint. For the third, compare the absolute margin peak with the first semantic candidate within each item when both align. The slots column counts eligible turns or item comparisons.
- `aggregate/S3B.csv` records paired participant-level contrasts summarized by split. H denotes highlighted and U unmarked. Each difference is the first column minus the second. For repeat_mean, average each participant’s item MSE over the three repeats before inference. Confidence intervals use 19,999 participant draws and nominal two-sided sign-flip tests use 19,999 random sign vectors. The check uses the same seed and participant order for each comparison.

For authorized users, `python check_passages.py --turns turns.npz --losses losses.npz` recomputes the paired statistics. Either argument can be used separately. Use numeric NumPy arrays without pickled objects.

1. Align the [published annotations](https://github.com/navneet-agarwal/DAIC-WOZ-Annotations/tree/efc9efac7183d8e67363564aa15657f50e6130cf) following Table S3B. For turns.npz, concatenate turns by interview in transcript order. Supply integer arrays offsets (cumulative boundaries starting at zero), words (whitespace word count) and marked (1 highlighted, 0 unmarked, −1 unaligned). Use signed integer labels. Supply positions and margins, each shaped interviews × 8 × 6, in descending semantic order. Positions are zero-based within interview. Margins use Eq. (2).
2. Use the original fitted base model in each development fold. Match nonzero scores within participant, item and polarity using minimum-cost assignment with absolute differences in magnitude, turn index divided by interview length, and log(1 + word count), weighted 1, 0.2 and 0.2. Follow Table S3B for the interventions. Recompute local features while fixing the original shared inputs and updated total. Use the 178 participants with at least one pair.
3. For losses.npz supply losses shaped 3 × 14 × 178, ordered by seeds 42, 2024, 7, then ARMS in check_passages.py, then participant. Each value is the mean squared error across eight items. The arms are paired equal weakening, paired removal, paired retention, paired equal retention, all aligned removal, and all aligned retention, each in H then U order, followed by intact and zero local evidence. The optional checks start at aligned inputs and saved losses, without fitting models.

## Recompute from authorized transcripts

From the repository root, run the following with the original data layout and dependencies listed in the repository README.

```bash
python supplement/reproduce_passages.py --dataset-dir "$EDAIC" --original-dir "$DAIC_WOZ" --feature-cache-dir "$FEATURE_CACHE" --evidence-dir "$EVIDENCE_CACHE" --annotations "$ANNOTATIONS_JSON"
```

Use the [Agarwal et al. annotations](https://github.com/navneet-agarwal/DAIC-WOZ-Annotations/blob/efc9efac7183d8e67363564aa15657f50e6130cf/annotations.json). The original DAIC-WOZ directory must contain `<id>_P/<id>_TRANSCRIPT.csv`. The E-DAIC directory must include timed transcripts and the label file. Supply the same feature caches as the base model and the original evidence caches `dual_polarity/posterior_inputs.npz` and `edaic_target_context_attribution/development_directions.npz`. No official split is scored here.

The script first prints the published aggregate rows. It then aligns highlights, checks the retrieval contrasts, fits the unperturbed base model in each of 15 development folds, and verifies the paired results against the stored summaries. It keeps individual records in memory. Use the original feature order, package versions and numerical precision for the strict checks. Run without Python optimization flags to keep assertions enabled.
