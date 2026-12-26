# Speaker sensitivity in Section 4.2.3 and Table S3B

The base model retrieves six segments for each of eight items from all nonempty transcript rows. A segment may be selected for multiple items. This post hoc check asks whether the two fixed-total contrasts persist after masking local evidence by speaker.

## Reported results

Each cell gives the increase in item MSE over the original evidence under the same mask, with a paired 95% bootstrap interval.

| Local evidence retained | Reversal | Reassignment |
| --- | ---: | ---: |
| All candidates | 0.0451 (0.0267 to 0.0637) | 0.0244 (0.0137 to 0.0352) |
| Excluding interviewer matches | 0.0451 (0.0271 to 0.0631) | 0.0242 (0.0137 to 0.0348) |
| Participant matches only | 0.0328 (0.0188 to 0.0471) | 0.0186 (0.0105 to 0.0271) |

Each E-DAIC segment was aligned to the DAIC-WOZ turn with greatest temporal overlap. We required at least 0.25 s of overlap covering at least half the segment, one or more shared words and at least half the smaller distinct-word set in common. Among 9,024 candidate positions, 5,976 aligned to participants, 819 to interviewers and 2,229 were unresolved. These counts refer to retrieval positions. They do not measure contributions to the score.

The three five-fold repeats use the original 218 development interviews and seeds 2024, 42 and 7. The contrasts use only the 188 Wizard-of-Oz interviews. We zero excluded local margins at prediction time without replacing candidates. All masks share the fitted model, global and shared inputs, neighboring context and updated total. Interviewer speech may still enter through those inputs. We match adjustment lengths separately for each contrast and average losses over repeats before resampling participants 19,999 times. The intervals quantify the within-mask effects. Differences between masks were not tested.

## Check the reported values

From the repository root, run `python supplement/check_speaker.py`. This uses only the standard library. It checks the group counts, mean differences and six estimates with their interval endpoints against Table S3B at four decimal places. It does not regenerate intervals from summary data.

The [JSON file](aggregate/speaker_summary.json) follows the row order above. The table columns use `negated_polarity` and `rotated_item_channels`. Each row also contains a shared-only comparison without length matching.

## Reproduce from authorized inputs

Use the repository dependencies and an authorized E-DAIC feature and evidence workspace. The scripts and summary are the same files as `speaker.py` and `speaker_summary.json` in the submission archive.

- `WORKBENCH` contains `ext_cache/`, `dual_polarity/posterior_inputs.npz`, `edaic_target_context_attribution/development_directions.npz` and `edaic_bounded_official_evaluation/heldout_directions.npz`. The common loader reads both split caches. No official test interview enters a fold or the reported subset.
- `EDAIC` contains the official label file and timed transcripts in the original directory structure.
- `DAIC_WOZ` contains the corresponding speaker-labelled files under `<id>_P/<id>_TRANSCRIPT.csv`. No psychiatrist annotations are needed for this check.

Set the three paths in your shell and run from the repository root.

```bash
python supplement/speaker.py "$WORKBENCH" . "$EDAIC" "$DAIC_WOZ" --output rerun_speaker.json
python supplement/check_speaker.py rerun_speaker.json
```

For expert passage comparisons in the second part of Table S3B, see [passage analyses](passages.md).
