# Validation record

The regression script `validate_anes.py` was run on the eight-model political-opinion compact prediction archive supplied by the author. It compared 586 numerical values per model: 64 matched condition comparisons (pair counts, change rates, full and alternative accuracy, net accuracy change, corrections and spoils), 65 unpaired accuracy estimates and counts, and four deletion-level summaries. All eight models passed within absolute tolerance 1e-10; observed differences were below 7e-17. Total rows read: 2,913,560. The first six models were processed in one invocation and the last two in a second invocation after a runtime timeout; all eight individual comparisons completed. `anes_validation.json` records the per-model results. No private prediction data are included.

This validates point estimates against the original exported analyses, not the original model inference, sampling procedure, voting or ordinal robustness exports, or exact bootstrap intervals. The validation script reconstructs condition families from the existing names and uses the original `is_valid_pair` eligibility flag. It does not regenerate the original sampled permutations. The generic package uses a new reproducible design when generating perturbations.

Reproduce with the author's archive (not included):

```bash
python validation/validate_anes.py /path/to/analysis_eight_models_full.zip --output validation_results.json
```

For shorter runs, use `--models haiku55` or another model identifier. Unit tests and the fictional example do not require this archive.
