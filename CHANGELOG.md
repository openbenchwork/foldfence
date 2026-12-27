# Changelog

## v0.1.0 — 2026-12-27

Initial public release.

### Added
- Real adapters for `scikit-learn==1.9.1` `TargetEncoder` and
  `category_encoders==2.13.0` `TargetEncoder` with binary/continuous numeric targets
  and deterministic inner/outer split handling.
- Four preprocessing arrangements (`global_oof_kfold`, `global_oof_grouped`,
  `nested_fold_oof`, `outer_fit_direct`) and three frozen split strategies
  (`stratified_kfold`, `shuffled_kfold`, `group_kfold`) over six deterministic
  synthetic datasets (100–600 rows).
- Held-out-label intervention engine with strict frozen-split, row-ID, and feature
  contract validation; independent structural row-dependency oracle; cell-level
  attribution; minimal influencing-row search with black-box mask reproduction;
  executable `NestedFoldRecipe`.
- CLI (`foldfence list-datasets`, `foldfence audit`), pytest plugin fixtures
  (`foldfence_audit`, `foldfence_config`), API exports.
- Deterministic evidence generation (`experiments/run_all.py`) and pre-registered gate
  evaluator (`experiments/check_gate.py`) with checked-in reports under `reports/`.
- Tests (66) including S2 `tests/global_oof` live reproduction, adversarial split
  mutation tests, oracle parity, attribution/repair verification, CLI, plugin, and
  report/checksum/gate checks. CI offline/unit + live jobs; Apache-2.0 license.

### Gate snapshot
- S1: 144 executed configurations across 2 libraries × 3 splits × 4 arrangements × 6
  datasets; every cross-cell populated once.
- S2: both libraries leak globally precomputed OOF encodings; min 240 changed training
  cells per fold, 960 per fixture.
- S3: 72 unsafe + 72 safe; TP=72, FP=0, TN=72, FN=0 vs independent oracle; 0/36 clean
  nested controls flagged.
- S4: 40/40 correct attributed rows and columns; 40/40 minimal masks reproduced.
- S5: 40 repaired cases × 10 fresh perturbations = 1,200 checks, 0 changed training
  cells above 1e-10, row IDs and feature dimensions unchanged, target-derived columns
  retained and training-label-dependent.

### Known limitations
- Finite perturbations cannot prove independence for arbitrary feature builders.
- Synthetic categorical tabular scope only; no downstream model training.
- Attribution evaluates one frozen outer fold per small case and ranks dominant
  influence magnitude; minimal row sets are relative to the detector counterfactual.
- Repair verifies the provided fold-local nested recipe rather than rewriting arbitrary
  pipelines.
