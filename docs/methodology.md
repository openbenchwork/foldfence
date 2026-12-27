# FoldFence methodology

## 1. Problem

Let `X` contain categorical features, `y` numeric targets, optional `groups`, and let
`S = {(train_idx_f, val_idx_f)}` be frozen outer cross-validation splits. A feature
builder takes `(X, y, groups, fold_f)` and returns the outer-training feature matrix
`F_f` indexed by the original row IDs in `train_idx_f`.

FoldFence asks whether `F_f` changes when only `y[val_idx_f]` changes, with `X`,
`groups`, split membership, seeds, and row order fixed. This is validation-label
leakage into outer-training features: a cell `(train_row_id, feature_column)` depends
on a held-out target if changing held-out labels changes that cell.

A changed cell is defined as `abs(F_perturbed - F_baseline) > 1e-10`. The tolerance is
used uniformly in detection, attribution evidence, and repair verification.

## 2. Supported encoders and preprocessing arrangements

Real adapters wrap:

- `sklearn.preprocessing.TargetEncoder` 1.9.1. The adapter passes explicit
  deterministic `(train, test)` internal folds through `cv=[...]`, uses
  `target_type='binary'` or `'continuous'`, and supports `smooth='auto'`, positive
  numeric smoothing, and zero smoothing.
- `category_encoders.TargetEncoder` 2.13.0. Because it has no built-in OOF
  `fit_transform`, the adapter implements deterministic cross-fitting by fitting on
  each internal training subset and transforming its held-out subset, using
  `cols`, `smoothing`, and `min_samples_leaf`.

The four arrangements are:

| Arrangement | What is fitted | Held-out label dependency |
|---|---|---|
| `global_oof_kfold` | One global KFold OOF encoding over all rows, then slice `train_idx_f` | Leaks: outer-validation rows lie in internal training subsets used for some outer-training rows |
| `global_oof_grouped` | One global GroupKFold OOF encoding over all rows, then slice `train_idx_f` | Leaks for the same reason across groups |
| `nested_fold_oof` | Per outer fold, inner OOF encoding fitted only on `train_idx_f` rows | Clean wrt `val_idx_f` labels |
| `outer_fit_direct` | Per outer fold, encoder fit on `train_idx_f`, transform `train_idx_f` | Clean wrt `val_idx_f` labels (training rows include their own labels, but held-out labels are never read) |

Outer split strategies are `stratified_kfold` (StratifiedKFold on binary classes or
deterministic quartile bins for continuous targets), `shuffled_kfold` (KFold with
shuffle), and `group_kfold` (GroupKFold). Inner splits use the declared strategy on the
relevant subset; global OOF arrangements use plain shuffled KFold (`global_oof_kfold`)
or GroupKFold (`global_oof_grouped`). All split arrays are frozen before any label
perturbation.

## 3. Datasets and configuration grid

Six deterministic synthetic datasets (seeds 1101–1106) span 100–600 rows (within the
declared 100–2,000 bound), 8–15 groups, two categorical columns, and binary or
continuous numeric targets:

| Dataset | Rows | Groups | Categories (cat_a, cat_b) | Target |
|---|---:|---:|---|---|
| `d100_binary_a` | 100 | 8 | 5, 7 | binary |
| `d120_binary_b` | 120 | 8 | 6, 8 | binary |
| `d160_continuous_c` | 160 | 10 | 6, 9 | continuous |
| `d240_binary_d` | 240 | 10 | 8, 12 | binary |
| `d360_continuous_e` | 360 | 12 | 10, 14 | continuous |
| `d600_binary_f` | 600 | 15 | 12, 16 | binary |

The full grid is `2 libraries × 3 split strategies × 4 arrangements × 6 datasets =
144` configurations, each with 4 frozen outer folds and 3 inner splits. Default
encoder settings are `smooth='auto'` for scikit-learn and `smoothing=10`,
`min_samples_leaf=20` for Category Encoders in the matrix.

## 4. Intervention engine and split-membership safeguards

For each outer fold `f`:

1. Build baseline features `F_f(y)` and record the expected row index and column list.
2. Construct `y_pert` by changing only `y[val_idx_f]`. For binary-like targets, all
   held-out targets are set to the constant farthest from the held-out mean
   (`1` when held-out mean ≤ 0.5, else `0`). Changed rows therefore move in one
   direction and category/prior sums cannot cancel. For continuous targets, one
   positive offset `max(1, std(y) + 1, ptp(y) + 1)` is added to every held-out target.
3. Verify only held-out targets changed and at least one did change.
4. Build perturbed features `F_f(y_pert)` and compare against the baseline with strict
   contract checks: identical row IDs and order, identical columns/features, finite
   values. A changed cell is `abs(delta) > 1e-10`.
5. Count split/row-ID invariants: frozen fold arrays unchanged, split fingerprint
   unchanged, `X` fingerprint unchanged, returned index equals `train_idx_f`,
   perturbation support is contained in `val_idx_f`.

Violations raise `SplitMembershipError` or `FeatureContractError`. Dedicated tests use
adversarial builders (wrong row indices, dropped columns, mutated fold arrays, mutated
`X`) to confirm each failure is detected, supporting kill criterion K2.

The black-box detector flags a configuration unsafe iff any fold has any changed
training cell. It does not inspect the arrangement name or encoder internals.

## 5. Independent row-dependency oracle

`foldfence.oracle.oracle_row_dependency` is a separate structural implementation that
does not call feature builders, intervention, or label perturbation. It reconstructs
the internal fit sets `T` from the declared split strategy/configuration and evaluates
the documented aggregation formulas:

- **scikit-learn positive smoothing** (`smooth > 0`): encoding uses
  `(n_c mean_c + m prior)/(n_c + m)`; the prior mean depends on every target in `T`, so
  any cell whose `T` contains a held-out row depends on it.
- **scikit-learn `smooth='auto'`** (1.9.1): `lambda = v*n_c / (v*n_c + ssd_c/n_c)`,
  `encoding = lambda*mean_c + (1-lambda)*prior`. If `ssd_c > 0` for the cell category
  in `T`, the prior term gives dependence on all targets in `T`; if the category is
  homogeneous inside `T` (`ssd_c == 0`), `lambda = 1` and only held-out rows in the
  same category inside `T` matter. Unseen categories (`n_c == 0`) fall back to the
  prior and depend on all of `T`.
- **scikit-learn `smooth=0`**: category mean only, with unseen-category prior fallback.
- **Category Encoders**: `w = expit((n_c - min_samples_leaf)/smoothing)`,
  `encoding = prior*(1-w) + mean_c*w`; when `1-w > 0`, dependence propagates through
  the prior to all of `T`; when `1-w` is exactly zero in float64, only same-category
  held-out rows in `T` contribute. Unseen categories use the prior.

The oracle reports dependent cell counts, per-column counts, and involved held-out
rows per fold and configuration. Across the 144 configurations it classifies exactly
72 unsafe and 72 safe; the intervention detector matches it 144/144 (TP=72, FP=0).

## 6. Attribution and minimal influencing rows

Each of the 40 attribution cases is a 100-row synthetic dataset with 10 groups, two
categorical features, binary or continuous target, and one frozen outer fold selected
from a 3-fold partition (`n_splits=3` partition was used to choose the fold; only that
frozen fold is evaluated). The generator recodes categories so:

- the planted validation row `r` shares a rare category only with one outer-training
  row `i` whose internal encoding fit set `T_i` contains `r` and not `i`;
- `r`'s other categorical column has a private category absent from all training rows;
- all other rows use two frequent categories.

The encoder is `smooth=1.0` for scikit-learn or `min_samples_leaf=1, smoothing=10`
for Category Encoders, with 3 inner splits and a leaking global arrangement. The
attribution algorithm scans every validation row, perturbs only that row (binary
flip or positive additive shift), builds features, and records the absolute delta
matrix. Rows are ranked by maximum cell delta; the attributed column is the column
with largest maximum delta for the winning row. Across 40 cases, the planted row and
column are recovered 40/40 with a minimum winner/runner-up score ratio of 13.3×.

For the winning fold, minimization uses the detector counterfactual values: it finds
a subset of held-out rows whose individual changed-cell masks greedily cover the full
changed-cell mask, then verifies by replaying the subset that its boolean changed-cell
mask exactly equals the full perturbation mask, augments if needed, and applies
leave-one-out pruning with black-box replay. All 40 minimal sets reproduce the full
mask; sizes are 1–2 (mean 1.775).

## 7. Repair recipe and verification

`NestedFoldRecipe` implements fold-local preprocessing:

1. Inner splits are computed from the outer-training rows only.
2. Inner-OOF encodings for outer-training rows are fitted only on inner-training
   subsets of the outer-training fold.
3. Outer-validation rows are transformed using an encoder fitted on the full
   outer-training fold (scanning validation rows gets no label information from the
   validation fold).

Each of the 40 repair cases uses a fresh deterministic small dataset (100/120/140
rows), both libraries, all three split strategies, and both leaking arrangements.
Baseline original features are confirmed leaking in 40/40 cases. For each case we
apply 10 fresh random held-out-label perturbations (binary: flip each held-out label
with probability 0.5, ensuring at least one flip; continuous: fresh positive random
offsets), rebuild repaired outer-training features per fold for every perturbation,
and compare. All 1,200 fold-level comparisons have zero changed cells above `1e-10`
and max absolute delta `0.0`. Training row IDs, row order, feature columns, and feature
dimensions are unchanged. Target-derived features are retained: all repaired cases
keep both encoded feature columns, and a training-label intervention changes hundreds
of repaired training cells per case, showing the features are still target-derived and
the repair did not simply delete them (K3).

## 8. Gate evaluation and determinism

`experiments/run_all.py` executes all phases in-process using real libraries and writes
`coverage.json`, `global_oof.json`, `detection.json`, `attribution.json`,
`repairs.json`, generated `findings.md`, and `run_manifest.json` with SHA-256 checksums.
No wall-clock timestamps are written into reports (timings go to ignored
`.runtime/timings.json`). `experiments/check_gate.py` re-reads the reports, verifies
manifest checksums, recomputes each criterion's observed values from raw entries/cases
(not summary fields), evaluates K1–K3, and writes `reports/gate.json`. The gate passes
only if every S1–S5 criterion passes, no kill criterion triggers, all reports are
present, and checksums match.

Scope: CPU-only, deterministic seeds, synthetic tabular data only, no model weights,
no paid APIs or network calls during gate execution, and bounded runtime/memory.
