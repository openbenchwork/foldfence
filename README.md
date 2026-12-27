# FoldFence

**Detect validation-label leakage into out-of-fold training features, attribute the
held-out rows and feature cells responsible, and verify a fold-local nested repair.**

Target encoding creates one numeric feature per categorical column using the target.
A common pipeline computes out-of-fold target encodings once across the whole dataset
and then slices those features inside a different outer cross-validation loop. Every
row may look “out-of-fold” for itself, yet outer-training rows can still have encodings
computed from outer-validation labels. FoldFence exposes that dependency with
held-out-label interventions on the real encoders, locates the changed training cells,
minimizes the influencing held-out rows, and verifies a nested fold-local recipe.

## Pre-registered gate result

The gate was copied verbatim from `proposals/batch-09-selected.md` into `GATE.md`
before implementation. `uv run python experiments/check_gate.py` evaluates the
checked-in reports produced by `uv run python experiments/run_all.py` and writes
[`reports/gate.json`](reports/gate.json).

**Snapshot result: PASS** (`all_success_passed=true`, `kill_triggered=false`,
`gate_passed=true`). Pinned environment: Python 3.12.13, scikit-learn 1.9.1,
category-encoders 2.13.0, numpy 2.2.6, pandas 2.2.3.

| ID | Pre-registered threshold | Observed snapshot |
|---|---|---|
| S1 | `coverage.json` exactly 144 configurations across 2 encoder libraries, 3 split strategies, 4 preprocessing arrangements, 6 deterministic datasets per combination | **144/144 executed**, 144 unique cross-cells (2×3×4×6, each populated once); libraries 72+72, splits 48×3, arrangements 36×4, datasets 24×6; rows 100–600 |
| S2 | `pytest tests/global_oof` reproduces outer-validation influence in both libraries using globally precomputed OOF encodings; ≥10 changed training cells per library in designated fixtures | **PASS**; 2 designated fixtures per library, all leak detected; min changed training cells per fold = **240**, per fixture total = **960** (both libraries); `pytest -q tests/global_oof` = 8 passed |
| S3 | 72 unsafe + 72 safe configurations; `detection.true_positive >= 70` and `false_positive <= 1` vs independent row-dependency oracle | **72 unsafe + 72 safe; TP=72, FP=0, TN=72, FN=0**; clean nested controls: 36 total, 0 flagged |
| S4 | Attribution on 40 small cases: `correct_row >= 38` and `correct_column >= 38` | **correct_row=40/40, correct_column=40/40**; minimal changed-cell mask reproduced 40/40, mean minimal influencing-set size 1.775; min planted-row/runner-up score ratio 13.3× |
| S5 | `repairs.json` 0 changed training cells above 1e-10 across 10 fresh held-out-label perturbations for each of 40 repaired cases; unchanged training row IDs and feature dimensions | **40 cases × 10 fresh perturbations = 1,200 fold-level checks; 0 changed cells >1e-10; max abs delta = 0.0**; row IDs and feature dimensions unchanged; original leakage confirmed in 40/40; target-derived columns retained and training-label-dependent |
| Kill K1 | Clean nested encodings routinely flagged | Not triggered (0/36 flagged; 0/72 safe FP) |
| Kill K2 | Test accidentally changes split membership | Not triggered (11,894 split/row-contract checks, 0 violations; adversarial mutation tests pass) |
| Kill K3 | Repair removes all target-derived features | Not triggered (all repaired cases keep 2 target-encoded columns whose values change under training-label intervention) |

The full machine-readable evidence is in `reports/gate.json`; the narrative snapshot
is generated in [`reports/findings.md`](reports/findings.md).

## What it supports

- Real adapters for `sklearn.preprocessing.TargetEncoder` (pinned 1.9.1) and
  `category_encoders.TargetEncoder` (pinned 2.13.0).
- Numeric targets: binary and continuous `target_type`.
- Three frozen outer split strategies: `stratified_kfold`, `shuffled_kfold`,
  `group_kfold` (and grouped inner splits for global/grouped arrangements).
- Four preprocessing arrangements:
  - `global_oof_kfold` — global OOF encodings (plain KFold internal splits), then
    sliced by outer folds (leaking).
  - `global_oof_grouped` — global OOF encodings with GroupKFold internal splits,
    then sliced by outer folds (still leaking via cross-group label mixing).
  - `nested_fold_oof` — inner OOF encodings fitted only on outer-training rows
    (clean).
  - `outer_fit_direct` — encoder fitted and applied on outer-training rows only
    (clean for held-out-label influence, though in-sample for training rows).
- Held-out-label intervention detection with strict frozen split, row-ID, and feature
  contract checks; an independent structural row-dependency oracle; cell-level
  attribution; greedy + black-box-verified minimal influencing row sets; and an
  executable fold-local preprocessing recipe (`NestedFoldRecipe`).

## Quick start

```bash
# Python 3.12 env pinned by uv.lock
uv sync --all-extras

# Regenerate all checked-in evidence deterministically, then evaluate the gate
uv run python experiments/run_all.py
uv run python experiments/check_gate.py
uv run pytest -q

# CLI demo (prints JSON; exits 2 with --fail-on-leak when leakage is found)
uv run foldfence list-datasets
uv run foldfence audit --library sklearn --dataset d100_binary_a \
  --split stratified_kfold --arrangement global_oof_kfold --fail-on-leak
uv run foldfence audit --library category_encoders --dataset d100_binary_a \
  --split stratified_kfold --arrangement nested_fold_oof
```

### Python API

```python
from foldfence import (
    ExperimentConfig,
    NestedFoldRecipe,
    attribute_single_row_influence,
    audit_builder,
    config_builder,
    config_outer_splits,
    default_encoder_spec,
    make_dataset,
)

config = ExperimentConfig(
    library="sklearn",
    split_strategy="stratified_kfold",
    arrangement="global_oof_kfold",
    dataset_id="d100_binary_a",
    target_type="binary",
    seed=4000,
    encoder=default_encoder_spec("sklearn", "binary"),
)
dataset = make_dataset(config.dataset_id)
splits = config_outer_splits(config, dataset)
builder = config_builder(config)

audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, splits)
print(audit["leak_detected"], audit["changed_cells_total"])

# Attribute the dominant held-out row/column on one frozen fold.
attr = attribute_single_row_influence(
    builder, dataset.X, dataset.y, dataset.groups, splits[:1]
)
print(attr.row_id, attr.column, attr.minimal_influencing_rows)

# Executable fold-local repair recipe (uses outer-training labels only).
recipe = NestedFoldRecipe(
    spec=config.encoder,
    split_strategy=config.split_strategy,
    target_type=config.target_type,
    n_inner=config.inner_n_splits,
    seed=config.seed,
)
train_clean, val_clean = recipe.fit_fold(dataset.X, dataset.y, dataset.groups, splits[0])
```

A custom feature-building callable has the signature
`builder(X, y, groups, fold) -> pandas.DataFrame`, must return the outer-training
feature matrix indexed by `fold.train_idx` in order, and keeps its own column names.
`audit_builder` will raise `SplitMembershipError` or `FeatureContractError` if the
callable changes row IDs, fold membership, or feature dimensions under perturbation.

## Repository layout

- `GATE.md` — verbatim pre-registered gate and exact local checks.
- `src/foldfence/` — datasets, splits, real encoder adapters, arrangements, intervention
  engine, independent oracle, experiment definitions, API/CLI, pytest plugin.
- `experiments/run_all.py` — deterministic regeneration of all reports.
- `experiments/check_gate.py` — recomputes S1–S5 and K1–K3 from checked-in reports and
  writes `reports/gate.json`.
- `tests/global_oof/` — S2 live reproduction in both encoder libraries.
- `reports/` — checked-in evidence (`coverage.json`, `global_oof.json`,
  `detection.json`, `attribution.json`, `repairs.json`, `findings.md`,
  `run_manifest.json`, `gate.json`).
- `docs/methodology.md` — formulas, oracle definition, fixture construction,
  attribution/minimization, repair verification, and scope.

## Prior art and honest positioning

- scikit-learn `TargetEncoder` documentation (internal cross-fitting, grouped-split
  metadata routing in 1.9) and issue #32076 discuss grouped target encoding and
  interface limitations.
- Category Encoders `NestedCVWrapper` implements an out-of-fold supervised encoding
  wrapper.
- PreventLeak measures several leakage channels including mean/target encoding;
  FoldGuard uses taint tracking for evaluation-protocol mistakes; LeakProbe uses
  counterfactual perturbations for temporal leakage and explicitly places cross-row
  target encoding outside its scope.

FoldFence does not claim a new upstream bug or maintainer confirmation. The
defensible contribution is the bounded, executable workflow: black-box split-aware
held-out-label intervention, cell-level attribution with an independent row-dependency
oracle, minimal influencing-row witness, and verified fold-local repair on two real
target-encoder libraries.

## Limitations

- A finite set of perturbations cannot prove independence for arbitrary user code; an
  unchanged result means no influence was observed under the tested counterfactuals.
- The gate scope is synthetic categorical tabular data (100–600 rows here, within the
  declared 100–2,000 bound), two categorical features, four arrangements, three split
  strategies, and pinned library versions. Results are not a broad benchmark across
  arbitrary pipelines or real customer datasets.
- No downstream estimator is trained; FoldFence measures preprocessing/runtime label
  influence, not end-to-end model score inflation.
- Attribution cases each use one frozen outer fold with one planted dominant held-out
  row and column; global OOF smoothing lets every held-out row shift prior-mixed cells
  slightly, so attribution ranks dominant magnitude rather than claiming other rows
  are exactly zero. Minimal influencing-row sets are relative to the detector's
  counterfactual values (binary rows already equal to the counterfactual target
  contribute no delta in that specific intervention).
- Repair verifies the provided fold-local nested recipe; it does not automatically
  rewrite arbitrary user pipelines.

## Development

```bash
uv run ruff check .
uv run pytest -q
uv build
```

CI (`.github/workflows/ci.yml`) runs offline/unit and live jobs on `ubuntu-latest`
with pinned dependencies, regenerates and checks the gate evidence, verifies the
checked-in reports are fresh, runs `pytest -q tests/global_oof`, and builds the wheel
and sdist. Apache-2.0 licensed for original code and synthetic fixtures; third-party
libraries retain their own licenses.
