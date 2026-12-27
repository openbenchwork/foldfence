# FoldFence — pre-registered release gate

Copied verbatim from `proposals/batch-09-selected.md` (foldfence) before any implementation.
No success or kill criterion depends on external humans, maintainers, stars, downloads or adoption.

### foldfence
- S1: coverage.json exactly 144 configurations across 2 encoder libraries, 3 split strategies, 4 preprocessing arrangements, 6 deterministic datasets per combination.
- S2: pytest tests/global_oof reproduces outer-validation influence in both libraries using globally precomputed out-of-fold encodings; >=10 changed training cells per library in designated fixtures.
- S3: 72 unsafe + 72 safe configurations; detection.true_positive >=70 and false_positive <=1 vs independent row-dependency oracle.
- S4: attribution on 40 small cases: correct_row >=38 and correct_column >=38.
- S5: repairs.json 0 changed training cells above 1e-10 across 10 fresh held-out-label perturbations per each of 40 repaired cases; unchanged training row IDs and feature dimensions.
- Kill: clean nested encodings routinely flagged; test accidentally changes split membership; repair removes all target-derived features.
- Pinned scikit-learn 1.9.x + Category Encoders; synthetic tabular data only.

## Gate decision

A project passes only if ALL success criteria pass (`reports/gate.json`) and NO kill criterion
triggers. On failure: no repo/push/tag/release; report NOT RELEASED.

## Exact local checks

All evidence is regenerated deterministically from real runs against the pinned environments:

- `uv run python experiments/run_all.py` — runs the 144-configuration coverage and
  detection matrix, the `tests/global_oof` fixtures, the 40 attribution cases, and the
  40 repair verification cases; writes `reports/coverage.json`, `reports/global_oof.json`,
  `reports/detection.json`, `reports/attribution.json`, `reports/repairs.json`, and
  `reports/run_manifest.json`.
- `uv run pytest -q tests/global_oof` — live reproduction of outer-validation influence in
  both encoder libraries using globally precomputed out-of-fold encodings (S2).
- `uv run pytest -q` — full test suite, including split-membership invariance, exact
  repair verification, oracle parity, and gate report consistency.
- `uv run python experiments/check_gate.py` — evaluates every criterion below from the
  checked-in reports and emits `reports/gate.json`.

Operational definitions used by the automated check (none relaxes the pre-registered
thresholds above):

- A changed training cell is a cell of the outer-training feature matrix whose absolute
  difference between baseline and held-out-label perturbation exceeds `1e-10`.
- Detection: the black-box intervention detector flags a configuration unsafe iff at least
  one outer fold has at least one changed training cell after perturbing only held-out
  targets with features, splits, seeds and row order frozen. The independent
  row-dependency oracle computes row-level influence analytically from the encoder
  aggregation formulas and actual fold/category memberships, without calling the
  intervention comparison path.
- K1 (clean nested encodings routinely flagged): triggered if more than one of the 36 clean
  nested configurations (`nested_fold_oof` arrangement) is flagged unsafe, or if total safe
  false positives exceed the S3 ceiling of 1.
- K2 (test accidentally changes split membership): triggered if any intervention or test
  sees different train/validation row indices, fold order, row IDs, or target values on
  rows outside the designated held-out fold; every intervention asserts this invariant and
  the count of violations is recorded in `reports/detection.json` and `reports/run_manifest.json`.
- K3 (repair removes all target-derived features): triggered if any repaired case has zero
  retained target-encoded columns, changed feature dimensions, or target-encoded feature
  values that do not depend on training labels under fixed splits/held-out labels
  (verified by a training-label intervention on the repaired recipe).

## Scope constraints (from the task and proposal)

- Pinned scikit-learn 1.9.x and Category Encoders in isolated pinned environments; CPU-only.
- Synthetic tabular data with 100–2,000 rows only; no model weights, paid APIs, or network
  calls during gate execution.
- Deterministic seeds and bounded memory/time; artifacts under `.runtime/` are ignored and
  checked-in `reports/` are produced by code.

## Post-release (not part of gate)

Distribution via PyPI/CI examples only after the gate passes; no external adoption or
maintainer criteria.
