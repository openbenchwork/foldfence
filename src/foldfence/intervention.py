"""Held-out-label intervention engine, cell comparison and attribution helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .arrangements import FeatureBuilder
from .splits import Fold, splits_fingerprint

DEFAULT_TOLERANCE = 1e-10
FeatureFrame = pd.DataFrame


class SplitMembershipError(RuntimeError):
    """Raised when an intervention observes changed outer split membership or row IDs."""


class FeatureContractError(RuntimeError):
    """Raised when returned feature dimensions or columns violate the frozen contract."""


def _is_binary_like(y: np.ndarray) -> bool:
    arr = np.asarray(y, dtype=float)
    if arr.size == 0:
        return False
    uniq = np.unique(arr)
    return bool(np.all(np.isin(uniq, [0.0, 1.0])) and len(uniq) >= 1)


def detection_perturbation(y: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
    """Deterministic counterfactual changing only held-out targets.

    For binary-like targets every held-out value is set to the constant farthest
    from the held-out mean, so changed rows all move in the same direction and
    category/prior sums cannot cancel. Continuous targets receive one positive
    offset large enough to be numerically unambiguous.
    """
    y_arr = np.asarray(y, dtype=float)
    val = np.asarray(val_idx, dtype=np.int64)
    out = y_arr.copy()
    if len(val) == 0:
        raise ValueError("Held-out fold is empty")
    if _is_binary_like(y_arr):
        target = 1.0 if float(np.mean(y_arr[val])) <= 0.5 else 0.0
        out[val] = target
    else:
        scale = max(1.0, float(np.std(y_arr)) + 1.0, float(np.ptp(y_arr)) + 1.0)
        out[val] = y_arr[val] + scale
    return out


def single_row_counterfactual_value(y: np.ndarray, row: int) -> float:
    """Counterfactual target value for one held-out row (flip or positive shift)."""
    y_arr = np.asarray(y, dtype=float)
    if _is_binary_like(y_arr):
        return float(1.0 - y_arr[row]) if y_arr[row] in (0.0, 1.0) else float(1.0 - round(y_arr[row]))
    scale = max(1.0, float(np.std(y_arr)) + 1.0, float(np.ptp(y_arr)) + 1.0)
    return float(y_arr[row] + scale)


def perturb_single_row(y: np.ndarray, row: int) -> np.ndarray:
    out = np.asarray(y, dtype=float).copy()
    row = int(row)
    new_value = single_row_counterfactual_value(y, row)
    if new_value == out[row]:
        # Binary target values can be non-canonical floats; force a different value.
        new_value = 1.0 if out[row] == 0.0 else 0.0
    out[row] = new_value
    return out


def perturb_rows_with_values(y: np.ndarray, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.asarray(y, dtype=float).copy()
    rows = np.asarray(rows, dtype=np.int64)
    vals = np.asarray(values, dtype=float)
    out[rows] = vals
    return out


def fresh_perturbation(y: np.ndarray, val_idx: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Fresh random held-out-label perturbation; returns (perturbed y, changed count)."""
    y_arr = np.asarray(y, dtype=float)
    val = np.asarray(val_idx, dtype=np.int64)
    out = y_arr.copy()
    if len(val) == 0:
        raise ValueError("Held-out fold is empty")
    rng = np.random.default_rng(int(seed))
    if _is_binary_like(y_arr):
        flips = rng.random(len(val)) < 0.5
        if not np.any(flips):
            flips[int(rng.integers(0, len(val)))] = True
        # Ensure every flipped row actually changes value.
        for pos in np.flatnonzero(flips):
            row = int(val[pos])
            out[row] = 1.0 if y_arr[row] <= 0.5 else 0.0
    else:
        scale = max(1.0, float(np.std(y_arr)) + 1.0, float(np.ptp(y_arr)) + 1.0)
        noise = rng.normal(loc=1.0, scale=0.75, size=len(val)) * scale
        too_small = np.abs(noise) < 0.05 * scale
        noise[too_small] = np.where(noise[too_small] >= 0, 0.25 * scale, -0.25 * scale)
        out[val] = y_arr[val] + noise
    changed = int(np.sum(out != y_arr))
    if changed == 0:
        row = int(val[0])
        out[row] = y_arr[row] + (1.0 if not _is_binary_like(y_arr) else (1.0 if y_arr[row] == 0.0 else -1.0))
        changed = 1
    return out, changed


@dataclass
class FoldIntervention:
    fold_id: int
    n_train: int
    n_val: int
    n_features: int
    n_cells: int
    changed_cells: int
    max_abs_delta: float
    perturbation_changed_rows: int
    split_checks: int
    split_violations: int
    columns: list[str]
    top_changes: list[dict[str, Any]] = field(default_factory=list)
    changed_mask: np.ndarray | None = None
    delta_matrix: np.ndarray | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_features": self.n_features,
            "n_cells": self.n_cells,
            "changed_cells": self.changed_cells,
            "max_abs_delta": self.max_abs_delta,
            "perturbation_changed_rows": self.perturbation_changed_rows,
            "split_checks": self.split_checks,
            "split_violations": self.split_violations,
            "top_changes": self.top_changes,
        }


def compare_feature_frames(
    baseline: FeatureFrame,
    perturbed: FeatureFrame,
    tolerance: float = DEFAULT_TOLERANCE,
    collect_matrices: bool = False,
    max_top: int = 10,
) -> dict[str, Any]:
    """Compare two feature matrices strictly enforcing row IDs and column contract."""
    if not baseline.index.equals(perturbed.index):
        raise SplitMembershipError("Training row IDs/order changed between baseline and perturbation")
    if list(baseline.columns) != list(perturbed.columns):
        raise FeatureContractError("Feature columns changed between baseline and perturbation")
    if baseline.shape != perturbed.shape:
        raise FeatureContractError("Feature dimension changed between baseline and perturbation")
    base_arr = baseline.to_numpy(dtype=float)
    pert_arr = perturbed.to_numpy(dtype=float)
    if not np.all(np.isfinite(base_arr)) or not np.all(np.isfinite(pert_arr)):
        raise FeatureContractError("Non-finite feature values returned by builder")
    delta = np.abs(pert_arr - base_arr)
    changed_mask = delta > tolerance
    changed_cells = int(np.sum(changed_mask))
    max_abs_delta = float(delta.max()) if delta.size else 0.0
    top_changes: list[dict[str, Any]] = []
    if changed_cells > 0 and max_top > 0:
        # Top changed cells by absolute delta, with a complete deterministic
        # tie-break: (delta desc, train row id asc, column asc).  The previous
        # argpartition tie order could differ across CPUs/NumPy builds.
        ncols = delta.shape[1]
        flat = delta.ravel()
        critical = np.flatnonzero(flat > tolerance)
        row_ids = [int(v) for v in baseline.index]
        cols = list(baseline.columns)
        ordered = sorted(
            (int(idx) for idx in critical),
            key=lambda idx: (-float(flat[idx]), row_ids[idx // ncols], cols[idx % ncols]),
        )
        for idx in ordered[:max_top]:
            r, c = divmod(idx, ncols)
            top_changes.append(
                {
                    "train_row_id": row_ids[r],
                    "column": cols[c],
                    "baseline": float(base_arr[r, c]),
                    "perturbed": float(pert_arr[r, c]),
                    "abs_delta": float(delta[r, c]),
                }
            )
    return {
        "n_features": baseline.shape[1],
        "n_cells": int(baseline.size),
        "changed_cells": changed_cells,
        "max_abs_delta": max_abs_delta,
        "top_changes": top_changes,
        "changed_mask": changed_mask if collect_matrices else None,
        "delta_matrix": delta if collect_matrices else None,
    }


def _validate_contract_frame(
    frame: FeatureFrame,
    expected_index: pd.Index,
    expected_columns: list[str] | None,
    label: str,
) -> list[str]:
    if not isinstance(frame, pd.DataFrame):
        raise SplitMembershipError(f"{label} feature builder must return a pandas DataFrame")
    if not frame.index.equals(expected_index):
        raise SplitMembershipError(f"{label} changed outer-training row IDs or row order")
    cols = list(frame.columns)
    if expected_columns is not None and cols != expected_columns:
        raise FeatureContractError(f"{label} changed feature columns or dimensions")
    if not np.all(np.isfinite(frame.to_numpy(dtype=float))):
        raise FeatureContractError(f"{label} returned non-finite feature values")
    return cols


def validate_perturbation_only_heldout(y_base: np.ndarray, y_pert: np.ndarray, val_idx: np.ndarray) -> int:
    """Verify only held-out labels changed and at least one actually changed."""
    y_base_arr = np.asarray(y_base, dtype=float)
    y_pert_arr = np.asarray(y_pert, dtype=float)
    if y_base_arr.shape != y_pert_arr.shape:
        raise SplitMembershipError("Target vector shape changed during perturbation")
    val_mask = np.zeros(len(y_base_arr), dtype=bool)
    val_mask[np.asarray(val_idx, dtype=np.int64)] = True
    if not np.array_equal(y_base_arr[~val_mask], y_pert_arr[~val_mask]):
        raise SplitMembershipError("Perturbation modified non-held-out targets")
    changed = int(np.sum(y_base_arr[val_mask] != y_pert_arr[val_mask]))
    if changed == 0:
        raise SplitMembershipError("Perturbation did not change any held-out target")
    return changed


def _x_fingerprint(X: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(X.shape, dtype=np.int64).tobytes())
    for col in X.columns:
        for val in X[col].astype(str).to_numpy():
            h.update(val.encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()


def run_fold_intervention(
    builder: FeatureBuilder,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    fold: Fold,
    tolerance: float = DEFAULT_TOLERANCE,
    collect_matrices: bool = False,
    perturb_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> FoldIntervention:
    """Run one frozen-fold held-out-label intervention and compare training features."""
    y_base = np.asarray(y, dtype=float).copy()
    train_idx = np.asarray(fold.train_idx, dtype=np.int64)
    val_idx = np.asarray(fold.val_idx, dtype=np.int64)
    train_idx_snapshot = train_idx.copy()
    val_idx_snapshot = val_idx.copy()
    expected_index = pd.Index(train_idx)
    x_fp_before = _x_fingerprint(X)
    split_fp_before = splits_fingerprint([fold])

    baseline = builder(X, y_base.copy(), groups, fold)
    columns = _validate_contract_frame(baseline, expected_index, None, "baseline")
    split_checks = 2  # baseline row IDs; frozen split snapshot
    split_violations = 0

    y_pert = perturb_fn(y_base, val_idx) if perturb_fn is not None else detection_perturbation(y_base, val_idx)
    changed_targets = validate_perturbation_only_heldout(y_base, y_pert, val_idx)
    if not np.array_equal(fold.train_idx, train_idx_snapshot) or not np.array_equal(fold.val_idx, val_idx_snapshot):
        split_violations += 1
        raise SplitMembershipError("Frozen fold membership mutated during intervention")
    if splits_fingerprint([fold]) != split_fp_before:
        split_violations += 1
        raise SplitMembershipError("Split fingerprint changed during intervention")
    if _x_fingerprint(X) != x_fp_before:
        split_violations += 1
        raise SplitMembershipError("Dataset rows were modified during intervention")
    split_checks += 3

    perturbed = builder(X, y_pert.copy(), groups, fold)
    _validate_contract_frame(perturbed, expected_index, columns, "perturbed")
    split_checks += 2

    if not np.array_equal(fold.train_idx, train_idx_snapshot) or not np.array_equal(fold.val_idx, val_idx_snapshot):
        split_violations += 1
        raise SplitMembershipError("Frozen fold membership mutated after perturbed build")
    if splits_fingerprint([fold]) != split_fp_before:
        split_violations += 1
        raise SplitMembershipError("Split fingerprint changed after perturbed build")
    split_checks += 1

    cmp = compare_feature_frames(
        baseline,
        perturbed,
        tolerance=tolerance,
        collect_matrices=collect_matrices,
        max_top=10,
    )
    n_features = cmp["n_features"]
    return FoldIntervention(
        fold_id=fold.fold_id,
        n_train=len(train_idx),
        n_val=len(val_idx),
        n_features=n_features,
        n_cells=cmp["n_cells"],
        changed_cells=cmp["changed_cells"],
        max_abs_delta=cmp["max_abs_delta"],
        perturbation_changed_rows=changed_targets,
        split_checks=split_checks,
        split_violations=split_violations,
        columns=columns,
        top_changes=cmp["top_changes"],
        changed_mask=cmp["changed_mask"],
        delta_matrix=cmp["delta_matrix"],
    )


def audit_builder(
    builder: FeatureBuilder,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    splits: list[Fold],
    tolerance: float = DEFAULT_TOLERANCE,
    collect_matrices: bool = False,
) -> dict[str, Any]:
    """Run held-out-label interventions on every outer fold for one configuration."""
    fold_results = []
    for fold in splits:
        result = run_fold_intervention(
            builder,
            X,
            y,
            groups,
            fold,
            tolerance=tolerance,
            collect_matrices=collect_matrices,
        )
        fold_results.append(result)
    # Validate overall split partition invariance.
    split_membership_ok = all(
        sorted(np.concatenate([f.train_idx, f.val_idx]).tolist()) == list(range(len(X))) for f in splits
    )
    split_checks = sum(r.split_checks for r in fold_results) + len(splits)
    split_violations = sum(r.split_violations for r in fold_results) + (0 if split_membership_ok else 1)
    if not split_membership_ok:
        raise SplitMembershipError("Outer splits do not partition dataset rows")
    leak_detected = any(r.changed_cells > 0 for r in fold_results)
    return {
        "leak_detected": bool(leak_detected),
        "changed_cells_total": int(sum(r.changed_cells for r in fold_results)),
        "changed_cells_max_fold": int(max((r.changed_cells for r in fold_results), default=0)),
        "max_abs_delta": float(max((r.max_abs_delta for r in fold_results), default=0.0)),
        "split_checks": int(split_checks),
        "split_violations": int(split_violations),
        "folds": [r.summary() for r in fold_results],
        "fold_results": fold_results,
    }


@dataclass
class AttributionResult:
    row_id: int | None
    column: str | None
    fold_id: int | None
    train_row_id: int | None
    cell_abs_delta: float
    row_score: float
    column_score: float
    runner_up_row_id: int | None
    runner_up_row_score: float
    top_rows: list[dict[str, Any]]
    column_scores: dict[str, float]
    minimal_influencing_rows: list[int]
    minimal_set_size: int
    minimal_mask_reproduced: bool
    full_changed_cells: int
    minimal_changed_cells: int
    split_checks: int
    split_violations: int

    def summary(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "column": self.column,
            "fold_id": self.fold_id,
            "train_row_id": self.train_row_id,
            "cell_abs_delta": self.cell_abs_delta,
            "row_score": self.row_score,
            "column_score": self.column_score,
            "runner_up_row_id": self.runner_up_row_id,
            "runner_up_row_score": self.runner_up_row_score,
            "top_rows": self.top_rows,
            "column_scores": self.column_scores,
            "minimal_influencing_rows": self.minimal_influencing_rows,
            "minimal_set_size": self.minimal_set_size,
            "minimal_mask_reproduced": self.minimal_mask_reproduced,
            "full_changed_cells": self.full_changed_cells,
            "minimal_changed_cells": self.minimal_changed_cells,
            "split_checks": self.split_checks,
            "split_violations": self.split_violations,
        }


def _greedy_minimal_rows(
    full_mask: np.ndarray,
    row_masks: dict[int, np.ndarray],
    row_ids: list[int],
) -> list[int]:
    """Greedy set cover + pruning over single-row changed-cell masks."""
    target = full_mask.ravel()
    uncovered = set(np.flatnonzero(target).tolist())
    if not uncovered:
        return []
    selected: list[int] = []
    mask_flat = {row: row_masks[row].ravel() for row in row_ids if row in row_masks and row_masks[row].any()}
    remaining = dict(mask_flat)
    while uncovered and remaining:
        best_row = None
        best_cover: set[int] = set()
        for row, flat in remaining.items():
            cover = set(np.flatnonzero(flat).tolist()) & uncovered
            if len(cover) > len(best_cover) or (len(cover) == len(best_cover) and best_row is not None and row < best_row):
                best_row = row
                best_cover = cover
        if best_row is None or not best_cover:
            break
        selected.append(best_row)
        uncovered -= best_cover
        remaining.pop(best_row, None)
    # Prune rows made redundant by later selections.
    pruned: list[int] = []
    for row in selected:
        others: set[int] = set()
        for other in selected:
            if other == row:
                continue
            others |= set(np.flatnonzero(mask_flat[other]).tolist()) if other in mask_flat else set()
        if not (set(np.flatnonzero(mask_flat[row]).tolist()) - others) and len(selected) > 1:
            if set(np.flatnonzero(mask_flat[row]).tolist()) <= others:
                continue
        pruned.append(row)
    return sorted(set(pruned))


@dataclass
class MinimizationResult:
    rows: list[int]
    mask_reproduced: bool
    full_changed_cells: int
    minimal_changed_cells: int
    split_checks: int
    split_violations: int


def minimize_influencing_rows(
    builder: FeatureBuilder,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    fold: Fold,
    tolerance: float = DEFAULT_TOLERANCE,
) -> MinimizationResult:
    """Find an inclusion-minimal subset of held-out rows reproducing the full changed-cell mask.

    The counterfactual values are those of the deterministic held-out perturbation
    used by the detector. Only held-out rows whose labels actually change under
    that counterfactual can appear in the minimal set. The selected subset is
    replayed through the black-box builder and must reproduce the exact boolean
    changed-cell mask of perturbing the whole held-out fold; redundant rows are
    removed by leave-one-out checks.
    """
    y_arr = np.asarray(y, dtype=float)
    val_idx = np.asarray(fold.val_idx, dtype=np.int64)
    train_idx = np.asarray(fold.train_idx, dtype=np.int64)
    expected_index = pd.Index(train_idx)
    y_det = detection_perturbation(y_arr, val_idx)
    validate_perturbation_only_heldout(y_arr, y_det, val_idx)
    baseline = builder(X, y_arr.copy(), groups, fold)
    columns = _validate_contract_frame(baseline, expected_index, None, "baseline")
    full_features = builder(X, y_det.copy(), groups, fold)
    _validate_contract_frame(full_features, expected_index, columns, "full perturbation")
    full_cmp = compare_feature_frames(
        baseline, full_features, tolerance=tolerance, collect_matrices=True
    )
    split_checks = 4
    split_violations = 0
    full_mask = full_cmp["changed_mask"]
    assert full_mask is not None
    if full_cmp["changed_cells"] == 0:
        return MinimizationResult([], True, 0, 0, split_checks, split_violations)

    changed_rows = [int(r) for r in val_idx if y_det[int(r)] != y_arr[int(r)]]
    row_masks: dict[int, np.ndarray] = {}
    for row in changed_rows:
        y_row = y_arr.copy()
        y_row[row] = y_det[row]
        feats = builder(X, y_row, groups, fold)
        _validate_contract_frame(feats, expected_index, columns, "single changed-row perturbation")
        split_checks += 1
        cmp = compare_feature_frames(baseline, feats, tolerance=tolerance, collect_matrices=True)
        assert cmp["changed_mask"] is not None
        row_masks[row] = cmp["changed_mask"]

    selected = _greedy_minimal_rows(full_mask, row_masks, changed_rows)

    def subset_reproduces(rows: list[int]) -> tuple[bool, int]:
        y_sub = y_arr.copy()
        if rows:
            y_sub[np.asarray(rows, dtype=np.int64)] = y_det[np.asarray(rows, dtype=np.int64)]
        feats = builder(X, y_sub, groups, fold)
        _validate_contract_frame(feats, expected_index, columns, "subset perturbation")
        cmp = compare_feature_frames(baseline, feats, tolerance=tolerance, collect_matrices=True)
        assert cmp["changed_mask"] is not None
        return bool(np.array_equal(cmp["changed_mask"], full_mask)), int(cmp["changed_cells"])

    reproduced, minimal_changed = subset_reproduces(selected)
    if not reproduced:
        # Defensive augmentation in case non-additive smoothing made a single-row
        # mask miss a cell that requires several rows jointly.
        remaining = [r for r in changed_rows if r not in selected]
        remaining.sort(key=lambda r: (-int(row_masks[r].sum()), r))
        while remaining and not reproduced:
            candidate = selected + [remaining.pop(0)]
            ok, n_changed = subset_reproduces(candidate)
            if n_changed >= minimal_changed or ok:
                selected = candidate
                reproduced = ok
                minimal_changed = n_changed
            split_checks += 1
    # Leave-one-out 1-minimality pruning via black-box verification.
    for row in list(selected):
        if len(selected) <= 1:
            break
        candidate = [r for r in selected if r != row]
        ok, n_changed = subset_reproduces(candidate)
        split_checks += 1
        if ok:
            selected = candidate
            reproduced = True
            minimal_changed = n_changed
    return MinimizationResult(
        rows=sorted(int(r) for r in selected),
        mask_reproduced=bool(reproduced),
        full_changed_cells=int(full_cmp["changed_cells"]),
        minimal_changed_cells=int(minimal_changed),
        split_checks=int(split_checks),
        split_violations=int(split_violations),
    )


def attribute_single_row_influence(
    builder: FeatureBuilder,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    splits: list[Fold],
    tolerance: float = DEFAULT_TOLERANCE,
) -> AttributionResult:
    """Identify the most influential held-out row and feature column by magnitude.

    Scans every validation row once (each row is held out in one outer fold) and
    ranks rows by maximum absolute cell change and columns by maximum absolute
    change within the winning row's perturbation. Also returns a greedy minimal
    set of validation rows whose individual change masks cover the full
    held-out perturbation mask of the winning fold.
    """
    y_arr = np.asarray(y, dtype=float)
    row_records: list[dict[str, Any]] = []
    split_checks = 0
    split_violations = 0
    columns_ref: list[str] | None = None
    fold_by_id = {f.fold_id: f for f in splits}

    for fold in splits:
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        val_idx = np.asarray(fold.val_idx, dtype=np.int64)
        expected_index = pd.Index(train_idx)
        base = builder(X, y_arr.copy(), groups, fold)
        cols = _validate_contract_frame(base, expected_index, columns_ref, "baseline")
        columns_ref = cols
        split_checks += 1
        base_values = base.to_numpy(dtype=float)
        for row in val_idx:
            row_i = int(row)
            y_pert = perturb_single_row(y_arr, row_i)
            changed_targets = validate_perturbation_only_heldout(y_arr, y_pert, val_idx)
            if changed_targets != 1:
                split_violations += 1
                raise SplitMembershipError("Single-row perturbation changed more than one target")
            pert = builder(X, y_pert, groups, fold)
            _validate_contract_frame(pert, expected_index, columns_ref, "single-row perturbation")
            split_checks += 1
            delta = np.abs(pert.to_numpy(dtype=float) - base_values)
            col_scores = delta.max(axis=0) if delta.size else np.zeros(len(cols))
            best_flat = int(np.argmax(delta)) if delta.size else 0
            best_r, best_c = divmod(best_flat, delta.shape[1]) if delta.shape[1] else (0, 0)
            best_delta = float(delta[best_r, best_c]) if delta.size else 0.0
            row_records.append(
                {
                    "row_id": row_i,
                    "fold_id": fold.fold_id,
                    "row_score": best_delta,
                    "column_scores": {cols[j]: float(col_scores[j]) for j in range(len(cols))},
                    "best_column": cols[int(np.argmax(col_scores))] if len(cols) else None,
                    "train_row_id": int(train_idx[best_r]),
                    "cell_abs_delta": best_delta,
                }
            )

    if not row_records:
        return AttributionResult(
            None, None, None, None, 0.0, 0.0, 0.0, None, 0.0, [], {}, [], 0, True, 0, 0, split_checks, split_violations
        )

    # Deterministic ranking: score descending, then row_id ascending.
    row_records_sorted = sorted(row_records, key=lambda rec: (-rec["row_score"], rec["row_id"]))
    winner = row_records_sorted[0]
    runner = row_records_sorted[1] if len(row_records_sorted) > 1 else None
    col_items = sorted(winner["column_scores"].items(), key=lambda kv: (-kv[1], kv[0]))
    best_column = col_items[0][0] if col_items else None
    best_column_score = float(col_items[0][1]) if col_items else 0.0

    # Minimize influencing rows for the winning fold with a consistent
    # counterfactual and black-box mask reproduction verification.
    fold = fold_by_id[int(winner["fold_id"])]
    minim = minimize_influencing_rows(builder, X, y_arr, groups, fold, tolerance=tolerance)
    split_checks += minim.split_checks
    split_violations += minim.split_violations

    top_rows = [
        {
            "row_id": rec["row_id"],
            "fold_id": rec["fold_id"],
            "row_score": float(rec["row_score"]),
            "best_column": rec["best_column"],
        }
        for rec in row_records_sorted[:5]
    ]
    return AttributionResult(
        row_id=int(winner["row_id"]),
        column=best_column,
        fold_id=int(winner["fold_id"]),
        train_row_id=int(winner["train_row_id"]),
        cell_abs_delta=float(winner["cell_abs_delta"]),
        row_score=float(winner["row_score"]),
        column_score=best_column_score,
        runner_up_row_id=int(runner["row_id"]) if runner is not None else None,
        runner_up_row_score=float(runner["row_score"]) if runner is not None else 0.0,
        top_rows=top_rows,
        column_scores={k: float(v) for k, v in sorted(winner["column_scores"].items())},
        minimal_influencing_rows=minim.rows,
        minimal_set_size=len(minim.rows),
        minimal_mask_reproduced=minim.mask_reproduced,
        full_changed_cells=minim.full_changed_cells,
        minimal_changed_cells=minim.minimal_changed_cells,
        split_checks=split_checks,
        split_violations=split_violations,
    )
