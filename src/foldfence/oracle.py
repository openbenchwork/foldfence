"""Independent structural row-dependency oracle.

This module deliberately does not call the intervention engine or any feature
builder. It reconstructs fold/training-set membership from the declared
configuration and evaluates the documented target-encoding aggregation formulas
to decide whether each outer-training feature cell has nonzero mathematical
dependence on any held-out target value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from .datasets import Dataset
from .encoders import EncoderSpec
from .splits import Fold


@dataclass
class OracleResult:
    unsafe: bool
    dependent_cells: int
    dependent_cells_by_column: dict[str, int]
    dependent_heldout_rows: list[int]
    total_cells: int
    fold_details: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "unsafe": self.unsafe,
            "dependent_cells": self.dependent_cells,
            "dependent_cells_by_column": self.dependent_cells_by_column,
            "dependent_heldout_rows": self.dependent_heldout_rows,
            "total_cells": self.total_cells,
            "fold_details": self.fold_details,
        }


def _quantile_labels(y: np.ndarray, target_type: str, n_splits: int) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    if target_type == "binary":
        labels = (y_arr > 0.5).astype(np.int64)
        if len(np.unique(labels)) < 2:
            labels = np.zeros(len(y_arr), dtype=np.int64)
        return labels
    qs = np.linspace(0.0, 1.0, n_splits + 1)[1:-1]
    edges = np.quantile(y_arr, qs)
    labels = np.searchsorted(edges, y_arr, side="right").astype(np.int64)
    if len(np.unique(labels)) < 2:
        labels = (np.arange(len(y_arr)) % n_splits).astype(np.int64)
    return labels


def _oracle_inner_splits(
    n_rows: int,
    y_subset: np.ndarray,
    target_type: str,
    groups_subset: np.ndarray | None,
    strategy: str,
    n_splits: int = 3,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Local independent reproduction of the declared inner fold specification."""
    idx = np.arange(n_rows, dtype=np.int64)
    effective = min(n_splits, n_rows)
    if strategy == "group_kfold":
        if groups_subset is None:
            raise ValueError("group_kfold requires groups")
        groups_arr = np.asarray(groups_subset)
        n_groups = len(np.unique(groups_arr))
        if n_groups < 2:
            splitter = KFold(n_splits=effective, shuffle=True, random_state=seed)
            pairs = splitter.split(idx)
        else:
            effective = min(effective, n_groups)
            pairs = GroupKFold(n_splits=effective).split(idx, y_subset, groups=groups_arr)
    elif strategy == "stratified_kfold":
        labels = _quantile_labels(y_subset, target_type, effective)
        counts = np.bincount(labels)
        if counts.min() < effective:
            pairs = KFold(n_splits=effective, shuffle=True, random_state=seed).split(idx)
        else:
            pairs = StratifiedKFold(n_splits=effective, shuffle=True, random_state=seed).split(idx, labels)
    elif strategy == "shuffled_kfold":
        pairs = KFold(n_splits=effective, shuffle=True, random_state=seed).split(idx)
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")
    return [(np.sort(tr), np.sort(te)) for tr, te in pairs]


def _global_inner_splits(
    arrangement: str,
    n_rows: int,
    groups: np.ndarray,
    n_inner: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n_rows, dtype=np.int64)
    if arrangement == "global_oof_kfold":
        pairs = KFold(n_splits=min(n_inner, n_rows), shuffle=True, random_state=seed + 202).split(idx)
    elif arrangement == "global_oof_grouped":
        n_groups = len(np.unique(groups))
        effective = min(n_inner, n_groups)
        if effective < 2:
            pairs = KFold(n_splits=min(n_inner, n_rows), shuffle=True, random_state=seed + 202).split(idx)
        else:
            pairs = GroupKFold(n_splits=effective).split(idx, groups=groups)
    else:
        raise ValueError(arrangement)
    return [(np.sort(tr), np.sort(te)) for tr, te in pairs]


def _cell_dependency_profile(
    spec: EncoderSpec,
    X_values: np.ndarray,
    y_baseline: np.ndarray,
    group_rows: np.ndarray,
    t_rows: np.ndarray,
    val_set: set[int],
    columns: list[str],
) -> tuple[int, dict[str, int], set[int]]:
    """Return dependent cell count, per-column counts, and influencing held-out rows.

    ``group_rows`` are outer-training rows whose feature value was produced from
    the encoding-fit rows ``t_rows``. Only cells whose value has a nonzero
    dependency on at least one row in ``val_set`` are counted.
    """
    t_list = [int(r) for r in t_rows]
    heldout_in_t = [r for r in t_list if r in val_set]
    if not heldout_in_t:
        return 0, {c: 0 for c in columns}, set()

    dep_cells = 0
    per_col = {c: 0 for c in columns}
    dep_rows: set[int] = set()

    if spec.library == "sklearn" and spec.smooth == "auto":
        # Empirical-Bayes auto smoothing sets lambda = v*n_c / (v*n_c + ssd_c/n_c).
        # If the category is homogeneous inside T (ssd_c == 0), lambda == 1 and
        # the value depends only on same-category rows of T. Otherwise (or for an
        # unseen category) the prior vector (y_mean, y_variance) makes the cell
        # depend on every target in T.
        for col_idx, col in enumerate(columns):
            t_cats = X_values[t_rows, col_idx].astype(str)
            g_cats = X_values[group_rows, col_idx].astype(str)
            y_t = y_baseline[t_rows]
            heldout_cats = set(X_values[np.asarray(heldout_in_t, dtype=np.int64), col_idx].astype(str).tolist())
            val_by_cat: dict[str, list[int]] = {}
            for r in heldout_in_t:
                val_by_cat.setdefault(str(X_values[r, col_idx]), []).append(r)
            t_cat_series = pd.Series(t_cats, index=np.asarray(t_rows, dtype=np.int64))
            y_series = pd.Series(y_t, index=np.asarray(t_rows, dtype=np.int64))
            for cat, count_group in pd.Series(g_cats).value_counts().items():
                cat_mask = (t_cat_series == cat).to_numpy()
                n_c = int(cat_mask.sum())
                if n_c == 0:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(heldout_in_t)
                    continue
                cat_y = y_series.to_numpy()[cat_mask]
                ssd_c = float(np.sum((cat_y - cat_y.mean()) ** 2))
                if ssd_c > 0.0:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(heldout_in_t)
                elif str(cat) in heldout_cats:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(val_by_cat[str(cat)])
        return dep_cells, per_col, dep_rows

    if spec.library == "sklearn" and spec.smooth == 0.0:
        # Category-mean-only regime: a cell only depends on held-out rows in
        # the same category, except unseen categories fall back to T's mean.
        for col_idx, col in enumerate(columns):
            t_cats = X_values[t_rows, col_idx].astype(str)
            t_cat_counts = pd.Series(t_cats).value_counts()
            g_cats = X_values[group_rows, col_idx].astype(str)
            heldout_cats = set(X_values[np.asarray(heldout_in_t, dtype=np.int64), col_idx].astype(str).tolist())
            val_by_cat: dict[str, list[int]] = {}
            for r in heldout_in_t:
                val_by_cat.setdefault(str(X_values[r, col_idx]), []).append(r)
            for cat, count_group in pd.Series(g_cats).value_counts().items():
                if t_cat_counts.get(cat, 0) == 0:
                    # Unseen in T: falls back to T's target mean (all T rows).
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(heldout_in_t)
                elif str(cat) in heldout_cats:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(val_by_cat[str(cat)])
        return dep_cells, per_col, dep_rows

    # Positive prior mixing (sklearn positive smooth, or CE with a nonzero
    # prior coefficient) makes every cell that uses T depend on every target in
    # T through the prior mean.
    if spec.library == "category_encoders":
        for col_idx, col in enumerate(columns):
            t_cats = X_values[t_rows, col_idx].astype(str)
            t_counts = pd.Series(t_cats).value_counts()
            g_cats = X_values[group_rows, col_idx].astype(str)
            val_by_cat: dict[str, list[int]] = {}
            for r in heldout_in_t:
                val_by_cat.setdefault(str(X_values[r, col_idx]), []).append(r)
            for cat, count_group in pd.Series(g_cats).value_counts().items():
                n_c = int(t_counts.get(cat, 0))
                if n_c == 0:
                    prior_coeff = 1.0
                else:
                    w = 1.0 / (1.0 + math.exp(-(n_c - spec.ce_min_samples_leaf) / spec.ce_smoothing))
                    prior_coeff = 1.0 - w
                if prior_coeff > 0.0:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(heldout_in_t)
                elif str(cat) in val_by_cat:
                    per_col[col] += int(count_group)
                    dep_cells += int(count_group)
                    dep_rows.update(val_by_cat[str(cat)])
        return dep_cells, per_col, dep_rows

    # sklearn positive smoothing: prior weight strictly > 0 for every cell.
    n_group = len(group_rows)
    for col in columns:
        per_col[col] = n_group
    dep_cells = n_group * len(columns)
    dep_rows.update(heldout_in_t)
    return dep_cells, per_col, dep_rows


def oracle_row_dependency(
    spec: EncoderSpec,
    arrangement: str,
    split_strategy: str,
    dataset: Dataset,
    y_baseline: np.ndarray,
    outer_splits: list[Fold],
    n_inner: int = 3,
    seed: int = 0,
) -> OracleResult:
    """Compute independent structural row dependencies for one configuration."""
    X = dataset.X.reset_index(drop=True)
    X_values = X.to_numpy(dtype=object)
    columns = list(X.columns)
    n_rows = len(X)
    y = np.asarray(y_baseline, dtype=float)
    groups = np.asarray(dataset.groups)

    total_dependent_cells = 0
    per_col_total = {c: 0 for c in columns}
    all_dep_rows: set[int] = set()
    total_cells = 0
    fold_details: list[dict[str, Any]] = []

    for fold in outer_splits:
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        val_idx = np.asarray(fold.val_idx, dtype=np.int64)
        val_set = set(int(r) for r in val_idx)
        total_cells += len(train_idx) * len(columns)

        if arrangement in ("global_oof_kfold", "global_oof_grouped"):
            inner = _global_inner_splits(arrangement, n_rows, groups, n_inner, seed)
            # Each row belongs to exactly one inner test fold; T is that split's train rows.
            assignment = np.full(n_rows, -1, dtype=np.int64)
            for j, (_, te) in enumerate(inner):
                assignment[te] = j
            if np.any(assignment < 0):
                raise ValueError("Inner global splits do not cover all rows")
            groups_to_process = []
            for j, (tr, _te) in enumerate(inner):
                group_rows = train_idx[assignment[train_idx] == j]
                if len(group_rows) > 0:
                    groups_to_process.append((group_rows, tr))
        elif arrangement == "nested_fold_oof":
            y_train = y[train_idx]
            groups_train = groups[train_idx]
            inner = _oracle_inner_splits(
                n_rows=len(train_idx),
                y_subset=y_train,
                target_type=dataset.target_type,
                groups_subset=groups_train,
                strategy=split_strategy,
                n_splits=n_inner,
                seed=seed + 101,
            )
            groups_to_process = []
            for tr_pos, te_pos in inner:
                group_rows = train_idx[te_pos]
                t_rows = train_idx[tr_pos]
                if len(group_rows) > 0:
                    groups_to_process.append((group_rows, t_rows))
        elif arrangement == "outer_fit_direct":
            groups_to_process = [(train_idx, train_idx)]
        else:
            raise ValueError(f"Unknown arrangement {arrangement!r}")

        fold_dep_cells = 0
        fold_per_col = {c: 0 for c in columns}
        fold_dep_rows: set[int] = set()
        for group_rows, t_rows in groups_to_process:
            c_count, c_per_col, c_rows = _cell_dependency_profile(
                spec, X_values, y, group_rows, t_rows, val_set, columns
            )
            fold_dep_cells += c_count
            for col in columns:
                fold_per_col[col] += c_per_col[col]
            fold_dep_rows.update(c_rows)

        total_dependent_cells += fold_dep_cells
        for col in columns:
            per_col_total[col] += fold_per_col[col]
        all_dep_rows.update(fold_dep_rows)
        fold_details.append(
            {
                "fold_id": fold.fold_id,
                "dependent_cells": int(fold_dep_cells),
                "dependent_cells_by_column": {c: int(fold_per_col[c]) for c in columns},
                "dependent_heldout_rows": sorted(int(r) for r in fold_dep_rows),
            }
        )

    return OracleResult(
        unsafe=total_dependent_cells > 0,
        dependent_cells=int(total_dependent_cells),
        dependent_cells_by_column={c: int(per_col_total[c]) for c in columns},
        dependent_heldout_rows=sorted(int(r) for r in all_dep_rows),
        total_cells=int(total_cells),
        fold_details=fold_details,
    )
