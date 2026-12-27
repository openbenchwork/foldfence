"""Frozen outer-fold and deterministic inner-fold construction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

SPLIT_STRATEGIES = ["stratified_kfold", "shuffled_kfold", "group_kfold"]


@dataclass(frozen=True)
class Fold:
    """One frozen outer fold with positional row indices."""

    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_idx", np.asarray(self.train_idx, dtype=np.int64))
        object.__setattr__(self, "val_idx", np.asarray(self.val_idx, dtype=np.int64))


def _stratification_labels(y: np.ndarray, target_type: str, n_splits: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if target_type == "binary":
        labels = (y > 0.5).astype(np.int64)
        if len(np.unique(labels)) < 2:
            labels = np.zeros(len(y), dtype=np.int64)
        return labels
    # Continuous target: stratify on deterministic quantile bins of the baseline target.
    qs = np.linspace(0.0, 1.0, n_splits + 1)[1:-1]
    edges = np.quantile(y, qs)
    labels = np.searchsorted(edges, y, side="right").astype(np.int64)
    if len(np.unique(labels)) < 2:
        labels = (np.arange(len(y)) % n_splits).astype(np.int64)
    return labels


def make_outer_splits(
    n_rows: int,
    y: np.ndarray,
    target_type: str,
    groups: np.ndarray | None,
    strategy: str,
    n_splits: int = 4,
    seed: int = 0,
) -> list[Fold]:
    """Create frozen outer folds from baseline labels/groups."""
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy {strategy!r}")
    idx = np.arange(n_rows, dtype=np.int64)
    if strategy == "shuffled_kfold":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(idx)
    elif strategy == "stratified_kfold":
        labels = _stratification_labels(y, target_type, n_splits)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(idx, labels)
    else:
        if groups is None:
            raise ValueError("group_kfold requires groups")
        groups_arr = np.asarray(groups)
        if len(np.unique(groups_arr)) < n_splits:
            raise ValueError("group_kfold requires at least n_splits distinct groups")
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(idx, y, groups=groups_arr)
    folds = []
    for fold_id, (tr, va) in enumerate(split_iter):
        folds.append(Fold(fold_id=fold_id, train_idx=np.sort(tr), val_idx=np.sort(va)))
    return folds


def make_inner_splits(
    n_rows: int,
    y_subset: np.ndarray,
    target_type: str,
    groups_subset: np.ndarray | None,
    strategy: str,
    n_splits: int = 3,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create deterministic inner OOF splits as positional (train, test) pairs.

    For ``group_kfold`` the grouping is taken from ``groups_subset``.
    """
    if n_rows < 2:
        raise ValueError("Need at least two rows for inner splits")
    idx = np.arange(n_rows, dtype=np.int64)
    effective_splits = min(n_splits, n_rows)
    if strategy == "group_kfold":
        if groups_subset is None:
            raise ValueError("group_kfold requires groups")
        groups_arr = np.asarray(groups_subset)
        n_groups = len(np.unique(groups_arr))
        if n_groups < 2:
            # Degenerate group subset: fall back to deterministic row folds.
            splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(idx)
        else:
            effective_splits = min(effective_splits, n_groups)
            splitter = GroupKFold(n_splits=effective_splits)
            split_iter = splitter.split(idx, y_subset, groups=groups_arr)
    elif strategy == "stratified_kfold":
        labels = _stratification_labels(y_subset, target_type, effective_splits)
        # StratifiedKFold requires each class to have at least n_splits members.
        counts = np.bincount(labels)
        if counts.min() < effective_splits:
            splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(idx)
        else:
            splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(idx, labels)
    elif strategy == "shuffled_kfold":
        splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(idx)
    else:
        raise ValueError(f"Unknown split strategy {strategy!r}")
    return [(np.sort(tr), np.sort(te)) for tr, te in split_iter]


def make_kfold_inner_splits(
    n_rows: int,
    n_splits: int = 3,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plain shuffled KFold splits used by the global_oof_kfold arrangement."""
    splitter = KFold(n_splits=min(n_splits, n_rows), shuffle=True, random_state=seed)
    idx = np.arange(n_rows, dtype=np.int64)
    return [(np.sort(tr), np.sort(te)) for tr, te in splitter.split(idx)]


def make_group_inner_splits(
    n_rows: int,
    groups: np.ndarray,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold splits used by the global_oof_grouped arrangement."""
    groups_arr = np.asarray(groups)
    n_groups = len(np.unique(groups_arr))
    effective = min(n_splits, n_groups)
    if effective < 2:
        return make_kfold_inner_splits(n_rows, n_splits=n_splits, seed=0)
    splitter = GroupKFold(n_splits=effective)
    idx = np.arange(n_rows, dtype=np.int64)
    return [(np.sort(tr), np.sort(te)) for tr, te in splitter.split(idx, groups=groups_arr)]


def splits_fingerprint(folds: list[Fold]) -> str:
    """Stable hash over fold membership and order."""
    h = hashlib.sha256()
    for fold in folds:
        h.update(np.asarray(fold.train_idx, dtype=np.int64).tobytes())
        h.update(b"|")
        h.update(np.asarray(fold.val_idx, dtype=np.int64).tobytes())
        h.update(b";")
    return h.hexdigest()


def fold_membership_ok(fold: Fold, n_rows: int) -> bool:
    """Validate that a fold partitions rows without overlap or omission."""
    tr = np.asarray(fold.train_idx)
    va = np.asarray(fold.val_idx)
    all_idx = np.concatenate([tr, va])
    if len(all_idx) != n_rows:
        return False
    if len(np.unique(all_idx)) != n_rows:
        return False
    if set(tr.tolist()) & set(va.tolist()):
        return False
    if tr.min() < 0 or va.min() < 0 or tr.max() >= n_rows or va.max() >= n_rows:
        return False
    return True
