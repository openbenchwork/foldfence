from __future__ import annotations

import numpy as np

from foldfence.datasets import DATASET_NAMES, make_dataset
from foldfence.intervention import detection_perturbation, fresh_perturbation, validate_perturbation_only_heldout
from foldfence.splits import (
    SPLIT_STRATEGIES,
    fold_membership_ok,
    make_outer_splits,
    splits_fingerprint,
)


def test_datasets_are_deterministic_and_bounded():
    assert len(DATASET_NAMES) == 6
    for name in DATASET_NAMES:
        first = make_dataset(name)
        second = make_dataset(name)
        assert 100 <= first.n_rows <= 2000
        assert first.X.equals(second.X)
        assert np.array_equal(first.y, second.y)
        assert np.array_equal(first.groups, second.groups)
        assert list(first.X.columns) == ["cat_a", "cat_b"]
        assert len(np.unique(first.y)) >= 2
        assert len(np.unique(first.groups)) >= 5
        assert first.target_type in {"binary", "continuous"}
        if first.target_type == "binary":
            assert set(np.unique(first.y)).issubset({0.0, 1.0})


def test_split_strategies_partition_and_are_deterministic():
    for dataset_name in ["d100_binary_a", "d160_continuous_c"]:
        dataset = make_dataset(dataset_name)
        for strategy in SPLIT_STRATEGIES:
            folds_a = make_outer_splits(
                dataset.n_rows, dataset.y, dataset.target_type, dataset.groups, strategy, n_splits=4, seed=17
            )
            folds_b = make_outer_splits(
                dataset.n_rows, dataset.y, dataset.target_type, dataset.groups, strategy, n_splits=4, seed=17
            )
            assert len(folds_a) == 4
            assert splits_fingerprint(folds_a) == splits_fingerprint(folds_b)
            assert all(fold_membership_ok(fold, dataset.n_rows) for fold in folds_a)
            seen = np.concatenate([fold.val_idx for fold in folds_a])
            assert sorted(seen.tolist()) == list(range(dataset.n_rows))


def test_group_kfold_keeps_groups_whole():
    dataset = make_dataset("d120_binary_b")
    folds = make_outer_splits(
        dataset.n_rows,
        dataset.y,
        dataset.target_type,
        dataset.groups,
        "group_kfold",
        n_splits=4,
        seed=3,
    )
    for fold in folds:
        train_groups = set(dataset.groups[fold.train_idx].tolist())
        val_groups = set(dataset.groups[fold.val_idx].tolist())
        assert train_groups.isdisjoint(val_groups)


def test_stratified_kfold_preserves_binary_class_balance():
    dataset = make_dataset("d100_binary_a")
    folds = make_outer_splits(
        dataset.n_rows, dataset.y, dataset.target_type, dataset.groups, "stratified_kfold", n_splits=4, seed=5
    )
    global_rate = float(dataset.y.mean())
    for fold in folds:
        assert abs(float(dataset.y[fold.val_idx].mean()) - global_rate) < 0.15


def test_fold_membership_validator_detects_overlap():
    from foldfence.splits import Fold

    bad = Fold(fold_id=0, train_idx=np.array([0, 1, 2]), val_idx=np.array([2, 3]))
    assert fold_membership_ok(bad, 4) is False
    good = Fold(fold_id=0, train_idx=np.array([0, 1]), val_idx=np.array([2, 3]))
    assert fold_membership_ok(good, 4) is True


def test_splits_fingerprint_changes_when_membership_changes():
    from foldfence.splits import Fold

    a = [Fold(fold_id=0, train_idx=np.array([0, 1]), val_idx=np.array([2, 3]))]
    b = [Fold(fold_id=0, train_idx=np.array([0, 2]), val_idx=np.array([1, 3]))]
    assert splits_fingerprint(a) != splits_fingerprint(b)


def test_detection_and_fresh_perturbations_only_touch_heldout():
    for dataset_name in ["d100_binary_a", "d160_continuous_c"]:
        dataset = make_dataset(dataset_name)
        val_idx = np.arange(0, 25, dtype=np.int64)
        y_det = detection_perturbation(dataset.y, val_idx)
        changed = validate_perturbation_only_heldout(dataset.y, y_det, val_idx)
        assert changed > 0
        outside = np.ones(dataset.n_rows, dtype=bool)
        outside[val_idx] = False
        assert np.array_equal(dataset.y[outside], y_det[outside])
        y_fresh, fresh_changed = fresh_perturbation(dataset.y, val_idx, seed=123)
        assert fresh_changed > 0
        assert validate_perturbation_only_heldout(dataset.y, y_fresh, val_idx) == fresh_changed
        y_fresh2, _ = fresh_perturbation(dataset.y, val_idx, seed=124)
        assert not np.array_equal(y_fresh[val_idx], y_fresh2[val_idx])
