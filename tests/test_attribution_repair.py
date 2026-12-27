from __future__ import annotations

import pandas as pd
import pytest

from foldfence.arrangements import NestedFoldRecipe
from foldfence.cases import config_builder, make_attribution_case, make_repair_case
from foldfence.intervention import (
    attribute_single_row_influence,
    audit_builder,
    compare_feature_frames,
    detection_perturbation,
    fresh_perturbation,
)


@pytest.mark.live
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_attribution_finds_planted_row_and_column(index):
    case = make_attribution_case(index)
    builder = config_builder(case.config)
    attr = attribute_single_row_influence(
        builder, case.dataset.X, case.dataset.y, case.dataset.groups, case.outer_splits
    )
    assert attr.row_id == case.planted_row
    assert attr.column == case.planted_column
    assert attr.split_violations == 0
    assert attr.row_score > attr.runner_up_row_score * 2.0
    fold = case.outer_splits[0]
    assert set(attr.minimal_influencing_rows).issubset({int(r) for r in fold.val_idx})
    assert attr.minimal_set_size == len(attr.minimal_influencing_rows)
    assert attr.minimal_set_size >= 1
    assert attr.minimal_mask_reproduced is True
    assert attr.minimal_changed_cells == attr.full_changed_cells


@pytest.mark.live
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_repair_recipe_removes_heldout_influence_and_retains_target_features(index):
    case = make_repair_case(index)
    config = case.config
    dataset = case.dataset
    X, y, groups = dataset.X, dataset.y, dataset.groups
    splits = case.outer_splits

    original_builder = config_builder(config)
    original_audit = audit_builder(original_builder, X, y, groups, splits)
    assert original_audit["leak_detected"] is True
    assert original_audit["split_violations"] == 0

    recipe = NestedFoldRecipe(
        spec=config.encoder,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    baseline = {}
    original_baseline = {}
    for fold in splits:
        baseline[fold.fold_id] = recipe.build_training_features(X, y, groups, fold)
        original_baseline[fold.fold_id] = original_builder(X, y.copy(), groups, fold)
        assert baseline[fold.fold_id].index.equals(pd.Index(fold.train_idx))
        assert baseline[fold.fold_id].index.equals(original_baseline[fold.fold_id].index)
        assert list(baseline[fold.fold_id].columns) == list(original_baseline[fold.fold_id].columns)

    total_changed = 0
    max_delta = 0.0
    for k in range(10):
        for fold in splits:
            y_pert, changed_rows = fresh_perturbation(y, fold.val_idx, seed=7000 + index * 100 + k)
            assert changed_rows > 0
            feats = recipe.build_training_features(X, y_pert, groups, fold)
            cmp = compare_feature_frames(baseline[fold.fold_id], feats, tolerance=1e-10)
            total_changed += cmp["changed_cells"]
            max_delta = max(max_delta, cmp["max_abs_delta"])
            assert feats.index.equals(pd.Index(fold.train_idx))
            assert list(feats.columns) == list(original_baseline[fold.fold_id].columns)
    assert total_changed == 0
    assert max_delta <= 1e-10

    # Training-label dependence confirms target-derived features were not removed.
    training_label_changed = 0
    for fold in splits:
        y_train_pert = detection_perturbation(y, fold.train_idx)
        feats = recipe.build_training_features(X, y_train_pert, groups, fold)
        cmp = compare_feature_frames(baseline[fold.fold_id], feats, tolerance=1e-10)
        training_label_changed += cmp["changed_cells"]
    assert training_label_changed > 0
    assert len(baseline[splits[0].fold_id].columns) == 2


@pytest.mark.live
def test_repair_recipe_fit_fold_validation_features_use_only_training_labels():
    case = make_repair_case(1)
    config = case.config
    recipe = NestedFoldRecipe(
        spec=config.encoder,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    fold = case.outer_splits[0]
    train_a, val_a = recipe.fit_fold(case.dataset.X, case.dataset.y, case.dataset.groups, fold)
    y_val_pert, _ = fresh_perturbation(case.dataset.y, fold.val_idx, seed=999)
    train_b, val_b = recipe.fit_fold(case.dataset.X, y_val_pert, case.dataset.groups, fold)
    assert train_a.equals(train_b)
    assert val_a.equals(val_b)
    assert list(val_a.index) == list(fold.val_idx)
    assert list(val_a.columns) == list(case.dataset.X.columns)
