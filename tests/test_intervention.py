from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foldfence.cases import ExperimentConfig, config_builder, config_outer_splits, default_encoder_spec
from foldfence.datasets import make_dataset
from foldfence.intervention import (
    FeatureContractError,
    SplitMembershipError,
    audit_builder,
    compare_feature_frames,
    run_fold_intervention,
    validate_perturbation_only_heldout,
)
from foldfence.oracle import oracle_row_dependency


def test_compare_feature_frames_tolerance_boundary_and_contract_errors():
    index = pd.Index([3, 5, 7])
    base = pd.DataFrame({"cat_a": [0.1, 0.2, 0.3], "cat_b": [1.0, 1.0, 1.0]}, index=index)
    below = base.copy()
    below.iloc[0, 0] += 5e-11
    above = base.copy()
    above.iloc[0, 0] += 2e-10
    assert compare_feature_frames(base, below, tolerance=1e-10)["changed_cells"] == 0
    cmp = compare_feature_frames(base, above, tolerance=1e-10)
    assert cmp["changed_cells"] == 1
    assert cmp["top_changes"][0]["train_row_id"] == 3
    assert cmp["top_changes"][0]["column"] == "cat_a"

    reordered = above.copy()
    reordered.index = pd.Index([5, 3, 7])
    with pytest.raises(SplitMembershipError):
        compare_feature_frames(base, reordered)

    extra_col = base.copy()
    extra_col["extra"] = 0.0
    with pytest.raises(FeatureContractError):
        compare_feature_frames(base, extra_col)


def test_perturbation_validation_rejects_non_heldout_edits_and_noops():
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    perturbed = y.copy()
    perturbed[4] = 1.0
    assert validate_perturbation_only_heldout(y, perturbed, np.array([4])) == 1
    bad = perturbed.copy()
    bad[0] = 1.0 - bad[0]
    with pytest.raises(SplitMembershipError):
        validate_perturbation_only_heldout(y, bad, np.array([4]))
    with pytest.raises(SplitMembershipError):
        validate_perturbation_only_heldout(y, y.copy(), np.array([4]))


def _base_config(arrangement: str, library: str = "sklearn") -> ExperimentConfig:
    return ExperimentConfig(
        library=library,
        split_strategy="shuffled_kfold",
        arrangement=arrangement,
        dataset_id="d120_binary_b",
        target_type="binary",
        seed=555,
        encoder=default_encoder_spec(library, "binary"),
        outer_n_splits=4,
        inner_n_splits=3,
    )


def test_builder_that_changes_row_ids_raises_split_membership_error():
    config = _base_config("nested_fold_oof")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    good_builder = config_builder(config)

    def bad_builder(X, y, groups, fold):
        frame = good_builder(X, y, groups, fold)
        frame.index = np.arange(len(frame))
        return frame

    with pytest.raises(SplitMembershipError):
        run_fold_intervention(bad_builder, dataset.X, dataset.y, dataset.groups, splits[0])


def test_builder_that_changes_feature_columns_raises_contract_error():
    config = _base_config("nested_fold_oof")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    good_builder = config_builder(config)
    calls = {"n": 0}

    def flaky_builder(X, y, groups, fold):
        frame = good_builder(X, y, groups, fold)
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            frame = frame.drop(columns=["cat_b"])
        return frame

    with pytest.raises(FeatureContractError):
        run_fold_intervention(flaky_builder, dataset.X, dataset.y, dataset.groups, splits[0])


def test_builder_that_mutates_fold_membership_is_detected():
    config = _base_config("nested_fold_oof")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    good_builder = config_builder(config)

    def mutating_builder(X, y, groups, fold):
        frame = good_builder(X, y, groups, fold)
        fold.train_idx[0], fold.train_idx[1] = fold.train_idx[1], fold.train_idx[0]
        return frame

    with pytest.raises(SplitMembershipError):
        run_fold_intervention(mutating_builder, dataset.X, dataset.y, dataset.groups, splits[0])


def test_builder_that_mutates_dataset_is_detected():
    config = _base_config("nested_fold_oof")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    good_builder = config_builder(config)
    X = dataset.X.copy()

    def mutating_builder(X_in, y, groups, fold):
        frame = good_builder(X_in, y, groups, fold)
        X_in.iloc[0, 0] = "tampered"
        return frame

    with pytest.raises(SplitMembershipError):
        run_fold_intervention(mutating_builder, X, dataset.y, dataset.groups, splits[0])


@pytest.mark.live
def test_intervention_records_split_checks_and_detects_leak_only_for_global():
    for arrangement, expected_leak in [("global_oof_kfold", True), ("nested_fold_oof", False)]:
        config = _base_config(arrangement)
        dataset = make_dataset(config.dataset_id)
        splits = config_outer_splits(config, dataset)
        audit = audit_builder(config_builder(config), dataset.X, dataset.y, dataset.groups, splits)
        assert audit["leak_detected"] is expected_leak
        assert audit["split_violations"] == 0
        assert audit["split_checks"] > 0
        if expected_leak:
            assert audit["changed_cells_total"] > 0


@pytest.mark.live
def test_oracle_agrees_with_black_box_intervention_on_selected_configs():
    for library in ["sklearn", "category_encoders"]:
        for arrangement in ["global_oof_kfold", "global_oof_grouped", "nested_fold_oof", "outer_fit_direct"]:
            config = _base_config(arrangement, library=library)
            dataset = make_dataset(config.dataset_id)
            splits = config_outer_splits(config, dataset)
            audit = audit_builder(config_builder(config), dataset.X, dataset.y, dataset.groups, splits)
            oracle = oracle_row_dependency(
                config.encoder,
                config.arrangement,
                config.split_strategy,
                dataset,
                dataset.y,
                splits,
                n_inner=config.inner_n_splits,
                seed=config.seed,
            )
            assert oracle.unsafe is audit["leak_detected"]
            assert (oracle.dependent_cells > 0) is oracle.unsafe
