"""S2 fixtures: globally precomputed out-of-fold target encodings leak outer-validation labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foldfence.arrangements import make_feature_builder
from foldfence.cases import config_builder, config_outer_splits, make_global_oof_fixtures
from foldfence.datasets import make_dataset
from foldfence.encoders import CategoryEncodersAdapter, SklearnAdapter
from foldfence.intervention import (
    audit_builder,
    compare_feature_frames,
    detection_perturbation,
    run_fold_intervention,
)

FIXTURES = make_global_oof_fixtures()


@pytest.mark.live
@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.fixture_id for f in FIXTURES])
def test_global_oof_reproduces_outer_validation_influence(fixture):
    config = fixture.config
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    builder = config_builder(config)
    assert isinstance(builder.adapter, SklearnAdapter | CategoryEncodersAdapter)
    assert builder.arrangement == "global_oof_kfold"

    fold = splits[0]
    baseline = builder(dataset.X, dataset.y.copy(), dataset.groups, fold)
    y_pert = detection_perturbation(dataset.y, fold.val_idx)
    perturbed = builder(dataset.X, y_pert, dataset.groups, fold)
    assert baseline.index.equals(pd.Index(fold.train_idx))
    assert perturbed.index.equals(pd.Index(fold.train_idx))
    assert list(baseline.columns) == list(dataset.X.columns)
    cmp = compare_feature_frames(baseline, perturbed)
    assert cmp["changed_cells"] >= 10
    assert cmp["max_abs_delta"] > 1e-4

    audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, splits)
    assert audit["leak_detected"] is True
    assert audit["changed_cells_total"] >= 10
    assert all(f["changed_cells"] >= 10 for f in audit["folds"])
    assert audit["split_violations"] == 0
    assert audit["split_checks"] > 0


@pytest.mark.live
def test_both_libraries_show_designated_global_oof_leakage():
    changed_by_library = {}
    for fixture in FIXTURES:
        config = fixture.config
        dataset = make_dataset(config.dataset_id)
        splits = config_outer_splits(config, dataset)
        audit = audit_builder(config_builder(config), dataset.X, dataset.y, dataset.groups, splits)
        changed_by_library.setdefault(config.library, []).append(audit["changed_cells_total"])
    assert set(changed_by_library) == {"sklearn", "category_encoders"}
    for library, counts in changed_by_library.items():
        assert len(counts) == 2
        assert min(counts) >= 10, f"{library} changed cells below threshold: {counts}"


@pytest.mark.live
def test_global_oof_row_ids_and_columns_are_preserved_under_perturbation():
    fixture = FIXTURES[0]
    config = fixture.config
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    builder = config_builder(config)
    for fold in splits:
        fold_before = (fold.train_idx.copy(), fold.val_idx.copy())
        result = run_fold_intervention(builder, dataset.X, dataset.y, dataset.groups, fold)
        assert result.changed_cells >= 10
        assert result.split_violations == 0
        assert np.array_equal(fold.train_idx, fold_before[0])
        assert np.array_equal(fold.val_idx, fold_before[1])
        assert result.columns == list(dataset.X.columns)


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
def test_clean_nested_fold_control_has_zero_changed_cells(library):
    from foldfence.cases import ExperimentConfig, default_encoder_spec

    config = ExperimentConfig(
        library=library,
        split_strategy="stratified_kfold",
        arrangement="nested_fold_oof",
        dataset_id="d100_binary_a",
        target_type="binary",
        seed=4100,
        encoder=default_encoder_spec(library, "binary"),
        outer_n_splits=4,
        inner_n_splits=3,
    )
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    builder = make_feature_builder(
        spec=config.encoder,
        arrangement=config.arrangement,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, splits)
    assert audit["leak_detected"] is False
    assert audit["changed_cells_total"] == 0
    assert audit["split_violations"] == 0
