from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foldfence.arrangements import NestedFoldRecipe, make_feature_builder
from foldfence.cases import (
    ExperimentConfig,
    config_builder,
    config_outer_splits,
    default_encoder_spec,
    small_encoder_spec,
)
from foldfence.datasets import make_dataset
from foldfence.intervention import audit_builder


def _small_config(library: str, arrangement: str) -> ExperimentConfig:
    return ExperimentConfig(
        library=library,
        split_strategy="shuffled_kfold",
        arrangement=arrangement,
        dataset_id="d120_binary_b",
        target_type="binary",
        seed=777,
        encoder=default_encoder_spec(library, "binary"),
        outer_n_splits=4,
        inner_n_splits=3,
    )


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
@pytest.mark.parametrize("arrangement", ["global_oof_kfold", "global_oof_grouped"])
def test_global_arrangements_leak_for_both_libraries(library, arrangement):
    config = _small_config(library, arrangement)
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    audit = audit_builder(config_builder(config), dataset.X, dataset.y, dataset.groups, splits)
    assert audit["leak_detected"] is True
    assert audit["changed_cells_total"] > 0
    assert audit["split_violations"] == 0


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
@pytest.mark.parametrize("arrangement", ["nested_fold_oof", "outer_fit_direct"])
def test_fold_local_arrangements_do_not_leak(library, arrangement):
    config = _small_config(library, arrangement)
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    audit = audit_builder(config_builder(config), dataset.X, dataset.y, dataset.groups, splits)
    assert audit["leak_detected"] is False
    assert audit["changed_cells_total"] == 0
    assert audit["split_violations"] == 0


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
def test_nested_fold_builder_matches_repair_recipe_training_features(library):
    config = _small_config(library, "nested_fold_oof")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    builder = config_builder(config)
    recipe = NestedFoldRecipe(
        spec=config.encoder,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    for fold in splits:
        builder_features = builder(dataset.X, dataset.y.copy(), dataset.groups, fold)
        recipe_features = recipe.build_training_features(dataset.X, dataset.y.copy(), dataset.groups, fold)
        assert builder_features.index.equals(pd.Index(fold.train_idx))
        assert builder_features.index.equals(recipe_features.index)
        assert list(builder_features.columns) == list(recipe_features.columns)
        assert np.allclose(builder_features.to_numpy(), recipe_features.to_numpy(), atol=0.0, rtol=0.0)


@pytest.mark.live
def test_repair_recipe_returns_train_and_val_features_with_intact_ids():
    config = _small_config("sklearn", "global_oof_kfold")
    dataset = make_dataset(config.dataset_id)
    splits = config_outer_splits(config, dataset)
    recipe = NestedFoldRecipe(
        spec=config.encoder,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    fold = splits[0]
    train_features, val_features = recipe.fit_fold(dataset.X, dataset.y, dataset.groups, fold)
    assert train_features.index.equals(pd.Index(fold.train_idx))
    assert val_features.index.equals(pd.Index(fold.val_idx))
    assert list(train_features.columns) == list(dataset.X.columns)
    assert list(val_features.columns) == list(dataset.X.columns)
    assert np.all(np.isfinite(train_features.to_numpy(dtype=float)))
    assert np.all(np.isfinite(val_features.to_numpy(dtype=float)))


def test_builder_factory_rejects_unknown_arrangement():
    spec = small_encoder_spec("sklearn", "binary")
    with pytest.raises(ValueError):
        make_feature_builder(spec, "not_an_arrangement", "shuffled_kfold", "binary")
