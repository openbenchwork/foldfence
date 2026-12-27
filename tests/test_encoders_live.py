from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest

from foldfence.cases import default_encoder_spec
from foldfence.datasets import make_dataset
from foldfence.encoders import CategoryEncodersAdapter, SklearnAdapter, make_adapter
from foldfence.splits import make_inner_splits, make_outer_splits


def test_pinned_library_versions():
    assert importlib.metadata.version("scikit-learn").startswith("1.9.")
    assert importlib.metadata.version("category-encoders") == "2.13.0"
    assert importlib.metadata.version("numpy") == "2.2.6"
    assert importlib.metadata.version("pandas") == "2.2.3"


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
@pytest.mark.parametrize("dataset_name", ["d100_binary_a", "d160_continuous_c"])
def test_oof_and_direct_adapters_produce_contract_shaped_frames(library, dataset_name):
    dataset = make_dataset(dataset_name)
    spec = default_encoder_spec(library, dataset.target_type)
    adapter = make_adapter(spec)
    if library == "sklearn":
        assert isinstance(adapter, SklearnAdapter)
    else:
        assert isinstance(adapter, CategoryEncodersAdapter)

    folds_all = make_outer_splits(
        dataset.n_rows, dataset.y, dataset.target_type, dataset.groups, "shuffled_kfold", n_splits=4, seed=11
    )
    splits = [(fold.train_idx, fold.val_idx) for fold in folds_all]
    oof = adapter.fit_transform_oof(dataset.X, dataset.y, splits)
    assert list(oof.index) == list(dataset.X.index)
    assert list(oof.columns) == list(dataset.X.columns)
    assert oof.shape == (dataset.n_rows, 2)
    assert np.all(np.isfinite(oof.to_numpy(dtype=float)))

    direct = adapter.fit_transform_direct(dataset.X, dataset.y)
    assert list(direct.index) == list(dataset.X.index)
    assert list(direct.columns) == list(dataset.X.columns)
    assert direct.shape == (dataset.n_rows, 2)
    assert np.all(np.isfinite(direct.to_numpy(dtype=float)))

    fold = folds_all[0]
    train = dataset.X.iloc[fold.train_idx].copy()
    val = dataset.X.iloc[fold.val_idx].copy()
    inner = make_inner_splits(
        len(fold.train_idx),
        dataset.y[fold.train_idx],
        dataset.target_type,
        dataset.groups[fold.train_idx],
        "shuffled_kfold",
        n_splits=3,
        seed=7,
    )
    train_features, val_features = adapter.fit_transform_partition(
        train, dataset.y[fold.train_idx], val, inner
    )
    assert list(train_features.index) == list(fold.train_idx)
    assert list(val_features.index) == list(fold.val_idx)
    assert list(train_features.columns) == list(dataset.X.columns)
    assert list(val_features.columns) == list(dataset.X.columns)
    assert train_features.shape == (len(fold.train_idx), 2)
    assert val_features.shape == (len(fold.val_idx), 2)
    assert np.all(np.isfinite(train_features.to_numpy(dtype=float)))
    assert np.all(np.isfinite(val_features.to_numpy(dtype=float)))


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
def test_oof_encoding_is_deterministic(library):
    dataset = make_dataset("d120_binary_b")
    adapter = make_adapter(default_encoder_spec(library, "binary"))
    folds = make_outer_splits(
        dataset.n_rows, dataset.y, dataset.target_type, dataset.groups, "shuffled_kfold", n_splits=3, seed=5
    )
    splits = [(fold.train_idx, fold.val_idx) for fold in folds]
    a = adapter.fit_transform_oof(dataset.X, dataset.y, splits)
    b = adapter.fit_transform_oof(dataset.X, dataset.y, splits)
    assert a.equals(b)


@pytest.mark.live
@pytest.mark.parametrize("library", ["sklearn", "category_encoders"])
def test_new_row_encoding_depends_on_fitting_labels(library):
    dataset = make_dataset("d100_binary_a")
    adapter = make_adapter(default_encoder_spec(library, "binary"))
    fold_train = np.arange(0, 70, dtype=np.int64)
    fold_val = np.arange(70, 100, dtype=np.int64)
    y_base = dataset.y.copy()
    y_train_alt = y_base.copy()
    y_train_alt[fold_train] = 1.0 - y_train_alt[fold_train]
    val_a = adapter.fit_transform_new(
        dataset.X.iloc[fold_train], y_base[fold_train], dataset.X.iloc[fold_val]
    )
    val_b = adapter.fit_transform_new(
        dataset.X.iloc[fold_train], y_train_alt[fold_train], dataset.X.iloc[fold_val]
    )
    assert not val_a.equals(val_b)
    assert list(val_a.index) == list(fold_val)
