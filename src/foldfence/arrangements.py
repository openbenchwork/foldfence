"""Feature-building arrangements for out-of-fold target encoding.

A feature builder has the signature::

    builder(X, y, groups, fold) -> pandas.DataFrame

and must return the outer-training feature matrix for ``fold.train_idx`` with an
index equal to those original row IDs and one column per generated feature.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .encoders import EncoderSpec, make_adapter
from .splits import (
    Fold,
    make_group_inner_splits,
    make_inner_splits,
    make_kfold_inner_splits,
)

ARRANGEMENTS = [
    "global_oof_kfold",
    "global_oof_grouped",
    "nested_fold_oof",
    "outer_fit_direct",
]
LEAKING_ARRANGEMENTS = ["global_oof_kfold", "global_oof_grouped"]
SAFE_ARRANGEMENTS = ["nested_fold_oof", "outer_fit_direct"]

FeatureBuilder = Callable[[pd.DataFrame, np.ndarray, np.ndarray | None, Fold], pd.DataFrame]


def _ensure_train_frame(frame: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    expected = pd.Index(np.asarray(fold.train_idx, dtype=np.int64))
    if not frame.index.equals(expected):
        raise ValueError("Feature builder returned outer-training row IDs that differ from the frozen fold")
    return frame


@dataclass
class TargetEncoderBuilder:
    """Black-box feature builder for one target-encoder preprocessing arrangement."""

    spec: EncoderSpec
    arrangement: str
    split_strategy: str
    target_type: str
    n_inner: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        if self.arrangement not in ARRANGEMENTS:
            raise ValueError(f"Unknown arrangement {self.arrangement!r}")
        self.adapter = make_adapter(self.spec)
        self._global_cache: dict[bytes, pd.DataFrame] = {}

    def _inner_seed(self) -> int:
        return int(self.seed) + 101

    def _global_inner_splits(self, n_rows: int, y: np.ndarray, groups: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.arrangement == "global_oof_kfold":
            return make_kfold_inner_splits(n_rows, n_splits=self.n_inner, seed=self.seed + 202)
        if self.arrangement == "global_oof_grouped":
            if groups is None:
                raise ValueError("global_oof_grouped requires groups")
            return make_group_inner_splits(n_rows, np.asarray(groups), n_splits=self.n_inner)
        raise AssertionError(self.arrangement)

    def _fold_inner_splits(self, y_train: np.ndarray, groups_train: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray]]:
        return make_inner_splits(
            n_rows=len(y_train),
            y_subset=y_train,
            target_type=self.target_type,
            groups_subset=groups_train,
            strategy=self.split_strategy,
            n_splits=self.n_inner,
            seed=self._inner_seed(),
        )

    def __call__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None,
        fold: Fold,
    ) -> pd.DataFrame:
        y_arr = np.asarray(y, dtype=float)
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        if self.arrangement in ("global_oof_kfold", "global_oof_grouped"):
            inner = self._global_inner_splits(len(X), y_arr, groups)
            key = np.ascontiguousarray(y_arr, dtype=np.float64).tobytes()
            cached = self._global_cache.get(key)
            if cached is None:
                cached = self.adapter.fit_transform_oof(X, y_arr, inner)
                if len(self._global_cache) >= 16:
                    self._global_cache.clear()
                self._global_cache[key] = cached
            return _ensure_train_frame(cached.iloc[train_idx].copy(), fold)

        X_train = X.iloc[train_idx].copy()
        y_train = y_arr[train_idx]
        groups_train = None if groups is None else np.asarray(groups)[train_idx]

        if self.arrangement == "nested_fold_oof":
            inner = self._fold_inner_splits(y_train, groups_train)
            train_features = self.adapter.fit_transform_oof(X_train, y_train, inner)
            return _ensure_train_frame(train_features, fold)

        if self.arrangement == "outer_fit_direct":
            train_features = self.adapter.fit_transform_direct(X_train, y_train)
            return _ensure_train_frame(train_features, fold)

        raise AssertionError(self.arrangement)


def make_feature_builder(
    spec: EncoderSpec,
    arrangement: str,
    split_strategy: str,
    target_type: str,
    n_inner: int = 3,
    seed: int = 0,
) -> TargetEncoderBuilder:
    return TargetEncoderBuilder(
        spec=spec,
        arrangement=arrangement,
        split_strategy=split_strategy,
        target_type=target_type,
        n_inner=n_inner,
        seed=seed,
    )


@dataclass
class NestedFoldRecipe:
    """Executable fold-local preprocessing recipe.

    Fits entirely on the outer-training rows: inner-OOF encodings for training
    rows and a full-outer-train encoder for validation rows. Held-out targets are
    never read.
    """

    spec: EncoderSpec
    split_strategy: str
    target_type: str
    n_inner: int = 3
    seed: int = 0

    def __post_init__(self) -> None:
        self.adapter = make_adapter(self.spec)

    def _fold_inputs(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None,
        fold: Fold,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]]:
        y_arr = np.asarray(y, dtype=float)
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        val_idx = np.asarray(fold.val_idx, dtype=np.int64)
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y_arr[train_idx]
        groups_train = None if groups is None else np.asarray(groups)[train_idx]
        inner = make_inner_splits(
            n_rows=len(train_idx),
            y_subset=y_train,
            target_type=self.target_type,
            groups_subset=groups_train,
            strategy=self.split_strategy,
            n_splits=self.n_inner,
            seed=int(self.seed) + 101,
        )
        return X_train, y_train, X_val, inner

    def fit_fold(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None,
        fold: Fold,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        val_idx = np.asarray(fold.val_idx, dtype=np.int64)
        X_train, y_train, X_val, inner = self._fold_inputs(X, y, groups, fold)
        train_features, val_features = self.adapter.fit_transform_partition(X_train, y_train, X_val, inner)
        if not train_features.index.equals(pd.Index(train_idx)):
            raise ValueError("Repair recipe changed outer-training row IDs")
        if not val_features.index.equals(pd.Index(val_idx)):
            raise ValueError("Repair recipe changed outer-validation row IDs")
        return train_features, val_features

    def build_training_features(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None,
        fold: Fold,
    ) -> pd.DataFrame:
        train_idx = np.asarray(fold.train_idx, dtype=np.int64)
        X_train, y_train, _, inner = self._fold_inputs(X, y, groups, fold)
        train_features = self.adapter.fit_transform_oof(X_train, y_train, inner)
        if not train_features.index.equals(pd.Index(train_idx)):
            raise ValueError("Repair recipe changed outer-training row IDs")
        return train_features
