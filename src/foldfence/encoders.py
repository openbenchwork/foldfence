"""Adapters for real scikit-learn and Category Encoders target encoders."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

LIBRARIES = ["sklearn", "category_encoders"]


@dataclass(frozen=True)
class EncoderSpec:
    """Pinned parameters for one target-encoder library."""

    library: str
    target_type: str
    smooth: str | float = "auto"
    ce_smoothing: float = 10.0
    ce_min_samples_leaf: int = 20

    def describe(self) -> dict[str, Any]:
        data = asdict(self)
        if self.library == "sklearn":
            data.pop("ce_smoothing")
            data.pop("ce_min_samples_leaf")
        else:
            data.pop("smooth")
        return data


def _as_float_frame(values: np.ndarray, index: pd.Index, columns: list[str]) -> pd.DataFrame:
    arr = np.asarray(values, dtype=float)
    if arr.shape != (len(index), len(columns)):
        raise ValueError(f"Unexpected encoder output shape {arr.shape} for {len(index)} rows and {len(columns)} columns")
    return pd.DataFrame(arr, index=index, columns=columns)


class BaseTargetEncoderAdapter:
    """Common wrapper around a real target encoder implementation."""

    def __init__(self, spec: EncoderSpec) -> None:
        if spec.library not in LIBRARIES:
            raise ValueError(f"Unknown library {spec.library!r}")
        self.spec = spec

    def fit_transform_oof(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit_transform_direct(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def fit_transform_partition(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        inner_splits: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (inner-OOF train encoding, val encoding) using training fold labels only."""
        train_features = self.fit_transform_oof(X_train, y_train, inner_splits)
        val_features = self.fit_transform_new(X_train, y_train, X_val)
        return train_features, val_features

    def fit_transform_new(
        self,
        X_fit: pd.DataFrame,
        y_fit: np.ndarray,
        X_new: pd.DataFrame,
    ) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError


class SklearnAdapter(BaseTargetEncoderAdapter):
    """Adapter for ``sklearn.preprocessing.TargetEncoder`` (pinned 1.9.1)."""

    def __init__(self, spec: EncoderSpec) -> None:
        super().__init__(spec)
        if spec.library != "sklearn":
            raise ValueError("SklearnAdapter requires library='sklearn'")

    def _new_encoder(self, cv: Any) -> Any:
        from sklearn.preprocessing import TargetEncoder

        return TargetEncoder(
            categories="auto",
            target_type=self.spec.target_type,
            smooth=self.spec.smooth,
            cv=cv,
        )

    def fit_transform_oof(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        split_list = [(np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)) for tr, te in splits]
        enc = self._new_encoder(cv=split_list)
        out = enc.fit_transform(X, np.asarray(y, dtype=float))
        return _as_float_frame(out, X.index, list(X.columns))

    def fit_transform_direct(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        enc = self._new_encoder(cv=None)
        enc.fit(X, np.asarray(y, dtype=float))
        out = enc.transform(X)
        return _as_float_frame(out, X.index, list(X.columns))

    def fit_transform_new(self, X_fit: pd.DataFrame, y_fit: np.ndarray, X_new: pd.DataFrame) -> pd.DataFrame:
        enc = self._new_encoder(cv=None)
        enc.fit(X_fit, np.asarray(y_fit, dtype=float))
        out = enc.transform(X_new)
        return _as_float_frame(out, X_new.index, list(X_fit.columns))


class CategoryEncodersAdapter(BaseTargetEncoderAdapter):
    """Adapter for ``category_encoders.TargetEncoder`` (pinned 2.13.0)."""

    def __init__(self, spec: EncoderSpec) -> None:
        super().__init__(spec)
        if spec.library != "category_encoders":
            raise ValueError("CategoryEncodersAdapter requires library='category_encoders'")

    def _new_encoder(self, columns: list[str]) -> Any:
        import category_encoders as ce

        return ce.TargetEncoder(
            cols=list(columns),
            drop_invariant=False,
            return_df=True,
            handle_missing="value",
            handle_unknown="value",
            min_samples_leaf=int(self.spec.ce_min_samples_leaf),
            smoothing=float(self.spec.ce_smoothing),
        )

    @staticmethod
    def _frame(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        X_pos = X.reset_index(drop=True)
        index = pd.RangeIndex(len(X_pos))
        X_pos = X_pos.copy()
        X_pos.index = index
        return X_pos, index

    @staticmethod
    def _transform_values(encoder: Any, X: pd.DataFrame, columns: list[str]) -> np.ndarray:
        out = encoder.transform(X)
        if isinstance(out, pd.DataFrame):
            return out[columns].to_numpy(dtype=float)
        return np.asarray(out, dtype=float)

    def fit_transform_oof(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        columns = list(X.columns)
        X_pos, _ = self._frame(X)
        y_arr = np.asarray(y, dtype=float)
        values = np.full((len(X_pos), len(columns)), np.nan, dtype=float)
        seen = np.zeros(len(X_pos), dtype=np.int64)
        for tr, te in splits:
            tr = np.asarray(tr, dtype=np.int64)
            te = np.asarray(te, dtype=np.int64)
            enc = self._new_encoder(columns)
            X_tr = X_pos.iloc[tr].reset_index(drop=True)
            X_te = X_pos.iloc[te].reset_index(drop=True)
            enc.fit(X_tr, pd.Series(y_arr[tr], index=pd.RangeIndex(len(tr))))
            values[te, :] = self._transform_values(enc, X_te, columns)
            seen[te] += 1
        if not np.all(seen == 1):
            raise ValueError("Out-of-fold splits must cover each row exactly once")
        return _as_float_frame(values, X.index, columns)

    def fit_transform_direct(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        columns = list(X.columns)
        X_pos, _ = self._frame(X)
        y_arr = np.asarray(y, dtype=float)
        enc = self._new_encoder(columns)
        enc.fit(X_pos, pd.Series(y_arr, index=pd.RangeIndex(len(X_pos))))
        return _as_float_frame(self._transform_values(enc, X_pos, columns), X.index, columns)

    def fit_transform_new(self, X_fit: pd.DataFrame, y_fit: np.ndarray, X_new: pd.DataFrame) -> pd.DataFrame:
        columns = list(X_fit.columns)
        X_pos, _ = self._frame(X_fit)
        y_arr = np.asarray(y_fit, dtype=float)
        enc = self._new_encoder(columns)
        enc.fit(X_pos, pd.Series(y_arr, index=pd.RangeIndex(len(X_pos))))
        X_new_pos = X_new.reset_index(drop=True)[columns]
        vals = self._transform_values(enc, X_new_pos, columns)
        return _as_float_frame(vals, X_new.index, columns)


def make_adapter(spec: EncoderSpec) -> BaseTargetEncoderAdapter:
    if spec.library == "sklearn":
        return SklearnAdapter(spec)
    if spec.library == "category_encoders":
        return CategoryEncodersAdapter(spec)
    raise ValueError(f"Unknown library {spec.library!r}")
