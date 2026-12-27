"""Deterministic synthetic tabular datasets used by FoldFence experiments and tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["cat_a", "cat_b"]


@dataclass(frozen=True)
class Dataset:
    """A small synthetic tabular dataset with categorical features and numeric target."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    target_type: str  # "binary" or "continuous"
    seed: int
    description: str = ""

    @property
    def n_rows(self) -> int:
        return int(len(self.X))

    @property
    def feature_columns(self) -> list[str]:
        return list(self.X.columns)

    @property
    def row_ids(self) -> np.ndarray:
        return np.arange(self.n_rows, dtype=np.int64)

    def with_target(self, y: np.ndarray) -> Dataset:
        return Dataset(
            name=self.name,
            X=self.X,
            y=np.asarray(y, dtype=float),
            groups=self.groups,
            target_type=self.target_type,
            seed=self.seed,
            description=self.description,
        )


def _weighted_choice(rng: np.random.Generator, levels: list[str], weights: np.ndarray, size: int) -> np.ndarray:
    probs = np.asarray(weights, dtype=float)
    probs = probs / probs.sum()
    idx = rng.choice(len(levels), size=size, p=probs)
    return np.asarray([levels[i] for i in idx], dtype=object)


def _make_dataset(
    name: str,
    n_rows: int,
    n_groups: int,
    card_a: int,
    card_b: int,
    target_type: str,
    seed: int,
    description: str = "",
) -> Dataset:
    if not 100 <= n_rows <= 2000:
        raise ValueError("FoldFence synthetic datasets must have 100-2000 rows")
    rng = np.random.default_rng(seed)
    levels_a = [f"a{k:02d}" for k in range(card_a)]
    levels_b = [f"b{k:02d}" for k in range(card_b)]
    # Skewed category frequencies so rare and frequent categories coexist.
    weights_a = np.linspace(0.5, 2.0, card_a)
    weights_b = np.linspace(0.4, 2.2, card_b)
    cat_a = _weighted_choice(rng, levels_a, weights_a, n_rows)
    cat_b = _weighted_choice(rng, levels_b, weights_b, n_rows)
    X = pd.DataFrame({"cat_a": cat_a, "cat_b": cat_b})

    effect_a = rng.normal(0.0, 1.0, size=card_a)
    effect_b = rng.normal(0.0, 1.0, size=card_b)
    idx_a = np.asarray([int(s[1:]) for s in cat_a])
    idx_b = np.asarray([int(s[1:]) for s in cat_b])
    signal = effect_a[idx_a] + 0.7 * effect_b[idx_b] + rng.normal(0.0, 0.8, size=n_rows)
    if target_type == "binary":
        threshold = float(np.median(signal))
        y = (signal > threshold).astype(float)
        # Guard against degenerate labels in tiny datasets.
        if y.min() == y.max():
            y[np.argmax(signal)] = 1.0 - y[0]
    elif target_type == "continuous":
        y = signal.astype(float)
    else:  # pragma: no cover - internal guard
        raise ValueError(f"Unsupported target_type {target_type!r}")

    # Balanced deterministic group assignment (every fold sees several groups).
    reps = int(np.ceil(n_rows / n_groups))
    base_groups = np.repeat(np.arange(n_groups, dtype=np.int64), reps)[:n_rows]
    groups = rng.permutation(base_groups)

    return Dataset(
        name=name,
        X=X,
        y=y.astype(float),
        groups=groups.astype(np.int64),
        target_type=target_type,
        seed=seed,
        description=description,
    )


DATASET_SPECS: dict[str, dict[str, Any]] = {
    "d100_binary_a": dict(n_rows=100, n_groups=8, card_a=5, card_b=7, target_type="binary", seed=1101),
    "d120_binary_b": dict(n_rows=120, n_groups=8, card_a=6, card_b=8, target_type="binary", seed=1102),
    "d160_continuous_c": dict(n_rows=160, n_groups=10, card_a=6, card_b=9, target_type="continuous", seed=1103),
    "d240_binary_d": dict(n_rows=240, n_groups=10, card_a=8, card_b=12, target_type="binary", seed=1104),
    "d360_continuous_e": dict(n_rows=360, n_groups=12, card_a=10, card_b=14, target_type="continuous", seed=1105),
    "d600_binary_f": dict(n_rows=600, n_groups=15, card_a=12, card_b=16, target_type="binary", seed=1106),
}
DATASET_NAMES = list(DATASET_SPECS)


def make_dataset(name: str) -> Dataset:
    """Return a fresh deterministic dataset by name."""
    if name not in DATASET_SPECS:
        raise KeyError(f"Unknown dataset {name!r}; choose from {DATASET_NAMES}")
    spec = DATASET_SPECS[name]
    return _make_dataset(
        name=name,
        n_rows=int(spec["n_rows"]),
        n_groups=int(spec["n_groups"]),
        card_a=int(spec["card_a"]),
        card_b=int(spec["card_b"]),
        target_type=str(spec["target_type"]),
        seed=int(spec["seed"]),
        description=f"synthetic {spec['target_type']} tabular dataset",
    )


def make_small_case_dataset(
    name: str,
    n_rows: int = 100,
    n_groups: int = 10,
    card_a: int = 6,
    card_b: int = 7,
    target_type: str = "binary",
    seed: int = 7000,
    description: str = "",
) -> Dataset:
    """Build a small deterministic dataset for attribution/repair cases."""
    return _make_dataset(
        name=name,
        n_rows=n_rows,
        n_groups=n_groups,
        card_a=card_a,
        card_b=card_b,
        target_type=target_type,
        seed=seed,
        description=description,
    )
