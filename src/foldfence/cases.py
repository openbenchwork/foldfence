"""Deterministic experiment configurations and small attribution/repair cases."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .arrangements import (
    ARRANGEMENTS,
    LEAKING_ARRANGEMENTS,
    TargetEncoderBuilder,
    make_feature_builder,
)
from .datasets import (
    DATASET_NAMES,
    DATASET_SPECS,
    FEATURE_COLUMNS,
    Dataset,
    make_small_case_dataset,
)
from .encoders import LIBRARIES, EncoderSpec
from .splits import (
    SPLIT_STRATEGIES,
    Fold,
    make_group_inner_splits,
    make_kfold_inner_splits,
    make_outer_splits,
)


@dataclass(frozen=True)
class ExperimentConfig:
    library: str
    split_strategy: str
    arrangement: str
    dataset_id: str
    target_type: str
    seed: int
    encoder: EncoderSpec
    outer_n_splits: int = 4
    inner_n_splits: int = 3

    @property
    def config_id(self) -> str:
        return f"{self.library}__{self.split_strategy}__{self.arrangement}__{self.dataset_id}"

    def describe(self) -> dict:
        return {
            "config_id": self.config_id,
            "library": self.library,
            "split_strategy": self.split_strategy,
            "arrangement": self.arrangement,
            "dataset_id": self.dataset_id,
            "target_type": self.target_type,
            "seed": int(self.seed),
            "outer_n_splits": int(self.outer_n_splits),
            "inner_n_splits": int(self.inner_n_splits),
            "encoder": self.encoder.describe(),
        }


def default_encoder_spec(library: str, target_type: str) -> EncoderSpec:
    if library == "sklearn":
        return EncoderSpec(library="sklearn", target_type=target_type, smooth="auto")
    return EncoderSpec(
        library="category_encoders",
        target_type=target_type,
        ce_smoothing=10.0,
        ce_min_samples_leaf=20,
    )


def small_encoder_spec(library: str, target_type: str) -> EncoderSpec:
    if library == "sklearn":
        return EncoderSpec(library="sklearn", target_type=target_type, smooth=1.0)
    return EncoderSpec(
        library="category_encoders",
        target_type=target_type,
        ce_smoothing=10.0,
        ce_min_samples_leaf=1,
    )


def make_config_grid() -> list[ExperimentConfig]:
    """Exactly 2 libraries x 3 split strategies x 4 arrangements x 6 datasets = 144."""
    configs: list[ExperimentConfig] = []
    for dataset_idx, dataset_name in enumerate(DATASET_NAMES):
        spec = DATASET_SPECS[dataset_name]
        target_type = str(spec["target_type"])
        for split_idx, split_strategy in enumerate(SPLIT_STRATEGIES):
            for library in LIBRARIES:
                for arrangement in ARRANGEMENTS:
                    seed = 4000 + dataset_idx * 100 + split_idx * 10
                    configs.append(
                        ExperimentConfig(
                            library=library,
                            split_strategy=split_strategy,
                            arrangement=arrangement,
                            dataset_id=dataset_name,
                            target_type=target_type,
                            seed=seed,
                            encoder=default_encoder_spec(library, target_type),
                            outer_n_splits=4,
                            inner_n_splits=3,
                        )
                    )
    return configs


def config_outer_splits(config: ExperimentConfig, dataset: Dataset) -> list[Fold]:
    return make_outer_splits(
        n_rows=dataset.n_rows,
        y=dataset.y,
        target_type=dataset.target_type,
        groups=dataset.groups,
        strategy=config.split_strategy,
        n_splits=config.outer_n_splits,
        seed=config.seed,
    )


def config_builder(config: ExperimentConfig) -> TargetEncoderBuilder:
    return make_feature_builder(
        spec=config.encoder,
        arrangement=config.arrangement,
        split_strategy=config.split_strategy,
        target_type=config.target_type,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )


@dataclass(frozen=True)
class GlobalOofFixture:
    fixture_id: str
    config: ExperimentConfig


def make_global_oof_fixtures() -> list[GlobalOofFixture]:
    """Designated S2 fixtures: two per encoder library, global OOF then outer slicing."""
    fixtures: list[GlobalOofFixture] = []
    specs = [
        ("binary_stratified", "d240_binary_d", "stratified_kfold", "binary", 5100),
        ("continuous_shuffled", "d160_continuous_c", "shuffled_kfold", "continuous", 5200),
    ]
    for library in LIBRARIES:
        for name, dataset_id, split_strategy, target_type, seed in specs:
            config = ExperimentConfig(
                library=library,
                split_strategy=split_strategy,
                arrangement="global_oof_kfold",
                dataset_id=dataset_id,
                target_type=target_type,
                seed=seed,
                encoder=default_encoder_spec(library, target_type),
                outer_n_splits=4,
                inner_n_splits=3,
            )
            fixtures.append(GlobalOofFixture(fixture_id=f"{library}_{name}", config=config))
    return fixtures


@dataclass
class AttributionCase:
    case_id: str
    config: ExperimentConfig
    dataset: Dataset
    outer_splits: list[Fold]
    planted_row: int
    planted_column: str
    planted_train_row: int
    planted_fold_id: int


def _internal_assignment(case_arrangement: str, n_rows: int, groups, seed: int) -> list[tuple]:
    if case_arrangement == "global_oof_kfold":
        return make_kfold_inner_splits(n_rows, n_splits=3, seed=seed + 202)
    if case_arrangement == "global_oof_grouped":
        return make_group_inner_splits(n_rows, groups, n_splits=3)
    raise ValueError(case_arrangement)


def make_attribution_case(index: int) -> AttributionCase:
    """Construct one small case with one deliberately influential validation row/column."""
    library = LIBRARIES[index % 2]
    target_type = "binary" if (index // 2) % 2 == 0 else "continuous"
    split_strategy = SPLIT_STRATEGIES[(index // 4) % 3]
    arrangement = LEAKING_ARRANGEMENTS[(index // 3) % 2]
    seed = 8100 + index * 17
    outer_seed = 9200 + index * 31
    base = make_small_case_dataset(
        name=f"attr_{index:02d}",
        n_rows=100,
        n_groups=10,
        card_a=6,
        card_b=7,
        target_type=target_type,
        seed=seed,
        description="attribution fixture with one planted influential held-out row",
    )
    partition_splits = make_outer_splits(
        n_rows=base.n_rows,
        y=base.y,
        target_type=target_type,
        groups=base.groups,
        strategy=split_strategy,
        n_splits=3,
        seed=outer_seed,
    )
    inner = _internal_assignment(arrangement, base.n_rows, base.groups, outer_seed)
    assignment = [-1] * base.n_rows
    for j, (_, te) in enumerate(inner):
        for row in te:
            assignment[int(row)] = j

    planted_row = None
    planted_train_row = None
    planted_fold_id = None
    chosen_fold = partition_splits[index % len(partition_splits)]
    # Each attribution case evaluates one frozen outer fold (drawn from a real
    # 3-fold partition) so the planted validation row is the single influential
    # held-out row in that case; other partitions are not part of this case.
    for r in [int(x) for x in chosen_fold.val_idx]:
        matches = [int(i) for i in chosen_fold.train_idx if assignment[int(i)] != assignment[r]]
        if matches:
            planted_row = r
            planted_train_row = matches[(index * 7 + 3) % len(matches)]
            planted_fold_id = chosen_fold.fold_id
            break
    if planted_row is None or planted_train_row is None or planted_fold_id is None:
        raise RuntimeError("Could not construct an attribution fixture")
    outer_splits = [
        Fold(
            fold_id=int(chosen_fold.fold_id),
            train_idx=np.asarray(chosen_fold.train_idx, dtype=np.int64),
            val_idx=np.asarray(chosen_fold.val_idx, dtype=np.int64),
        )
    ]

    planted_column = FEATURE_COLUMNS[index % 2]
    other_column = FEATURE_COLUMNS[1 - (index % 2)]
    X = base.X.copy()
    # Make every ordinary row use frequent common categories so only the planted
    # row has a rare category in the planted column.
    for col in FEATURE_COLUMNS:
        normal = [f"{col}_common_{k}" for k in range(2)]
        X[col] = [normal[row % 2] for row in range(len(X))]
    plant_label = f"plant_{index:02d}_{planted_column}"
    private_label = f"private_{index:02d}_{other_column}"
    X.loc[planted_row, planted_column] = plant_label
    X.loc[planted_train_row, planted_column] = plant_label
    X.loc[planted_row, other_column] = private_label

    dataset = Dataset(
        name=base.name,
        X=X,
        y=base.y,
        groups=base.groups,
        target_type=base.target_type,
        seed=base.seed,
        description=base.description,
    )
    config = ExperimentConfig(
        library=library,
        split_strategy=split_strategy,
        arrangement=arrangement,
        dataset_id=dataset.name,
        target_type=target_type,
        seed=outer_seed,
        encoder=small_encoder_spec(library, target_type),
        outer_n_splits=3,
        inner_n_splits=3,
    )
    return AttributionCase(
        case_id=f"attr_{index:02d}",
        config=config,
        dataset=dataset,
        outer_splits=outer_splits,
        planted_row=int(planted_row),
        planted_column=planted_column,
        planted_train_row=int(planted_train_row),
        planted_fold_id=int(planted_fold_id),
    )


def make_attribution_cases() -> list[AttributionCase]:
    return [make_attribution_case(i) for i in range(40)]


@dataclass
class RepairCase:
    case_id: str
    config: ExperimentConfig
    dataset: Dataset
    outer_splits: list[Fold]


def make_repair_case(index: int) -> RepairCase:
    """Small case for verified nested fold-local repair."""
    library = LIBRARIES[index % 2]
    target_type = "binary" if (index // 2) % 2 == 0 else "continuous"
    split_strategy = SPLIT_STRATEGIES[(index // 2) % 3]
    arrangement = LEAKING_ARRANGEMENTS[(index // 3) % 2]
    n_rows = 100 + (index % 3) * 20
    seed = 9500 + index * 19
    outer_seed = 9700 + index * 29
    dataset = make_small_case_dataset(
        name=f"repair_{index:02d}",
        n_rows=n_rows,
        n_groups=10,
        card_a=6,
        card_b=7,
        target_type=target_type,
        seed=seed,
        description="repair verification fixture",
    )
    outer_splits = make_outer_splits(
        n_rows=dataset.n_rows,
        y=dataset.y,
        target_type=target_type,
        groups=dataset.groups,
        strategy=split_strategy,
        n_splits=3,
        seed=outer_seed,
    )
    config = ExperimentConfig(
        library=library,
        split_strategy=split_strategy,
        arrangement=arrangement,
        dataset_id=dataset.name,
        target_type=target_type,
        seed=outer_seed,
        encoder=small_encoder_spec(library, target_type),
        outer_n_splits=3,
        inner_n_splits=3,
    )
    return RepairCase(case_id=f"repair_{index:02d}", config=config, dataset=dataset, outer_splits=outer_splits)


def make_repair_cases() -> list[RepairCase]:
    return [make_repair_case(i) for i in range(40)]


def grid_dimension_counts(configs: list[ExperimentConfig]) -> dict:
    from collections import Counter

    libraries = Counter(c.library for c in configs)
    splits = Counter(c.split_strategy for c in configs)
    arrangements = Counter(c.arrangement for c in configs)
    datasets = Counter(c.dataset_id for c in configs)
    cross = Counter((c.library, c.split_strategy, c.arrangement, c.dataset_id) for c in configs)
    return {
        "libraries": dict(sorted(libraries.items())),
        "split_strategies": dict(sorted(splits.items())),
        "arrangements": dict(sorted(arrangements.items())),
        "datasets": dict(sorted(datasets.items())),
        "distinct_combinations": len(cross),
        "max_per_combination": max(cross.values()) if cross else 0,
        "min_per_combination": min(cross.values()) if cross else 0,
    }


def all_expected_combinations() -> list[tuple[str, str, str, str]]:
    return list(product(LIBRARIES, SPLIT_STRATEGIES, ARRANGEMENTS, DATASET_NAMES))
