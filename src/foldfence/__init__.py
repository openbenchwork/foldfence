"""FoldFence: detect validation-label leakage into out-of-fold training features."""

from .arrangements import (
    ARRANGEMENTS,
    LEAKING_ARRANGEMENTS,
    SAFE_ARRANGEMENTS,
    NestedFoldRecipe,
    TargetEncoderBuilder,
    make_feature_builder,
)
from .cases import (
    ExperimentConfig,
    config_builder,
    config_outer_splits,
    default_encoder_spec,
    make_attribution_case,
    make_attribution_cases,
    make_config_grid,
    make_global_oof_fixtures,
    make_repair_case,
    make_repair_cases,
)
from .datasets import DATASET_NAMES, Dataset, make_dataset
from .encoders import LIBRARIES, EncoderSpec
from .intervention import (
    DEFAULT_TOLERANCE,
    FeatureContractError,
    SplitMembershipError,
    attribute_single_row_influence,
    audit_builder,
    compare_feature_frames,
    detection_perturbation,
    fresh_perturbation,
    run_fold_intervention,
)
from .oracle import oracle_row_dependency
from .splits import SPLIT_STRATEGIES, Fold, make_outer_splits, splits_fingerprint
from .study import evaluate_config

__version__ = "0.1.0"

__all__ = [
    "ARRANGEMENTS",
    "DATASET_NAMES",
    "DEFAULT_TOLERANCE",
    "LEAKING_ARRANGEMENTS",
    "LIBRARIES",
    "SAFE_ARRANGEMENTS",
    "SPLIT_STRATEGIES",
    "Dataset",
    "EncoderSpec",
    "ExperimentConfig",
    "FeatureContractError",
    "Fold",
    "NestedFoldRecipe",
    "SplitMembershipError",
    "TargetEncoderBuilder",
    "__version__",
    "attribute_single_row_influence",
    "audit_builder",
    "compare_feature_frames",
    "config_builder",
    "config_outer_splits",
    "default_encoder_spec",
    "detection_perturbation",
    "evaluate_config",
    "fresh_perturbation",
    "make_attribution_case",
    "make_attribution_cases",
    "make_config_grid",
    "make_dataset",
    "make_feature_builder",
    "make_global_oof_fixtures",
    "make_outer_splits",
    "make_repair_case",
    "make_repair_cases",
    "oracle_row_dependency",
    "run_fold_intervention",
    "splits_fingerprint",
]
