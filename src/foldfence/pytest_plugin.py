"""Small pytest plugin exposing FoldFence audit helpers to downstream projects."""

from __future__ import annotations

import pytest

from .cases import ExperimentConfig, default_encoder_spec
from .study import evaluate_config


@pytest.fixture
def foldfence_audit():
    """Return a helper that audits one ExperimentConfig via real interventions."""

    def _audit(config: ExperimentConfig) -> dict:
        return evaluate_config(config)

    return _audit


@pytest.fixture
def foldfence_config():
    """Return a constructor for a standard ExperimentConfig."""

    def _make(
        *,
        library: str,
        dataset_id: str,
        split_strategy: str = "stratified_kfold",
        arrangement: str = "global_oof_kfold",
        seed: int = 4000,
        target_type: str | None = None,
    ) -> ExperimentConfig:
        from .datasets import DATASET_SPECS

        ttype = target_type or str(DATASET_SPECS[dataset_id]["target_type"])
        return ExperimentConfig(
            library=library,
            split_strategy=split_strategy,
            arrangement=arrangement,
            dataset_id=dataset_id,
            target_type=ttype,
            seed=seed,
            encoder=default_encoder_spec(library, ttype),
            outer_n_splits=4,
            inner_n_splits=3,
        )

    return _make
