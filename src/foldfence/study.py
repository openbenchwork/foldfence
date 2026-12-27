"""Real-run evidence builders for the pre-registered FoldFence gate."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .arrangements import NestedFoldRecipe
from .cases import (
    config_builder,
    config_outer_splits,
    grid_dimension_counts,
    make_attribution_case,
    make_config_grid,
    make_global_oof_fixtures,
    make_repair_case,
)
from .datasets import make_dataset
from .intervention import (
    DEFAULT_TOLERANCE,
    attribute_single_row_influence,
    audit_builder,
    compare_feature_frames,
    detection_perturbation,
    fresh_perturbation,
    validate_perturbation_only_heldout,
)
from .oracle import oracle_row_dependency

IDENTIFICATION_NOTE = (
    "Black-box held-out-label intervention detector compared against an independent "
    "structural row-dependency oracle implemented in foldfence.oracle."
)


def _sample_top_changes(audit: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for fold in audit["folds"]:
        for change in fold["top_changes"]:
            cells.append(
                {
                    "fold_id": fold["fold_id"],
                    "train_row_id": change["train_row_id"],
                    "column": change["column"],
                    "baseline": change["baseline"],
                    "perturbed": change["perturbed"],
                    "abs_delta": change["abs_delta"],
                }
            )
    cells.sort(key=lambda item: (-item["abs_delta"], item["fold_id"], item["train_row_id"], item["column"]))
    return cells[:limit]


def run_matrix(configs=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute all 144 configurations: coverage + detection evidence."""
    if configs is None:
        configs = make_config_grid()
    coverage_entries: list[dict[str, Any]] = []
    detection_entries: list[dict[str, Any]] = []
    split_checks_total = 0
    split_violations_total = 0
    for config in configs:
        dataset = make_dataset(config.dataset_id)
        outer_splits = config_outer_splits(config, dataset)
        builder = config_builder(config)
        audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, outer_splits)
        oracle = oracle_row_dependency(
            spec=config.encoder,
            arrangement=config.arrangement,
            split_strategy=config.split_strategy,
            dataset=dataset,
            y_baseline=dataset.y,
            outer_splits=outer_splits,
            n_inner=config.inner_n_splits,
            seed=config.seed,
        )
        split_checks_total += int(audit["split_checks"])
        split_violations_total += int(audit["split_violations"])
        fold_train_rows = [int(f["n_train"]) for f in audit["folds"]]
        fold_val_rows = [int(f["n_val"]) for f in audit["folds"]]
        fold_changed = [int(f["changed_cells"]) for f in audit["folds"]]
        coverage_entries.append(
            {
                **config.describe(),
                "n_rows": int(dataset.n_rows),
                "feature_columns": list(dataset.X.columns),
                "n_features": int(dataset.X.shape[1]),
                "n_groups": int(len(np.unique(dataset.groups))),
                "outer_folds": int(len(outer_splits)),
                "fold_train_rows": fold_train_rows,
                "fold_val_rows": fold_val_rows,
                "executed": True,
                "baseline_feature_cells_compared": int(sum(f["n_cells"] for f in audit["folds"])),
                "oracle_unsafe": bool(oracle.unsafe),
                "detector_unsafe": bool(audit["leak_detected"]),
                "split_checks": int(audit["split_checks"]),
                "split_violations": int(audit["split_violations"]),
            }
        )
        detection_entries.append(
            {
                **config.describe(),
                "n_rows": int(dataset.n_rows),
                "oracle_unsafe": bool(oracle.unsafe),
                "oracle_dependent_cells": int(oracle.dependent_cells),
                "oracle_dependent_cells_by_column": oracle.dependent_cells_by_column,
                "oracle_dependent_heldout_row_count": int(len(oracle.dependent_heldout_rows)),
                "oracle_fold_dependent_cells": [int(f["dependent_cells"]) for f in oracle.fold_details],
                "detector_unsafe": bool(audit["leak_detected"]),
                "changed_cells_total": int(audit["changed_cells_total"]),
                "changed_cells_max_fold": int(audit["changed_cells_max_fold"]),
                "fold_changed_cells": fold_changed,
                "max_abs_delta": float(audit["max_abs_delta"]),
                "sample_changed_cells": _sample_top_changes(audit),
                "split_checks": int(audit["split_checks"]),
                "split_violations": int(audit["split_violations"]),
            }
        )

    dims = grid_dimension_counts(configs)
    dimension_counts = {
        "libraries": dims["libraries"],
        "split_strategies": dims["split_strategies"],
        "arrangements": dims["arrangements"],
        "datasets": dims["datasets"],
    }
    config_ids = [e["config_id"] for e in coverage_entries]
    row_counts = [e["n_rows"] for e in coverage_entries]
    coverage = {
        "phase": "coverage",
        "generated_by": "experiments/run_all.py",
        "configurations": len(coverage_entries),
        "unique_config_ids": len(set(config_ids)),
        "executed_configurations": sum(1 for e in coverage_entries if e["executed"]),
        "dimensions": dimension_counts,
        "cross_cells": {
            "declared": 144,
            "populated": int(dims["distinct_combinations"]),
            "min_configs_per_combination": int(dims["min_per_combination"]),
            "max_configs_per_combination": int(dims["max_per_combination"]),
        },
        "row_count_range": {"min": int(min(row_counts)), "max": int(max(row_counts))},
        "entries": coverage_entries,
    }

    library_counts: dict[str, Counter] = {}
    for entry in detection_entries:
        lib = entry["library"]
        library_counts.setdefault(lib, Counter())
        truth = bool(entry["oracle_unsafe"])
        pred = bool(entry["detector_unsafe"])
        library_counts[lib]["true_positive" if truth and pred else "false_negative" if truth else "false_positive" if pred else "true_negative"] += 1
    unsafe_count = sum(1 for e in detection_entries if e["oracle_unsafe"])
    safe_count = len(detection_entries) - unsafe_count
    tp = sum(1 for e in detection_entries if e["oracle_unsafe"] and e["detector_unsafe"])
    fp = sum(1 for e in detection_entries if (not e["oracle_unsafe"]) and e["detector_unsafe"])
    tn = sum(1 for e in detection_entries if (not e["oracle_unsafe"]) and (not e["detector_unsafe"]))
    fn = sum(1 for e in detection_entries if e["oracle_unsafe"] and (not e["detector_unsafe"]))
    clean_nested_entries = [
        e for e in detection_entries if e["arrangement"] == "nested_fold_oof" and not e["oracle_unsafe"]
    ]
    clean_nested_fp = sum(1 for e in clean_nested_entries if e["detector_unsafe"])
    detection = {
        "phase": "detection",
        "generated_by": "experiments/run_all.py",
        "oracle": {
            "description": IDENTIFICATION_NOTE,
            "module": "foldfence.oracle.oracle_row_dependency",
            "independent_of_intervention": True,
        },
        "cell_change_threshold": DEFAULT_TOLERANCE,
        "total_configurations": len(detection_entries),
        "unsafe_configurations": int(unsafe_count),
        "safe_configurations": int(safe_count),
        "detection": {
            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn),
            "total_unsafe": int(unsafe_count),
            "total_safe": int(safe_count),
            "clean_nested_total": int(len(clean_nested_entries)),
            "clean_nested_false_positive": int(clean_nested_fp),
            "true_positive_rate": float(tp / unsafe_count) if unsafe_count else 0.0,
            "false_positive_rate": float(fp / safe_count) if safe_count else 0.0,
            "by_library": {lib: dict(sorted(counts.items())) for lib, counts in sorted(library_counts.items())},
        },
        "split_membership_checks": int(split_checks_total),
        "split_membership_violations": int(split_violations_total),
        "configurations": detection_entries,
    }
    return coverage, detection


def run_global_oof() -> dict[str, Any]:
    fixtures_out: list[dict[str, Any]] = []
    for fixture in make_global_oof_fixtures():
        config = fixture.config
        dataset = make_dataset(config.dataset_id)
        outer_splits = config_outer_splits(config, dataset)
        builder = config_builder(config)
        audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, outer_splits)
        per_fold = [int(f["changed_cells"]) for f in audit["folds"]]
        fixtures_out.append(
            {
                "fixture_id": fixture.fixture_id,
                "config_id": config.config_id,
                "library": config.library,
                "split_strategy": config.split_strategy,
                "arrangement": config.arrangement,
                "dataset_id": config.dataset_id,
                "target_type": config.target_type,
                "seed": int(config.seed),
                "encoder": config.encoder.describe(),
                "n_rows": int(dataset.n_rows),
                "outer_folds": int(len(outer_splits)),
                "leak_detected": bool(audit["leak_detected"]),
                "changed_training_cells_total": int(audit["changed_cells_total"]),
                "changed_training_cells_per_fold": per_fold,
                "min_changed_cells_fold": int(min(per_fold)) if per_fold else 0,
                "max_abs_delta": float(audit["max_abs_delta"]),
                "split_checks": int(audit["split_checks"]),
                "split_violations": int(audit["split_violations"]),
            }
        )
    by_library: dict[str, dict[str, Any]] = {}
    for library in sorted({f["library"] for f in fixtures_out}):
        subset = [f for f in fixtures_out if f["library"] == library]
        by_library[library] = {
            "fixtures": len(subset),
            "all_leak_detected": all(f["leak_detected"] for f in subset),
            "min_changed_training_cells_total": int(min(f["changed_training_cells_total"] for f in subset)),
            "min_changed_cells_fold": int(min(f["min_changed_cells_fold"] for f in subset)),
            "max_abs_delta": float(max(f["max_abs_delta"] for f in subset)),
            "split_violations": int(sum(f["split_violations"] for f in subset)),
        }
    return {
        "phase": "global_oof",
        "generated_by": "experiments/run_all.py",
        "description": (
            "Globally precomputed out-of-fold target encodings sliced inside an outer CV loop; "
            "designated fixtures for both encoder libraries."
        ),
        "cell_change_threshold": DEFAULT_TOLERANCE,
        "fixtures": fixtures_out,
        "by_library": by_library,
        "split_membership_checks": int(sum(f["split_checks"] for f in fixtures_out)),
        "split_membership_violations": int(sum(f["split_violations"] for f in fixtures_out)),
    }


def run_attribution() -> dict[str, Any]:
    cases_out: list[dict[str, Any]] = []
    for index in range(40):
        case = make_attribution_case(index)
        builder = config_builder(case.config)
        attr = attribute_single_row_influence(
            builder,
            case.dataset.X,
            case.dataset.y,
            case.dataset.groups,
            case.outer_splits,
            tolerance=DEFAULT_TOLERANCE,
        )
        correct_row = attr.row_id == case.planted_row
        correct_column = attr.column == case.planted_column
        cases_out.append(
            {
                "case_id": case.case_id,
                **case.config.describe(),
                "n_rows": int(case.dataset.n_rows),
                "evaluated_outer_folds": int(len(case.outer_splits)),
                "planted_row": int(case.planted_row),
                "planted_column": case.planted_column,
                "planted_train_row": int(case.planted_train_row),
                "planted_fold_id": int(case.planted_fold_id),
                "attributed_row": None if attr.row_id is None else int(attr.row_id),
                "attributed_column": attr.column,
                "correct_row": bool(correct_row),
                "correct_column": bool(correct_column),
                "fold_id": attr.fold_id,
                "train_row_id": attr.train_row_id,
                "row_score": float(attr.row_score),
                "column_score": float(attr.column_score),
                "cell_abs_delta": float(attr.cell_abs_delta),
                "runner_up_row_id": attr.runner_up_row_id,
                "runner_up_row_score": float(attr.runner_up_row_score),
                "column_scores": attr.column_scores,
                "top_rows": attr.top_rows,
                "minimal_influencing_rows": [int(r) for r in attr.minimal_influencing_rows],
                "minimal_set_size": int(attr.minimal_set_size),
                "minimal_mask_reproduced": bool(attr.minimal_mask_reproduced),
                "full_changed_cells": int(attr.full_changed_cells),
                "minimal_changed_cells": int(attr.minimal_changed_cells),
                "split_checks": int(attr.split_checks),
                "split_violations": int(attr.split_violations),
            }
        )
    correct_row = sum(1 for c in cases_out if c["correct_row"])
    correct_column = sum(1 for c in cases_out if c["correct_column"])
    minimal_reproduced = sum(1 for c in cases_out if c["minimal_mask_reproduced"])
    return {
        "phase": "attribution",
        "generated_by": "experiments/run_all.py",
        "description": (
            "40 small deterministic cases, each with one planted influential validation row and "
            "one planted feature column; attribution scans held-out rows and ranks cells by "
            "absolute feature change under frozen splits."
        ),
        "total_cases": len(cases_out),
        "attribution": {
            "correct_row": int(correct_row),
            "correct_column": int(correct_column),
            "total": int(len(cases_out)),
            "row_accuracy": float(correct_row / len(cases_out)),
            "column_accuracy": float(correct_column / len(cases_out)),
            "minimal_mask_reproduced_cases": int(minimal_reproduced),
            "mean_minimal_set_size": float(sum(c["minimal_set_size"] for c in cases_out) / len(cases_out)),
        },
        "split_membership_checks": int(sum(c["split_checks"] for c in cases_out)),
        "split_membership_violations": int(sum(c["split_violations"] for c in cases_out)),
        "cases": cases_out,
    }


def run_repairs() -> dict[str, Any]:
    cases_out: list[dict[str, Any]] = []
    perturbations_per_case = 10
    for index in range(40):
        case = make_repair_case(index)
        config = case.config
        dataset = case.dataset
        X, y, groups = dataset.X, dataset.y, dataset.groups
        outer_splits = case.outer_splits
        original_builder = config_builder(config)
        original_audit = audit_builder(original_builder, X, y, groups, outer_splits)
        split_checks = int(original_audit["split_checks"])
        split_violations = int(original_audit["split_violations"])

        recipe = NestedFoldRecipe(
            spec=config.encoder,
            split_strategy=config.split_strategy,
            target_type=config.target_type,
            n_inner=config.inner_n_splits,
            seed=config.seed,
        )
        baseline_original: dict[int, Any] = {}
        baseline: dict[int, Any] = {}
        for fold in outer_splits:
            orig_features = original_builder(X, y.copy(), groups, fold)
            base_features = recipe.build_training_features(X, y.copy(), groups, fold)
            baseline_original[fold.fold_id] = orig_features
            baseline[fold.fold_id] = base_features
            split_checks += 2
            if not base_features.index.equals(orig_features.index):
                split_violations += 1
            if list(base_features.columns) != list(orig_features.columns):
                split_violations += 1
            if not orig_features.index.equals(pd.Index(fold.train_idx)):
                split_violations += 1

        columns_before = list(baseline_original[outer_splits[0].fold_id].columns)
        columns_after = list(baseline[outer_splits[0].fold_id].columns)
        shapes_before = {
            str(fold.fold_id): [int(baseline_original[fold.fold_id].shape[0]), int(baseline_original[fold.fold_id].shape[1])]
            for fold in outer_splits
        }
        shapes_after = {
            str(fold.fold_id): [int(baseline[fold.fold_id].shape[0]), int(baseline[fold.fold_id].shape[1])]
            for fold in outer_splits
        }

        changed_per_perturbation: list[int] = []
        max_delta_per_perturbation: list[float] = []
        perturbation_checks = 0
        perturbation_changed_targets: list[int] = []
        distinct_perturbations = 0
        for k in range(perturbations_per_case):
            changed_k = 0
            max_delta_k = 0.0
            perturbation_seed = 30000 + index * 1000 + k
            y_hash_before = np.asarray(y, dtype=float).tobytes()
            y_hashes = set()
            for fold in outer_splits:
                y_pert, n_changed = fresh_perturbation(
                    y, fold.val_idx, seed=perturbation_seed + int(fold.fold_id) * 17
                )
                validate_perturbation_only_heldout(y, y_pert, fold.val_idx)
                y_hashes.add(np.asarray(y_pert, dtype=float).tobytes())
                perturbation_changed_targets.append(int(n_changed))
                feats = recipe.build_training_features(X, y_pert, groups, fold)
                cmp = compare_feature_frames(baseline[fold.fold_id], feats, tolerance=DEFAULT_TOLERANCE)
                changed_k += int(cmp["changed_cells"])
                max_delta_k = max(max_delta_k, float(cmp["max_abs_delta"]))
                perturbation_checks += 1
                split_checks += 2  # row-id/column contract in compare_feature_frames
                if not feats.index.equals(baseline[fold.fold_id].index):
                    split_violations += 1
            changed_per_perturbation.append(int(changed_k))
            max_delta_per_perturbation.append(float(max_delta_k))
            if y_hash_before not in y_hashes:
                distinct_perturbations += 1

        # Verify target-derived features still depend on training labels (K3).
        training_label_changed_cells = 0
        for fold in outer_splits:
            y_train_pert = detection_perturbation(y, fold.train_idx)
            changed_targets = validate_perturbation_only_heldout(y, y_train_pert, fold.train_idx)
            if changed_targets <= 0:
                raise RuntimeError("Training-label dependence intervention changed no labels")
            feats = recipe.build_training_features(X, y_train_pert, groups, fold)
            cmp = compare_feature_frames(baseline[fold.fold_id], feats, tolerance=DEFAULT_TOLERANCE)
            training_label_changed_cells += int(cmp["changed_cells"])
            split_checks += 2

        row_ids_unchanged = all(
            baseline[fold.fold_id].index.equals(pd.Index(fold.train_idx))
            and baseline_original[fold.fold_id].index.equals(pd.Index(fold.train_idx))
            for fold in outer_splits
        )
        feature_dimensions_unchanged = columns_before == columns_after and shapes_before == shapes_after
        target_derived_columns = len(columns_after)
        target_retained = target_derived_columns > 0 and feature_dimensions_unchanged
        training_label_dependence = training_label_changed_cells > 0
        cases_out.append(
            {
                "case_id": case.case_id,
                **config.describe(),
                "n_rows": int(dataset.n_rows),
                "repaired_arrangement": "nested_fold_oof",
                "perturbations": perturbations_per_case,
                "perturbation_seeds": [30000 + index * 1000 + k for k in range(perturbations_per_case)],
                "distinct_perturbations": int(distinct_perturbations),
                "perturbation_checks": int(perturbation_checks),
                "perturbation_changed_cells_above_1e-10": int(sum(changed_per_perturbation)),
                "perturbation_changed_cells_per_step": changed_per_perturbation,
                "perturbation_max_abs_delta_per_step": max_delta_per_perturbation,
                "perturbation_max_abs_delta": float(max(max_delta_per_perturbation) if max_delta_per_perturbation else 0.0),
                "perturbation_min_changed_targets": int(min(perturbation_changed_targets) if perturbation_changed_targets else 0),
                "training_row_ids_unchanged": bool(row_ids_unchanged),
                "feature_dimensions_before": columns_before,
                "feature_dimensions_after": columns_after,
                "fold_shapes_before": shapes_before,
                "fold_shapes_after": shapes_after,
                "feature_dimensions_unchanged": bool(feature_dimensions_unchanged),
                "target_derived_columns_before": len(columns_before),
                "target_derived_columns_after": int(target_derived_columns),
                "target_derived_features_retained": bool(target_retained),
                "training_label_dependence_changed_cells": int(training_label_changed_cells),
                "training_label_dependence_verified": bool(training_label_dependence),
                "original_leakage_detected": bool(original_audit["leak_detected"]),
                "original_leakage_changed_cells": int(original_audit["changed_cells_total"]),
                "split_checks": int(split_checks),
                "split_violations": int(split_violations),
            }
        )

    total_changed = sum(c["perturbation_changed_cells_above_1e-10"] for c in cases_out)
    total_checks = sum(c["perturbation_checks"] for c in cases_out)
    max_delta = max((c["perturbation_max_abs_delta"] for c in cases_out), default=0.0)
    summary = {
        "cases": len(cases_out),
        "perturbations_per_case": perturbations_per_case,
        "total_perturbation_checks": int(total_checks),
        "total_changed_cells_above_tolerance": int(total_changed),
        "max_abs_delta": float(max_delta),
        "all_row_ids_unchanged": bool(all(c["training_row_ids_unchanged"] for c in cases_out)),
        "all_feature_dimensions_unchanged": bool(all(c["feature_dimensions_unchanged"] for c in cases_out)),
        "all_target_derived_columns_retained": bool(all(c["target_derived_features_retained"] for c in cases_out)),
        "all_training_label_dependence_verified": bool(
            all(c["training_label_dependence_verified"] for c in cases_out)
        ),
        "original_leakage_confirmed_cases": int(sum(1 for c in cases_out if c["original_leakage_detected"])),
    }
    return {
        "phase": "repairs",
        "generated_by": "experiments/run_all.py",
        "tolerance": DEFAULT_TOLERANCE,
        "summary": summary,
        "split_membership_checks": int(sum(c["split_checks"] for c in cases_out)),
        "split_membership_violations": int(sum(c["split_violations"] for c in cases_out)),
        "cases": cases_out,
    }


def aggregate_split_membership(*reports: dict[str, Any]) -> tuple[int, int]:
    checks = sum(int(r.get("split_membership_checks", 0)) for r in reports)
    violations = sum(int(r.get("split_membership_violations", 0)) for r in reports)
    return checks, violations


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_config(config) -> dict[str, Any]:
    """Public one-configuration audit used by the CLI, pytest fixture and tests."""
    dataset = make_dataset(config.dataset_id)
    outer_splits = config_outer_splits(config, dataset)
    builder = config_builder(config)
    audit = audit_builder(builder, dataset.X, dataset.y, dataset.groups, outer_splits)
    oracle = oracle_row_dependency(
        spec=config.encoder,
        arrangement=config.arrangement,
        split_strategy=config.split_strategy,
        dataset=dataset,
        y_baseline=dataset.y,
        outer_splits=outer_splits,
        n_inner=config.inner_n_splits,
        seed=config.seed,
    )
    dependency_graph: list[dict[str, Any]] = []
    for fold in audit["folds"]:
        for change in fold["top_changes"]:
            dependency_graph.append(
                {
                    "fold_id": fold["fold_id"],
                    "train_row_id": change["train_row_id"],
                    "column": change["column"],
                    "abs_delta": change["abs_delta"],
                }
            )
    dependency_graph.sort(key=lambda x: (-x["abs_delta"], x["fold_id"], x["train_row_id"], x["column"]))
    return {
        "config": config.describe(),
        "dataset": {
            "name": dataset.name,
            "n_rows": dataset.n_rows,
            "n_features": len(dataset.feature_columns),
            "feature_columns": dataset.feature_columns,
            "target_type": dataset.target_type,
        },
        "n_outer_folds": len(outer_splits),
        "leak_detected": bool(audit["leak_detected"]),
        "changed_cells_total": int(audit["changed_cells_total"]),
        "changed_cells_max_fold": int(audit["changed_cells_max_fold"]),
        "max_abs_delta": float(audit["max_abs_delta"]),
        "split_checks": int(audit["split_checks"]),
        "split_violations": int(audit["split_violations"]),
        "fold_summaries": audit["folds"],
        "dependency_graph": dependency_graph[:20],
        "minimal_reproducer": {
            "folds_with_changes": [
                {"fold_id": f["fold_id"], "changed_cells": f["changed_cells"], "n_val": f["n_val"]}
                for f in audit["folds"]
                if f["changed_cells"] > 0
            ],
            "cell_change_threshold": DEFAULT_TOLERANCE,
        },
        "recommended_repair": (
            {
                "arrangement": "nested_fold_oof",
                "recipe": "FoldFence NestedFoldRecipe: fit inner-OOF encodings and validation transform using outer-training labels only",
                "retains_feature_columns": dataset.feature_columns,
            }
            if audit["leak_detected"]
            else None
        ),
        "oracle": oracle.summary(),
    }
