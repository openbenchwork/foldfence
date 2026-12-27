#!/usr/bin/env python3
"""Evaluate the pre-registered FoldFence gate from real checked-in reports."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REPORT_FILES = [
    "coverage.json",
    "global_oof.json",
    "detection.json",
    "attribution.json",
    "repairs.json",
    "findings.md",
]

EXPECTED_LIBRARIES = {"sklearn", "category_encoders"}
EXPECTED_SPLIT_STRATEGIES = {"stratified_kfold", "shuffled_kfold", "group_kfold"}
EXPECTED_ARRANGEMENTS = {"global_oof_kfold", "global_oof_grouped", "nested_fold_oof", "outer_fit_direct"}
EXPECTED_DATASET_COUNT = 6


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _load(reports_dir: Path, name: str) -> dict[str, Any] | None:
    path = reports_dir / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _versions() -> dict[str, str]:
    import importlib.metadata

    out = {"python": platform.python_version()}
    for pkg in ("scikit-learn", "category-encoders", "numpy", "pandas", "pytest", "foldfence"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = "missing"
    return out


def _integrity(reports_dir: Path) -> dict[str, Any]:
    manifest_path = reports_dir / "run_manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "reason": "run_manifest.json missing", "checked_files": {}, "mismatches": []}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("report_sha256", {})
    checked: dict[str, str] = {}
    mismatches: list[str] = []
    for name in REPORT_FILES:
        path = reports_dir / name
        if not path.exists():
            mismatches.append(f"{name}:missing")
            continue
        digest = _sha256(path)
        checked[name] = digest
        if expected.get(name) != digest:
            mismatches.append(f"{name}:sha256_mismatch")
    return {
        "ok": len(mismatches) == 0,
        "manifest": "run_manifest.json",
        "checked_files": checked,
        "mismatches": mismatches,
    }


def evaluate_gate(reports_dir: Path | None = None) -> dict[str, Any]:
    reports_dir = ROOT / "reports" if reports_dir is None else Path(reports_dir)
    coverage = _load(reports_dir, "coverage.json")
    global_oof = _load(reports_dir, "global_oof.json")
    detection = _load(reports_dir, "detection.json")
    attribution = _load(reports_dir, "attribution.json")
    repairs = _load(reports_dir, "repairs.json")
    integrity = _integrity(reports_dir)
    missing = [
        name
        for name, value in [
            ("coverage.json", coverage),
            ("global_oof.json", global_oof),
            ("detection.json", detection),
            ("attribution.json", attribution),
            ("repairs.json", repairs),
        ]
        if value is None
    ]

    # ---------------- S1 ----------------
    cov_entries = [] if coverage is None else list(coverage.get("entries", []))
    libs = {e.get("library") for e in cov_entries}
    splits = {e.get("split_strategy") for e in cov_entries}
    arrs = {e.get("arrangement") for e in cov_entries}
    datasets = {e.get("dataset_id") for e in cov_entries}
    combos: dict[tuple[str, str, str, str], int] = {}
    for e in cov_entries:
        key = (
            str(e.get("library")),
            str(e.get("split_strategy")),
            str(e.get("arrangement")),
            str(e.get("dataset_id")),
        )
        combos[key] = combos.get(key, 0) + 1
    lib_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    arr_counts: dict[str, int] = {}
    ds_counts: dict[str, int] = {}
    for e in cov_entries:
        lib_counts[str(e.get("library"))] = lib_counts.get(str(e.get("library")), 0) + 1
        split_counts[str(e.get("split_strategy"))] = split_counts.get(str(e.get("split_strategy")), 0) + 1
        arr_counts[str(e.get("arrangement"))] = arr_counts.get(str(e.get("arrangement")), 0) + 1
        ds_counts[str(e.get("dataset_id"))] = ds_counts.get(str(e.get("dataset_id")), 0) + 1
    row_counts = [int(e.get("n_rows", -1)) for e in cov_entries] if cov_entries else []
    cov_ids = [e.get("config_id") for e in cov_entries]
    s1_observed = {
        "configurations": len(cov_entries),
        "unique_config_ids": len(set(cov_ids)),
        "executed_configurations": sum(1 for e in cov_entries if bool(e.get("executed"))),
        "libraries": sorted(x for x in libs if x is not None),
        "library_counts": dict(sorted(lib_counts.items())),
        "split_strategies": sorted(x for x in splits if x is not None),
        "split_strategy_counts": dict(sorted(split_counts.items())),
        "arrangements": sorted(x for x in arrs if x is not None),
        "arrangement_counts": dict(sorted(arr_counts.items())),
        "dataset_count": len({x for x in datasets if x is not None}),
        "dataset_counts": dict(sorted(ds_counts.items())),
        "distinct_combinations": len(combos),
        "min_configs_per_combination": min(combos.values()) if combos else 0,
        "max_configs_per_combination": max(combos.values()) if combos else 0,
        "row_count_min": min(row_counts) if row_counts else None,
        "row_count_max": max(row_counts) if row_counts else None,
        "rows_within_100_2000": bool(row_counts) and min(row_counts) >= 100 and max(row_counts) <= 2000,
        "nonempty_baseline_evidence": all(
            int(e.get("baseline_feature_cells_compared", 0)) > 0 and int(e.get("n_features", 0)) > 0 for e in cov_entries
        ),
        "coverage_report_summary_configurations": None if coverage is None else coverage.get("configurations"),
    }
    s1_pass = (
        coverage is not None
        and len(cov_entries) == 144
        and len(set(cov_ids)) == 144
        and s1_observed["executed_configurations"] == 144
        and libs == EXPECTED_LIBRARIES
        and splits == EXPECTED_SPLIT_STRATEGIES
        and arrs == EXPECTED_ARRANGEMENTS
        and len({x for x in datasets if x is not None}) == EXPECTED_DATASET_COUNT
        and len(combos) == 144
        and min(combos.values()) == 1
        and max(combos.values()) == 1
        and all(v == 72 for v in lib_counts.values())
        and all(v == 48 for v in split_counts.values())
        and all(v == 36 for v in arr_counts.values())
        and all(v == 24 for v in ds_counts.values())
        and s1_observed["rows_within_100_2000"]
        and s1_observed["nonempty_baseline_evidence"]
    )

    # ---------------- S2 ----------------
    go_fixtures = [] if global_oof is None else list(global_oof.get("fixtures", []))
    go_by_lib: dict[str, dict[str, Any]] = {}
    for lib in sorted({str(f.get("library")) for f in go_fixtures}):
        subset = [f for f in go_fixtures if str(f.get("library")) == lib]
        go_by_lib[lib] = {
            "fixtures": len(subset),
            "all_leak_detected": all(bool(f.get("leak_detected")) for f in subset),
            "min_changed_training_cells_total": min(int(f.get("changed_training_cells_total", 0)) for f in subset),
            "min_changed_cells_fold": min(int(f.get("min_changed_cells_fold", 0)) for f in subset),
            "max_abs_delta": max(float(f.get("max_abs_delta", 0.0)) for f in subset),
            "split_violations": sum(int(f.get("split_violations", 0)) for f in subset),
        }
    tests_global_oof_dir = ROOT / "tests" / "global_oof"
    global_oof_test_files = (
        sorted(str(p.relative_to(ROOT)) for p in tests_global_oof_dir.glob("test_*.py"))
        if tests_global_oof_dir.is_dir()
        else []
    )
    s2_observed = {
        "fixtures": len(go_fixtures),
        "libraries": sorted(go_by_lib),
        "by_library": go_by_lib,
        "tests_global_oof_present": bool(global_oof_test_files),
        "tests_global_oof_files": global_oof_test_files,
        "changed_training_cells_min_fold_per_library": {
            lib: info["min_changed_cells_fold"] for lib, info in go_by_lib.items()
        },
        "split_membership_violations": sum(info["split_violations"] for info in go_by_lib.values()),
    }
    s2_pass = (
        global_oof is not None
        and set(go_by_lib) == EXPECTED_LIBRARIES
        and all(info["fixtures"] >= 1 for info in go_by_lib.values())
        and all(info["all_leak_detected"] for info in go_by_lib.values())
        and all(info["min_changed_training_cells_total"] >= 10 for info in go_by_lib.values())
        and all(info["min_changed_cells_fold"] >= 10 for info in go_by_lib.values())
        and s2_observed["split_membership_violations"] == 0
        and s2_observed["tests_global_oof_present"]
    )

    # ---------------- S3 ----------------
    det_entries = [] if detection is None else list(detection.get("configurations", []))
    unsafe_entries = [e for e in det_entries if bool(e.get("oracle_unsafe"))]
    safe_entries = [e for e in det_entries if not bool(e.get("oracle_unsafe"))]
    tp = sum(1 for e in det_entries if bool(e.get("oracle_unsafe")) and bool(e.get("detector_unsafe")))
    fn = sum(1 for e in det_entries if bool(e.get("oracle_unsafe")) and not bool(e.get("detector_unsafe")))
    fp = sum(1 for e in det_entries if not bool(e.get("oracle_unsafe")) and bool(e.get("detector_unsafe")))
    tn = sum(1 for e in det_entries if not bool(e.get("oracle_unsafe")) and not bool(e.get("detector_unsafe")))
    clean_nested = [e for e in safe_entries if e.get("arrangement") == "nested_fold_oof"]
    clean_nested_fp = sum(1 for e in clean_nested if bool(e.get("detector_unsafe")))
    s3_observed = {
        "configurations": len(det_entries),
        "unsafe_configurations": len(unsafe_entries),
        "safe_configurations": len(safe_entries),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "clean_nested_total": len(clean_nested),
        "clean_nested_false_positive": clean_nested_fp,
        "oracle_module": None if detection is None else detection.get("oracle", {}).get("module"),
    }
    s3_pass = (
        detection is not None
        and len(det_entries) == 144
        and len(unsafe_entries) == 72
        and len(safe_entries) == 72
        and tp >= 70
        and fp <= 1
    )

    # ---------------- S4 ----------------
    attr_cases = [] if attribution is None else list(attribution.get("cases", []))
    correct_row = sum(
        1
        for c in attr_cases
        if c.get("attributed_row") is not None and c.get("attributed_row") == c.get("planted_row")
    )
    correct_column = sum(
        1
        for c in attr_cases
        if c.get("attributed_column") is not None and c.get("attributed_column") == c.get("planted_column")
    )
    s4_observed = {
        "cases": len(attr_cases),
        "correct_row": correct_row,
        "correct_column": correct_column,
        "row_accuracy": float(correct_row / len(attr_cases)) if attr_cases else 0.0,
        "column_accuracy": float(correct_column / len(attr_cases)) if attr_cases else 0.0,
        "min_margin_row_score_ratio": min(
            (
                float(c.get("row_score", 0.0)) / max(float(c.get("runner_up_row_score", 0.0)), 1e-300)
                for c in attr_cases
            ),
            default=0.0,
        ),
    }
    s4_pass = attribution is not None and len(attr_cases) == 40 and correct_row >= 38 and correct_column >= 38

    # ---------------- S5 ----------------
    repair_cases = [] if repairs is None else list(repairs.get("cases", []))
    total_changed = 0
    max_delta = 0.0
    all_row_ids = True
    all_dims = True
    all_have_ten = True
    all_fresh = True
    for c in repair_cases:
        steps = list(c.get("perturbation_changed_cells_per_step", []))
        deltas = list(c.get("perturbation_max_abs_delta_per_step", []))
        total_changed += int(sum(int(x) for x in steps))
        if deltas:
            max_delta = max(max_delta, float(max(deltas)))
        if not (
            int(c.get("perturbations", 0)) == 10
            and len(steps) == 10
            and len(deltas) == 10
            and int(c.get("distinct_perturbations", 0)) == 10
            and int(c.get("perturbation_min_changed_targets", 0)) > 0
        ):
            all_have_ten = False
        if int(c.get("distinct_perturbations", 0)) != 10:
            all_fresh = False
        if not bool(c.get("training_row_ids_unchanged")):
            all_row_ids = False
        if not bool(c.get("feature_dimensions_unchanged")):
            all_dims = False
    s5_observed = {
        "cases": len(repair_cases),
        "perturbations_per_case": 10,
        "all_cases_have_ten_fresh_perturbations": all_have_ten and all_fresh,
        "changed_training_cells_above_1e-10": int(total_changed),
        "max_abs_delta": float(max_delta),
        "all_training_row_ids_unchanged": all_row_ids,
        "all_feature_dimensions_unchanged": all_dims,
        "total_perturbation_steps": int(sum(int(c.get("perturbation_checks", 0)) for c in repair_cases)),
    }
    s5_pass = (
        repairs is not None
        and len(repair_cases) == 40
        and all_have_ten
        and all_fresh
        and total_changed == 0
        and max_delta <= 1e-10
        and all_row_ids
        and all_dims
    )

    criteria = [
        {
            "id": "S1",
            "description": (
                "coverage.json exactly 144 configurations across 2 encoder libraries, 3 split strategies, "
                "4 preprocessing arrangements, 6 deterministic datasets per combination."
            ),
            "threshold": "144 executed configurations; 2x3x4x6 cross-cells each populated exactly once",
            "observed": s1_observed,
            "passed": bool(s1_pass),
        },
        {
            "id": "S2",
            "description": (
                "pytest tests/global_oof reproduces outer-validation influence in both libraries using "
                "globally precomputed out-of-fold encodings; >=10 changed training cells per library in designated fixtures."
            ),
            "threshold": "both libraries, each designated fixture leak_detected and >=10 changed training cells (per fold and total); pytest tests/global_oof present",
            "observed": s2_observed,
            "passed": bool(s2_pass),
        },
        {
            "id": "S3",
            "description": (
                "72 unsafe + 72 safe configurations; detection.true_positive >=70 and false_positive <=1 "
                "vs independent row-dependency oracle."
            ),
            "threshold": "72 unsafe and 72 safe; true_positive >=70; false_positive <=1",
            "observed": s3_observed,
            "passed": bool(s3_pass),
        },
        {
            "id": "S4",
            "description": "attribution on 40 small cases: correct_row >=38 and correct_column >=38.",
            "threshold": "40 cases; correct_row >=38; correct_column >=38",
            "observed": s4_observed,
            "passed": bool(s4_pass),
        },
        {
            "id": "S5",
            "description": (
                "repairs.json 0 changed training cells above 1e-10 across 10 fresh held-out-label perturbations "
                "per each of 40 repaired cases; unchanged training row IDs and feature dimensions."
            ),
            "threshold": "40 cases x 10 fresh perturbations; 0 changed training cells >1e-10; row IDs and feature dimensions unchanged",
            "observed": s5_observed,
            "passed": bool(s5_pass),
        },
    ]

    # ---------------- Kill criteria ----------------
    k2_phase_checks = {
        "detection": 0 if detection is None else int(detection.get("split_membership_checks", 0)),
        "global_oof": 0 if global_oof is None else int(global_oof.get("split_membership_checks", 0)),
        "attribution": 0 if attribution is None else int(attribution.get("split_membership_checks", 0)),
        "repairs": 0 if repairs is None else int(repairs.get("split_membership_checks", 0)),
    }
    k2_phase_violations = {
        "detection": 0 if detection is None else int(detection.get("split_membership_violations", 0)),
        "global_oof": 0 if global_oof is None else int(global_oof.get("split_membership_violations", 0)),
        "attribution": 0 if attribution is None else int(attribution.get("split_membership_violations", 0)),
        "repairs": 0 if repairs is None else int(repairs.get("split_membership_violations", 0)),
    }
    # Also verify per-entry split_violations directly from entries/cases.
    per_entry_violations = sum(
        int(e.get("split_violations", 0)) for e in cov_entries + det_entries
    )
    per_case_split_violations = sum(int(c.get("split_violations", 0)) for c in attr_cases + repair_cases)
    go_entry_violations = sum(int(f.get("split_violations", 0)) for f in go_fixtures)
    k2_checks_total = int(sum(k2_phase_checks.values()))
    k2_violations_total = int(
        sum(k2_phase_violations.values()) + per_entry_violations + per_case_split_violations + go_entry_violations
    )
    k1_triggered = bool(clean_nested_fp > 1 or fp > 1)
    k1_observed = {
        "clean_nested_total": len(clean_nested),
        "clean_nested_false_positive": clean_nested_fp,
        "safe_false_positive": fp,
        "rule": "triggered if >1 clean nested encoding flagged or total safe false positives >1",
    }

    k2_triggered = bool(k2_violations_total > 0 or k2_checks_total <= 0)
    k2_observed = {
        "split_membership_checks_total": k2_checks_total,
        "split_membership_violations_total": k2_violations_total,
        "per_phase_checks": k2_phase_checks,
        "per_phase_violations": k2_phase_violations,
        "per_entry_violations": int(per_entry_violations + go_entry_violations),
        "per_case_violations": int(per_case_split_violations),
        "rule": "triggered if any split/row-ID membership violation is observed or no invariants were checked",
    }

    k3_bad_cases = []
    min_train_dep = None
    target_cols_after = []
    for c in repair_cases:
        dep = int(c.get("training_label_dependence_changed_cells", 0))
        min_train_dep = dep if min_train_dep is None else min(min_train_dep, dep)
        cols_after = int(c.get("target_derived_columns_after", 0))
        target_cols_after.append(cols_after)
        bad = (
            cols_after <= 0
            or not bool(c.get("target_derived_features_retained"))
            or not bool(c.get("feature_dimensions_unchanged"))
            or list(c.get("feature_dimensions_before", [])) != list(c.get("feature_dimensions_after", []))
            or dep <= 0
            or not bool(c.get("training_label_dependence_verified"))
        )
        if bad:
            k3_bad_cases.append(c.get("case_id"))
    k3_triggered = bool(repair_cases) and bool(k3_bad_cases)
    if not repair_cases:
        k3_triggered = True
    k3_observed = {
        "cases": len(repair_cases),
        "cases_failing_target_feature_retention": k3_bad_cases,
        "min_training_label_dependent_cells": min_train_dep,
        "min_target_derived_columns_after": min(target_cols_after) if target_cols_after else 0,
        "max_target_derived_columns_after": max(target_cols_after) if target_cols_after else 0,
        "rule": (
            "triggered if any repaired case removes all target-derived features, changes feature dimensions, "
            "or has no repaired feature cells dependent on training labels"
        ),
    }

    kill_criteria = [
        {
            "id": "K1",
            "description": "clean nested encodings routinely flagged",
            "observed": k1_observed,
            "triggered": bool(k1_triggered),
        },
        {
            "id": "K2",
            "description": "test accidentally changes split membership",
            "observed": k2_observed,
            "triggered": bool(k2_triggered),
        },
        {
            "id": "K3",
            "description": "repair removes all target-derived features",
            "observed": k3_observed,
            "triggered": bool(k3_triggered),
        },
    ]

    all_success_passed = bool(all(c["passed"] for c in criteria))
    kill_triggered = bool(any(k["triggered"] for k in kill_criteria))
    gate_passed = bool(all_success_passed and not kill_triggered and integrity["ok"] and not missing)

    return {
        "gate": "foldfence",
        "version": "0.1.0",
        "criteria_source": "proposals/batch-09-selected.md#foldfence (copied to GATE.md before implementation)",
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "missing_reports": missing,
        "reports_integrity": integrity,
        "environment": _versions(),
    }


def main() -> int:
    result = evaluate_gate()
    out_path = ROOT / "reports" / "gate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"gate_passed={result['gate_passed']} all_success_passed={result['all_success_passed']} kill_triggered={result['kill_triggered']}")
    for criterion in result["criteria"]:
        print(f"  {criterion['id']}: passed={criterion['passed']}")
    for kill in result["kill_criteria"]:
        print(f"  {kill['id']}: triggered={kill['triggered']}")
    print(f"wrote {out_path}")
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
