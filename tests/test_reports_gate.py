from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.check_gate import REPORT_FILES, _sha256, evaluate_gate  # noqa: E402


def _report(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_required_reports_exist_and_manifest_checksums_match():
    for name in REPORT_FILES + ["run_manifest.json", "gate.json"]:
        assert (ROOT / "reports" / name).is_file(), f"missing reports/{name}"
    manifest = _report("run_manifest.json")
    for name, digest in manifest["report_sha256"].items():
        assert _sha256(ROOT / "reports" / name) == digest


def test_checked_in_gate_matches_fresh_evaluation_and_passes():
    checked_in = _report("gate.json")
    fresh = evaluate_gate()
    assert checked_in == fresh
    assert fresh["all_success_passed"] is True
    assert fresh["kill_triggered"] is False
    assert fresh["gate_passed"] is True
    assert fresh["reports_integrity"]["ok"] is True


def test_s1_coverage_counts_are_recomputed_from_entries():
    coverage = _report("coverage.json")
    entries = coverage["entries"]
    assert len(entries) == 144
    assert len({e["config_id"] for e in entries}) == 144
    combos = {(e["library"], e["split_strategy"], e["arrangement"], e["dataset_id"]) for e in entries}
    assert len(combos) == 144
    assert {e["library"] for e in entries} == {"sklearn", "category_encoders"}
    assert len({e["split_strategy"] for e in entries}) == 3
    assert len({e["arrangement"] for e in entries}) == 4
    assert len({e["dataset_id"] for e in entries}) == 6
    assert all(100 <= e["n_rows"] <= 2000 for e in entries)
    assert all(e["executed"] for e in entries)
    gate = _report("gate.json")
    s1 = next(c for c in gate["criteria"] if c["id"] == "S1")
    assert s1["observed"]["configurations"] == 144
    assert s1["passed"] is True


def test_s2_designated_fixtures_have_at_least_ten_changed_cells_per_library():
    global_oof = _report("global_oof.json")
    assert {f["library"] for f in global_oof["fixtures"]} == {"sklearn", "category_encoders"}
    for fixture in global_oof["fixtures"]:
        assert fixture["leak_detected"] is True
        assert fixture["changed_training_cells_total"] >= 10
        assert fixture["min_changed_cells_fold"] >= 10
        assert fixture["split_violations"] == 0
    for library in ["sklearn", "category_encoders"]:
        mine = [f for f in global_oof["fixtures"] if f["library"] == library]
        assert min(f["changed_training_cells_total"] for f in mine) >= 10
    assert (ROOT / "tests" / "global_oof").is_dir()


def test_s3_detection_confusion_recomputed_from_configurations():
    detection = _report("detection.json")
    entries = detection["configurations"]
    unsafe = [e for e in entries if e["oracle_unsafe"]]
    safe = [e for e in entries if not e["oracle_unsafe"]]
    assert len(unsafe) == 72
    assert len(safe) == 72
    tp = sum(1 for e in entries if e["oracle_unsafe"] and e["detector_unsafe"])
    fp = sum(1 for e in entries if (not e["oracle_unsafe"]) and e["detector_unsafe"])
    assert tp >= 70
    assert fp <= 1
    assert detection["detection"]["true_positive"] == tp
    assert detection["detection"]["false_positive"] == fp


def test_s4_attribution_counts_recomputed_from_cases():
    attribution = _report("attribution.json")
    cases = attribution["cases"]
    assert len(cases) == 40
    correct_row = sum(1 for c in cases if c["attributed_row"] == c["planted_row"])
    correct_col = sum(1 for c in cases if c["attributed_column"] == c["planted_column"])
    assert correct_row >= 38
    assert correct_col >= 38
    assert all(c["minimal_mask_reproduced"] for c in cases)
    assert all(1 <= c["minimal_set_size"] <= 2 for c in cases)


def test_s5_repair_report_has_zero_changed_cells_and_retained_dimensions():
    repairs = _report("repairs.json")
    cases = repairs["cases"]
    assert len(cases) == 40
    for case in cases:
        assert case["perturbations"] == 10
        assert len(case["perturbation_changed_cells_per_step"]) == 10
        assert len(case["perturbation_max_abs_delta_per_step"]) == 10
        assert sum(case["perturbation_changed_cells_per_step"]) == 0
        assert max(case["perturbation_max_abs_delta_per_step"]) <= 1e-10
        assert case["distinct_perturbations"] == 10
        assert case["perturbation_min_changed_targets"] > 0
        assert case["training_row_ids_unchanged"] is True
        assert case["feature_dimensions_unchanged"] is True
        assert case["feature_dimensions_before"] == case["feature_dimensions_after"]
        assert case["target_derived_columns_after"] == 2
        assert case["training_label_dependence_changed_cells"] > 0


def test_kill_criteria_observed_values():
    gate = _report("gate.json")
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K1"]["triggered"] is False
    assert kills["K1"]["observed"]["clean_nested_false_positive"] == 0
    assert kills["K1"]["observed"]["safe_false_positive"] == 0
    assert kills["K2"]["triggered"] is False
    assert kills["K2"]["observed"]["split_membership_violations_total"] == 0
    assert kills["K2"]["observed"]["split_membership_checks_total"] > 0
    assert kills["K3"]["triggered"] is False
    assert kills["K3"]["observed"]["min_target_derived_columns_after"] > 0
    assert kills["K3"]["observed"]["min_training_label_dependent_cells"] > 0


def test_findings_and_manifest_snapshot_match_gate_observations():
    findings = (ROOT / "reports" / "findings.md").read_text(encoding="utf-8")
    detection = _report("detection.json")
    attribution = _report("attribution.json")
    repairs = _report("repairs.json")
    assert f"true_positive={detection['detection']['true_positive']}" in findings
    assert f"correct row: {attribution['attribution']['correct_row']}" in findings
    assert f"Changed training cells above 1e-10: {repairs['summary']['total_changed_cells_above_tolerance']}" in findings
    manifest = _report("run_manifest.json")
    gate = _report("gate.json")
    assert manifest["environment"]["scikit-learn"] == gate["environment"]["scikit-learn"]
    assert manifest["environment"]["category-encoders"] == gate["environment"]["category-encoders"]
