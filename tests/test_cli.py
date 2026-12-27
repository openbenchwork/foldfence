from __future__ import annotations

import json
import subprocess
import sys


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "foldfence.cli", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_list_datasets():
    proc = _run("list-datasets")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    names = {row["name"] for row in data["datasets"]}
    assert len(names) == 6
    assert all(100 <= row["n_rows"] <= 2000 for row in data["datasets"])


def test_cli_audit_reports_global_oof_leak_and_nested_clean():
    leaked = _run(
        "audit",
        "--library",
        "sklearn",
        "--dataset",
        "d100_binary_a",
        "--split",
        "stratified_kfold",
        "--arrangement",
        "global_oof_kfold",
        "--fail-on-leak",
    )
    assert leaked.returncode == 2
    payload = json.loads(leaked.stdout)
    assert payload["leak_detected"] is True
    assert payload["changed_cells_total"] > 0
    assert payload["split_violations"] == 0
    assert payload["dependency_graph"]
    assert payload["recommended_repair"]["arrangement"] == "nested_fold_oof"

    clean = _run(
        "audit",
        "--library",
        "category_encoders",
        "--dataset",
        "d100_binary_a",
        "--split",
        "stratified_kfold",
        "--arrangement",
        "nested_fold_oof",
        "--fail-on-leak",
    )
    assert clean.returncode == 0, clean.stderr
    clean_payload = json.loads(clean.stdout)
    assert clean_payload["leak_detected"] is False
    assert clean_payload["changed_cells_total"] == 0
    assert clean_payload["recommended_repair"] is None


def test_cli_version():
    proc = _run("--version")
    assert proc.returncode == 0
    assert "foldfence 0.1.0" in proc.stdout
