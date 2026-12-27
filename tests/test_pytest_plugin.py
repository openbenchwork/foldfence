from __future__ import annotations


def test_pytest_plugin_fixtures_are_loaded(foldfence_audit, foldfence_config):
    clean = foldfence_config(
        library="sklearn",
        dataset_id="d100_binary_a",
        split_strategy="stratified_kfold",
        arrangement="nested_fold_oof",
    )
    result = foldfence_audit(clean)
    assert result["leak_detected"] is False
    assert result["changed_cells_total"] == 0

    leaked = foldfence_config(
        library="category_encoders",
        dataset_id="d100_binary_a",
        split_strategy="stratified_kfold",
        arrangement="global_oof_kfold",
    )
    leak_result = foldfence_audit(leaked)
    assert leak_result["leak_detected"] is True
    assert leak_result["changed_cells_total"] > 0
