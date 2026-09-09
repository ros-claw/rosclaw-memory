from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pytest

from scripts.record_integrated_full16_monitor_ledger import record


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    main = tmp_path / "main.json"
    resource = tmp_path / "resource.json"
    reconciliation = tmp_path / "reconciliation.json"
    _write(
        main,
        {
            "generated_at": "2026-08-30T00:00:00+08:00",
            "qualification": {
                "scientific_outcomes_inspected_by_monitor": 0,
                "automatic_retry_or_restart": False,
            },
            "integrated_full16": {
                "status": "RUNNING",
                "expected_terminal_branches": 2400,
                "consumed_branches": 2,
                "terminal_branches": 0,
                "terminal_errors": 0,
                "integrated_receipts": 0,
                "inflight_consumed_not_terminal": 2,
                "runner_process_count": 2,
                "per_seed": {},
                "latest_receipt_progress_at": None,
                "execution_health": "HEALTHY_RUNNING",
                "binding_integrity": {"execution_freeze_matches_expected": True},
                "live_integrity": {
                    "status": "PASS_LIVE_INTEGRITY",
                    "integrity_issue_count": 0,
                    "scientific_outcome_values_interpreted_or_aggregated": 0,
                },
                "scientific_outcomes_inspected_by_monitor": 0,
                "automatic_retry_or_restart": False,
            },
        },
    )
    _write(
        resource,
        {
            "generated_at_epoch": 1.0,
            "status": "PASS_RESOURCE_HEALTH",
            "filesystem": {
                "code_free_bytes": 100,
                "data_free_bytes": 200,
                "projected_final_persistent_bytes": 10,
                "seconds_since_latest_file_write": 1,
            },
            "gpus": [
                {"memory_free_mib": 12000, "temperature_c": 60},
                {"memory_free_mib": 13000, "temperature_c": 61},
            ],
            "checks": {"terminal_errors_zero": True},
            "hard_failure_checks": [],
            "warning_checks": [],
            "scientific_outcome_values_read_interpreted_or_aggregated": 0,
            "automatic_process_stop_start_retry_replace_backfill_or_cleanup": False,
        },
    )
    _write(
        reconciliation,
        {
            "generated_at": "2026-08-30T00:00:00+08:00",
            "status": "PENDING_COMPLETE_MATRIX_AND_LANE_RESULTS",
            "lane_result_files": 0,
            "reconciliation_freeze_sha256": "a" * 64,
            "scientific_success_or_outcome_values_read_interpreted_or_aggregated": 0,
            "automatic_retry_restart_replace_backfill_or_runner_mutation": False,
        },
    )
    return main, resource, reconciliation


def _record(tmp_path: Path) -> dict[str, object]:
    main, resource, reconciliation = _sources(tmp_path)
    return record(
        main_status=main,
        resource_status=resource,
        reconciliation_status=reconciliation,
        ledger_path=tmp_path / "ledger.jsonl",
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "ledger.lock",
        freeze_path=None,
    )


def test_appends_and_verifies_first_hash_chained_heartbeat(tmp_path: Path) -> None:
    result = _record(tmp_path)
    entry = json.loads((tmp_path / "ledger.jsonl").read_text())

    assert result["status"] == "APPENDED_HEARTBEAT"
    assert result["ledger_entries"] == 1
    assert entry["sequence"] == 1
    assert entry["previous_entry_sha256"] is None
    assert entry["entry_sha256"] == result["ledger_tip_sha256"]
    assert entry["scientific_outcome_values_read_interpreted_or_aggregated"] == 0


def test_identical_source_bindings_are_deduplicated(tmp_path: Path) -> None:
    first = _record(tmp_path)
    second = _record(tmp_path)

    assert second["status"] == "ALREADY_RECORDED_VERIFIED"
    assert second["ledger_tip_sha256"] == first["ledger_tip_sha256"]
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 1


def test_existing_chain_tampering_fails_closed(tmp_path: Path) -> None:
    _record(tmp_path)
    entry = json.loads((tmp_path / "ledger.jsonl").read_text())
    entry["matrix"]["terminal_branches"] = 999
    (tmp_path / "ledger.jsonl").write_text(json.dumps(entry) + "\n")

    with pytest.raises(ValueError, match="chain differs"):
        _record(tmp_path)


def test_nonzero_source_outcome_guard_fails_closed(tmp_path: Path) -> None:
    main, resource, reconciliation = _sources(tmp_path)
    value = json.loads(main.read_text())
    value["integrated_full16"]["scientific_outcomes_inspected_by_monitor"] = 1
    _write(main, value)

    with pytest.raises(ValueError, match="source guard differs"):
        record(
            main_status=main,
            resource_status=resource,
            reconciliation_status=reconciliation,
            ledger_path=tmp_path / "ledger.jsonl",
            status_path=tmp_path / "status.json",
            lock_path=tmp_path / "ledger.lock",
            freeze_path=None,
        )


def test_recorder_does_not_access_named_scientific_result_fields() -> None:
    tree = ast.parse(inspect.getsource(record))
    forbidden = {"success", "outcome"}
    accessed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in forbidden
            ):
                accessed.add(str(node.args[0].value))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if node.slice.value in forbidden:
                accessed.add(str(node.slice.value))
    assert accessed == set()
