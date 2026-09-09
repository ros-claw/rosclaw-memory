from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from record_integrated_full16_attempt3_heartbeat import record  # noqa: E402


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _status(path: Path) -> Path:
    _write(
        path,
        {
            "schema_version": "rosclaw_memory.integrated_full16_attempt3_monitor.v1",
            "generated_at": "2026-08-30T22:00:00+08:00",
            "attempt": 3,
            "status": "HEALTHY_RUNNING",
            "execution_freeze_sha256": "a" * 64,
            "matrix": {
                "consumed": 4,
                "normal_terminal": 2,
                "terminal_error": 0,
                "integrated": 2,
                "inflight": 2,
            },
            "service": {"active_state": "active", "restart_count": 0},
            "fd_hard_stop": 768,
            "maximum_client_open_file_descriptors": 138,
            "simulator_client_processes": [
                {"pid": 1, "open_file_descriptors": 138}
            ],
            "integrity": {"status": "PASS_LIVE_INTEGRITY", "issue_count": 0},
            "resources": {
                "status": "PASS_RESOURCE_HEALTH",
                "hard_failure_checks": [],
                "warning_checks": [],
                "filesystem": {
                    "code_free_bytes": 100,
                    "data_free_bytes": 200,
                    "projected_final_persistent_bytes": 50,
                    "seconds_since_latest_file_write": 1,
                },
                "gpus": [
                    {"memory_free_mib": 12000, "temperature_c": 60},
                    {"memory_free_mib": 13000, "temperature_c": 61},
                ],
            },
            "hard_failure_checks": [],
            "scientific_metrics_computed": [],
            "scientific_outcome_values_interpreted_or_aggregated": 0,
            "automatic_process_stop_start_retry_replace_backfill_or_cleanup": False,
        },
    )
    return path


def _record(tmp_path: Path) -> dict:
    return record(
        monitor_status=_status(tmp_path / "monitor.json"),
        ledger_path=tmp_path / "ledger.jsonl",
        ledger_status=tmp_path / "ledger-status.json",
        lock_path=tmp_path / "ledger.lock",
        freeze_path=None,
    )


def test_first_attempt3_heartbeat_is_hash_chained(tmp_path: Path) -> None:
    result = _record(tmp_path)
    entry = json.loads((tmp_path / "ledger.jsonl").read_text())
    assert result["status"] == "APPENDED_HEARTBEAT"
    assert entry["sequence"] == 1
    assert entry["previous_entry_sha256"] is None
    assert entry["entry_sha256"] == result["ledger_tip_sha256"]
    assert entry["matrix"]["normal_terminal"] == 2
    assert entry["scientific_outcome_values_read"] == 0


def test_identical_attempt3_monitor_snapshot_is_deduplicated(tmp_path: Path) -> None:
    first = _record(tmp_path)
    second = _record(tmp_path)
    assert second["status"] == "ALREADY_RECORDED_VERIFIED"
    assert second["ledger_tip_sha256"] == first["ledger_tip_sha256"]
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 1


def test_attempt3_heartbeat_tampering_fails_closed(tmp_path: Path) -> None:
    _record(tmp_path)
    entry = json.loads((tmp_path / "ledger.jsonl").read_text())
    entry["matrix"]["normal_terminal"] = 999
    (tmp_path / "ledger.jsonl").write_text(json.dumps(entry) + "\n")
    with pytest.raises(ValueError, match="chain differs"):
        _record(tmp_path)


def test_nonzero_monitor_outcome_guard_is_rejected(tmp_path: Path) -> None:
    status = _status(tmp_path / "monitor.json")
    value = json.loads(status.read_text())
    value["scientific_outcome_values_interpreted_or_aggregated"] = 1
    _write(status, value)
    with pytest.raises(ValueError, match="outcome/mutation guard"):
        record(
            monitor_status=status,
            ledger_path=tmp_path / "ledger.jsonl",
            ledger_status=tmp_path / "ledger-status.json",
            lock_path=tmp_path / "ledger.lock",
            freeze_path=None,
        )


def test_attempt3_recorder_does_not_access_named_scientific_fields() -> None:
    tree = ast.parse(inspect.getsource(record))
    forbidden = {"success", "outcome"}
    accessed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
                if node.args[0].value in forbidden:
                    accessed.add(str(node.args[0].value))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if node.slice.value in forbidden:
                accessed.add(str(node.slice.value))
    assert accessed == set()
