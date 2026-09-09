from __future__ import annotations

import ast
import inspect
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_integrated_full16_attempt3_progress as progress  # noqa: E402


NOW = datetime(2026, 8, 30, 22, 0, tzinfo=timezone.utc)


def _monitor(*, write_age: float = 1.0, status: str = "HEALTHY_RUNNING") -> dict:
    return {
        "status": status,
        "matrix": {
            "consumed": 2,
            "normal_terminal": 1,
            "terminal_error": 0,
            "integrated": 1,
            "inflight": 1,
        },
        "service": {"active_state": "active"},
        "simulator_client_processes": [{"pid": 1, "open_file_descriptors": 100}],
        "resources": {"filesystem": {"seconds_since_latest_file_write": write_age}},
        "hard_failure_checks": [],
    }


def _touch(path: Path, age_seconds: float, content: str = "not JSON") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    epoch = NOW.timestamp() - age_seconds
    os.utime(path, (epoch, epoch))


def test_invalid_receipt_content_is_never_parsed_and_timing_is_computed(
    tmp_path: Path,
) -> None:
    complete = tmp_path / "branches/BinFill/seed-7/episode-00"
    inflight = tmp_path / "branches/BinFill/seed-7/episode-01"
    _touch(complete / "CONSUMED.json", 300)
    _touch(complete / "TERMINAL.json", 200)
    _touch(inflight / "CONSUMED.json", 100)
    result = progress.collect(tmp_path, monitor_snapshot=_monitor(), now=NOW)
    assert result["status"] == "HEALTHY_ACTIVE_PROGRESS"
    assert result["timing"]["completed_branch_duration_seconds"]["median"] == 100
    assert result["timing"]["oldest_inflight_age_seconds"] == 100
    assert result["scientific_outcome_values_read"] == 0
    assert result["timing"]["eta_hours"] is None


def test_stall_requires_stale_writes_and_old_inflight_branch(tmp_path: Path) -> None:
    inflight = tmp_path / "branches/BinFill/seed-7/episode-00/CONSUMED.json"
    _touch(inflight, progress.STALL_WRITE_SECONDS + 10)
    result = progress.collect(
        tmp_path,
        monitor_snapshot=_monitor(write_age=progress.STALL_WRITE_SECONDS + 10),
        now=NOW,
    )
    assert result["status"] == "PROGRESS_ALERT_REQUIRES_DIAGNOSIS"
    assert "no_active_output_write_during_inflight_branch" in result["hard_failure_checks"]


def test_long_branch_with_recent_writes_is_warning_not_failure(tmp_path: Path) -> None:
    complete = tmp_path / "branches/BinFill/seed-7/episode-00"
    inflight = tmp_path / "branches/BinFill/seed-7/episode-01"
    _touch(complete / "CONSUMED.json", 5000)
    _touch(complete / "TERMINAL.json", 4000)
    _touch(inflight / "CONSUMED.json", 3900)
    result = progress.collect(
        tmp_path, monitor_snapshot=_monitor(write_age=2), now=NOW
    )
    assert result["status"] == "HEALTHY_ACTIVE_PROGRESS"
    assert result["warnings"] == ["long_running_branch_with_recent_active_writes"]
    assert result["hard_failure_checks"] == []


def test_complete_monitor_is_propagated(tmp_path: Path) -> None:
    result = progress.collect(
        tmp_path,
        monitor_snapshot=_monitor(status="COMPLETE_PENDING_FINAL_AUDIT"),
        now=NOW,
    )
    assert result["status"] == "COMPLETE_PENDING_FINAL_AUDIT"


def test_progress_collect_has_no_named_scientific_field_access() -> None:
    tree = ast.parse(inspect.getsource(progress.collect))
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
