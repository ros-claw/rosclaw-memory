from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_integrated_full16_attempt3 as monitor  # noqa: E402


def _integrity() -> dict:
    return {
        "status": "PASS_LIVE_INTEGRITY",
        "valid_at_snapshot": True,
        "integrity_issue_count": 0,
        "integrity_issues": [],
        "transient_publication_warning_count": 0,
    }


def _resources() -> dict:
    return {
        "status": "PASS_RESOURCE_HEALTH",
        "hard_failure_checks": [],
        "warning_checks": [],
        "filesystem": {},
        "gpus": [],
    }


def _configure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        monitor,
        "_load_and_verify_files",
        lambda: (
            {"protocol_id": "selective_authority_integrated_full16_v1"},
            {"status": "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"},
            "a" * 64,
        ),
    )
    monkeypatch.setattr(monitor, "integrity_audit", lambda *args, **kwargs: _integrity())
    monkeypatch.setattr(monitor, "resource_collect", lambda *args, **kwargs: _resources())


def test_prelaunch_status_is_ready_without_creating_formal_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure(monkeypatch)
    monkeypatch.setattr(
        monitor,
        "_service_state",
        lambda: {
            "active_state": "inactive",
            "sub_state": "dead",
            "restart_count": 0,
        },
    )
    monkeypatch.setattr(monitor, "_process_rows", lambda needle: [])
    output = tmp_path / "not-created"
    result = monitor.collect(output)
    assert result["status"] == "PRELAUNCH_READY"
    assert result["matrix"]["consumed"] == 0
    assert result["scientific_metrics_computed"] == []
    assert output.exists() is False


def test_fd_threshold_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure(monkeypatch)
    monkeypatch.setattr(
        monitor,
        "_service_state",
        lambda: {
            "active_state": "active",
            "sub_state": "running",
            "restart_count": 0,
        },
    )
    monkeypatch.setattr(
        monitor,
        "_process_rows",
        lambda needle: (
            [{"pid": 1, "open_file_descriptors": monitor.FD_HARD_STOP}]
            if "shard_v2" in needle
            else []
        ),
    )
    output = tmp_path / "output"
    output.mkdir()
    result = monitor.collect(output)
    assert result["status"] == "FAIL_CLOSED_REQUIRES_DIAGNOSIS"
    assert "fd_hard_stop" in result["hard_failure_checks"]


def test_path_counts_do_not_parse_receipt_content(tmp_path: Path) -> None:
    output = tmp_path / "output"
    branch = output / "branches/BinFill/seed-7/episode-00"
    branch.mkdir(parents=True)
    (branch / "CONSUMED.json").write_text("not JSON")
    (branch / "TERMINAL.json").write_text("not JSON")
    receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("not JSON")
    counts = monitor._path_counts(output)  # noqa: SLF001
    assert counts["consumed"] == 1
    assert counts["normal_terminal"] == 1
    assert counts["integrated"] == 1


def test_monitor_does_not_access_named_scientific_fields() -> None:
    tree = ast.parse(inspect.getsource(monitor.collect))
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


def test_process_matching_requires_an_exact_argv_program() -> None:
    runner = "run_selective_authority_integrated_full16_shard_v2.py"
    assert monitor._matches_process(  # noqa: SLF001
        ["python", f"/repo/scripts/{runner}", "--policy-seed", "7"], runner
    )
    assert not monitor._matches_process(  # noqa: SLF001
        ["/bin/bash", "-lc", f"pgrep -af '{runner}'"], runner
    )
    assert monitor._matches_process(  # noqa: SLF001
        ["python", "scripts/serve_policy.py", "--seed=7"], "serve_policy.py"
    )
    assert not monitor._matches_process(  # noqa: SLF001
        ["/bin/bash", "-lc", "pgrep -af 'serve_policy.py --seed='"],
        "serve_policy.py",
    )
