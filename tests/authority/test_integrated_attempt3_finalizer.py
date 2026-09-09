from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import finalize_integrated_full16_attempt3_once as finalizer  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256  # noqa: E402


def _freeze(path: Path) -> None:
    targets = {
        "finalizer": ROOT / "scripts/finalize_integrated_full16_attempt3_once.py",
        "tests": ROOT / "tests/authority/test_integrated_attempt3_finalizer.py",
        "auditor": ROOT / "scripts/audit_selective_authority_integrated_full16_attempt3.py",
        "analyzer": ROOT / "scripts/analyze_integrated_full16_attempt3_final.py",
        "analysis_freeze": ROOT
        / "artifacts/evidence/integrated_full16_attempt3_final_analysis_freeze_v1.json",
        "execution_freeze": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json",
    }
    path.write_text(
        json.dumps(
            {
                "status": "FROZEN_ATTEMPT3_FINALIZER_BEFORE_COMPLETE_MATRIX",
                "attempt": 3,
                "expected_branches": 2400,
                "bindings": {
                    name: {"sha256": file_sha256(target)}
                    for name, target in targets.items()
                },
                "automatic_retry_restart_replace_or_backfill": False,
                "score_threshold": None,
            }
        )
    )


def test_incomplete_finalizer_counts_only_and_does_not_parse_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("deliberately invalid JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    monkeypatch.setattr(finalizer, "_process_count", lambda program: 1)
    result = finalizer.run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        freeze_path=freeze,
        runtime_preflight=tmp_path / "preflight.json",
        audit_path=tmp_path / "audit.json",
        analysis_path=tmp_path / "analysis.json",
        receipt_path=tmp_path / "finalization.json",
    )
    assert result["status"] == "RUNNING_WAITING_FOR_COMPLETE_MATRIX"
    assert result["integrated_receipts"] == 1
    assert result["integrated_outcome_values_read_before_complete_matrix"] == 0


def test_terminal_error_fails_closed_without_parsing_it(tmp_path: Path) -> None:
    output = tmp_path / "output"
    error = output / "branches/BinFill/seed-7/episode-00/TERMINAL_ERROR.json"
    error.parent.mkdir(parents=True)
    error.write_text("not JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    result = finalizer.run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        freeze_path=freeze,
        runtime_preflight=tmp_path / "preflight.json",
        audit_path=tmp_path / "audit.json",
        analysis_path=tmp_path / "analysis.json",
        receipt_path=tmp_path / "finalization.json",
    )
    assert result["status"] == "INVALID_TERMINAL_ERRORS_FAIL_CLOSED"


def _complete_snapshot() -> dict:
    return {
        "consumed_branches": 2400,
        "normal_terminal_branches": 2400,
        "terminal_errors": 0,
        "integrated_receipts": 2400,
        "shard_status_files": 48,
        "lane_result_files": 3,
        "formal_process_count": 0,
    }


def test_complete_preverified_results_finalize_once_regardless_of_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    preflight = tmp_path / "preflight.json"
    preflight.write_text("{}")
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "status": "PASS_INTEGRATED_FULL16_ATTEMPT3",
                "valid": True,
                "terminal_integrated_receipts": 2400,
                "technical_errors": 0,
                "retry_count": 0,
                "replacement_count": 0,
                "errors": [],
            }
        )
    )
    analysis = tmp_path / "analysis.json"
    analysis.write_text(
        json.dumps(
            {
                "status": "PASS_ATTEMPT3_FINAL_ANALYSIS",
                "valid": True,
                "endpoints": {"overall": {"successes": 0, "trials": 2400}},
            }
        )
    )
    monkeypatch.setattr(finalizer, "_snapshot", lambda root: _complete_snapshot())
    receipt = tmp_path / "finalization.json"
    result = finalizer.run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        freeze_path=freeze,
        runtime_preflight=preflight,
        audit_path=audit,
        analysis_path=analysis,
        receipt_path=receipt,
    )
    sealed = json.loads(receipt.read_text())
    assert result["status"] == "PASS_ATTEMPT3_FINALIZED_ONCE"
    assert sealed["status"] == "PASS_ATTEMPT3_FINALIZED_ONCE"
    assert sealed["score_threshold"] is None
    assert sealed["automatic_retry_restart_replace_or_backfill"] is False


def test_existing_finalization_is_verified_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    preflight = tmp_path / "preflight.json"
    audit = tmp_path / "audit.json"
    analysis = tmp_path / "analysis.json"
    for path, content in (
        (preflight, "preflight"),
        (audit, "audit"),
        (analysis, "analysis"),
    ):
        path.write_text(content)
    receipt = tmp_path / "finalization.json"
    receipt.write_text(
        json.dumps(
            {
                "result_bindings": {
                    str(audit): file_sha256(audit),
                    str(analysis): file_sha256(analysis),
                    str(preflight): file_sha256(preflight),
                }
            }
        )
    )
    before = receipt.read_bytes()
    monkeypatch.setattr(finalizer, "_snapshot", lambda root: _complete_snapshot())
    result = finalizer.run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        freeze_path=freeze,
        runtime_preflight=preflight,
        audit_path=audit,
        analysis_path=analysis,
        receipt_path=receipt,
    )
    assert result["status"] == "ALREADY_FINALIZED_VERIFIED"
    assert receipt.read_bytes() == before
