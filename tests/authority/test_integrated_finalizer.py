from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from finalize_integrated_full16_once import run_once  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256  # noqa: E402


def _freeze(path: Path) -> None:
    targets = {
        "scripts/finalize_integrated_full16_once.py": ROOT
        / "scripts/finalize_integrated_full16_once.py",
        "scripts/audit_selective_authority_integrated_full16.py": ROOT
        / "scripts/audit_selective_authority_integrated_full16.py",
        "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py": ROOT
        / "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py",
        "scripts/analyze_integrated_full16_final_v1.py": ROOT
        / "scripts/analyze_integrated_full16_final_v1.py",
        "artifacts/evidence/integrated_full16_final_analysis_freeze_v1.json": ROOT
        / "artifacts/evidence/integrated_full16_final_analysis_freeze_v1.json",
    }
    path.write_text(
        json.dumps(
            {
                "status": "FROZEN_FINALIZER_BEFORE_COMPLETE_MATRIX",
                "content_bindings": {
                    name: file_sha256(target) for name, target in targets.items()
                },
                "automatic_retry_restart_replace_or_backfill": False,
                "score_threshold": None,
            }
        )
    )


def test_incomplete_finalizer_counts_only_and_does_not_parse_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "output"
    receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("deliberately invalid JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    monkeypatch.setattr(
        "finalize_integrated_full16_once._process_count", lambda needle: 1
    )
    result = run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        finalizer_freeze=freeze,
    )
    assert result["status"] == "RUNNING_WAITING_FOR_COMPLETE_MATRIX"
    assert result["integrated_receipts"] == 1
    assert result["integrated_outcome_values_read_before_complete_matrix"] == 0
    assert result["automatic_retry_restart_replace_or_backfill"] is False


def test_terminal_error_fails_closed_without_finalization(tmp_path: Path) -> None:
    output = tmp_path / "output"
    error = output / "branches/BinFill/seed-7/episode-00/TERMINAL_ERROR.json"
    error.parent.mkdir(parents=True)
    error.write_text("{}")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    result = run_once(
        output,
        status_path=tmp_path / "status.json",
        lock_path=tmp_path / "lock",
        finalizer_freeze=freeze,
    )
    assert result["status"] == "INVALID_TERMINAL_ERRORS_FAIL_CLOSED"
    assert not (tmp_path / "INTEGRATED_FINALIZATION_RECEIPT_V1.json").exists()
