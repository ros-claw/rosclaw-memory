from __future__ import annotations

import json
from pathlib import Path

from rosclaw_memory.repro.audit_all import audit

ROOT = Path(__file__).resolve().parents[2]


def test_all_release_evidence_recomputes() -> None:
    result = audit(ROOT)
    assert result["status"] == "PASS"
    assert result["failed_sections"] == []


def test_no_retry_or_episode_replacement() -> None:
    result = audit(ROOT)["sections"]["patternlock_public_test"]
    assert result["unique_schedule_keys"] == 150
    assert result["retry_replacement_backfill"] == 0


def test_headline_denominators_are_exact() -> None:
    sections = audit(ROOT)["sections"]
    assert sections["formal_portfolio"]["formal_portfolio"] == {
        "successes": 1225,
        "trials": 2400,
        "rate": 1225 / 2400,
    }
    assert sections["patternlock_public_test"]["branches"]["trials"] == 150
    assert sections["videounmask"]["val_correct_memory"]["trials"] == 180


def test_projection_remains_projection_only() -> None:
    projection = audit(ROOT)["sections"]["selective_full16_projection"]
    assert projection["identity"] == "1225 - 82 + 140 = 1283"
    assert projection["result_status"] == "PROJECTION_ONLY"


def test_experiment_ledger_has_no_integrated_score_claim() -> None:
    ledger = json.loads((ROOT / "artifacts/evidence/experiment_ledger.json").read_text())
    full16 = next(
        item for item in ledger["experiments"]
        if item["experiment_id"] == "selective_authority_integrated_full16_v1"
    )
    assert full16["result_status"] == "FUTURE_WORK"
    assert full16["successes"] is None
