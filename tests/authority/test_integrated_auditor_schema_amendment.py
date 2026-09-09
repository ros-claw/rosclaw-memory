from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_selective_authority_integrated_full16_schema_amended_v2 import (  # noqa: E402
    _route_schema_check,
    _verify_amendment_binding,
)
from rosclaw_memory.authority import MemoryAuthorityDecision  # noqa: E402


def test_serialized_authority_values_are_lowercase() -> None:
    assert MemoryAuthorityDecision.AUGMENT.value == "augment"
    assert MemoryAuthorityDecision.BYPASS.value == "bypass"
    assert MemoryAuthorityDecision.ABSTAIN.value == "abstain"


def test_schema_amendment_is_content_bound() -> None:
    amendment = _verify_amendment_binding()
    assert amendment["scientific_threshold_or_outcome_change"] is False
    assert amendment["branch_execution_change"] is False


def test_lowercase_route_matches_frozen_mapping(tmp_path: Path) -> None:
    receipt = tmp_path / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps(
            {
                "branch_id": "BinFill:0:7",
                "task_id": "BinFill",
                "route": {"decision": "bypass", "provider_id": "memer"},
            }
        )
    )
    checked = _route_schema_check(tmp_path)
    assert checked["receipt_count"] == 1
    assert checked["route_errors"] == []
    assert checked["decision_counts"] == {"bypass": 1}
