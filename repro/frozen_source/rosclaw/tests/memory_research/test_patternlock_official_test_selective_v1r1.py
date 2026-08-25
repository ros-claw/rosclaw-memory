from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts/memory_research"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "patternlock_official_test_selective_v1r1_contract.py"
SPEC = importlib.util.spec_from_file_location("patternlock_official_v1r1_contract", SCRIPT)
assert SPEC and SPEC.loader
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def test_v1r1_is_strictly_an_adapter_provenance_correction() -> None:
    v1 = contract.read_json(contract.V1_CONFIG)
    corrected = contract.protocol_payload()
    invariant_fields = (
        "authority",
        "condition",
        "schedule",
        "compiler",
        "model",
        "execution",
        "statistics",
        "decision_policy",
        "metadata_binding",
    )
    assert all(corrected[field] == v1[field] for field in invariant_fields)
    assert set(corrected["evidence_bindings"]) == {"public_camera_source"}
    assert corrected["correction"]["algorithm_changed"] is False
    assert corrected["correction"]["schedule_changed"] is False
    assert corrected["correction"]["decision_thresholds_changed"] is False


def test_v1r1_discloses_source_exposure_and_zero_outcomes() -> None:
    corrected = contract.protocol_payload()
    boundary = corrected["selection_boundary"]
    assert boundary["exact_specialist_test_source_resets_before_v1r1_freeze"] == 1
    assert boundary["source_exposed_episodes_before_v1r1_freeze"] == [0]
    assert boundary["exact_specialist_test_policy_outcomes_before_v1r1_freeze"] == 0
