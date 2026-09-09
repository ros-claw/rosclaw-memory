#!/usr/bin/env python3
"""Apply the frozen qualification decision to a v2 Authority registry."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

RESULT = ROOT / (
    "artifacts/experiments/videounmask_auto8_authority_v1/"
    "QUALIFICATION_RESULT.json"
)
RESULT_SEAL = RESULT.with_suffix(".SEAL.json")
REGISTRY_V1 = ROOT / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json"
REGISTRY_V2 = ROOT / "release/evidence-v2/selective_specialist_registry_v2.FROZEN.json"
TERMINAL_DECISION = ROOT / (
    "artifacts/experiments/videounmask_auto8_authority_v1/"
    "REGISTRY_DECISION.json"
)
CAPSULE_IMPLEMENTATION = ROOT.parent / (
    "rosclaw/src/rosclaw/memory_research/intervention/visual_history_capsule_v2.py"
)
PROTOCOL = ROOT / "configs/robomme/videounmask_auto8_authority_qualification_v1.json"
FREEZE = PROTOCOL.with_suffix(".FROZEN.json")
PREFLIGHT = ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/PREFLIGHT.json"
SOURCE = ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/SOURCE_RESULT.json"


def _evidence_ref(path: Path) -> str:
    return f"sha256:{file_sha256(path)}"


def candidate_algorithm(config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    material = {
        "schema_version": "rosclaw_memory.visual_history_capsule_auto8_algorithm.v2",
        "candidate": config["candidate"],
        "capsule_implementation_sha256": file_sha256(CAPSULE_IMPLEMENTATION),
        "retrieval_preflight_sha256": file_sha256(PREFLIGHT),
        "policy_interface": "frozen GroundSG checkpoint-1200 + symbolic policy 79999",
    }
    return material, canonical_sha256(material)


def verify_result() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if TERMINAL_DECISION.exists() or REGISTRY_V2.exists():
        raise FileExistsError("authority registry decision is already terminal")
    result = json.loads(RESULT.read_text())
    seal = json.loads(RESULT_SEAL.read_text())
    config = json.loads(PROTOCOL.read_text())
    if not (
        result.get("protocol_id") == config.get("protocol_id")
        and result.get("protocol_sha256") == file_sha256(PROTOCOL)
        and result.get("freeze_sha256") == file_sha256(FREEZE)
        and seal.get("result_sha256") == file_sha256(RESULT)
        and seal.get("decision") == result.get("decision")
        and seal.get("registry_v2_authorized")
        == result.get("registry_v2_authorized")
    ):
        raise ValueError("qualification result/seal does not match the frozen protocol")
    return result, seal, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result, seal, config = verify_result()
    decision = str(result["decision"])
    decision_receipt: dict[str, Any] = {
        "schema_version": "rosclaw_memory.authority_registry_decision.v2",
        "generated_at": datetime.now().astimezone().isoformat(),
        "qualification_result_path": str(RESULT),
        "qualification_result_sha256": file_sha256(RESULT),
        "qualification_seal_path": str(RESULT_SEAL),
        "qualification_seal_sha256": file_sha256(RESULT_SEAL),
        "qualification_decision": decision,
        "registry_v2_authorized": result["registry_v2_authorized"],
        "post_outcome_gate_or_algorithm_change": False,
    }
    if decision != "QUALIFIED_SECOND_AUTHORITY_SPECIALIST":
        decision_receipt.update(
            {
                "status": "TERMINAL_DO_NOT_ADD_SECOND_SPECIALIST",
                "registry_path": None,
                "registry_sha256": None,
                "active_registry_remains": str(REGISTRY_V1),
                "active_registry_sha256": file_sha256(REGISTRY_V1),
            }
        )
        atomic_json(TERMINAL_DECISION, decision_receipt)
        print(json.dumps(decision_receipt, ensure_ascii=False, indent=2))
        return 2

    if not all(result.get("checks", {}).values()):
        raise ValueError("qualification says authorized but at least one frozen gate failed")
    registry = deepcopy(json.loads(REGISTRY_V1.read_text()))
    algorithm_material, algorithm_sha256 = candidate_algorithm(config)
    metrics = result["metrics"]
    specialist = {
        "specialist_id": "visual_history_capsule_auto8_v2",
        "provider_id": "visual_history_capsule_auto8_provider_v2",
        "policy_id": "rosclaw_videounmask_visual_history_capsule_auto8_v2",
        "task_ids": ["VideoUnmask"],
        "algorithm_sha256": algorithm_sha256,
        "algorithm_material": algorithm_material,
        "algorithm_bindings": {
            "capsule_implementation": {
                "path": str(CAPSULE_IMPLEMENTATION),
                "sha256": file_sha256(CAPSULE_IMPLEMENTATION),
            },
            "qualification_protocol": {
                "path": str(PROTOCOL),
                "sha256": file_sha256(PROTOCOL),
            },
            "qualification_freeze": {
                "path": str(FREEZE),
                "sha256": file_sha256(FREEZE),
            },
            "retrieval_preflight": {
                "path": str(PREFLIGHT),
                "sha256": file_sha256(PREFLIGHT),
            },
        },
        "authority_boundaries": ["episode_start"],
        "min_relevance": 1.0,
        "min_paired_episodes": 30,
        "fail_closed_on_invalid": False,
        "qualified": True,
        "qualification_failures": [],
        "evidence": {
            "evidence_id": "videounmask_auto8_generated_holdout_authority_v1",
            "source_split": config["source_split"],
            "paired_episode_seed_count": 90,
            "specialist_successes": metrics["auto8_successes"],
            "control_successes": metrics["memer_successes"],
            "rescues": metrics["rescues"],
            "harms": metrics["harms"],
            "harm_rate": metrics["harms"] / 90,
            "net_rescues": metrics["rescues"] - metrics["harms"],
            "one_sided_exact_pvalue": metrics["one_sided_exact_pvalue"],
            "gate_passed": True,
            "selected_before_outcomes": True,
            "test_outcomes_used_for_selection": False,
            "qualification_is_generated_train_holdout": True,
            "evidence_refs": [
                _evidence_ref(RESULT),
                _evidence_ref(RESULT_SEAL),
                _evidence_ref(PROTOCOL),
                _evidence_ref(FREEZE),
                _evidence_ref(PREFLIGHT),
                _evidence_ref(SOURCE),
            ],
        },
    }
    registry.update(
        {
            "registry_id": "rosclaw_memory_closeout_selective_specialists_v2",
            "status": "FROZEN_AFTER_PROSPECTIVE_GENERATED_HOLDOUT_QUALIFICATION",
            "frozen_at": datetime.now().astimezone().isoformat(),
            "parent_registry": {
                "path": str(REGISTRY_V1),
                "sha256": file_sha256(REGISTRY_V1),
            },
            "test_outcomes_available_to_registry_selection": False,
            "generated_holdout_qualification_outcomes_available": True,
            "specialists": [*registry["specialists"], specialist],
            "claim_boundary": (
                "This registry authorizes PatternLock and VideoUnmask specialists. "
                "VideoUnmask authorization is based on a prospectively frozen "
                "generated train holdout, not organizer-heldout or leaderboard data."
            ),
        }
    )
    registry.pop("registry_sha256", None)
    registry["registry_sha256"] = canonical_sha256(registry)
    atomic_json(REGISTRY_V2, registry)
    decision_receipt.update(
        {
            "status": "FROZEN_REGISTRY_V2_WITH_SECOND_SPECIALIST",
            "registry_path": str(REGISTRY_V2),
            "registry_sha256": file_sha256(REGISTRY_V2),
            "registry_canonical_sha256": registry["registry_sha256"],
            "specialist_id": specialist["specialist_id"],
            "specialist_algorithm_sha256": algorithm_sha256,
        }
    )
    atomic_json(TERMINAL_DECISION, decision_receipt)
    print(json.dumps(decision_receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
