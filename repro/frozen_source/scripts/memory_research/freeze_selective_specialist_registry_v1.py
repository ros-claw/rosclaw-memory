#!/usr/bin/env python3
"""Freeze the evidence-qualified selective specialist registry for closeout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
ROSCLAW_SRC = ROOT / "rosclaw/src"
sys.path.insert(0, str(ROSCLAW_SRC))

from rosclaw.memory.policy import (  # noqa: E402
    SelectiveSpecialistRegistry,
    SpecialistEvidence,
    SpecialistRegistration,
)


V12_FREEZE = ROOT / "configs/robomme/structured_trajectory_patternlock_hard_confirmation_v12.FROZEN.json"
V12_RESULT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json"
V12_RESULT_SEAL = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.SEAL.json"
V12_VALIDATION = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12_VALIDATION.json"
AUTHORITY_CODE = ROOT / "rosclaw/src/rosclaw/memory/policy/authority.py"
DEFAULT_OUTPUT = ROOT / "configs/robomme/selective_specialist_registry_v1.FROZEN.json"
DEFAULT_VALIDATION = ROOT / "reports/memory_research/SELECTIVE_SPECIALIST_REGISTRY_V1_VALIDATION.json"

CORE_BINDINGS = (
    "event_writer",
    "structured_compiler",
    "preflight_engine_v11",
    "runner_engine_v11",
    "public_camera_source",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def build() -> tuple[dict[str, Any], dict[str, Any]]:
    freeze = read_json(V12_FREEZE)
    result = read_json(V12_RESULT)
    seal = read_json(V12_RESULT_SEAL)
    validation = read_json(V12_VALIDATION)
    errors: list[str] = []

    if seal.get("result_sha256") != file_sha256(V12_RESULT):
        errors.append("V12 result seal does not match result bytes")
    if validation.get("valid") is not True or validation.get("errors") != []:
        errors.append("V12 independent validation is not clean")
    metrics = result.get("metrics", {})
    if metrics.get("strong_hard_confirmation_gate_passed") is not True:
        errors.append("V12 strong hard confirmation gate did not pass")
    if freeze.get("official_test_access_before_freeze") != 0:
        errors.append("V12 freeze records official-test access")

    bindings: dict[str, dict[str, str]] = {}
    for name in CORE_BINDINGS:
        binding = freeze.get("bindings", {}).get(name)
        if not isinstance(binding, dict):
            errors.append(f"missing V12 core binding: {name}")
            continue
        path = resolve(str(binding.get("path", "")))
        expected = str(binding.get("sha256", ""))
        observed = file_sha256(path) if path.is_file() else ""
        if observed != expected:
            errors.append(f"V12 core binding differs: {name}")
        bindings[name] = {"path": str(path.relative_to(ROOT)), "sha256": expected}

    algorithm_sha256 = canonical_sha256(bindings)
    paired = metrics.get("paired_correct_vs_reversed", {})
    evidence = SpecialistEvidence(
        evidence_id="structured_trajectory_patternlock_hard_confirmation_v12",
        source_split="generated_holdout",
        paired_episode_count=24,
        specialist_successes=int(
            metrics.get("successes", {}).get("compiled_correct_public_rgb_closed_loop", -1)
        ),
        control_successes=int(
            metrics.get("successes", {}).get("compiled_reversed_public_rgb_closed_loop", -1)
        ),
        rescues=int(paired.get("rescues", -1)),
        harms=int(paired.get("harms", -1)),
        algorithm_sha256=algorithm_sha256,
        evidence_refs=(
            f"sha256:{file_sha256(V12_RESULT)}",
            f"sha256:{file_sha256(V12_VALIDATION)}",
            f"sha256:{file_sha256(V12_FREEZE)}",
        ),
        gate_passed=bool(metrics.get("strong_hard_confirmation_gate_passed")),
        selected_before_outcomes=True,
        test_outcomes_used_for_selection=False,
    )
    registration = SpecialistRegistration(
        specialist_id="structured_trajectory_patternlock_v12",
        provider_id="structured_trajectory_provider_v1",
        policy_id="rosclaw_patternlock_structured_trajectory_v12",
        task_ids=("PatternLock",),
        algorithm_sha256=algorithm_sha256,
        evidence=evidence,
        authority_boundaries=("episode_start",),
        min_relevance=1.0,
        min_paired_episodes=20,
        max_harm_rate=0.05,
        fail_closed_on_invalid=False,
        metadata={
            "integration": "specialist_replaces_task_majority_framesamp_only_for_PatternLock",
            "default_behavior_for_all_other_tasks": "BYPASS",
        },
    )
    registry = SelectiveSpecialistRegistry((registration,))
    if not registration.qualified:
        errors.extend(registration.qualification_failures())
    if len(registry.registrations()) != 1:
        errors.append("registry cardinality differs")

    frozen_at = datetime.now().astimezone().isoformat()
    payload = {
        "schema_version": "rosclaw.selective_specialist_registry.v1",
        "registry_id": "rosclaw_memory_closeout_selective_specialists_v1",
        "status": "FROZEN_BEFORE_PATTERNLOCK_OFFICIAL_SPECIALIST_OUTCOMES",
        "frozen_at": frozen_at,
        "principle": "RELEVANCE_NE_UTILITY_NE_AUTHORITY",
        "default_decision": "BYPASS",
        "test_outcomes_available_to_registry_selection": False,
        "authority_implementation": {
            "path": str(AUTHORITY_CODE.relative_to(ROOT)),
            "sha256": file_sha256(AUTHORITY_CODE),
            "class": "MemoryApplicabilityGateV1",
        },
        "specialists": [
            {
                "specialist_id": registration.specialist_id,
                "provider_id": registration.provider_id,
                "policy_id": registration.policy_id,
                "task_ids": list(registration.task_ids),
                "algorithm_sha256": registration.algorithm_sha256,
                "algorithm_bindings": bindings,
                "authority_boundaries": list(registration.authority_boundaries),
                "min_relevance": registration.min_relevance,
                "min_paired_episodes": registration.min_paired_episodes,
                "max_harm_rate": registration.max_harm_rate,
                "fail_closed_on_invalid": registration.fail_closed_on_invalid,
                "qualified": registration.qualified,
                "qualification_failures": list(registration.qualification_failures()),
                "evidence": {
                    "evidence_id": evidence.evidence_id,
                    "source_split": evidence.source_split,
                    "paired_episode_count": evidence.paired_episode_count,
                    "specialist_successes": evidence.specialist_successes,
                    "control_successes": evidence.control_successes,
                    "rescues": evidence.rescues,
                    "harms": evidence.harms,
                    "harm_rate": evidence.harm_rate,
                    "net_rescues": evidence.net_rescues,
                    "gate_passed": evidence.gate_passed,
                    "selected_before_outcomes": evidence.selected_before_outcomes,
                    "test_outcomes_used_for_selection": evidence.test_outcomes_used_for_selection,
                    "evidence_refs": list(evidence.evidence_refs),
                },
            }
        ],
        "base_policy_mapping": {
            "path": "configs/robomme/task_majority_v1_frozen.json",
            "sha256": file_sha256(ROOT / "configs/robomme/task_majority_v1_frozen.json"),
        },
        "hybrid_v2_terminal_decision": {
            "path": "reports/memory_research/HYBRID_GROUNDED_SMOKE_V2_COMPLETION.SEAL.json",
            "sha256": file_sha256(
                ROOT / "reports/memory_research/HYBRID_GROUNDED_SMOKE_V2_COMPLETION.SEAL.json"
            ),
            "decision": "STOP_HYBRID_AFTER_SMOKE",
        },
        "claim_boundary": (
            "This registry freezes one evidence-qualified PatternLock specialist and BYPASS for "
            "all other tasks. It does not authorize post-hoc task selection, dynamic test-outcome "
            "routing, leaderboard claims, or the retired always-on Hybrid V2 path."
        ),
    }
    payload["registry_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "registry_sha256"}
    )
    validation_payload = {
        "schema_version": "rosclaw.selective_specialist_registry_validation.v1",
        "generated_at": frozen_at,
        "valid": not errors,
        "errors": errors,
        "registry_sha256": payload["registry_sha256"],
        "algorithm_sha256": algorithm_sha256,
        "specialist_count": 1,
        "qualified_specialist_count": int(registration.qualified),
        "default_decision": "BYPASS",
        "test_outcomes_used_for_selection": False,
    }
    return payload, validation_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    validation_path = args.validation.resolve()
    if not args.overwrite and (output.exists() or validation_path.exists()):
        raise FileExistsError("selective specialist registry output already exists")
    payload, validation = build()
    atomic_json(output, payload)
    atomic_json(validation_path, validation)
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    return 0 if validation["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
