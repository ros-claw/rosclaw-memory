#!/usr/bin/env python3
"""Validate an external PatternLock R3 run without an efficacy threshold."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

EXPECTED_IMAGE_ID = "sha256:9d20b7bfe87074fbd8126d4f934ae6028a55988c3de95cab14a2421100659500"
EXPECTED_ARCHIVE_SHA256 = "200522c8abe029746cacea3108440eac6bc7b549428847a277ea66169d6081a0"
EXPECTED_CHECKPOINT_TREE = "c2a1068196ff6bbb17fff28ec8a64db0164e0f57ac48a6253cd721d4eefd607f"
EXPECTED_BASE_LAUNCHER_SHA256 = (
    "322a4e6bbb096a6c10ffbe5338eb779df695a124e7d294a44fd5f0440baa7de9"
)
ATTESTATION_FLAGS = (
    "different_physical_host_from_development",
    "independent_operator_or_unattended_automation",
    "fresh_host_or_fresh_execution_account",
    "historical_results_absent_before_and_during_execution",
    "expected_score_and_failure_episode_list_not_disclosed_before_sealing",
    "output_directory_verified_empty_before_execution",
    "checkpoint_retrieved_independently",
    "checkpoint_19_of_19_sha256_passed",
    "image_archive_sha256_passed",
    "image_content_id_passed",
    "single_terminal_attempt",
    "observed_result_retained_regardless_of_score",
)


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def validate(output_root: Path, attestation_path: Path) -> dict[str, Any]:
    result_path = output_root / "LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json"
    attempt_path = output_root / "EXECUTION_ATTEMPT.json"
    host_gate_path = output_root / "R3_HOST_LAUNCH_VERIFICATION.json"
    result = load(result_path)
    attempt = load(attempt_path)
    attestation = load(attestation_path)
    branches = result.get("branches", [])
    errors: list[str] = []
    if host_gate_path.is_file():
        host_gate = load(host_gate_path)
    else:
        host_gate = {}
        errors.append("missing machine-verifiable host launch receipt")

    expected_keys = {(episode, seed) for episode in range(50) for seed in (7, 42, 123)}
    observed_keys = {
        (int(row.get("episode", -1)), int(row.get("rollout_seed", -1)))
        for row in branches
    }
    if len(branches) != 150 or observed_keys != expected_keys:
        errors.append("150 unique episode/seed branches")
    if any(row.get("technical_error") is not None for row in branches):
        errors.append("terminal technical error")
    metrics = result.get("metrics", {})
    if not (
        metrics.get("complete") is True
        and metrics.get("branches") == 150
        and metrics.get("zero_forbidden_model_input_access") is True
    ):
        errors.append("result completeness or forbidden-access gate")
    if not (
        attempt.get("status") == "TERMINAL"
        and attempt.get("retry_count") == 0
        and attempt.get("replacement_count") == 0
        and attempt.get("backfill_count") == 0
    ):
        errors.append("single-use execution attempt gate")
    if result.get("historical_results_visible_to_execution") is not False:
        errors.append("historical result visibility")

    input_gates = host_gate.get("input_gates") or {}
    checkpoint_gate = input_gates.get("checkpoint_verification") or {}
    if not (
        host_gate.get("schema_version")
        == "rosclaw_memory.patternlock_r3_host_launch_verification.v1"
        and host_gate.get("status") == "PASS_INPUT_GATES_AND_CONTAINER_TERMINAL"
        and host_gate.get("mode") == "full"
        and host_gate.get("container_exit_code") == 0
        and input_gates.get("exact_image_content_id") == EXPECTED_IMAGE_ID
        and input_gates.get("exact_image_content_id_passed") is True
        and input_gates.get("base_launcher_sha256") == EXPECTED_BASE_LAUNCHER_SHA256
        and input_gates.get("base_launcher_sha256_passed") is True
    ):
        errors.append("machine-verifiable image/container input gate")
    if not (
        checkpoint_gate.get("status") == "PASS"
        and checkpoint_gate.get("mode") == "full_sha256"
        and checkpoint_gate.get("execution_authorized") is True
        and checkpoint_gate.get("files_expected") == 19
        and checkpoint_gate.get("files_found") == 19
        and checkpoint_gate.get("hash_matches") == 19
        and checkpoint_gate.get("missing") == []
        and checkpoint_gate.get("extra") == []
        and checkpoint_gate.get("unsafe_entries") == []
        and checkpoint_gate.get("canonical_content_set_sha256")
        == EXPECTED_CHECKPOINT_TREE
    ):
        errors.append("machine-verifiable checkpoint input gate")

    traces = list((output_root / "branches").rglob("*_trace.jsonl"))
    videos = list((output_root / "branches").rglob("*.mp4"))
    if len(traces) != 150 or len(videos) != 150:
        errors.append(f"retained artifacts: traces={len(traces)} videos={len(videos)}")

    if attestation.get("schema_version") != (
        "rosclaw_memory.patternlock_external_r3_operator_attestation.v1"
    ):
        errors.append("attestation schema")
    failed_flags = [name for name in ATTESTATION_FLAGS if attestation.get(name) is not True]
    if failed_flags:
        errors.append(f"external attestation flags: {failed_flags}")
    for field in ("operator", "host_fingerprint", "signed_at", "signature_or_contact_reference"):
        if not str(attestation.get(field) or "").strip():
            errors.append(f"attestation field: {field}")

    successes = sum(bool(row.get("success")) for row in branches)
    result_successes = metrics.get("successes")
    if result_successes != successes:
        errors.append("branch/result success count")
    status = (
        "PASS_R3_TECHNICAL_WITH_OPERATOR_ATTESTATION"
        if not errors
        else "FAIL_RETAIN_OBSERVED_RESULT"
    )
    return {
        "schema_version": "rosclaw_memory.patternlock_external_r3_validation.v1",
        "status": status,
        "valid": not errors,
        "errors": errors,
        "observed_result": {
            "successes": successes,
            "trials": len(branches),
            "success_rate": successes / len(branches) if branches else None,
            "score_threshold": None,
            "retained_regardless_of_score": True,
        },
        "integrity": {
            "unique_schedule_keys": len(observed_keys),
            "technical_errors": sum(row.get("technical_error") is not None for row in branches),
            "traces": len(traces),
            "videos": len(videos),
            "retry_count": attempt.get("retry_count"),
            "replacement_count": attempt.get("replacement_count"),
            "backfill_count": attempt.get("backfill_count"),
            "historical_results_visible_to_execution": result.get(
                "historical_results_visible_to_execution"
            ),
            "host_launch_verification_sha256": (
                sha(host_gate_path) if host_gate_path.is_file() else None
            ),
            "exact_image_content_id_passed": input_gates.get(
                "exact_image_content_id_passed"
            ),
            "frozen_base_launcher_sha256_passed": (
                input_gates.get("base_launcher_sha256")
                == EXPECTED_BASE_LAUNCHER_SHA256
                and input_gates.get("base_launcher_sha256_passed") is True
            ),
            "checkpoint_19_of_19_sha256_passed": (
                checkpoint_gate.get("execution_authorized") is True
                and checkpoint_gate.get("hash_matches") == 19
            ),
        },
        "frozen_assets": {
            "image_content_id": EXPECTED_IMAGE_ID,
            "image_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "checkpoint_tree_sha256": EXPECTED_CHECKPOINT_TREE,
        },
        "attestation_path": str(attestation_path),
        "attestation_sha256": sha(attestation_path),
        "operator": attestation.get("operator"),
        "host_fingerprint": attestation.get("host_fingerprint"),
        "claim_boundary": (
            "Technical R3 plus operator attestation; not organizer-heldout, "
            "leaderboard, SOTA, formal-safety, or real-robot evidence. The "
            "attestation is not a cryptographic hardware proof."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--attestation", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.output_root.resolve(), args.attestation.resolve())
    atomic_json(args.receipt.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
