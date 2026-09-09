from __future__ import annotations

import json
from pathlib import Path

from scripts.validate_patternlock_external_r3 import (
    ATTESTATION_FLAGS,
    EXPECTED_BASE_LAUNCHER_SHA256,
    EXPECTED_CHECKPOINT_TREE,
    EXPECTED_IMAGE_ID,
    validate,
)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def make_output(tmp_path: Path, *, host_gate: bool = True) -> tuple[Path, Path]:
    output = tmp_path / "output"
    output.mkdir()
    branches = []
    branch_root = output / "branches"
    for episode in range(50):
        for seed in (7, 42, 123):
            branches.append(
                {
                    "episode": episode,
                    "rollout_seed": seed,
                    "success": False,
                    "technical_error": None,
                }
            )
            directory = branch_root / f"episode_{episode:02d}" / f"seed_{seed}"
            directory.mkdir(parents=True)
            (directory / "rollout_trace.jsonl").write_text("{}\n", encoding="utf-8")
            (directory / "rollout.mp4").write_bytes(b"test-video")
    write_json(
        output / "LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json",
        {
            "branches": branches,
            "metrics": {
                "complete": True,
                "branches": 150,
                "successes": 0,
                "zero_forbidden_model_input_access": True,
            },
            "historical_results_visible_to_execution": False,
        },
    )
    write_json(
        output / "EXECUTION_ATTEMPT.json",
        {
            "status": "TERMINAL",
            "retry_count": 0,
            "replacement_count": 0,
            "backfill_count": 0,
        },
    )
    if host_gate:
        write_json(
            output / "R3_HOST_LAUNCH_VERIFICATION.json",
            {
                "schema_version": (
                    "rosclaw_memory.patternlock_r3_host_launch_verification.v1"
                ),
                "status": "PASS_INPUT_GATES_AND_CONTAINER_TERMINAL",
                "mode": "full",
                "container_exit_code": 0,
                "input_gates": {
                    "exact_image_content_id": EXPECTED_IMAGE_ID,
                    "exact_image_content_id_passed": True,
                    "base_launcher_sha256": EXPECTED_BASE_LAUNCHER_SHA256,
                    "base_launcher_sha256_passed": True,
                    "checkpoint_verification": {
                        "status": "PASS",
                        "mode": "full_sha256",
                        "execution_authorized": True,
                        "files_expected": 19,
                        "files_found": 19,
                        "hash_matches": 19,
                        "missing": [],
                        "extra": [],
                        "unsafe_entries": [],
                        "canonical_content_set_sha256": EXPECTED_CHECKPOINT_TREE,
                    },
                },
            },
        )
    attestation = {
        "schema_version": (
            "rosclaw_memory.patternlock_external_r3_operator_attestation.v1"
        ),
        "operator": "independent-test-operator",
        "host_fingerprint": "test-different-host",
        "signed_at": "2026-09-09T00:00:00Z",
        "signature_or_contact_reference": "test-signature",
    }
    attestation.update({name: True for name in ATTESTATION_FLAGS})
    attestation_path = tmp_path / "attestation.json"
    write_json(attestation_path, attestation)
    return output, attestation_path


def test_zero_score_can_pass_when_external_integrity_is_complete(tmp_path: Path) -> None:
    output, attestation = make_output(tmp_path)
    result = validate(output, attestation)
    assert result["valid"] is True
    assert result["status"] == "PASS_R3_TECHNICAL_WITH_OPERATOR_ATTESTATION"
    assert result["observed_result"] == {
        "successes": 0,
        "trials": 150,
        "success_rate": 0.0,
        "score_threshold": None,
        "retained_regardless_of_score": True,
    }


def test_missing_machine_host_gate_fails_closed_without_hiding_result(
    tmp_path: Path,
) -> None:
    output, attestation = make_output(tmp_path, host_gate=False)
    result = validate(output, attestation)
    assert result["valid"] is False
    assert result["status"] == "FAIL_RETAIN_OBSERVED_RESULT"
    assert result["observed_result"]["trials"] == 150
    assert "missing machine-verifiable host launch receipt" in result["errors"]
