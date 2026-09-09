#!/usr/bin/env python3
"""Capture source-only histories for the frozen VideoUnmask authority cohort."""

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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
sys.path[:0] = [
    str(POLICY_REPO / "examples/robomme"),
    str(WORKSPACE_ROOT / "rosclaw/src"),
]

import env_runner as official_env_runner  # noqa: E402
from env_runner import EnvRunner  # noqa: E402
from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.content.robomme_blind_source_runtime_bound_v1 import (  # noqa: E402
    blind_source_capture_context_bound,
)

PROTOCOL_ID = "videounmask_auto8_authority_source_v1"
SOURCE_SPLIT = "blind_v8_auto8_authority"
DEFAULT_CONTRACT = (
    REPO_ROOT / "configs/robomme/videounmask_auto8_authority_source_v1.json"
)
DEFAULT_FREEZE = DEFAULT_CONTRACT.with_suffix(".FROZEN.json")
DEFAULT_RUN_ROOT = (
    REPO_ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/source"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/SOURCE_RESULT.json"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def resolve_binding(path: str) -> Path:
    source = Path(path)
    return source if source.is_absolute() else REPO_ROOT / source


def verify(
    contract_path: Path, freeze_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    contract = json.loads(contract_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if not (
        contract.get("protocol_id") == PROTOCOL_ID
        and contract.get("source_split") == SOURCE_SPLIT
        and contract.get("episode_count") == 30
        and contract.get("authorization", {}).get("source_resets_exact") == 30
        and contract.get("authorization", {}).get("policy_model_loads") == 0
        and contract.get("authorization", {}).get("policy_actions") == 0
        and contract.get("authorization", {}).get("branch_outcomes") == 0
        and contract.get("authorization", {}).get("retry_or_replacement") is False
        and freeze.get("status") == "FROZEN_BEFORE_SOURCE_PIXELS"
        and freeze.get("contract_sha256") == file_sha256(contract_path)
        and freeze.get("source_resets_before_freeze") == 0
        and freeze.get("source_pixels_before_freeze") == 0
        and freeze.get("qualification_outcomes_before_freeze") == 0
    ):
        raise ValueError("source contract/freeze boundary differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve_binding(str(binding["path"]))
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"frozen source binding differs: {name}/{path}")
    cohort_path = resolve_binding(str(contract["cohort_receipt_path"]))
    metadata_path = resolve_binding(str(contract["metadata_path"]))
    cohort = json.loads(cohort_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if not (
        cohort.get("valid") is True
        and cohort.get("selected_forbidden_overlap_count") == 0
        and cohort.get("episode_count") == 30
        and cohort.get("metadata_sha256") == file_sha256(metadata_path)
        and metadata.get("source_split") == SOURCE_SPLIT
        and [row.get("episode") for row in metadata.get("records", [])]
        == list(range(30))
    ):
        raise ValueError("metadata-only authority cohort differs")
    return contract, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    contract_path = args.contract.resolve()
    freeze_path = args.freeze.resolve()
    run_root = args.run_root.resolve()
    output_path = args.output.resolve()
    if run_root.exists() or output_path.exists():
        raise FileExistsError("source capture output already exists")
    contract, metadata = verify(contract_path, freeze_path)
    metadata_path = resolve_binding(str(contract["metadata_path"]))
    run_root.mkdir(parents=True)
    receipts: list[dict[str, Any]] = []
    reset_count = 0
    with blind_source_capture_context_bound(
        metadata_path.parent,
        logical_source_split=SOURCE_SPLIT,
        expected_metadata_sha256=file_sha256(metadata_path),
    ) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver as resolver

        original_cached_builder = official_env_runner.BenchmarkEnvBuilder
        official_env_runner.BenchmarkEnvBuilder = resolver.BenchmarkEnvBuilder
        try:
            for row in metadata["records"]:
                episode = int(row["episode"])
                episode_dir = run_root / f"episode-{episode:02d}"
                episode_dir.mkdir()
                runner = EnvRunner(
                    "VideoUnmask",
                    str(episode_dir / "unused-videos"),
                    max_steps=700,
                    dataset=SOURCE_SPLIT,
                )
                try:
                    runner.make_env(episode)
                    initial = runner.get_init_obs()
                    reset_count += 1
                    images = np.ascontiguousarray(
                        np.asarray(initial["images"], dtype=np.uint8)
                    )
                    wrists = np.ascontiguousarray(
                        np.asarray(initial["wrist_images"], dtype=np.uint8)
                    )
                    states = np.ascontiguousarray(
                        np.asarray(initial["states"], dtype=np.float32)
                    )
                    if not (len(images) == len(wrists) == len(states) == 67):
                        raise ValueError(
                            f"episode {episode} initial history length differs"
                        )
                    arrays = {
                        "history_front_rgb": images[:-1],
                        "current_front_rgb": images[-1],
                        "current_wrist_rgb": wrists[-1],
                        "current_robot_state": states[-1],
                    }
                    arrays_path = episode_dir / "source.npz"
                    atomic_npz(arrays_path, arrays)
                    manifest = {
                        "schema_version": "rosclaw_memory.videounmask_authority_source.v1",
                        "protocol_id": PROTOCOL_ID,
                        "episode": episode,
                        "seed_commitment": hashlib.sha256(
                            str(row["seed"]).encode()
                        ).hexdigest(),
                        "difficulty": row["difficulty"],
                        "source_split": SOURCE_SPLIT,
                        "task_instruction": str(initial["task_goal"]),
                        "array_artifact": "source.npz",
                        "array_artifact_sha256": file_sha256(arrays_path),
                        "array_inventory": {
                            name: {
                                "shape": list(value.shape),
                                "dtype": str(value.dtype),
                                "sha256": digest_nested(value),
                            }
                            for name, value in arrays.items()
                        },
                        "source_resets_consumed": 1,
                        "policy_models_loaded": 0,
                        "policy_actions_observed": 0,
                        "branch_outcomes_observed": 0,
                        "oracle_or_hidden_state_consumed": 0,
                    }
                    manifest_path = episode_dir / "source.json"
                    atomic_json(manifest_path, manifest)
                    receipts.append(
                        {
                            "episode": episode,
                            "manifest": str(manifest_path.relative_to(run_root)),
                            "manifest_sha256": file_sha256(manifest_path),
                            "arrays": str(arrays_path.relative_to(run_root)),
                            "arrays_sha256": file_sha256(arrays_path),
                        }
                    )
                finally:
                    runner.close_env()
        finally:
            official_env_runner.BenchmarkEnvBuilder = original_cached_builder
    if reset_count != 30 or len(receipts) != 30:
        raise ValueError(f"exact source reset count differs: {reset_count}")
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_source_result.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_SOURCE_ONLY_CAPTURE",
        "valid": True,
        "contract_sha256": file_sha256(contract_path),
        "freeze_sha256": file_sha256(freeze_path),
        "metadata_sha256": file_sha256(metadata_path),
        "runtime_receipt": runtime_receipt,
        "source_reset_count": reset_count,
        "policy_model_load_count": 0,
        "policy_action_count": 0,
        "branch_outcome_count": 0,
        "oracle_or_hidden_state_access_count": 0,
        "receipts": receipts,
    }
    atomic_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
