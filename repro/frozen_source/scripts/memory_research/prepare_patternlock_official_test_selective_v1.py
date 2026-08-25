#!/usr/bin/env python3
"""Capture official-test PatternLock sources without observing specialist outcomes."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
sys.path[:0] = [
    str(POLICY_REPO / "examples/robomme"),
    str(ROOT / "scripts/memory_research"),
    str(ROOT / "rosclaw/src"),
]

import patternlock_official_test_selective_v1_contract as contract  # noqa: E402
import prepare_structured_trajectory_closed_loop_patternlock_screen_v9 as v9prep  # noqa: E402
import prepare_structured_trajectory_patternlock_blind_replication_v11 as v11prep  # noqa: E402
from env_runner import EnvRunner  # noqa: E402

from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.intervention.query_conditioned_event_capsule_v1 import (  # noqa: E402
    array_sha256,
    write_query_conditioned_event_capsule,
)

DEFAULT_SOURCE_ROOT = contract.DEFAULT_RUN_ROOT.parent / f"{contract.PROTOCOL_ID}_source"


def prepare(
    config_path: Path,
    freeze_path: Path,
    source_root: Path,
) -> dict[str, Any]:
    config, freeze = contract.verify_frozen_boundary(config_path, freeze_path)
    if source_root.exists():
        raise FileExistsError(source_root)
    source_root.mkdir(parents=True)
    metadata = contract.read_json(contract.TEST_METADATA_PATH)
    if metadata.get("env_id") != "PatternLock" or metadata.get("record_count") != 50:
        raise ValueError("official PatternLock test metadata shape differs")
    records = metadata.get("records")
    if not isinstance(records, list) or len(records) != 50:
        raise ValueError("official PatternLock test records differ")

    source_rows: list[dict[str, Any]] = []
    condition_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    started = datetime.now().astimezone()
    for record in records:
        episode = int(record["episode"])
        if episode != len(source_rows):
            raise ValueError("official PatternLock episodes are not ordered 0..49")
        episode_dir = source_root / f"episode_{episode:03d}"
        episode_dir.mkdir()
        runner = EnvRunner(
            "PatternLock",
            str(episode_dir / "unused_videos"),
            max_steps=int(config["execution"]["maximum_steps_per_branch"]),
            dataset="test",
        )
        try:
            runner.make_env(episode)
            initial = runner.get_init_obs()
            images = np.ascontiguousarray(np.asarray(initial["images"], dtype=np.uint8))
            wrist = np.ascontiguousarray(np.asarray(initial["wrist_images"], dtype=np.uint8))
            states = np.ascontiguousarray(np.asarray(initial["states"], dtype=np.float32))
            arrays = {
                "history_front_rgb": np.ascontiguousarray(images[:-1]),
                "current_front_rgb": np.ascontiguousarray(images[-1]),
                "current_wrist_rgb": np.ascontiguousarray(wrist[-1]),
                "current_robot_state": np.ascontiguousarray(states[-1]),
            }
            arrays_path = episode_dir / "source.npz"
            v11prep.atomic_npz(arrays_path, arrays)
            manifest = {
                "schema_version": "rosclaw.patternlock_official_test_source.v1",
                "protocol_id": contract.PROTOCOL_ID,
                "task_id": "PatternLock",
                "episode": episode,
                "seed": int(record["seed"]),
                "difficulty": str(record["difficulty"]),
                "source_split": "test",
                "task_instruction": str(initial["task_goal"]),
                "array_inventory": {
                    name: {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "sha256": array_sha256(value),
                    }
                    for name, value in arrays.items()
                },
                "source_resets_consumed": 1,
                "policy_models_loaded": 0,
                "policy_actions_observed": 0,
                "policy_outcomes_observed": 0,
                "oracle_or_hidden_state_access": 0,
                "official_test_record": True,
            }
            manifest_path = episode_dir / "source.json"
            contract.atomic_json(manifest_path, manifest)
            event = write_query_conditioned_event_capsule(
                arrays["history_front_rgb"],
                task_instruction=manifest["task_instruction"],
                capsule_id=v11prep.capsule_id(contract.file_sha256(arrays_path)),
                source_sha256=contract.file_sha256(arrays_path),
                provenance={
                    "audit_only_task_id": "PatternLock",
                    "audit_only_episode": episode,
                    "manifest_sha256": contract.file_sha256(manifest_path),
                },
            )
            events = v11prep.reordinal([dict(value) for value in event.events])
            memory = v9prep.compile_events(events, config)
            source_rows.append(
                {
                    "task_id": "PatternLock",
                    "episode": episode,
                    "seed": int(record["seed"]),
                    "difficulty": str(record["difficulty"]),
                    "history_frame_count": len(arrays["history_front_rgb"]),
                    "manifest": manifest,
                    "manifest_path": str(manifest_path),
                    "manifest_sha256": contract.file_sha256(manifest_path),
                    "arrays_path": str(arrays_path),
                    "arrays_sha256": contract.file_sha256(arrays_path),
                    "event_capsule_receipt": dict(event.receipt),
                    "event_records": events,
                }
            )
            condition_rows.append(
                {
                    "task_id": "PatternLock",
                    "episode": episode,
                    "conditions": {
                        contract.CONDITION: {
                            "source_episode": episode,
                            "event_count": len(events),
                            "events_sha256": digest_nested(events),
                            "nodes_yx": [list(node) for node in memory.nodes_yx],
                            "directions": list(memory.directions),
                            "subgoals": list(memory.subgoals),
                            "compiler_receipt": dict(memory.receipt),
                        }
                    },
                }
            )
        except BaseException as caught:
            errors.append(f"episode {episode}: {type(caught).__name__}: {caught}")
            raise
        finally:
            runner.close_env()

    if len(source_rows) != 50 or len(condition_rows) != 50:
        errors.append("exact 50-episode source/preflight count differs")
    if any(
        row["conditions"][contract.CONDITION]["compiler_receipt"].get(
            "forbidden_input_access_count"
        )
        != 0
        for row in condition_rows
    ):
        errors.append("compiler forbidden input access differs")
    valid = not errors
    finished = datetime.now().astimezone()
    return {
        "schema_version": "rosclaw.patternlock_official_test_selective_preflight.v1",
        "protocol_id": contract.PROTOCOL_ID,
        "generated_at": finished.isoformat(),
        "status": (
            "PASS_PATTERNLOCK_OFFICIAL_TEST_SOURCE_PREFLIGHT"
            if valid
            else "FAIL_PATTERNLOCK_OFFICIAL_TEST_SOURCE_PREFLIGHT"
        ),
        "valid": valid,
        "errors": errors,
        "protocol_path": str(config_path),
        "protocol_sha256": contract.file_sha256(config_path),
        "freeze_path": str(freeze_path),
        "freeze_sha256": contract.file_sha256(freeze_path),
        "registry_path": str(contract.REGISTRY_PATH),
        "registry_sha256": contract.file_sha256(contract.REGISTRY_PATH),
        "metadata_path": str(contract.TEST_METADATA_PATH),
        "metadata_sha256": contract.file_sha256(contract.TEST_METADATA_PATH),
        "source_rows": source_rows,
        "condition_rows": condition_rows,
        "scope_receipt": {
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "official_test_source_resets_after_freeze": len(source_rows),
            "official_test_source_histories_captured": len(source_rows),
            "event_capsules_written": len(source_rows),
            "structured_memories_compiled": len(condition_rows),
            "policy_models_loaded": 0,
            "policy_actions_observed": 0,
            "exact_specialist_test_policy_outcomes_observed": 0,
            "oracle_or_hidden_state_access": 0,
        },
        "policy_execution_authorized": valid,
        "claim_boundary": config["claim_boundary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_PREFLIGHT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("official-test preflight already exists")
    value = prepare(args.config.resolve(), args.freeze.resolve(), args.source_root.resolve())
    contract.atomic_json(output, value)
    contract.atomic_json(
        output.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.preflight_seal.v1",
            "protocol_id": contract.PROTOCOL_ID,
            "preflight_path": str(output),
            "preflight_sha256": contract.file_sha256(output),
            "valid": value["valid"],
            "policy_execution_authorized": value["policy_execution_authorized"],
            "exact_specialist_test_policy_outcomes_observed": 0,
        },
    )
    print(
        json.dumps(
            {
                "status": value["status"],
                "errors": value["errors"],
                "source_count": len(value["source_rows"]),
            },
            indent=2,
        )
    )
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
