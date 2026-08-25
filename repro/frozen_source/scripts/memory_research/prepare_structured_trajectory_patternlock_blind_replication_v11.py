#!/usr/bin/env python3
"""Capture source-only observations and compile the frozen PatternLock V11 memories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
sys.path[:0] = [str(POLICY_REPO / "examples/robomme"), str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import env_runner as official_env_runner  # noqa: E402
import prepare_structured_trajectory_closed_loop_patternlock_screen_v9 as v9prep  # noqa: E402
from env_runner import EnvRunner  # noqa: E402
from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.content import patternlock_blind_replication_cohort_v11 as cohort  # noqa: E402
from rosclaw.memory_research.content.patternlock_blind_runtime_bound_v11 import patternlock_blind_context  # noqa: E402
from rosclaw.memory_research.intervention.query_conditioned_event_capsule_v1 import array_sha256, write_query_conditioned_event_capsule  # noqa: E402


PROTOCOL_ID = "structured_trajectory_patternlock_blind_replication_v11"
DEFAULT_CONFIG = ROOT / f"configs/robomme/{PROTOCOL_ID}.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_SOURCE_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}_source"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_BLIND_REPLICATION_V11_PREFLIGHT.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def reordinal(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(event, event_ordinal=index) for index, event in enumerate(events)]


def capsule_id(arrays_sha256: str) -> str:
    return hashlib.sha256(f"patternlock-v11|{arrays_sha256}".encode()).hexdigest()[:20]


def verify(config_path: Path, freeze_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    metadata_path = resolve(config["metadata_binding"]["path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not (
        config.get("protocol_id") == PROTOCOL_ID
        and tuple(config.get("conditions", [])) == cohort.CONDITIONS
        and len(config.get("schedule", [])) == 72
        and freeze.get("status") == "FROZEN_BEFORE_SELECTED_SOURCE_PIXELS_OR_POLICY_OUTCOMES"
        and freeze.get("protocol_sha256") == sha256(config_path)
        and freeze.get("selected_source_resets_before_freeze") == 0
        and freeze.get("selected_source_pixels_before_freeze") == 0
        and freeze.get("exact_v11_policy_outcomes_before_freeze") == 0
        and freeze.get("post_v10_algorithm_or_threshold_changes") == 0
        and sha256(metadata_path) == config["metadata_binding"]["sha256"]
        and len(metadata.get("records", [])) == 24
    ):
        raise ValueError("PatternLock V11 source boundary differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve(binding["path"])
        if not path.is_file() or sha256(path) != binding["sha256"]:
            raise ValueError(f"PatternLock V11 binding differs: {name}/{path}")
    return config, freeze, metadata


def prepare(config_path: Path, freeze_path: Path, source_root: Path) -> dict[str, Any]:
    if source_root.exists():
        raise FileExistsError(source_root)
    config, freeze, metadata = verify(config_path, freeze_path)
    metadata_path = resolve(config["metadata_binding"]["path"])
    source_root.mkdir(parents=True)
    source_rows: list[dict[str, Any]] = []
    event_rows: dict[int, list[dict[str, Any]]] = {}
    source_resets = 0
    with patternlock_blind_context(metadata_path.parent, expected_metadata_sha256=config["metadata_binding"]["sha256"]) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver as resolver

        original = official_env_runner.BenchmarkEnvBuilder
        official_env_runner.BenchmarkEnvBuilder = resolver.BenchmarkEnvBuilder
        try:
            for row in metadata["records"]:
                episode = int(row["episode"])
                episode_dir = source_root / f"episode_{episode:03d}"
                episode_dir.mkdir()
                runner = EnvRunner("PatternLock", str(episode_dir / "unused_videos"), max_steps=700, dataset=cohort.SOURCE_SPLIT)
                try:
                    runner.make_env(episode)
                    initial = runner.get_init_obs()
                    source_resets += 1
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
                    atomic_npz(arrays_path, arrays)
                    manifest = {
                        "schema_version": "rosclaw.patternlock_blind_replication_source_manifest.v11",
                        "protocol_id": PROTOCOL_ID,
                        "task_id": "PatternLock",
                        "episode": episode,
                        "seed": int(row["seed"]),
                        "difficulty": row["difficulty"],
                        "source_split": cohort.SOURCE_SPLIT,
                        "task_instruction": str(initial["task_goal"]),
                        "array_inventory": {name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": array_sha256(value)} for name, value in arrays.items()},
                        "source_resets_consumed": 1,
                        "policy_models_loaded": 0,
                        "policy_actions_observed": 0,
                        "policy_outcomes_observed": 0,
                        "oracle_or_hidden_state_access": 0,
                        "official_test_records_consumed": 0,
                    }
                    manifest_path = episode_dir / "source.json"
                    atomic_json(manifest_path, manifest)
                    event = write_query_conditioned_event_capsule(
                        arrays["history_front_rgb"],
                        task_instruction=manifest["task_instruction"],
                        capsule_id=capsule_id(sha256(arrays_path)),
                        source_sha256=sha256(arrays_path),
                        provenance={"audit_only_task_id": "PatternLock", "audit_only_episode": episode, "manifest_sha256": sha256(manifest_path)},
                    )
                    events = [dict(value) for value in event.events]
                    event_rows[episode] = events
                    source_rows.append({
                        "task_id": "PatternLock", "episode": episode, "seed": int(row["seed"]), "difficulty": row["difficulty"],
                        "history_frame_count": len(arrays["history_front_rgb"]), "manifest": manifest,
                        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
                        "arrays_path": str(arrays_path), "arrays_sha256": sha256(arrays_path),
                        "event_capsule_receipt": dict(event.receipt), "event_records": events,
                    })
                finally:
                    runner.close_env()
        finally:
            official_env_runner.BenchmarkEnvBuilder = original
    condition_rows: list[dict[str, Any]] = []
    collisions: list[dict[str, Any]] = []
    for episode in range(24):
        wrong = cohort.wrong_episode(episode)
        inputs = {
            cohort.CONDITIONS[0]: reordinal(event_rows[episode]),
            cohort.CONDITIONS[1]: reordinal(list(reversed(event_rows[episode]))),
            cohort.CONDITIONS[2]: reordinal(event_rows[wrong]),
        }
        details: dict[str, Any] = {}
        for condition, events in inputs.items():
            memory = v9prep.compile_events(events, config)
            details[condition] = {
                "source_episode": wrong if condition == cohort.CONDITIONS[2] else episode,
                "event_count": len(events), "events_sha256": digest_nested(events),
                "nodes_yx": [list(node) for node in memory.nodes_yx], "directions": list(memory.directions),
                "subgoals": list(memory.subgoals), "compiler_receipt": dict(memory.receipt),
            }
        unique_event_payloads = len({value["events_sha256"] for value in details.values()})
        unique_subgoals = len({tuple(value["subgoals"]) for value in details.values()})
        if unique_event_payloads < 3 or unique_subgoals < 3:
            collisions.append({"episode": episode, "unique_event_payload_count": unique_event_payloads, "unique_compiled_subgoal_count": unique_subgoals})
        condition_rows.append({"task_id": "PatternLock", "episode": episode, "conditions": details})
    errors: list[str] = []
    if source_resets != 24 or len(source_rows) != 24 or len(condition_rows) != 24:
        errors.append("exact 24-episode source/preflight count differs")
    if any(value["compiler_receipt"].get("forbidden_input_access_count") != 0 for row in condition_rows for value in row["conditions"].values()):
        errors.append("compiler forbidden access differs")
    valid = not errors
    return {
        "schema_version": "rosclaw.structured_trajectory_patternlock_blind_replication_preflight.v11",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_PATTERNLOCK_V11_SOURCE_AND_COMPILER_PREFLIGHT" if valid else "FAIL_PATTERNLOCK_V11_SOURCE_AND_COMPILER_PREFLIGHT",
        "valid": valid, "errors": errors,
        "protocol_path": str(config_path), "protocol_sha256": sha256(config_path),
        "freeze_path": str(freeze_path), "freeze_sha256": sha256(freeze_path),
        "runtime_receipt": runtime_receipt, "source_rows": source_rows, "condition_rows": condition_rows,
        "source_or_compiler_collisions_retained_in_itt": collisions,
        "scope_receipt": {
            "selected_source_resets_after_freeze": source_resets,
            "selected_source_histories_captured": len(source_rows),
            "event_capsules_written": len(event_rows),
            "structured_memories_compiled": len(condition_rows) * 3,
            "policy_models_loaded": 0, "policy_actions_observed": 0, "exact_v11_policy_outcomes_observed": 0,
            "oracle_or_hidden_state_access": 0, "official_test_records_consumed": 0
        },
        "policy_execution_authorized": valid,
        "official_test_authorized": False,
        "claim_boundary": config["claim_boundary"]
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".SEAL.json").exists():
        raise FileExistsError("PatternLock V11 preflight already exists")
    value = prepare(args.config.resolve(), args.freeze.resolve(), args.source_root.resolve())
    atomic_json(args.output, value)
    atomic_json(args.output.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.preflight_seal.v1", "protocol_id": PROTOCOL_ID,
        "preflight_path": str(args.output.resolve()), "preflight_sha256": sha256(args.output),
        "valid": value["valid"], "policy_execution_authorized": value["policy_execution_authorized"],
        "exact_v11_policy_outcomes_observed": 0, "official_test_authorized": False
    })
    print(json.dumps({"status": value["status"], "errors": value["errors"], "collision_count": len(value["source_or_compiler_collisions_retained_in_itt"])}, indent=2))
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
