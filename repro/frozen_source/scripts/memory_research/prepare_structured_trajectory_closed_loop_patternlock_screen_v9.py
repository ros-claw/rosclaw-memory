#!/usr/bin/env python3
"""Preflight the frozen V9 PatternLock structured closed-loop screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "rosclaw/src")]

from rosclaw.memory.policy.branch_replay import digest_nested  # noqa: E402
from rosclaw.memory_research.intervention.query_conditioned_event_capsule_v1 import (  # noqa: E402
    write_query_conditioned_event_capsule,
)
from rosclaw.memory_research.intervention.structured_trajectory_memory_v1 import (  # noqa: E402
    StructuredTrajectoryMemory,
    compile_structured_trajectory_memory,
)


PROTOCOL_ID = "structured_trajectory_closed_loop_patternlock_screen_v9"
CONDITIONS = (
    "compiled_correct_public_rgb_closed_loop",
    "compiled_reversed_public_rgb_closed_loop",
    "forced_wrong_session_compiled_closed_loop",
)
DEFAULT_CONFIG = ROOT / f"configs/robomme/{PROTOCOL_ID}.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_CLOSED_LOOP_PATTERNLOCK_SCREEN_V9_PREFLIGHT.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def write_exclusive(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def reordinal(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(event, event_ordinal=index) for index, event in enumerate(events)]


def compile_events(events: Sequence[Mapping[str, Any]], config: dict[str, Any]) -> StructuredTrajectoryMemory:
    compiler = config["compiler"]
    return compile_structured_trajectory_memory(
        events,
        image_y_world_xy=compiler["image_y_world_xy"],
        image_x_world_xy=compiler["image_x_world_xy"],
        minimum_image_displacement=float(compiler["minimum_image_displacement_pixels"]),
        calibration_provenance={
            "public_camera_source": config["evidence_bindings"]["public_camera_source"],
            "development_calibration_boundary": "disclosed_PatternLock_episodes_0_3",
        },
    )


def preflight(config_path: Path, freeze_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    v8_path = resolve(config["evidence_bindings"]["v8_preflight"]["path"])
    v8 = json.loads(v8_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    schedule = [(row["task_id"], int(row["episode"]), row["condition"]) for row in config["schedule"]]
    expected = {("PatternLock", episode, condition) for episode in range(4) for condition in CONDITIONS}
    if not (
        config.get("protocol_id") == PROTOCOL_ID
        and tuple(config.get("conditions", [])) == CONDITIONS
        and len(schedule) == 12
        and len(set(schedule)) == 12
        and set(schedule) == expected
        and freeze.get("protocol_sha256") == sha256(config_path)
        and freeze.get("exact_v9_closed_loop_policy_outcomes_before_freeze") == 0
        and v8.get("valid") is True
        and len(v8.get("source_rows", [])) == 4
    ):
        errors.append("protocol/freeze/V8 source boundary differs")
    for name, binding in freeze.get("bindings", {}).items():
        path = resolve(binding["path"])
        if not path.is_file() or sha256(path) != binding["sha256"]:
            errors.append(f"frozen binding differs: {name}/{path}")

    source_rows = {int(row["episode"]): row for row in v8["source_rows"]}
    event_rows: dict[int, list[dict[str, Any]]] = {}
    replay_receipts: dict[int, dict[str, Any]] = {}
    for episode, source in source_rows.items():
        manifest_path, arrays_path = Path(source["manifest_path"]), Path(source["arrays_path"])
        if sha256(manifest_path) != source["manifest_sha256"] or sha256(arrays_path) != source["arrays_sha256"]:
            errors.append(f"source artifact differs: PatternLock/{episode}")
            continue
        with np.load(arrays_path, allow_pickle=False) as archive:
            history = np.ascontiguousarray(archive["history_front_rgb"])
        replay = write_query_conditioned_event_capsule(
            history,
            task_instruction=source["manifest"]["task_instruction"],
            capsule_id=source["event_capsule_receipt"]["capsule_id"],
            source_sha256=source["arrays_sha256"],
            provenance={
                "audit_only_task_id": "PatternLock",
                "audit_only_episode": episode,
                "manifest_sha256": source["manifest_sha256"],
            },
        )
        if dict(replay.receipt) != source["event_capsule_receipt"] or list(replay.events) != source["event_records"]:
            errors.append(f"event replay differs: PatternLock/{episode}")
        event_rows[episode] = [dict(row) for row in replay.events]
        replay_receipts[episode] = dict(replay.receipt)

    condition_rows: list[dict[str, Any]] = []
    for episode in range(4):
        wrong_episode = (episode + 1) % 4
        inputs = {
            "compiled_correct_public_rgb_closed_loop": reordinal(event_rows[episode]),
            "compiled_reversed_public_rgb_closed_loop": reordinal(list(reversed(event_rows[episode]))),
            "forced_wrong_session_compiled_closed_loop": reordinal(event_rows[wrong_episode]),
        }
        details: dict[str, Any] = {}
        for condition, events in inputs.items():
            memory = compile_events(events, config)
            details[condition] = {
                "source_episode": wrong_episode if condition.startswith("forced_wrong") else episode,
                "event_count": len(events),
                "events_sha256": digest_nested(events),
                "nodes_yx": [list(node) for node in memory.nodes_yx],
                "directions": list(memory.directions),
                "subgoals": list(memory.subgoals),
                "compiler_receipt": dict(memory.receipt),
            }
        if len({tuple(detail["subgoals"]) for detail in details.values()}) != 3:
            errors.append(f"condition subgoals are not distinct: PatternLock/{episode}")
        condition_rows.append({"task_id": "PatternLock", "episode": episode, "conditions": details})

    clean = all(
        detail["compiler_receipt"]["forbidden_input_access_count"] == 0
        for row in condition_rows
        for detail in row["conditions"].values()
    )
    if not clean:
        errors.append("one or more compiler receipts contain forbidden access")
    valid = not errors and len(condition_rows) == 4
    return {
        "schema_version": "rosclaw.structured_trajectory_closed_loop_patternlock_screen_preflight.v9",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": "PASS_STRUCTURED_TRAJECTORY_CLOSED_LOOP_V9_PREFLIGHT" if valid else "FAIL_STRUCTURED_TRAJECTORY_CLOSED_LOOP_V9_PREFLIGHT",
        "valid": valid,
        "errors": errors,
        "protocol_path": str(config_path),
        "protocol_sha256": sha256(config_path),
        "freeze_path": str(freeze_path),
        "freeze_sha256": sha256(freeze_path),
        "v8_preflight_path": str(v8_path),
        "v8_preflight_sha256": sha256(v8_path),
        "source_rows": [source_rows[episode] for episode in range(4)],
        "event_replay_receipts": replay_receipts,
        "condition_rows": condition_rows,
        "scope_receipt": {
            "source_arrays_read": 4,
            "event_capsules_replayed": 4,
            "structured_memories_compiled": 12,
            "policy_models_loaded": 0,
            "policy_actions_observed": 0,
            "exact_v9_policy_outcomes_observed": 0,
            "oracle_or_hidden_state_access": 0,
            "future_episodes_4_11_consumed": 0,
            "test_split_records_consumed": 0
        },
        "policy_execution_authorized": valid,
        "claim_boundary": config["claim_boundary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    seal = output.with_suffix(".SEAL.json")
    if output.exists() or seal.exists():
        raise FileExistsError("V9 structured preflight already exists")
    value = preflight(args.config.resolve(), args.freeze.resolve())
    write_exclusive(output, value)
    write_exclusive(
        seal,
        {
            "schema_version": "rosclaw.preflight_seal.v1",
            "protocol_id": PROTOCOL_ID,
            "generated_at": datetime.now().astimezone().isoformat(),
            "preflight_path": str(output),
            "preflight_sha256": sha256(output),
            "valid": value["valid"],
            "policy_execution_authorized": value["policy_execution_authorized"],
            "future_episodes_4_11_authorized": False,
            "official_test_authorized": False,
        },
    )
    print(json.dumps({"status": value["status"], "errors": value["errors"]}, indent=2))
    return 0 if value["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
