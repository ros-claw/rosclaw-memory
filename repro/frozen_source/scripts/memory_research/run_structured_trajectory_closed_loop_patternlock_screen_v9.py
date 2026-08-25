#!/usr/bin/env python3
"""Run the frozen V9 public-RGB structured trajectory closed-loop screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import run_visual_history_capsule_auto_retrieval_v2 as base  # noqa: E402
import prepare_structured_trajectory_closed_loop_patternlock_screen_v9 as prep  # noqa: E402
from rosclaw.memory_research.content.robomme_multitask_source_runtime_bound_v1 import (  # noqa: E402
    multitask_source_capture_context_bound_v1,
)
from rosclaw.memory_research.intervention.query_conditioned_event_capsule_v1 import (  # noqa: E402
    array_sha256,
    write_query_conditioned_event_capsule,
)
from rosclaw.memory_research.intervention.structured_trajectory_memory_v1 import (  # noqa: E402
    PublicRGBTrajectoryFollower,
    StructuredTrajectoryMemory,
)


PROTOCOL_ID = prep.PROTOCOL_ID
CONDITIONS = prep.CONDITIONS
DEFAULT_CONFIG = prep.DEFAULT_CONFIG
DEFAULT_FREEZE = prep.DEFAULT_FREEZE
DEFAULT_PREFLIGHT = prep.DEFAULT_OUTPUT
DEFAULT_RUN_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_CLOSED_LOOP_PATTERNLOCK_SCREEN_V9.json"


def resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return str(row["task_id"]), int(row["episode"]), str(row["condition"])


def one_sided_exact(rescues: int, harms: int) -> float:
    discordant = rescues + harms
    if discordant == 0:
        return 1.0
    return sum(math.comb(discordant, value) for value in range(rescues, discordant + 1)) / (2**discordant)


def verify(config_path: Path, freeze_path: Path, preflight_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    schedule = [key(row) for row in config["schedule"]]
    expected = {("PatternLock", episode, condition) for episode in range(4) for condition in CONDITIONS}
    if not (
        config.get("protocol_id") == PROTOCOL_ID
        and tuple(config.get("conditions", [])) == CONDITIONS
        and len(schedule) == 12
        and len(set(schedule)) == 12
        and set(schedule) == expected
        and freeze.get("protocol_sha256") == base.pilot.file_sha256(config_path)
        and freeze.get("exact_v9_closed_loop_policy_outcomes_before_freeze") == 0
        and preflight.get("valid") is True
        and preflight.get("policy_execution_authorized") is True
        and preflight.get("protocol_sha256") == base.pilot.file_sha256(config_path)
        and preflight.get("freeze_sha256") == base.pilot.file_sha256(freeze_path)
        and preflight.get("scope_receipt", {}).get("exact_v9_policy_outcomes_observed") == 0
    ):
        raise ValueError("V9 frozen boundary differs")
    for name, binding in freeze["bindings"].items():
        path = resolve(binding["path"])
        if not path.is_file() or base.pilot.file_sha256(path) != binding["sha256"]:
            raise ValueError(f"V9 binding differs: {name}/{path}")
    return config, freeze, preflight


class StructuredTrajectoryPredictor:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        condition: str,
        episode: int,
        source_row: dict[str, Any],
        source_rows: dict[int, dict[str, Any]],
        expected: dict[str, Any],
    ) -> None:
        self.config = config
        self.condition = condition
        self.episode = episode
        self.source_row = source_row
        self.source_rows = source_rows
        self.expected = expected
        self.follower: PublicRGBTrajectoryFollower | None = None
        self.video_buffer: list[np.ndarray] = []
        self.receipt: dict[str, Any] | None = None

    def _condition_events(self, live_events: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], str, int]:
        if self.condition == "compiled_correct_public_rgb_closed_loop":
            events = prep.reordinal(live_events)
            source = "active_session_ordered_public_rgb_events"
            source_episode = self.episode
        elif self.condition == "compiled_reversed_public_rgb_closed_loop":
            events = prep.reordinal(list(reversed(live_events)))
            source = "active_session_reversed_public_rgb_events_control"
            source_episode = self.episode
        elif self.condition == "forced_wrong_session_compiled_closed_loop":
            source_episode = (self.episode + 1) % 4
            events = prep.reordinal(self.source_rows[source_episode]["event_records"])
            source = "preregistered_wrong_session_public_rgb_events_control"
        else:
            raise ValueError(f"unsupported V9 condition: {self.condition}")
        return events, source, source_episode

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        live_history = np.ascontiguousarray(np.asarray(epstate.image_buffer[:-1], dtype=np.uint8))
        live_current = np.ascontiguousarray(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))
        manifest = self.source_row["manifest"]
        if not (
            array_sha256(live_history) == manifest["array_inventory"]["history_front_rgb"]["sha256"]
            and array_sha256(live_current) == manifest["array_inventory"]["current_front_rgb"]["sha256"]
            and hashlib.sha256(str(env_runner.task_goal).encode()).hexdigest()
            == hashlib.sha256(manifest["task_instruction"].encode()).hexdigest()
        ):
            raise ValueError("live V9 active-session public source differs")
        live_event = write_query_conditioned_event_capsule(
            live_history,
            task_instruction=str(env_runner.task_goal),
            capsule_id=self.source_row["event_capsule_receipt"]["capsule_id"],
            source_sha256=self.source_row["arrays_sha256"],
            provenance={
                "audit_only_task_id": "PatternLock",
                "audit_only_episode": self.episode,
                "manifest_sha256": self.source_row["manifest_sha256"],
            },
        )
        if dict(live_event.receipt) != self.source_row["event_capsule_receipt"]:
            raise ValueError("live V9 event writer replay differs")
        events, source, source_episode = self._condition_events(live_event.events)
        memory: StructuredTrajectoryMemory = prep.compile_events(events, self.config)
        if not (
            list(memory.subgoals) == self.expected["subgoals"]
            and list(memory.nodes_yx) == [tuple(node) for node in self.expected["nodes_yx"]]
            and dict(memory.receipt) == self.expected["compiler_receipt"]
        ):
            raise ValueError("live V9 structured trajectory differs from preflight")
        compiler = self.config["compiler"]
        self.follower = PublicRGBTrajectoryFollower(
            memory,
            highlight_match_radius=float(compiler["red_highlight_match_radius_pixels"]),
            minimum_highlight_pixels=int(compiler["minimum_red_highlight_pixels"]),
        )
        self.receipt = {
            "condition": self.condition,
            "source": source,
            "source_episode_for_audit_only": source_episode,
            "event_count": len(events),
            "compiled_subgoals": list(memory.subgoals),
            "compiler_receipt": dict(memory.receipt),
            "public_task_instruction_used_by_event_writer": True,
            "current_public_rgb_used_by_progress_tracker": True,
            "benchmark_task_identifier_used_by_compiler": False,
            "episode_identifier_used_by_compiler": False,
            "harness_episode_identifier_used_to_assign_negative_control": self.condition == "forced_wrong_session_compiled_closed_loop",
            "oracle_or_hidden_state_used_by_compiler_or_progress_tracker": False,
            "outcome_used_by_compiler_or_progress_tracker": False,
            "support_frame_label_used_by_compiler_or_progress_tracker": False,
            "external_vlm_loaded": False,
            "forbidden_model_input_access_count": 0,
            "model_inputs": [
                "natural_language_task_instruction",
                "history_front_rgb_event_centroids",
                "current_front_rgb_highlight_components",
                "current_front_rgb",
                "current_wrist_rgb",
                "current_robot_state",
            ],
        }

    def step(self, epstate: Any) -> None:
        self.video_buffer.append(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))

    def get_subgoal(self, count: int, current_subgoal: str | None, last_subgoal: str | None) -> tuple[str, bool]:
        del current_subgoal, last_subgoal
        if self.follower is None or not self.video_buffer:
            raise RuntimeError("V9 public-RGB trajectory follower is not initialized")
        subgoal = self.follower.choose(self.video_buffer[-1], step=int(count))
        self.video_buffer.clear()
        return subgoal, False

    def end_episode(self, epstate: Any, success_flag: str) -> None:
        del epstate, success_flag


def run_branch(
    *,
    config: dict[str, Any],
    scheduled: dict[str, Any],
    source_rows: dict[int, dict[str, Any]],
    condition_rows: dict[int, dict[str, Any]],
    run_root: Path,
) -> dict[str, Any]:
    task, episode, condition = key(scheduled)
    branch_dir = run_root / task / f"episode_{episode:03d}" / condition
    branch_dir.mkdir(parents=True, exist_ok=False)
    predictor = StructuredTrajectoryPredictor(
        config=config,
        condition=condition,
        episode=episode,
        source_row=source_rows[episode],
        source_rows=source_rows,
        expected=condition_rows[episode][condition],
    )
    execution = config["execution"]
    args = base.pilot.official_eval.Args(
        host="127.0.0.1",
        port=int(config["model"]["policy_port"]),
        obs_horizon=int(execution["action_chunk_horizon"]),
        max_steps=int(execution["maximum_steps_per_branch"]),
        save_dir=str(branch_dir),
        overwrite=False,
        use_history=True,
        policy_name=f"structured_v9_{episode}_{condition}",
        model_seed=int(config["model"]["policy_seed"]),
        model_ckpt_id=79999,
        subgoal_type="grounded_subgoal",
        dataset=config["selection_boundary"]["logical_split"],
    )
    evaluator = base.pilot.official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = base.pilot.EnvRunner(
        task,
        branch_dir / "videos",
        max_steps=int(execution["maximum_steps_per_branch"]),
        dataset=config["selection_boundary"]["logical_split"],
    )
    started = datetime.now().astimezone()
    try:
        env_runner.make_env(episode)
        outcome = evaluator.eval_each_episode(env_runner, predictor, branch_dir / "videos")
        error = None
    except BaseException as caught:
        outcome = "technical_error"
        error = {"type": type(caught).__name__, "message": str(caught)}
    finally:
        env_runner.close_env()
    finished = datetime.now().astimezone()
    return {
        "task_id": task,
        "episode": episode,
        "condition": condition,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "outcome": outcome,
        "success": outcome == "success",
        "technical_error": error,
        "memory_receipt": predictor.receipt,
        "progress_trace": [] if predictor.follower is None else predictor.follower.trace,
        "policy_checkpoint": config["model"]["policy_checkpoint"],
        "policy_seed": config["model"]["policy_seed"],
        "oracle_subgoal_access_count": 0,
        "hidden_state_access_count": 0,
        "outcome_access_for_model_input_count": 0,
    }


def evaluate(config: dict[str, Any], branches: list[dict[str, Any]], v8_result: dict[str, Any]) -> dict[str, Any]:
    schedule = [key(row) for row in config["schedule"]]
    by_key = {key(row): row for row in branches}
    complete = (
        len(branches) == 12
        and len(by_key) == 12
        and [key(row) for row in branches] == schedule
        and all(row.get("technical_error") is None for row in branches)
    )
    zero_forbidden = complete and all(
        row.get("oracle_subgoal_access_count") == 0
        and row.get("hidden_state_access_count") == 0
        and row.get("outcome_access_for_model_input_count") == 0
        and row.get("memory_receipt", {}).get("forbidden_model_input_access_count") == 0
        and row.get("memory_receipt", {}).get("compiler_receipt", {}).get("forbidden_input_access_count") == 0
        for row in branches
    )
    successes = {
        condition: sum(int(by_key[("PatternLock", episode, condition)]["success"]) for episode in range(4))
        for condition in CONDITIONS
    }
    v8_event = {
        int(row["episode"]): bool(row["success"])
        for row in v8_result["branches"]
        if row["condition"] == "query_event_ordered"
    }
    paired_rows: list[dict[str, Any]] = []
    rescues = harms = 0
    for episode in range(4):
        baseline = v8_event[episode]
        correct = bool(by_key[("PatternLock", episode, "compiled_correct_public_rgb_closed_loop")]["success"])
        rescue, harm = not baseline and correct, baseline and not correct
        rescues += int(rescue)
        harms += int(harm)
        paired_rows.append({"episode": episode, "v8_event_ordered": int(baseline), "v9_compiled_correct": int(correct), "rescue": rescue, "harm": harm})
    correct_count = successes["compiled_correct_public_rgb_closed_loop"]
    reversed_count = successes["compiled_reversed_public_rgb_closed_loop"]
    wrong_count = successes["forced_wrong_session_compiled_closed_loop"]
    v8_count = sum(v8_event.values())
    checks = {
        "S0_ALL_12_BRANCHES_TECHNICALLY_COMPLETE": complete,
        "S1_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": zero_forbidden,
        "S2_CORRECT_COMPILED_SUCCEEDS_ON_AT_LEAST_2_OF_4": correct_count >= 2,
        "S3_CORRECT_EXCEEDS_V8_EVENT_ORDERED_BY_AT_LEAST_2": correct_count - v8_count >= 2,
        "S4_V9_V8_RESCUES_EXCEED_HARMS": rescues > harms,
        "S5_CORRECT_EXCEEDS_REVERSED_BY_AT_LEAST_2": correct_count - reversed_count >= 2,
        "S6_CORRECT_EXCEEDS_WRONG_SESSION_BY_AT_LEAST_2": correct_count - wrong_count >= 2,
    }
    advance = all(checks.values())
    heldout = advance and correct_count == 4 and reversed_count == 0 and wrong_count == 0
    stopped = complete and (
        not zero_forbidden
        or correct_count == 0
        or correct_count <= v8_count
        or harms >= rescues
        or reversed_count >= correct_count
        or wrong_count >= correct_count
    )
    decision = (
        "ADVANCE_STRUCTURED_TRAJECTORY_TO_EPISODES_4_11"
        if heldout
        else "PASS_STRUCTURED_TRAJECTORY_CLOSED_LOOP_V9"
        if advance
        else "STOP_STRUCTURED_TRAJECTORY_CLOSED_LOOP_V9"
        if stopped
        else "INCONCLUSIVE_STRUCTURED_TRAJECTORY_CLOSED_LOOP_V9"
    )
    return {
        "successes": successes,
        "success_rates": {condition: value / 4 for condition, value in successes.items()},
        "v8_query_event_ordered_successes": v8_count,
        "correct_minus_v8_successes": correct_count - v8_count,
        "correct_minus_reversed_successes": correct_count - reversed_count,
        "correct_minus_wrong_session_successes": correct_count - wrong_count,
        "rescues": rescues,
        "harms": harms,
        "one_sided_exact_pvalue_correct_vs_v8": one_sided_exact(rescues, harms),
        "paired_rows": paired_rows,
        "checks": checks,
        "decision": decision,
        "development_efficacy_gate_passed": advance,
        "future_episodes_4_11_authorized": heldout,
        "official_test_authorized": False,
    }


def run(config_path: Path, freeze_path: Path, preflight_path: Path, run_root: Path, output_path: Path) -> dict[str, Any]:
    config, freeze, preflight = verify(config_path, freeze_path, preflight_path)
    if output_path.exists():
        raise FileExistsError("V9 structured closed-loop result already exists")
    source_rows = {int(row["episode"]): row for row in preflight["source_rows"]}
    condition_rows = {int(row["episode"]): row["conditions"] for row in preflight["condition_rows"]}
    progress_path = run_root / "progress.json"
    branches: list[dict[str, Any]] = []
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("protocol_sha256") != base.pilot.file_sha256(config_path):
            raise ValueError("V9 progress belongs to another protocol")
        branches = list(progress["branches"])
    schedule = [key(row) for row in config["schedule"]]
    if [key(row) for row in branches] != schedule[: len(branches)]:
        raise ValueError("V9 progress is not a frozen schedule prefix")
    source_contract_path = ROOT / "configs/robomme/visual_history_capsule_cross_task_val_source_v6.json"
    source_contract = json.loads(source_contract_path.read_text(encoding="utf-8"))
    metadata_binding = source_contract["metadata_bindings"]["PatternLock"]
    metadata_path = resolve(metadata_binding["path"])
    with multitask_source_capture_context_bound_v1(
        metadata_path.parent,
        logical_source_split=config["selection_boundary"]["logical_split"],
        official_source_split=config["selection_boundary"]["official_source_split"],
        authorized_task_ids=["PatternLock"],
        expected_metadata_sha256s={"PatternLock": metadata_binding["sha256"]},
    ) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver

        original = base.pilot.official_env_runner.BenchmarkEnvBuilder
        base.pilot.official_env_runner.BenchmarkEnvBuilder = episode_config_resolver.BenchmarkEnvBuilder
        runtime_receipt.update({"official_env_runner_cached_alias_rebound": True, "formal_policy_execution": True, "external_vlm_loaded": False, "subgoal_source": "structured_public_rgb_trajectory_v1"})
        try:
            for scheduled in config["schedule"][len(branches) :]:
                branch = run_branch(config=config, scheduled=scheduled, source_rows=source_rows, condition_rows=condition_rows, run_root=run_root)
                branch_dir = run_root / branch["task_id"] / f"episode_{branch['episode']:03d}" / branch["condition"]
                base.pilot.atomic_json(branch_dir / "branch_receipt.json", branch)
                branches.append(branch)
                base.pilot.atomic_json(progress_path, {"schema_version": "rosclaw.structured_trajectory_closed_loop_progress.v9", "protocol_id": PROTOCOL_ID, "protocol_sha256": base.pilot.file_sha256(config_path), "completed_branch_count": len(branches), "scheduled_branch_count": 12, "branches": branches})
                print(f"[structured-v9 {len(branches)}/12] episode={branch['episode']} condition={branch['condition']}: {branch['outcome']}", flush=True)
        finally:
            base.pilot.official_env_runner.BenchmarkEnvBuilder = original
    v8_path = resolve(config["evidence_bindings"]["v8_result"]["path"])
    v8_result = json.loads(v8_path.read_text(encoding="utf-8"))
    evaluation = evaluate(config, branches, v8_result)
    checks, decision = evaluation.pop("checks"), evaluation.pop("decision")
    result = {
        "schema_version": "rosclaw.structured_trajectory_closed_loop_patternlock_screen_result.v9",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": decision,
        "protocol_path": str(config_path),
        "protocol_sha256": base.pilot.file_sha256(config_path),
        "freeze_path": str(freeze_path),
        "freeze_sha256": base.pilot.file_sha256(freeze_path),
        "preflight_path": str(preflight_path),
        "preflight_sha256": base.pilot.file_sha256(preflight_path),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": base.pilot.file_sha256(Path(__file__).resolve()),
        "runtime_receipt": runtime_receipt,
        "branches": branches,
        "metrics": evaluation,
        "checks": checks,
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    base.pilot.atomic_json(output_path, result)
    base.pilot.atomic_json(
        output_path.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.result_seal.v1",
            "protocol_id": PROTOCOL_ID,
            "generated_at": datetime.now().astimezone().isoformat(),
            "result_path": str(output_path),
            "result_sha256": base.pilot.file_sha256(output_path),
            "decision": decision,
            "development_efficacy_gate_passed": evaluation["development_efficacy_gate_passed"],
            "future_episodes_4_11_authorized": evaluation["future_episodes_4_11_authorized"],
            "official_test_authorized": False,
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.config.resolve(), args.freeze.resolve(), args.preflight.resolve(), args.run_root.resolve(), args.output.resolve())
    print(json.dumps({"status": result["status"], "metrics": result["metrics"], "checks": result["checks"]}, indent=2))
    return 0 if result["status"].startswith(("PASS_", "ADVANCE_")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
