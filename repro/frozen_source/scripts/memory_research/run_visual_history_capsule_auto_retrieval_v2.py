#!/usr/bin/env python3
"""Run the frozen automatic-retrieval and eight-frame capsule bridge."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/memory_research"))

import run_grounded_history_capsule_paired_pilot_v1 as pilot  # noqa: E402

from rosclaw.memory_research.content.robomme_blind_v5_boundary import (  # noqa: E402
    blind_source_capture_context_v5,
)
from rosclaw.memory_research.intervention.visual_history_capsule_v2 import (  # noqa: E402
    VisualHistoryCapsule,
    array_sha256,
    rank_visual_history_capsules,
    retrieval_receipt,
    write_visual_history_capsule,
)


DEFAULT_CONFIG = ROOT / "configs/robomme/visual_history_capsule_auto_retrieval_v2.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_PREFLIGHT = ROOT / "reports/memory_research/VISUAL_HISTORY_CAPSULE_AUTO_RETRIEVAL_V2_PREFLIGHT.json"
DEFAULT_RUN_ROOT = ROOT / "runs/memory_research/visual_history_capsule_auto_retrieval_v2"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/VISUAL_HISTORY_CAPSULE_AUTO_RETRIEVAL_V2.json"
SOURCE_ROOT = ROOT / "runs/memory_research/robomme_p2r_v19_source_unseen_source_v5/source"


def _opaque_id(manifest: dict[str, Any]) -> str:
    material = (
        str(manifest["array_artifact_sha256"])
        + str(manifest["history"]["front_rgb_sha256"])
    )
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["episode"]), str(row["condition"])


def _verify(
    config_path: Path, freeze_path: Path, preflight_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    preflight = json.loads(preflight_path.read_text())
    if not (
        config.get("protocol_id") == "visual_history_capsule_auto_retrieval_v2"
        and config.get("protocol_status") == "frozen_before_policy_outcomes"
        and freeze.get("protocol_sha256") == pilot.file_sha256(config_path)
        and freeze.get("retrieval_preflight_sha256") == pilot.file_sha256(preflight_path)
        and freeze.get("policy_outcomes_observed_before_freeze") is False
        and freeze.get("heldout_or_test_split_access_before_freeze") == 0
        and freeze.get("retry_or_replacement_authorized") is False
        and preflight.get("valid") is True
        and preflight.get("top1_accuracy") == 1.0
        and preflight.get("all_top1_distances_nonzero") is True
        and preflight.get("all_top1_margins_positive") is True
        and preflight.get("policy_outcomes_observed") == 0
    ):
        raise ValueError("v2 auto-retrieval protocol/freeze/preflight boundary differs")
    for label, binding in freeze["bindings"].items():
        path = Path(binding["path"])
        if not path.is_file() or pilot.file_sha256(path) != binding["sha256"]:
            raise ValueError(f"frozen binding differs: {label}/{path}")
    targets = [int(value) for value in config["selection_boundary"]["target_episodes"]]
    conditions = [str(value) for value in config["conditions"]]
    schedule = [_key(row) for row in config["schedule"]]
    expected = {(episode, condition) for episode in targets for condition in conditions}
    if len(schedule) != len(expected) or set(schedule) != expected:
        raise ValueError("schedule is not one complete four-condition block per target")
    return config, freeze, preflight


def _load_pool(
    config: dict[str, Any]
) -> tuple[
    list[VisualHistoryCapsule],
    dict[int, dict[str, Any]],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    capsules: list[VisualHistoryCapsule] = []
    manifests: dict[int, dict[str, Any]] = {}
    histories: dict[int, np.ndarray] = {}
    currents: dict[int, np.ndarray] = {}
    for episode in config["selection_boundary"]["memory_pool_episodes"]:
        episode = int(episode)
        episode_dir = SOURCE_ROOT / f"episode_{episode:03d}"
        manifest_path = episode_dir / "arm_a.json"
        arrays_path = episode_dir / "arm_a.npz"
        manifest = json.loads(manifest_path.read_text())
        if not (
            manifest.get("episode") == episode
            and manifest.get("branch_outcomes_consumed") == 0
            and manifest.get("policy_models_loaded") == 0
            and manifest.get("grounded_subgoal_fields_consumed") == 0
            and manifest.get("heldout_records_consumed") == 0
        ):
            raise ValueError(f"pool episode {episode} crossed clean source boundary")
        with np.load(arrays_path, allow_pickle=False) as archive:
            history = np.ascontiguousarray(archive["history_front_rgb"])
            current = np.ascontiguousarray(archive["current_front_rgb"])
        capsule = write_visual_history_capsule(
            history,
            capsule_id=_opaque_id(manifest),
            source_sha256=manifest["array_artifact_sha256"],
            provenance={
                "audit_only_source_episode": episode,
                "audit_only_source_arm": "arm_a",
                "manifest_sha256": pilot.file_sha256(manifest_path),
                "arrays_sha256": pilot.file_sha256(arrays_path),
            },
            keyframe_count=int(config["capsule"]["keyframe_count"]),
        )
        capsules.append(capsule)
        manifests[episode] = manifest
        histories[episode] = history
        currents[episode] = current
    return capsules, manifests, histories, currents


class AutoRetrievedCapsulePredictor:
    """GroundSG wrapper that selects visual history without identifier authority."""

    def __init__(
        self,
        *,
        api: Any,
        condition: str,
        target_episode_for_audit_only: int,
        capsules: list[VisualHistoryCapsule],
        expected_manifest: dict[str, Any],
        expected_preflight: dict[str, Any],
        branch_dir: Path,
    ) -> None:
        self.api = api
        self.condition = condition
        self.target_episode_for_audit_only = target_episode_for_audit_only
        self.capsules = capsules
        self.expected_manifest = expected_manifest
        self.expected_preflight = expected_preflight
        self.branch_dir = branch_dir
        self.video_buffer: list[np.ndarray] = []
        self.receipt: dict[str, Any] | None = None
        self.subgoal_trace: list[dict[str, Any]] = []

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        correct = np.ascontiguousarray(np.asarray(epstate.image_buffer[:-1], dtype=np.uint8))
        current = np.ascontiguousarray(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))
        task_goal = str(env_runner.task_goal)
        expected_history = self.expected_manifest["array_inventory"]["history_front_rgb"]["sha256"]
        expected_current = self.expected_manifest["array_inventory"]["current_front_rgb"]["sha256"]
        expected_instruction = hashlib.sha256(
            self.expected_manifest["task_instruction"].encode()
        ).hexdigest()
        if array_sha256(correct) != expected_history:
            raise ValueError("live history differs from frozen target source")
        if array_sha256(current) != expected_current:
            raise ValueError("live current frame differs from frozen target source")
        if hashlib.sha256(task_goal.encode()).hexdigest() != expected_instruction:
            raise ValueError("live natural-language instruction differs from source")

        ranked = rank_visual_history_capsules(current, self.capsules)
        live_retrieval = retrieval_receipt(current, ranked)
        if live_retrieval != self.expected_preflight["receipt"]:
            raise ValueError("live task-ID-free retrieval differs from frozen preflight")
        ranked_episodes = [
            int(candidate.capsule.provenance["audit_only_source_episode"])
            for candidate in ranked
        ]
        if ranked_episodes != self.expected_preflight["ranked_source_episodes_for_audit_only"]:
            raise ValueError("live audit-only source ranking differs from preflight")

        selected_capsule: VisualHistoryCapsule | None = None
        if self.condition == "current_only":
            selected = None
            source = "exact_null_no_history_video"
        elif self.condition == "correct_full66":
            selected = correct.copy()
            source = "direct_full_target_history_control"
        elif self.condition == "auto_top1_keyframes8":
            selected_capsule = ranked[0].capsule
            selected = selected_capsule.keyframes.copy()
            source = "task_id_free_visual_top1_compressed_capsule"
        elif self.condition == "forced_runnerup_keyframes8":
            selected_capsule = ranked[1].capsule
            selected = selected_capsule.keyframes.copy()
            source = "task_id_free_visual_runnerup_compressed_capsule"
        else:
            raise ValueError(f"unsupported v2 condition: {self.condition}")
        selected_episode = (
            None
            if selected_capsule is None
            else int(selected_capsule.provenance["audit_only_source_episode"])
        )
        self.receipt = {
            "condition": self.condition,
            "source": source,
            "frame_count": 0 if selected is None else int(len(selected)),
            "shape": None if selected is None else list(selected.shape),
            "input_sha256": None if selected is None else array_sha256(selected),
            "selected_capsule_id": None if selected_capsule is None else selected_capsule.capsule_id,
            "selected_capsule_receipt": None if selected_capsule is None else dict(selected_capsule.receipt),
            "selected_source_episode_for_audit_only": selected_episode,
            "retrieval_receipt": live_retrieval,
            "ranked_source_episodes_for_audit_only": ranked_episodes,
            "natural_language_instruction_sha256": expected_instruction,
            "current_front_rgb_sha256": expected_current,
            "correct_full_history_sha256": expected_history,
            "task_identifier_used_for_scoring": False,
            "episode_identifier_used_for_scoring": False,
            "provenance_used_for_scoring": False,
            "oracle_state_used_for_scoring": False,
            "outcome_used_for_scoring": False,
            "forbidden_model_input_access_count": 0,
            "model_inputs": [
                "natural_language_task_instruction",
                "current_front_rgb",
                "selected_history_front_rgb",
            ],
        }
        self.api.start_new_episode(
            str(self.branch_dir / "qwen_workspace"),
            None if selected is None else list(selected),
            task_goal,
        )

    def step(self, epstate: Any) -> None:
        self.video_buffer.append(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))

    def get_subgoal(
        self, count: int, current_subgoal: str | None, last_subgoal: str | None
    ) -> tuple[str | None, bool]:
        del current_subgoal, last_subgoal
        if not self.video_buffer:
            raise RuntimeError("auto capsule predictor lacks a current frame")
        response = self.api.call(self.video_buffer[-1], count, keep_period=0)
        self.video_buffer.clear()
        self.subgoal_trace.append({"step": int(count), "subgoal": response})
        return response, False

    def end_episode(self, epstate: Any, success_flag: str) -> None:
        del epstate, success_flag
        workspace = self.branch_dir / "qwen_workspace"
        if workspace.is_dir():
            shutil.rmtree(workspace)


def _run_branch(
    *,
    config: dict[str, Any],
    api: Any,
    episode: int,
    condition: str,
    capsules: list[VisualHistoryCapsule],
    manifest: dict[str, Any],
    preflight: dict[str, Any],
    run_root: Path,
) -> dict[str, Any]:
    execution = config["execution"]
    branch_dir = run_root / f"episode_{episode:03d}" / condition
    branch_dir.mkdir(parents=True, exist_ok=False)
    predictor = AutoRetrievedCapsulePredictor(
        api=api,
        condition=condition,
        target_episode_for_audit_only=episode,
        capsules=capsules,
        expected_manifest=manifest,
        expected_preflight=preflight,
        branch_dir=branch_dir,
    )
    args = pilot.official_eval.Args(
        host="127.0.0.1",
        port=int(config["model"]["policy_port"]),
        obs_horizon=int(execution["action_chunk_horizon"]),
        max_steps=int(execution["maximum_steps_per_branch"]),
        save_dir=str(branch_dir),
        overwrite=False,
        use_history=True,
        policy_name=f"visual_capsule_v2_ep{episode}_{condition}",
        model_seed=int(config["model"]["policy_seed"]),
        model_ckpt_id=79999,
        subgoal_type="grounded_subgoal",
        dataset=str(config["selection_boundary"]["logical_split"]),
    )
    evaluator = pilot.official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = pilot.EnvRunner(
        str(config["selection_boundary"]["analysis_task"]),
        branch_dir / "videos",
        max_steps=int(execution["maximum_steps_per_branch"]),
        dataset=str(config["selection_boundary"]["logical_split"]),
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
    receipt = {
        "episode": episode,
        "condition": condition,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "outcome": outcome,
        "success": outcome == "success",
        "technical_error": error,
        "capsule_receipt": predictor.receipt,
        "subgoal_trace": predictor.subgoal_trace,
        "subgoal_call_count": len(predictor.subgoal_trace),
        "policy_checkpoint": config["model"]["policy_checkpoint"],
        "policy_seed": config["model"]["policy_seed"],
        "task_name_for_analysis_only": config["selection_boundary"]["analysis_task"],
        "oracle_subgoal_access_count": 0,
        "hidden_state_access_count": 0,
        "outcome_access_for_model_input_count": 0,
    }
    pilot.atomic_json(branch_dir / "branch_receipt.json", receipt)
    return receipt


def _one_sided_mcnemar(rescues: int, harms: int) -> float:
    discordant = rescues + harms
    if discordant == 0:
        return 1.0
    return sum(math.comb(discordant, value) for value in range(rescues, discordant + 1)) / (2**discordant)


def _evaluate(
    config: dict[str, Any], preflight: dict[str, Any], branches: list[dict[str, Any]]
) -> dict[str, Any]:
    targets = [int(value) for value in config["selection_boundary"]["target_episodes"]]
    conditions = [str(value) for value in config["conditions"]]
    by_key = {_key(row): row for row in branches}
    expected = {(episode, condition) for episode in targets for condition in conditions}
    complete = set(by_key) == expected and all(row.get("technical_error") is None for row in branches)
    zero_forbidden = complete and all(
        row.get("oracle_subgoal_access_count") == 0
        and row.get("hidden_state_access_count") == 0
        and row.get("outcome_access_for_model_input_count") == 0
        and row.get("capsule_receipt", {}).get("forbidden_model_input_access_count") == 0
        for row in branches
    )
    successes = {
        condition: sum(int(by_key.get((episode, condition), {}).get("success", False)) for episode in targets)
        for condition in conditions
    }
    pairs: list[dict[str, Any]] = []
    rescues = 0
    harms = 0
    for episode in targets:
        current = bool(by_key.get((episode, "current_only"), {}).get("success", False))
        auto = bool(by_key.get((episode, "auto_top1_keyframes8"), {}).get("success", False))
        full = bool(by_key.get((episode, "correct_full66"), {}).get("success", False))
        runnerup = bool(by_key.get((episode, "forced_runnerup_keyframes8"), {}).get("success", False))
        rescue = not current and auto
        harm = current and not auto
        rescues += int(rescue)
        harms += int(harm)
        pairs.append({
            "episode": episode,
            "current_only": int(current),
            "forced_runnerup_keyframes8": int(runnerup),
            "correct_full66": int(full),
            "auto_top1_keyframes8": int(auto),
            "auto_minus_current": int(auto) - int(current),
            "rescue": rescue,
            "harm": harm,
        })
    pvalue = _one_sided_mcnemar(rescues, harms)
    preflight_pass = bool(
        preflight.get("valid")
        and preflight.get("top1_correct_count") == len(targets)
        and preflight.get("all_top1_distances_nonzero")
        and preflight.get("all_top1_margins_positive")
    )
    auto_within_one_full = successes["auto_top1_keyframes8"] >= successes["correct_full66"] - 1
    auto_exceeds_runnerup = successes["auto_top1_keyframes8"] > successes["forced_runnerup_keyframes8"]
    strong = (
        complete and zero_forbidden and preflight_pass and rescues == 5 and harms == 0
        and pvalue <= 0.05 and auto_within_one_full and auto_exceeds_runnerup
    )
    promising = (
        complete and zero_forbidden and preflight_pass and rescues >= 3 and harms <= 1
        and auto_within_one_full and auto_exceeds_runnerup
    )
    stop = complete and (
        successes["auto_top1_keyframes8"] <= successes["current_only"] or harms > rescues
    )
    if strong:
        decision = "PASS_STRONG_AUTO_RETRIEVED_COMPRESSED_SYSTEM_BRIDGE"
    elif promising:
        decision = "PASS_PROMISING_AUTO_RETRIEVED_COMPRESSED_SYSTEM_BRIDGE"
    elif stop:
        decision = "STOP_COMPRESSION_OR_RETRIEVAL_BRIDGE"
    elif complete:
        decision = "INCONCLUSIVE_AUTO_RETRIEVAL_SYSTEM_BRIDGE"
    else:
        decision = "INVALID_INCOMPLETE_AUTO_RETRIEVAL_EXPERIMENT"
    return {
        "successes": successes,
        "paired_rows": pairs,
        "deltas": {
            "auto_minus_current_only": successes["auto_top1_keyframes8"] - successes["current_only"],
            "auto_minus_correct_full66": successes["auto_top1_keyframes8"] - successes["correct_full66"],
            "auto_minus_forced_runnerup": successes["auto_top1_keyframes8"] - successes["forced_runnerup_keyframes8"],
        },
        "auto_rescue_count": rescues,
        "auto_harm_count": harms,
        "discordant_pair_count": rescues + harms,
        "exact_one_sided_mcnemar_pvalue": pvalue,
        "checks": {
            "S0_ALL_TWENTY_BRANCHES_COMPLETE": complete,
            "S1_SOURCE_ONLY_TASK_ID_FREE_RETRIEVAL_PREFLIGHT": preflight_pass,
            "S2_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": zero_forbidden,
            "S3_AUTO_RESCUES_ALL_FIVE_CURRENT_FAILURES": rescues == 5 and harms == 0,
            "S4_AUTO_WITHIN_ONE_OF_FULL66": auto_within_one_full,
            "S5_AUTO_EXCEEDS_FORCED_RUNNERUP": auto_exceeds_runnerup,
            "S6_EXACT_ONE_SIDED_P_LE_0_05": pvalue <= 0.05,
        },
        "decision": decision,
        "leaderboard_or_population_claim_authorized": False,
    }


def run(
    *, config_path: Path, freeze_path: Path, preflight_path: Path,
    run_root: Path, output_path: Path,
) -> dict[str, Any]:
    config, freeze, preflight = _verify(config_path, freeze_path, preflight_path)
    if output_path.exists():
        raise FileExistsError(f"v2 result already exists: {output_path}")
    capsules, manifests, _, _ = _load_pool(config)
    preflight_by_target = {
        int(row["target_episode_for_audit_only"]): row for row in preflight["retrievals"]
    }
    progress_path = run_root / "progress.json"
    branches: list[dict[str, Any]] = []
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get("protocol_sha256") != pilot.file_sha256(config_path):
            raise ValueError("existing v2 progress belongs to another protocol")
        branches = list(progress.get("branches", []))
    completed = [_key(row) for row in branches]
    frozen_schedule = [_key(row) for row in config["schedule"]]
    if completed != frozen_schedule[: len(completed)]:
        raise ValueError("existing v2 progress is not a frozen schedule prefix")

    api = pilot.Qwen3VLModel(
        adapter_path=config["model"]["qwen_grounded_adapter"],
        subgoal_type=config["model"]["grounded_subgoal_type"],
        model_id_or_path=config["model"]["qwen_base"],
    )
    metadata = freeze["bindings"]["blind_v5_metadata"]
    with blind_source_capture_context_v5(
        Path(metadata["path"]).parent,
        expected_metadata_sha256=metadata["sha256"],
    ) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver

        original_cached_builder = pilot.official_env_runner.BenchmarkEnvBuilder
        pilot.official_env_runner.BenchmarkEnvBuilder = episode_config_resolver.BenchmarkEnvBuilder
        runtime_receipt["official_env_runner_cached_alias_rebound"] = True
        try:
            for scheduled in config["schedule"][len(branches):]:
                episode, condition = _key(scheduled)
                branch = _run_branch(
                    config=config,
                    api=api,
                    episode=episode,
                    condition=condition,
                    capsules=capsules,
                    manifest=manifests[episode],
                    preflight=preflight_by_target[episode],
                    run_root=run_root,
                )
                branches.append(branch)
                pilot.atomic_json(progress_path, {
                    "schema_version": "rosclaw.visual_history_capsule_auto_retrieval_progress.v2",
                    "protocol_id": config["protocol_id"],
                    "protocol_sha256": pilot.file_sha256(config_path),
                    "completed_branch_count": len(branches),
                    "scheduled_branch_count": len(config["schedule"]),
                    "branches": branches,
                })
                print(
                    f"[visual-capsule-v2 {len(branches)}/{len(config['schedule'])}] "
                    f"episode={episode} condition={condition}: {branch['outcome']}",
                    flush=True,
                )
        finally:
            pilot.official_env_runner.BenchmarkEnvBuilder = original_cached_builder

    evaluation = _evaluate(config, preflight, branches)
    result = {
        "schema_version": "rosclaw.visual_history_capsule_auto_retrieval_result.v2",
        "protocol_id": config["protocol_id"],
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": evaluation["decision"],
        "protocol_path": str(config_path.resolve()),
        "protocol_sha256": pilot.file_sha256(config_path),
        "freeze_path": str(freeze_path.resolve()),
        "freeze_sha256": pilot.file_sha256(freeze_path),
        "preflight_path": str(preflight_path.resolve()),
        "preflight_sha256": pilot.file_sha256(preflight_path),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": pilot.file_sha256(Path(__file__)),
        "runtime_receipt": runtime_receipt,
        "branches": branches,
        "metrics": {key: value for key, value in evaluation.items() if key not in {"checks", "decision"}},
        "checks": evaluation["checks"],
        "decision": evaluation["decision"],
        "claim_boundary": config["claim_boundary"],
    }
    pilot.atomic_json(output_path, result)
    pilot.atomic_json(output_path.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.result_seal.v1",
        "protocol_id": config["protocol_id"],
        "generated_at": datetime.now().astimezone().isoformat(),
        "result_path": str(output_path.resolve()),
        "result_sha256": pilot.file_sha256(output_path),
        "decision": evaluation["decision"],
        "leaderboard_or_population_claim_authorized": False,
    })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(
        config_path=args.config.resolve(), freeze_path=args.freeze.resolve(),
        preflight_path=args.preflight.resolve(), run_root=args.run_root.resolve(),
        output_path=args.output.resolve(),
    )
    print(json.dumps({"status": result["status"], "metrics": result["metrics"], "checks": result["checks"]}, ensure_ascii=False, indent=2))
    return 0 if result["status"].startswith("PASS_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
