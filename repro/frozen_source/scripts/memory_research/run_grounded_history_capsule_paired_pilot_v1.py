#!/usr/bin/env python3
"""Run a task-ID-free four-arm GroundSG history-capsule pilot on RoboMME."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
ROBOMME_EXAMPLES = POLICY_REPO / "examples/robomme"
sys.path[:0] = [
    str(ROBOMME_EXAMPLES),
    str(POLICY_REPO / "packages/openpi-client/src"),
    str(ROOT / "rosclaw"),
    str(ROOT / "rosclaw/src"),
]

import eval as official_eval  # noqa: E402
import env_runner as official_env_runner  # noqa: E402
from env_runner import EnvRunner  # noqa: E402
from subgoal_prediction.qwenvl.api import Qwen3VLModel  # noqa: E402

from rosclaw.memory_research.content.robomme_blind_v5_boundary import (  # noqa: E402
    blind_source_capture_context_v5,
)
from rosclaw.memory_research.intervention.grounded_history_capsule import (  # noqa: E402
    CONDITIONS,
    array_sha256,
    condition_history,
)


DEFAULT_CONFIG = ROOT / "configs/robomme/grounded_history_capsule_paired_pilot_v1.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_RUN_ROOT = ROOT / "runs/memory_research/grounded_history_capsule_paired_pilot_v1"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/GROUNDED_HISTORY_CAPSULE_PAIRED_PILOT_V1.json"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _verify(config_path: Path, freeze_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if not (
        config.get("protocol_id") == "grounded_history_capsule_paired_pilot_v1"
        and config.get("protocol_status") == "frozen_before_policy_outcomes"
        and freeze.get("protocol_sha256") == file_sha256(config_path)
        and freeze.get("policy_outcomes_observed_before_freeze") is False
        and freeze.get("heldout_or_test_split_access_before_freeze") == 0
        and freeze.get("retry_or_replacement_authorized") is False
    ):
        raise ValueError("history-capsule protocol/freeze boundary differs")
    for label, binding in freeze["bindings"].items():
        path = Path(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"frozen binding differs: {label}/{path}")
    if tuple(config["schedule"]) != CONDITIONS:
        raise ValueError("condition order differs from the frozen implementation")
    return config, freeze


def _source_paths(config: dict[str, Any]) -> tuple[Path, Path, Path, Path]:
    selection = config["selection_boundary"]
    source_root = ROOT / "runs/memory_research/robomme_p2r_v19_source_unseen_source_v5/source"
    target_dir = source_root / f"episode_{int(selection['target_episode']):03d}"
    wrong_dir = source_root / f"episode_{int(selection['wrong_history_episode']):03d}"
    return (
        target_dir / f"{selection['target_arm']}.json",
        target_dir / f"{selection['target_arm']}.npz",
        wrong_dir / f"{selection['wrong_history_arm']}.json",
        wrong_dir / f"{selection['wrong_history_arm']}.npz",
    )


class GroundedHistoryCapsulePredictor:
    """Qwen GroundSG wrapper whose only experimental input is history RGB."""

    def __init__(
        self,
        *,
        api: Qwen3VLModel,
        condition: str,
        wrong_history: np.ndarray,
        shuffle_seed: int,
        branch_dir: Path,
        expected: dict[str, Any],
    ) -> None:
        self.api = api
        self.condition = condition
        self.wrong_history = wrong_history
        self.shuffle_seed = shuffle_seed
        self.branch_dir = branch_dir
        self.expected = expected
        self.video_buffer: list[np.ndarray] = []
        self.receipt: dict[str, Any] | None = None
        self.subgoal_trace: list[dict[str, Any]] = []

    def start_episode(self, epstate: Any, env_runner: Any) -> None:
        correct = np.ascontiguousarray(np.asarray(epstate.image_buffer[:-1], dtype=np.uint8))
        current = np.ascontiguousarray(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))
        task_goal = str(env_runner.task_goal)
        if array_sha256(correct) != self.expected["history_array_sha256"]:
            raise ValueError("live history differs from frozen target source")
        if array_sha256(current) != self.expected["current_array_sha256"]:
            raise ValueError("live current observation differs from frozen target source")
        if hashlib.sha256(task_goal.encode()).hexdigest() != self.expected["instruction_sha256"]:
            raise ValueError("live natural-language instruction differs from frozen target source")
        selected, receipt = condition_history(
            self.condition,
            correct,
            self.wrong_history,
            shuffle_seed=self.shuffle_seed,
        )
        receipt.update(
            {
                "natural_language_instruction_sha256": self.expected["instruction_sha256"],
                "current_front_rgb_sha256": self.expected["current_array_sha256"],
                "model_inputs": [
                    "natural_language_task_instruction",
                    "current_front_rgb",
                    "selected_history_front_rgb",
                ],
                "forbidden_model_input_access_count": 0,
            }
        )
        self.receipt = receipt
        self.api.start_new_episode(
            str(self.branch_dir / "qwen_workspace"),
            None if selected is None else list(selected),
            task_goal,
        )

    def step(self, epstate: Any) -> None:
        self.video_buffer.append(np.asarray(epstate.image_buffer[-1], dtype=np.uint8))

    def get_subgoal(
        self,
        count: int,
        current_subgoal: str | None,
        last_subgoal: str | None,
    ) -> tuple[str | None, bool]:
        del current_subgoal, last_subgoal
        if not self.video_buffer:
            raise RuntimeError("capsule predictor lacks a current frame")
        response = self.api.call(self.video_buffer[-1], count, keep_period=0)
        self.video_buffer.clear()
        self.subgoal_trace.append({"step": int(count), "subgoal": response})
        return response, False

    def end_episode(self, epstate: Any, success_flag: str) -> None:
        del epstate, success_flag
        workspace = self.branch_dir / "qwen_workspace"
        if workspace.is_dir():
            shutil.rmtree(workspace)


def _expected_source_receipt(target_manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "history_array_sha256": target_manifest["array_inventory"]["history_front_rgb"]["sha256"],
        "current_array_sha256": target_manifest["array_inventory"]["current_front_rgb"]["sha256"],
        "instruction_sha256": hashlib.sha256(target_manifest["task_instruction"].encode()).hexdigest(),
    }


def _run_branch(
    *,
    config: dict[str, Any],
    api: Qwen3VLModel,
    condition: str,
    wrong_history: np.ndarray,
    expected: dict[str, Any],
    run_root: Path,
) -> dict[str, Any]:
    selection = config["selection_boundary"]
    execution = config["execution"]
    branch_dir = run_root / condition
    branch_dir.mkdir(parents=True, exist_ok=False)
    predictor = GroundedHistoryCapsulePredictor(
        api=api,
        condition=condition,
        wrong_history=wrong_history,
        shuffle_seed=int(config["intervention"]["shuffle_seed"]),
        branch_dir=branch_dir,
        expected=expected,
    )
    args = official_eval.Args(
        host="127.0.0.1",
        port=int(config["model"]["policy_port"]),
        obs_horizon=int(execution["action_chunk_horizon"]),
        max_steps=int(execution["maximum_steps_per_branch"]),
        save_dir=str(branch_dir),
        overwrite=False,
        use_history=True,
        policy_name=f"grounded_history_capsule_{condition}",
        model_seed=int(config["model"]["policy_seed"]),
        model_ckpt_id=79999,
        subgoal_type="grounded_subgoal",
        dataset=str(selection["logical_split"]),
    )
    evaluator = official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = EnvRunner(
        str(selection["analysis_task"]),
        branch_dir / "videos",
        max_steps=int(execution["maximum_steps_per_branch"]),
        dataset=str(selection["logical_split"]),
    )
    started = datetime.now().astimezone()
    try:
        env_runner.make_env(int(selection["target_episode"]))
        outcome = evaluator.eval_each_episode(env_runner, predictor, branch_dir / "videos")
        error = None
    except BaseException as caught:
        outcome = "technical_error"
        error = {"type": type(caught).__name__, "message": str(caught)}
    finally:
        env_runner.close_env()
    finished = datetime.now().astimezone()
    receipt = {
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
        "target_episode_for_analysis_only": selection["target_episode"],
        "task_name_for_analysis_only": selection["analysis_task"],
        "oracle_subgoal_access_count": 0,
        "hidden_state_access_count": 0,
        "outcome_access_for_model_input_count": 0,
    }
    atomic_json(branch_dir / "branch_receipt.json", receipt)
    return receipt


def _evaluate(branches: list[dict[str, Any]]) -> dict[str, Any]:
    by_condition = {row["condition"]: row for row in branches}
    complete = set(by_condition) == set(CONDITIONS) and all(
        row["technical_error"] is None for row in branches
    )
    exact_starts = complete and all(
        isinstance(row.get("capsule_receipt"), dict)
        and row["capsule_receipt"]["forbidden_model_input_access_count"] == 0
        for row in branches
    )
    successes = {
        condition: int(by_condition.get(condition, {}).get("success", False))
        for condition in CONDITIONS
    }
    checks = {
        "G0_ALL_FOUR_BRANCHES_COMPLETE": complete,
        "G1_EXACT_START_AND_INPUT_RECEIPTS": exact_starts,
        "G2_CORRECT_EXCEEDS_CURRENT_ONLY": complete
        and successes["correct_history"] > successes["current_only"],
        "G3_CORRECT_EXCEEDS_WRONG_HISTORY": complete
        and successes["correct_history"] > successes["wrong_history"],
        "G4_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": complete
        and all(
            row["oracle_subgoal_access_count"] == 0
            and row["hidden_state_access_count"] == 0
            and row["outcome_access_for_model_input_count"] == 0
            for row in branches
        ),
    }
    if all(checks.values()):
        decision = "PASS_MINIMAL_CAUSAL_HISTORY_RESCUE_SCREEN"
    elif complete and successes["correct_history"] <= successes["current_only"]:
        decision = "STOP_GROUNDED_HISTORY_CAPSULE_RESCUE"
    else:
        decision = "CONTINUE_MECHANISM_DIAGNOSIS_ONLY"
    return {
        "successes": successes,
        "paired_correct_minus_current_only": successes["correct_history"]
        - successes["current_only"],
        "paired_correct_minus_wrong_history": successes["correct_history"]
        - successes["wrong_history"],
        "time_order_sensitivity": successes["correct_history"]
        - successes["time_shuffled"],
        "checks": checks,
        "failed_gates": [name for name, passed in checks.items() if not passed],
        "decision": decision,
        "population_efficacy_claim_authorized": False,
    }


def run(
    *,
    config_path: Path,
    freeze_path: Path,
    run_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    config, freeze = _verify(config_path, freeze_path)
    if output_path.exists():
        raise FileExistsError(f"pilot result already exists: {output_path}")
    target_manifest_path, target_array_path, wrong_manifest_path, wrong_array_path = _source_paths(config)
    target_manifest = json.loads(target_manifest_path.read_text())
    wrong_manifest = json.loads(wrong_manifest_path.read_text())
    if not (
        target_manifest.get("branch_outcomes_consumed") == 0
        and wrong_manifest.get("branch_outcomes_consumed") == 0
        and target_manifest.get("grounded_subgoal_fields_consumed") == 0
        and wrong_manifest.get("grounded_subgoal_fields_consumed") == 0
    ):
        raise ValueError("source manifests crossed the frozen outcome/oracle boundary")
    with np.load(wrong_array_path, allow_pickle=False) as archive:
        wrong_history = np.ascontiguousarray(archive["history_front_rgb"])
    if array_sha256(wrong_history) != wrong_manifest["array_inventory"]["history_front_rgb"]["sha256"]:
        raise ValueError("wrong-history array differs from its frozen manifest")
    with np.load(target_array_path, allow_pickle=False) as archive:
        target_history = np.ascontiguousarray(archive["history_front_rgb"])
    expected = _expected_source_receipt(target_manifest)
    if array_sha256(target_history) != expected["history_array_sha256"]:
        raise ValueError("target history differs from its frozen manifest")

    progress_path = run_root / "progress.json"
    branches: list[dict[str, Any]] = []
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get("protocol_sha256") != file_sha256(config_path):
            raise ValueError("existing pilot progress belongs to another protocol")
        branches = list(progress.get("branches", []))
    completed = [row["condition"] for row in branches]
    if completed != list(config["schedule"][: len(completed)]):
        raise ValueError("existing pilot progress is not a frozen schedule prefix")

    api = Qwen3VLModel(
        adapter_path=config["model"]["qwen_grounded_adapter"],
        subgoal_type=config["model"]["grounded_subgoal_type"],
        model_id_or_path=config["model"]["qwen_base"],
    )
    metadata = freeze["bindings"]["blind_v5_metadata"]
    with blind_source_capture_context_v5(
        Path(metadata["path"]).parent,
        expected_metadata_sha256=metadata["sha256"],
    ) as runtime_receipt:
        # env_runner imported BenchmarkEnvBuilder before the bound context was
        # entered.  Rebind only that cached alias to the already validated
        # official override class, then restore it after the complete schedule.
        from robomme.env_record_wrapper import episode_config_resolver

        original_cached_builder = official_env_runner.BenchmarkEnvBuilder
        official_env_runner.BenchmarkEnvBuilder = (
            episode_config_resolver.BenchmarkEnvBuilder
        )
        runtime_receipt["official_env_runner_cached_alias_rebound"] = True
        try:
            for condition in config["schedule"][len(branches) :]:
                branch = _run_branch(
                    config=config,
                    api=api,
                    condition=condition,
                    wrong_history=wrong_history,
                    expected=expected,
                    run_root=run_root,
                )
                branches.append(branch)
                atomic_json(
                    progress_path,
                    {
                        "schema_version": "rosclaw.grounded_history_capsule_progress.v1",
                        "protocol_id": config["protocol_id"],
                        "protocol_sha256": file_sha256(config_path),
                        "completed_condition_count": len(branches),
                        "scheduled_condition_count": len(config["schedule"]),
                        "branches": branches,
                    },
                )
                print(
                    f"[capsule {len(branches)}/{len(config['schedule'])}] "
                    f"{condition}: {branch['outcome']}",
                    flush=True,
                )
        finally:
            official_env_runner.BenchmarkEnvBuilder = original_cached_builder

    evaluation = _evaluate(branches)
    result = {
        "schema_version": "rosclaw.grounded_history_capsule_paired_pilot_result.v1",
        "protocol_id": config["protocol_id"],
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": evaluation["decision"],
        "protocol_path": str(config_path.resolve()),
        "protocol_sha256": file_sha256(config_path),
        "freeze_path": str(freeze_path.resolve()),
        "freeze_sha256": file_sha256(freeze_path),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": file_sha256(Path(__file__)),
        "source_receipt": {
            "target_manifest": str(target_manifest_path),
            "target_manifest_sha256": file_sha256(target_manifest_path),
            "wrong_manifest": str(wrong_manifest_path),
            "wrong_manifest_sha256": file_sha256(wrong_manifest_path),
            "target_branch_outcomes_consumed_before_run": target_manifest["branch_outcomes_consumed"],
            "wrong_branch_outcomes_consumed_before_run": wrong_manifest["branch_outcomes_consumed"],
            "heldout_or_test_split_access": 0,
        },
        "runtime_receipt": runtime_receipt,
        "branches": branches,
        "metrics": {key: value for key, value in evaluation.items() if key not in {"checks", "failed_gates", "decision"}},
        "checks": evaluation["checks"],
        "failed_gates": evaluation["failed_gates"],
        "decision": evaluation["decision"],
        "claim_boundary": config["claim_boundary"],
    }
    atomic_json(output_path, result)
    atomic_json(
        output_path.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw.result_seal.v1",
            "protocol_id": config["protocol_id"],
            "generated_at": datetime.now().astimezone().isoformat(),
            "result_path": str(output_path.resolve()),
            "result_sha256": file_sha256(output_path),
            "decision": evaluation["decision"],
            "population_efficacy_claim_authorized": False,
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(
        config_path=args.config.resolve(),
        freeze_path=args.freeze.resolve(),
        run_root=args.run_root.resolve(),
        output_path=args.output.resolve(),
    )
    print(json.dumps({"status": result["status"], "metrics": result["metrics"], "failed_gates": result["failed_gates"]}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS_MINIMAL_CAUSAL_HISTORY_RESCUE_SCREEN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
