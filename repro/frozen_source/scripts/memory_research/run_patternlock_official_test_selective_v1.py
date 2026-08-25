#!/usr/bin/env python3
"""Run one rollout-seed lane of the frozen PatternLock official-test protocol."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import patternlock_official_test_selective_v1_contract as contract  # noqa: E402
import run_structured_trajectory_closed_loop_patternlock_screen_v9 as v9  # noqa: E402


def verify(
    config_path: Path, freeze_path: Path, preflight_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config, freeze = contract.verify_frozen_boundary(config_path, freeze_path)
    preflight = contract.read_json(preflight_path)
    if not (
        preflight.get("valid") is True
        and preflight.get("policy_execution_authorized") is True
        and preflight.get("protocol_sha256") == contract.file_sha256(config_path)
        and preflight.get("freeze_sha256") == contract.file_sha256(freeze_path)
        and preflight.get("scope_receipt", {}).get("exact_specialist_test_policy_outcomes_observed")
        == 0
        and len(preflight.get("source_rows", [])) == 50
        and len(preflight.get("condition_rows", [])) == 50
    ):
        raise ValueError("official-test preflight boundary differs")
    return config, freeze, preflight


def run_branch(
    *,
    config: dict[str, Any],
    scheduled: dict[str, Any],
    source_rows: dict[int, dict[str, Any]],
    condition_rows: dict[int, dict[str, Any]],
    run_root: Path,
    port: int,
) -> dict[str, Any]:
    seed, episode = contract.key(scheduled)
    branch_dir = run_root / f"seed_{seed}" / f"episode_{episode:03d}"
    branch_dir.mkdir(parents=True, exist_ok=False)
    predictor = v9.StructuredTrajectoryPredictor(
        config=config,
        condition=contract.CONDITION,
        episode=episode,
        source_row=source_rows[episode],
        source_rows=source_rows,
        expected=condition_rows[episode][contract.CONDITION],
    )
    execution = config["execution"]
    args = v9.base.pilot.official_eval.Args(
        host="127.0.0.1",
        port=port,
        obs_horizon=int(execution["action_chunk_horizon"]),
        max_steps=int(execution["maximum_steps_per_branch"]),
        save_dir=str(branch_dir),
        overwrite=False,
        use_history=True,
        policy_name=f"patternlock_selective_v1_seed{seed}_ep{episode}",
        model_seed=seed,
        model_ckpt_id=79999,
        subgoal_type="grounded_subgoal",
        dataset="test",
    )
    evaluator = v9.base.pilot.official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = v9.base.pilot.EnvRunner(
        "PatternLock",
        branch_dir / "videos",
        max_steps=int(execution["maximum_steps_per_branch"]),
        dataset="test",
    )
    started = datetime.now().astimezone()
    try:
        env_runner.make_env(episode)
        outcome = evaluator.eval_each_episode(env_runner, predictor, branch_dir / "videos")
        technical_error = None
    except BaseException as caught:
        outcome = "technical_error"
        technical_error = {"type": type(caught).__name__, "message": str(caught)}
    finally:
        env_runner.close_env()
    finished = datetime.now().astimezone()
    return {
        "branch_ordinal": int(scheduled["branch_ordinal"]),
        "task_id": "PatternLock",
        "episode": episode,
        "metadata_seed": int(source_rows[episode]["seed"]),
        "difficulty": source_rows[episode]["difficulty"],
        "rollout_seed": seed,
        "condition": contract.CONDITION,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "outcome": outcome,
        "success": outcome == "success",
        "technical_error": technical_error,
        "memory_receipt": predictor.receipt,
        "progress_trace": [] if predictor.follower is None else predictor.follower.trace,
        "policy_checkpoint": config["model"]["policy_checkpoint"],
        "policy_seed": seed,
        "oracle_subgoal_access_count": 0,
        "hidden_state_access_count": 0,
        "outcome_access_for_model_input_count": 0,
    }


def run(
    *,
    config_path: Path,
    freeze_path: Path,
    preflight_path: Path,
    run_root: Path,
    output_path: Path,
    rollout_seed: int,
    port: int,
) -> dict[str, Any]:
    if rollout_seed not in contract.ROLLOUT_SEEDS:
        raise ValueError(f"rollout seed must be one of {contract.ROLLOUT_SEEDS}")
    config, freeze, preflight = verify(config_path, freeze_path, preflight_path)
    source_rows = {int(row["episode"]): row for row in preflight["source_rows"]}
    condition_rows = {int(row["episode"]): row["conditions"] for row in preflight["condition_rows"]}
    if output_path.exists():
        persisted = contract.read_json(output_path)
        if not (
            persisted.get("protocol_sha256") == contract.file_sha256(config_path)
            and persisted.get("freeze_sha256") == contract.file_sha256(freeze_path)
            and persisted.get("preflight_sha256") == contract.file_sha256(preflight_path)
        ):
            raise ValueError("persisted official-test result belongs to another boundary")
        branches = list(persisted.get("branches", []))
    else:
        branches = []
    completed = {contract.key(row) for row in branches}
    scheduled_rows = [row for row in config["schedule"] if int(row["rollout_seed"]) == rollout_seed]
    for scheduled in scheduled_rows:
        branch_key = contract.key(scheduled)
        if branch_key in completed:
            continue
        branch = run_branch(
            config=config,
            scheduled=scheduled,
            source_rows=source_rows,
            condition_rows=condition_rows,
            run_root=run_root,
            port=port,
        )
        branches.append(branch)
        completed.add(branch_key)
        branches.sort(key=lambda row: int(row["branch_ordinal"]))
        partial = {
            "schema_version": "rosclaw.patternlock_official_test_selective_result.v1",
            "protocol_id": contract.PROTOCOL_ID,
            "generated_at": datetime.now().astimezone().isoformat(),
            "status": "RUNNING_PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1",
            "protocol_path": str(config_path),
            "protocol_sha256": contract.file_sha256(config_path),
            "freeze_path": str(freeze_path),
            "freeze_sha256": contract.file_sha256(freeze_path),
            "preflight_path": str(preflight_path),
            "preflight_sha256": contract.file_sha256(preflight_path),
            "registry_path": str(contract.REGISTRY_PATH),
            "registry_sha256": contract.file_sha256(contract.REGISTRY_PATH),
            "branches": branches,
            "completed_branch_count": len(branches),
            "expected_branch_count": 150,
            "metrics": None,
            "claim_boundary": config["claim_boundary"],
        }
        contract.atomic_json(output_path, partial)

    branches.sort(key=lambda row: int(row["branch_ordinal"]))
    metrics = contract.analyze_branches(config, branches) if len(branches) == 150 else None
    status = metrics["decision"] if metrics else "RUNNING_PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1"
    result = {
        "schema_version": "rosclaw.patternlock_official_test_selective_result.v1",
        "protocol_id": contract.PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": status,
        "protocol_path": str(config_path),
        "protocol_sha256": contract.file_sha256(config_path),
        "freeze_path": str(freeze_path),
        "freeze_sha256": contract.file_sha256(freeze_path),
        "preflight_path": str(preflight_path),
        "preflight_sha256": contract.file_sha256(preflight_path),
        "registry_path": str(contract.REGISTRY_PATH),
        "registry_sha256": contract.file_sha256(contract.REGISTRY_PATH),
        "branches": branches,
        "completed_branch_count": len(branches),
        "expected_branch_count": 150,
        "metrics": metrics,
        "claim_boundary": config["claim_boundary"],
    }
    contract.atomic_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=contract.DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=contract.DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=contract.DEFAULT_PREFLIGHT)
    parser.add_argument("--run-root", type=Path, default=contract.DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=contract.DEFAULT_RESULT)
    parser.add_argument("--rollout-seed", type=int, required=True)
    parser.add_argument("--port", type=int, default=8324)
    args = parser.parse_args()
    result = run(
        config_path=args.config.resolve(),
        freeze_path=args.freeze.resolve(),
        preflight_path=args.preflight.resolve(),
        run_root=args.run_root.resolve(),
        output_path=args.output.resolve(),
        rollout_seed=args.rollout_seed,
        port=args.port,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "completed_branch_count": result["completed_branch_count"],
                "metrics": result["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if result["metrics"] is None:
        return 0
    return 0 if result["metrics"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
