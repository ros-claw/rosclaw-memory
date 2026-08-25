#!/usr/bin/env python3
"""Run the frozen 24x3 generated-seed PatternLock V11 replication."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import prepare_structured_trajectory_patternlock_blind_replication_v11 as prep  # noqa: E402
import run_structured_trajectory_closed_loop_patternlock_screen_v9 as v9  # noqa: E402
from rosclaw.memory_research.content import patternlock_blind_replication_cohort_v11 as cohort  # noqa: E402
from rosclaw.memory_research.content.patternlock_blind_runtime_bound_v11 import patternlock_blind_context  # noqa: E402


PROTOCOL_ID = prep.PROTOCOL_ID
CONDITIONS = cohort.CONDITIONS
EPISODES = tuple(range(cohort.EPISODE_COUNT))
DEFAULT_CONFIG = prep.DEFAULT_CONFIG
DEFAULT_FREEZE = prep.DEFAULT_FREEZE
DEFAULT_PREFLIGHT = prep.DEFAULT_OUTPUT
DEFAULT_RUN_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_BLIND_REPLICATION_V11.json"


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


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 1.0]
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def verify(config_path: Path, freeze_path: Path, preflight_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    schedule = [key(row) for row in config["schedule"]]
    expected = {("PatternLock", episode, condition) for episode in EPISODES for condition in CONDITIONS}
    sha = v9.base.pilot.file_sha256
    if not (
        config.get("protocol_id") == PROTOCOL_ID
        and tuple(config.get("conditions", [])) == CONDITIONS
        and len(schedule) == 72 and len(set(schedule)) == 72 and set(schedule) == expected
        and freeze.get("status") == "FROZEN_BEFORE_SELECTED_SOURCE_PIXELS_OR_POLICY_OUTCOMES"
        and freeze.get("protocol_sha256") == sha(config_path)
        and freeze.get("selected_source_resets_before_freeze") == 0
        and freeze.get("selected_source_pixels_before_freeze") == 0
        and freeze.get("exact_v11_policy_outcomes_before_freeze") == 0
        and freeze.get("post_v10_algorithm_or_threshold_changes") == 0
        and preflight.get("valid") is True and preflight.get("policy_execution_authorized") is True
        and preflight.get("protocol_sha256") == sha(config_path)
        and preflight.get("freeze_sha256") == sha(freeze_path)
        and preflight.get("scope_receipt", {}).get("exact_v11_policy_outcomes_observed") == 0
    ):
        raise ValueError("PatternLock V11 frozen boundary differs")
    for name, binding in freeze["bindings"].items():
        path = resolve(binding["path"])
        if not path.is_file() or sha(path) != binding["sha256"]:
            raise ValueError(f"PatternLock V11 binding differs: {name}/{path}")
    return config, freeze, preflight


class PatternLockBlindPredictor(v9.StructuredTrajectoryPredictor):
    def _condition_events(self, live_events: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], str, int]:
        if self.condition == CONDITIONS[0]:
            return prep.reordinal(live_events), "active_session_ordered_public_rgb_events", self.episode
        if self.condition == CONDITIONS[1]:
            return prep.reordinal(list(reversed(live_events))), "active_session_reversed_public_rgb_events_control", self.episode
        if self.condition == CONDITIONS[2]:
            source_episode = cohort.wrong_episode(self.episode)
            return prep.reordinal(self.source_rows[source_episode]["event_records"]), "preregistered_plus7_session_public_rgb_events_control", source_episode
        raise ValueError(f"unsupported PatternLock V11 condition: {self.condition}")


def run_branch(*, config: dict[str, Any], scheduled: dict[str, Any], source_rows: dict[int, dict[str, Any]], condition_rows: dict[int, dict[str, Any]], run_root: Path) -> dict[str, Any]:
    task, episode, condition = key(scheduled)
    branch_dir = run_root / task / f"episode_{episode:03d}" / condition
    branch_dir.mkdir(parents=True, exist_ok=False)
    predictor = PatternLockBlindPredictor(
        config=config, condition=condition, episode=episode,
        source_row=source_rows[episode], source_rows=source_rows,
        expected=condition_rows[episode][condition],
    )
    execution = config["execution"]
    args = v9.base.pilot.official_eval.Args(
        host="127.0.0.1", port=int(config["model"]["policy_port"]),
        obs_horizon=int(execution["action_chunk_horizon"]), max_steps=int(execution["maximum_steps_per_branch"]),
        save_dir=str(branch_dir), overwrite=False, use_history=True,
        policy_name=f"patternlock_v11_{episode}_{condition}", model_seed=int(config["model"]["policy_seed"]),
        model_ckpt_id=79999, subgoal_type="grounded_subgoal", dataset=config["selection_boundary"]["logical_split"],
    )
    evaluator = v9.base.pilot.official_eval.EpisodeEvaluator(args, branch_dir)
    env_runner = v9.base.pilot.EnvRunner(task, branch_dir / "videos", max_steps=int(execution["maximum_steps_per_branch"]), dataset=config["selection_boundary"]["logical_split"])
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
        "task_id": task, "episode": episode, "seed": source_rows[episode]["seed"], "difficulty": source_rows[episode]["difficulty"],
        "condition": condition, "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(), "outcome": outcome, "success": outcome == "success",
        "technical_error": error, "memory_receipt": predictor.receipt,
        "progress_trace": [] if predictor.follower is None else predictor.follower.trace,
        "policy_checkpoint": config["model"]["policy_checkpoint"], "policy_seed": config["model"]["policy_seed"],
        "oracle_subgoal_access_count": 0, "hidden_state_access_count": 0, "outcome_access_for_model_input_count": 0,
    }


def paired(by_key: dict[tuple[str, int, str], dict[str, Any]], control: str) -> dict[str, Any]:
    rescues = harms = 0
    rows: list[dict[str, Any]] = []
    for episode in EPISODES:
        correct = bool(by_key[("PatternLock", episode, CONDITIONS[0])]["success"])
        negative = bool(by_key[("PatternLock", episode, control)]["success"])
        rescue, harm = correct and not negative, negative and not correct
        rescues += int(rescue); harms += int(harm)
        rows.append({"episode": episode, "correct": int(correct), "control": int(negative), "rescue": rescue, "harm": harm})
    return {"control_condition": control, "rescues": rescues, "harms": harms, "discordant": rescues + harms, "one_sided_exact_pvalue": one_sided_exact(rescues, harms), "paired_rows": rows}


def evaluate(config: dict[str, Any], branches: list[dict[str, Any]]) -> dict[str, Any]:
    schedule = [key(row) for row in config["schedule"]]
    by_key = {key(row): row for row in branches}
    complete = (
        len(branches) == 72
        and len(by_key) == 72
        and [key(row) for row in branches] == schedule
        and all(row.get("technical_error") is None for row in branches)
        and all(row.get("outcome") in {"success", "fail", "timeout"} for row in branches)
    )
    zero_forbidden = complete and all(
        row.get("oracle_subgoal_access_count") == row.get("hidden_state_access_count") == row.get("outcome_access_for_model_input_count") == 0
        and row.get("memory_receipt", {}).get("forbidden_model_input_access_count") == 0
        and row.get("memory_receipt", {}).get("compiler_receipt", {}).get("forbidden_input_access_count") == 0
        for row in branches
    )
    successes = {condition: sum(int(bool(by_key[("PatternLock", episode, condition)]["success"])) for episode in EPISODES) for condition in CONDITIONS} if complete else {condition: 0 for condition in CONDITIONS}
    correct, reversed_count, wrong_count = (successes[value] for value in CONDITIONS)
    versus_reversed = paired(by_key, CONDITIONS[1]) if complete else {"rescues": 0, "harms": 0, "one_sided_exact_pvalue": 1.0, "paired_rows": [], "control_condition": CONDITIONS[1], "discordant": 0}
    versus_wrong = paired(by_key, CONDITIONS[2]) if complete else {"rescues": 0, "harms": 0, "one_sided_exact_pvalue": 1.0, "paired_rows": [], "control_condition": CONDITIONS[2], "discordant": 0}
    difficulty_totals = {"easy": 12, "medium": 6, "hard": 6}
    correct_by_difficulty = {
        difficulty: sum(int(bool(by_key[("PatternLock", episode, CONDITIONS[0])]["success"])) for episode in EPISODES if by_key[("PatternLock", episode, CONDITIONS[0])].get("difficulty") == difficulty)
        for difficulty in difficulty_totals
    } if complete else {difficulty: 0 for difficulty in difficulty_totals}
    checks = {
        "S0_ALL_72_BRANCHES_TECHNICALLY_COMPLETE": complete,
        "S1_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": zero_forbidden,
        "S2_CORRECT_AT_LEAST_20_OF_24": correct >= 20,
        "S3_REVERSED_AT_MOST_4_OF_24": reversed_count <= 4,
        "S4_WRONG_SESSION_AT_MOST_4_OF_24": wrong_count <= 4,
        "S5_CORRECT_MINUS_REVERSED_AT_LEAST_16": correct - reversed_count >= 16,
        "S6_CORRECT_MINUS_WRONG_AT_LEAST_16": correct - wrong_count >= 16,
        "S7_CORRECT_VS_REVERSED_RESCUES_AT_LEAST_18_HARMS_AT_MOST_2_P_AT_MOST_0_005": versus_reversed["rescues"] >= 18 and versus_reversed["harms"] <= 2 and versus_reversed["one_sided_exact_pvalue"] <= 0.005,
        "S8_CORRECT_VS_WRONG_RESCUES_AT_LEAST_18_HARMS_AT_MOST_2_P_AT_MOST_0_005": versus_wrong["rescues"] >= 18 and versus_wrong["harms"] <= 2 and versus_wrong["one_sided_exact_pvalue"] <= 0.005,
        "S9_DIFFICULTY_FLOORS_EASY10_MEDIUM5_HARD5": correct_by_difficulty["easy"] >= 10 and correct_by_difficulty["medium"] >= 5 and correct_by_difficulty["hard"] >= 5,
    }
    passed = all(checks.values())
    strong = passed and correct >= 22 and reversed_count <= 2 and wrong_count <= 2 and versus_reversed["harms"] == 0 and versus_wrong["harms"] == 0 and versus_reversed["one_sided_exact_pvalue"] <= 0.001 and versus_wrong["one_sided_exact_pvalue"] <= 0.001
    stopped = complete and (not zero_forbidden or correct <= 14 or reversed_count >= correct or wrong_count >= correct)
    decision = "ADVANCE_PATTERNLOCK_V11_TO_PUBLICATION_EVIDENCE_PACKAGE" if strong else "PASS_PATTERNLOCK_V11_PUBLICATION_REPLICATION" if passed else "STOP_PATTERNLOCK_V11_PUBLICATION_REPLICATION" if stopped else "INCONCLUSIVE_PATTERNLOCK_V11_PUBLICATION_REPLICATION"
    return {
        "successes": successes, "success_rates": {condition: count / 24 for condition, count in successes.items()},
        "success_rate_wilson_95": {condition: wilson(count, 24) for condition, count in successes.items()},
        "correct_minus_reversed_successes": correct - reversed_count, "correct_minus_wrong_successes": correct - wrong_count,
        "paired_correct_vs_reversed": versus_reversed, "paired_correct_vs_wrong_session": versus_wrong,
        "correct_successes_by_difficulty": correct_by_difficulty, "difficulty_denominators": difficulty_totals,
        "checks": checks, "decision": decision, "publication_replication_gate_passed": passed,
        "strong_replication_gate_passed": strong, "publication_evidence_package_authorized": strong,
        "official_test_authorized": False, "whole_benchmark_leaderboard_claim_authorized": False,
    }


def run(config_path: Path, freeze_path: Path, preflight_path: Path, run_root: Path, output_path: Path) -> dict[str, Any]:
    config, freeze, preflight = verify(config_path, freeze_path, preflight_path)
    if output_path.exists() or output_path.with_suffix(".SEAL.json").exists():
        raise FileExistsError("PatternLock V11 result already exists")
    source_rows = {int(row["episode"]): row for row in preflight["source_rows"]}
    condition_rows = {int(row["episode"]): row["conditions"] for row in preflight["condition_rows"]}
    progress_path = run_root / "progress.json"
    branches: list[dict[str, Any]] = []
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("protocol_sha256") != v9.base.pilot.file_sha256(config_path):
            raise ValueError("PatternLock V11 progress belongs to another protocol")
        branches = list(progress["branches"])
    schedule = [key(row) for row in config["schedule"]]
    if [key(row) for row in branches] != schedule[:len(branches)]:
        raise ValueError("PatternLock V11 progress is not a frozen schedule prefix")
    metadata_path = resolve(config["metadata_binding"]["path"])
    with patternlock_blind_context(metadata_path.parent, expected_metadata_sha256=config["metadata_binding"]["sha256"]) as runtime_receipt:
        from robomme.env_record_wrapper import episode_config_resolver

        original = v9.base.pilot.official_env_runner.BenchmarkEnvBuilder
        v9.base.pilot.official_env_runner.BenchmarkEnvBuilder = episode_config_resolver.BenchmarkEnvBuilder
        runtime_receipt.update({"formal_policy_execution": True, "external_vlm_loaded": False, "subgoal_source": "frozen_v9_structured_public_rgb_trajectory_v1", "generated_seed_replication": True})
        try:
            for scheduled in config["schedule"][len(branches):]:
                branch = run_branch(config=config, scheduled=scheduled, source_rows=source_rows, condition_rows=condition_rows, run_root=run_root)
                branch_dir = run_root / branch["task_id"] / f"episode_{branch['episode']:03d}" / branch["condition"]
                v9.base.pilot.atomic_json(branch_dir / "branch_receipt.json", branch)
                branches.append(branch)
                v9.base.pilot.atomic_json(progress_path, {"schema_version": "rosclaw.structured_trajectory_patternlock_blind_replication_progress.v11", "protocol_id": PROTOCOL_ID, "protocol_sha256": v9.base.pilot.file_sha256(config_path), "completed_branch_count": len(branches), "scheduled_branch_count": 72, "branches": branches})
                print(f"[patternlock-v11 {len(branches)}/72] episode={branch['episode']} condition={branch['condition']}: {branch['outcome']}", flush=True)
        finally:
            v9.base.pilot.official_env_runner.BenchmarkEnvBuilder = original
    evaluation = evaluate(config, branches)
    checks, decision = evaluation.pop("checks"), evaluation.pop("decision")
    result = {
        "schema_version": "rosclaw.structured_trajectory_patternlock_blind_replication_result.v11", "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(), "status": decision,
        "protocol_path": str(config_path), "protocol_sha256": v9.base.pilot.file_sha256(config_path),
        "freeze_path": str(freeze_path), "freeze_sha256": v9.base.pilot.file_sha256(freeze_path),
        "preflight_path": str(preflight_path), "preflight_sha256": v9.base.pilot.file_sha256(preflight_path),
        "runner_path": str(Path(__file__).resolve()), "runner_sha256": v9.base.pilot.file_sha256(Path(__file__).resolve()),
        "runtime_receipt": runtime_receipt, "branches": branches, "metrics": evaluation, "checks": checks,
        "decision": decision, "claim_boundary": config["claim_boundary"]
    }
    v9.base.pilot.atomic_json(output_path, result)
    v9.base.pilot.atomic_json(output_path.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.result_seal.v1", "protocol_id": PROTOCOL_ID,
        "result_path": str(output_path), "result_sha256": v9.base.pilot.file_sha256(output_path),
        "decision": decision, "publication_replication_gate_passed": evaluation["publication_replication_gate_passed"],
        "strong_replication_gate_passed": evaluation["strong_replication_gate_passed"],
        "publication_evidence_package_authorized": evaluation["publication_evidence_package_authorized"],
        "official_test_authorized": False, "whole_benchmark_leaderboard_claim_authorized": False
    })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG); parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT); parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT); args = parser.parse_args()
    result = run(args.config.resolve(), args.freeze.resolve(), args.preflight.resolve(), args.run_root.resolve(), args.output.resolve())
    print(json.dumps({"status": result["status"], "metrics": result["metrics"], "checks": result["checks"]}, indent=2))
    return 0 if result["status"].startswith(("PASS_", "ADVANCE_")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
