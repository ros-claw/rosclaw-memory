#!/usr/bin/env python3
"""Independently validate V12 with the frozen V11 audit engine and V12 statistics."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import run_structured_trajectory_patternlock_hard_confirmation_v12 as runner  # noqa: E402
import validate_structured_trajectory_patternlock_blind_replication_v11 as engine  # noqa: E402


PROTOCOL_ID = runner.PROTOCOL_ID
DEFAULT_CONFIG = runner.DEFAULT_CONFIG
DEFAULT_FREEZE = runner.DEFAULT_FREEZE
DEFAULT_PREFLIGHT = runner.DEFAULT_PREFLIGHT
DEFAULT_RESULT = runner.DEFAULT_OUTPUT
DEFAULT_RUN_ROOT = runner.DEFAULT_RUN_ROOT
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12_VALIDATION.json"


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


def paired(by_key: dict[tuple[str, int, str], dict[str, Any]], control: str) -> dict[str, Any]:
    rescues = harms = 0
    rows: list[dict[str, Any]] = []
    for episode in runner.EPISODES:
        correct = bool(by_key[("PatternLock", episode, runner.CONDITIONS[0])]["success"])
        negative = bool(by_key[("PatternLock", episode, control)]["success"])
        rescue, harm = correct and not negative, negative and not correct
        rescues += int(rescue); harms += int(harm)
        rows.append({"episode": episode, "correct": int(correct), "control": int(negative), "rescue": rescue, "harm": harm})
    return {"control_condition": control, "rescues": rescues, "harms": harms, "discordant": rescues + harms, "one_sided_exact_pvalue": one_sided_exact(rescues, harms), "paired_rows": rows}


def recompute(config: dict[str, Any], branches: list[dict[str, Any]]):
    schedule = [key(row) for row in config["schedule"]]
    by_key = {key(row): row for row in branches}
    complete = len(branches) == 72 and len(by_key) == 72 and [key(row) for row in branches] == schedule and all(row.get("technical_error") is None and row.get("outcome") in {"success", "fail", "timeout"} for row in branches)
    zero_forbidden = complete and all(
        row.get("oracle_subgoal_access_count") == 0 and row.get("hidden_state_access_count") == 0 and row.get("outcome_access_for_model_input_count") == 0
        and row.get("memory_receipt", {}).get("forbidden_model_input_access_count") == 0
        and row.get("memory_receipt", {}).get("compiler_receipt", {}).get("forbidden_input_access_count") == 0
        for row in branches
    )
    successes = {condition: sum(int(bool(by_key[("PatternLock", episode, condition)]["success"])) for episode in runner.EPISODES) for condition in runner.CONDITIONS} if complete else {condition: 0 for condition in runner.CONDITIONS}
    correct, reversed_count, wrong_count = (successes[value] for value in runner.CONDITIONS)
    empty = lambda control: {"control_condition": control, "rescues": 0, "harms": 0, "discordant": 0, "one_sided_exact_pvalue": 1.0, "paired_rows": []}
    versus_reversed = paired(by_key, runner.CONDITIONS[1]) if complete else empty(runner.CONDITIONS[1])
    versus_wrong = paired(by_key, runner.CONDITIONS[2]) if complete else empty(runner.CONDITIONS[2])
    checks = {
        "S0_ALL_72_HARD_BRANCHES_TECHNICALLY_COMPLETE": complete,
        "S1_ZERO_FORBIDDEN_MODEL_INPUT_ACCESS": zero_forbidden,
        "S2_HARD_CORRECT_AT_LEAST_16_OF_24": correct >= 16,
        "S3_HARD_REVERSED_AT_MOST_4_OF_24": reversed_count <= 4,
        "S4_HARD_WRONG_SESSION_AT_MOST_4_OF_24": wrong_count <= 4,
        "S5_HARD_CORRECT_MINUS_REVERSED_AT_LEAST_12": correct - reversed_count >= 12,
        "S6_HARD_CORRECT_MINUS_WRONG_AT_LEAST_12": correct - wrong_count >= 12,
        "S7_VS_REVERSED_RESCUES_AT_LEAST_15_HARMS_AT_MOST_2_P_AT_MOST_0_005": versus_reversed["rescues"] >= 15 and versus_reversed["harms"] <= 2 and versus_reversed["one_sided_exact_pvalue"] <= 0.005,
        "S8_VS_WRONG_RESCUES_AT_LEAST_15_HARMS_AT_MOST_2_P_AT_MOST_0_005": versus_wrong["rescues"] >= 15 and versus_wrong["harms"] <= 2 and versus_wrong["one_sided_exact_pvalue"] <= 0.005,
    }
    passed = all(checks.values())
    strong = passed and correct >= 18 and reversed_count <= 2 and wrong_count <= 2 and versus_reversed["harms"] == 0 and versus_wrong["harms"] == 0 and versus_reversed["one_sided_exact_pvalue"] <= 0.001 and versus_wrong["one_sided_exact_pvalue"] <= 0.001
    stopped = complete and (not zero_forbidden or correct <= 10 or reversed_count >= correct or wrong_count >= correct)
    decision = "ADVANCE_PATTERNLOCK_V12_HARD_TO_PUBLICATION_EVIDENCE_PACKAGE" if strong else "PASS_PATTERNLOCK_V12_HARD_CONFIRMATION" if passed else "STOP_PATTERNLOCK_V12_HARD_CONFIRMATION" if stopped else "INCONCLUSIVE_PATTERNLOCK_V12_HARD_CONFIRMATION"
    metrics = {
        "successes": successes,
        "success_rates": {condition: count / 24 for condition, count in successes.items()},
        "success_rate_wilson_95": {condition: wilson(count, 24) for condition, count in successes.items()},
        "correct_minus_reversed_successes": correct - reversed_count,
        "correct_minus_wrong_successes": correct - wrong_count,
        "paired_correct_vs_reversed": versus_reversed,
        "paired_correct_vs_wrong_session": versus_wrong,
        "hard_confirmation_gate_passed": passed,
        "strong_hard_confirmation_gate_passed": strong,
        "publication_replication_gate_passed": passed,
        "strong_replication_gate_passed": strong,
        "publication_evidence_package_authorized": strong,
        "official_test_authorized": False,
        "whole_benchmark_leaderboard_claim_authorized": False,
    }
    return metrics, checks, decision


def configure_engine() -> None:
    runner.configure_engine()
    engine.PROTOCOL_ID = PROTOCOL_ID
    engine.CONDITIONS = runner.CONDITIONS
    engine.EPISODES = runner.EPISODES
    engine.DIFFICULTIES = tuple(["hard"] * 24)
    engine.recompute = recompute


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".SEAL.json").exists():
        raise FileExistsError(f"PatternLock V12 validation already exists: {args.output}")
    configure_engine()
    result = engine.validate(args)
    result["schema_version"] = "rosclaw.structured_trajectory_patternlock_hard_confirmation_validation.v12"
    result["status"] = "PASS_INDEPENDENT_PATTERNLOCK_V12_HARD_CONFIRMATION_VALIDATION" if result.get("valid") else "FAIL_INDEPENDENT_PATTERNLOCK_V12_HARD_CONFIRMATION_VALIDATION"
    metrics = result.get("independently_recomputed_metrics", {})
    result["adjudication"] = {
        "frozen_v11_algorithm_unchanged": result.get("valid", False),
        "all_72_hard_physical_branches_verified": result.get("valid", False) and result.get("branch_receipt_count") == 72,
        "hard_confirmation_gate_verified": result.get("valid", False) and metrics.get("hard_confirmation_gate_passed") is True,
        "strong_hard_confirmation_gate_verified": result.get("valid", False) and metrics.get("strong_hard_confirmation_gate_passed") is True,
        "publication_evidence_package_authorized": result.get("valid", False) and metrics.get("publication_evidence_package_authorized") is True,
        "official_test_not_authorized": result.get("valid", False) and metrics.get("official_test_authorized") is False,
        "whole_benchmark_leaderboard_claim_not_authorized": result.get("valid", False) and metrics.get("whole_benchmark_leaderboard_claim_authorized") is False,
    }
    result["claim_boundary"] = "Independent validation of prospective all-hard generated-seed PatternLock confirmation; not official-test, cross-task, leaderboard, real-robot, or SOTA evidence."
    engine.atomic_json(args.output, result)
    engine.atomic_json(args.output.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.validation_seal.v1", "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(), "validation_path": str(args.output.resolve()),
        "validation_sha256": engine.sha256(args.output), "valid": result.get("valid", False),
        "decision": result.get("independently_recomputed_decision"),
        "publication_evidence_package_authorized": result["adjudication"]["publication_evidence_package_authorized"],
        "official_test_authorized": False, "whole_benchmark_leaderboard_claim_authorized": False,
    })
    print(json.dumps({"status": result.get("status"), "valid": result.get("valid"), "errors": result.get("errors")}, indent=2))
    return 0 if result.get("valid") else 2


if __name__ == "__main__":
    raise SystemExit(main())
