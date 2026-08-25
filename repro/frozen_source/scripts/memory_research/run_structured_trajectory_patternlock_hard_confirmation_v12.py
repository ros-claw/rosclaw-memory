#!/usr/bin/env python3
"""Run the frozen V12 24x3 hard-only PatternLock confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path[:0] = [str(ROOT / "scripts/memory_research"), str(ROOT / "rosclaw/src")]

import prepare_structured_trajectory_patternlock_hard_confirmation_v12 as prep  # noqa: E402
import run_structured_trajectory_patternlock_blind_replication_v11 as engine  # noqa: E402
from rosclaw.memory_research.content import patternlock_hard_confirmation_cohort_v12 as cohort  # noqa: E402
from rosclaw.memory_research.content.patternlock_hard_runtime_bound_v12 import patternlock_hard_context  # noqa: E402


PROTOCOL_ID = prep.PROTOCOL_ID
CONDITIONS = cohort.CONDITIONS
EPISODES = tuple(range(24))
DEFAULT_CONFIG = prep.DEFAULT_CONFIG
DEFAULT_FREEZE = prep.DEFAULT_FREEZE
DEFAULT_PREFLIGHT = prep.DEFAULT_OUTPUT
DEFAULT_RUN_ROOT = ROOT / f"runs/memory_research/{PROTOCOL_ID}"
DEFAULT_OUTPUT = ROOT / "reports/memory_research/STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json"


def key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return str(row["task_id"]), int(row["episode"]), str(row["condition"])


def paired(by_key: dict[tuple[str, int, str], dict[str, Any]], control: str) -> dict[str, Any]:
    rescues = harms = 0
    rows: list[dict[str, Any]] = []
    for episode in EPISODES:
        correct = bool(by_key[("PatternLock", episode, CONDITIONS[0])]["success"])
        negative = bool(by_key[("PatternLock", episode, control)]["success"])
        rescue, harm = correct and not negative, negative and not correct
        rescues += int(rescue); harms += int(harm)
        rows.append({"episode": episode, "correct": int(correct), "control": int(negative), "rescue": rescue, "harm": harm})
    return {"control_condition": control, "rescues": rescues, "harms": harms, "discordant": rescues + harms, "one_sided_exact_pvalue": engine.one_sided_exact(rescues, harms), "paired_rows": rows}


def evaluate(config: dict[str, Any], branches: list[dict[str, Any]]) -> dict[str, Any]:
    schedule = [key(row) for row in config["schedule"]]
    by_key = {key(row): row for row in branches}
    complete = len(branches) == 72 and len(by_key) == 72 and [key(row) for row in branches] == schedule and all(row.get("technical_error") is None and row.get("outcome") in {"success", "fail", "timeout"} for row in branches)
    zero_forbidden = complete and all(
        row.get("oracle_subgoal_access_count") == row.get("hidden_state_access_count") == row.get("outcome_access_for_model_input_count") == 0
        and row.get("memory_receipt", {}).get("forbidden_model_input_access_count") == 0
        and row.get("memory_receipt", {}).get("compiler_receipt", {}).get("forbidden_input_access_count") == 0
        for row in branches
    )
    successes = {condition: sum(int(bool(by_key[("PatternLock", episode, condition)]["success"])) for episode in EPISODES) for condition in CONDITIONS} if complete else {condition: 0 for condition in CONDITIONS}
    correct, reversed_count, wrong_count = (successes[value] for value in CONDITIONS)
    empty = lambda control: {"control_condition": control, "rescues": 0, "harms": 0, "discordant": 0, "one_sided_exact_pvalue": 1.0, "paired_rows": []}
    versus_reversed = paired(by_key, CONDITIONS[1]) if complete else empty(CONDITIONS[1])
    versus_wrong = paired(by_key, CONDITIONS[2]) if complete else empty(CONDITIONS[2])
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
    return {
        "successes": successes,
        "success_rates": {condition: count / 24 for condition, count in successes.items()},
        "success_rate_wilson_95": {condition: engine.wilson(count, 24) for condition, count in successes.items()},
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
        "checks": checks,
        "decision": decision,
    }


def configure_engine() -> None:
    prep.configure_engine()
    engine.PROTOCOL_ID = PROTOCOL_ID
    engine.CONDITIONS = CONDITIONS
    engine.EPISODES = EPISODES
    engine.prep = prep
    engine.cohort = cohort
    engine.patternlock_blind_context = patternlock_hard_context
    engine.evaluate = evaluate


def run(config_path: Path, freeze_path: Path, preflight_path: Path, run_root: Path, output_path: Path) -> dict[str, Any]:
    configure_engine()
    result = engine.run(config_path, freeze_path, preflight_path, run_root, output_path)
    result["schema_version"] = "rosclaw.structured_trajectory_patternlock_hard_confirmation_result.v12"
    result["execution_adapter_path"] = str(Path(__file__).resolve())
    result["execution_adapter_sha256"] = engine.v9.base.pilot.file_sha256(Path(__file__).resolve())
    result["adaptation_disclosure"] = "V12 reuses the exact frozen V11 physical execution engine and changes only the frozen all-hard cohort, schedule, port, and preregistered V12 adjudication."
    engine.v9.base.pilot.atomic_json(output_path, result)
    metrics = result["metrics"]
    engine.v9.base.pilot.atomic_json(output_path.with_suffix(".SEAL.json"), {
        "schema_version": "rosclaw.result_seal.v1", "protocol_id": PROTOCOL_ID,
        "result_path": str(output_path), "result_sha256": engine.v9.base.pilot.file_sha256(output_path),
        "decision": result["decision"], "publication_replication_gate_passed": metrics["publication_replication_gate_passed"],
        "strong_replication_gate_passed": metrics["strong_replication_gate_passed"],
        "hard_confirmation_gate_passed": metrics["hard_confirmation_gate_passed"],
        "strong_hard_confirmation_gate_passed": metrics["strong_hard_confirmation_gate_passed"],
        "publication_evidence_package_authorized": metrics["publication_evidence_package_authorized"],
        "official_test_authorized": False, "whole_benchmark_leaderboard_claim_authorized": False,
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
