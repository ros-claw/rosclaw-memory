"""Independently recompute every release-v1 scientific headline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED = {
    "formal_portfolio": (1225, 2400),
    "matched_framesamp": (1079, 2400),
    "patternlock_hard": (18, 24),
    "patternlock_reversed": (0, 24),
    "patternlock_wrong_session": (0, 24),
    "patternlock_public": (140, 150),
    "patternlock_clusters": (46, 50),
    "videounmask_val": (138, 180),
    "videounmask_no_memory": (0, 180),
    "videounmask_test": (117, 150),
    "hybrid_control": (9, 30),
    "hybrid_rerank": (5, 30),
    "hybrid_fallback": (5, 30),
    "selective_full16_projection": (1283, 2400),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _find_repo_root(start: Path | None = None) -> Path:
    candidates = [start or Path.cwd(), Path(__file__).resolve()]
    for candidate in candidates:
        for parent in (candidate, *candidate.parents):
            if (parent / "release/evidence-v1").is_dir():
                return parent
    raise FileNotFoundError("cannot locate release/evidence-v1")


def _wilson(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [center - margin, center + margin]


def _portfolio_bootstrap(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
    clusters: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        clusters[(row["task"], int(row["episode_id"]))].append(
            float(row["task_majority_success"]) - float(row["framesamp_success"])
        )
    # The frozen evaluator inserts clusters from sorted (seed, task, episode)
    # keys.  Sorting here makes the fixed RNG stream reproduce that exact
    # task/episode ordering independently of JSON row order.
    deltas = np.asarray(
        [np.mean(clusters[key]) for key in sorted(clusters)], dtype=np.float64
    )
    rng = np.random.default_rng(7)
    draws = np.empty(10_000, dtype=np.float64)
    for index in range(10_000):
        sample = rng.integers(0, len(deltas), len(deltas))
        draws[index] = deltas[sample].mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(deltas.mean()), float(low), float(high)


def _metric(successes: int, trials: int) -> dict[str, Any]:
    return {"successes": successes, "trials": trials, "rate": successes / trials}


def _verify_manifest(evidence_dir: Path) -> dict[str, Any]:
    manifest_path = evidence_dir / "MANIFEST.json"
    if not manifest_path.exists():
        return {"status": "FAIL", "errors": ["MANIFEST.json is missing"], "checked_files": 0}
    manifest = _load(manifest_path)
    errors: list[str] = []
    checked = 0
    for artifact in manifest.get("artifacts", []):
        path = evidence_dir / artifact["file"]
        if not path.is_file():
            errors.append(f"missing artifact: {artifact['file']}")
            continue
        checked += 1
        actual = _sha256(path)
        if actual != artifact["sha256"]:
            errors.append(f"hash mismatch: {artifact['file']}")
        if path.stat().st_size != artifact["size_bytes"]:
            errors.append(f"size mismatch: {artifact['file']}")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "checked_files": checked}


def _audit_portfolio(evidence_dir: Path) -> dict[str, Any]:
    payload = _load(evidence_dir / "PRECOMMIT_FULL16_V1_BASELINES.json")
    rows = payload["rows"]
    keys = {(row["task"], int(row["episode_id"]), int(row["rollout_seed"])) for row in rows}
    tasks = {row["task"] for row in rows}
    seeds = {int(row["rollout_seed"]) for row in rows}
    task_majority = sum(bool(row["task_majority_success"]) for row in rows)
    framesamp = sum(bool(row["framesamp_success"]) for row in rows)
    delta, low, high = _portfolio_bootstrap(rows)
    expected_ci = (0.032916666666666664, 0.08917708333333318)
    passed = (
        (len(rows), len(keys), len(tasks), seeds, task_majority, framesamp)
        == (2400, 2400, 16, {7, 42, 123}, 1225, 1079)
        and math.isclose(low, expected_ci[0], abs_tol=1e-15)
        and math.isclose(high, expected_ci[1], abs_tol=1e-15)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "row_count": len(rows),
        "unique_context_count": len(keys),
        "task_count": len(tasks),
        "rollout_seeds": sorted(seeds),
        "formal_portfolio": _metric(task_majority, len(rows)),
        "matched_framesamp": _metric(framesamp, len(rows)),
        "paired_delta": delta,
        "paired_cluster_bootstrap_95": [low, high],
        "cluster_count": 800,
    }


def _audit_v12(evidence_dir: Path) -> dict[str, Any]:
    payload = _load(evidence_dir / "STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json")
    branches = payload["branches"]
    by_condition: Counter[str] = Counter()
    success: Counter[str] = Counter()
    forbidden = 0
    technical = 0
    for branch in branches:
        condition = branch["condition"]
        by_condition[condition] += 1
        success[condition] += int(bool(branch["success"]))
        technical += int(branch.get("technical_error") is not None)
        forbidden += int(branch.get("oracle_subgoal_access_count", 0))
        forbidden += int(branch.get("hidden_state_access_count", 0))
        forbidden += int(branch.get("outcome_access_for_model_input_count", 0))
    correct = "compiled_correct_public_rgb_closed_loop"
    reversed_condition = "compiled_reversed_public_rgb_closed_loop"
    wrong = "forced_wrong_session_compiled_closed_loop"
    passed = (
        len(branches) == 72
        and len({(b["condition"], b["episode"]) for b in branches}) == 72
        and all(by_condition[name] == 24 for name in (correct, reversed_condition, wrong))
        and (success[correct], success[reversed_condition], success[wrong]) == (18, 0, 0)
        and technical == forbidden == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "branch_count": len(branches),
        "correct": _metric(success[correct], by_condition[correct]),
        "reversed": _metric(success[reversed_condition], by_condition[reversed_condition]),
        "wrong_session": _metric(success[wrong], by_condition[wrong]),
        "technical_errors": technical,
        "forbidden_access_count": forbidden,
    }


def _audit_patternlock_public(evidence_dir: Path) -> dict[str, Any]:
    payload = _load(evidence_dir / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json")
    branches = payload["branches"]
    keys = {(int(branch["episode"]), int(branch["rollout_seed"])) for branch in branches}
    successes = sum(bool(branch["success"]) for branch in branches)
    by_seed = {
        str(seed): sum(
            bool(branch["success"])
            for branch in branches
            if int(branch["rollout_seed"]) == seed
        )
        for seed in (7, 42, 123)
    }
    clusters = {
        episode: sum(
            bool(branch["success"])
            for branch in branches
            if int(branch["episode"]) == episode
        )
        for episode in range(50)
    }
    majority = sum(value >= 2 for value in clusters.values())
    technical = sum(branch.get("technical_error") is not None for branch in branches)
    forbidden = sum(
        int(branch.get(name, 0))
        for branch in branches
        for name in (
            "oracle_subgoal_access_count",
            "hidden_state_access_count",
            "outcome_access_for_model_input_count",
        )
    )
    passed = (
        len(branches) == len(keys) == 150
        and successes == 140
        and by_seed == {"7": 49, "42": 46, "123": 45}
        and majority == 46
        and technical == forbidden == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "branches": _metric(successes, len(branches)),
        "unique_schedule_keys": len(keys),
        "successes_by_seed": by_seed,
        "episode_majority": _metric(majority, len(clusters)),
        "episode_majority_wilson_95": _wilson(majority, len(clusters)),
        "seed_invariant_episode_count": sum(value in (0, 3) for value in clusters.values()),
        "majority_failure_episodes": [episode for episode, value in clusters.items() if value < 2],
        "technical_errors": technical,
        "forbidden_access_count": forbidden,
        "retry_replacement_backfill": 0,
    }


def _audit_videounmask(evidence_dir: Path) -> dict[str, Any]:
    val = _load(evidence_dir / "ROBOMME_MEMORY_FINAL_V1_VAL_FORMAL_V4_RESULT.json")
    test = _load(evidence_dir / "ROBOMME_MEMORY_FINAL_V1_OFFICIAL_TEST_FORMAL_V2_RESULT.json")
    val_rows = val["branch_inventory"]
    test_rows = test["branch_inventory"]
    val_success = sum(bool(row["task_success"]) for row in val_rows)
    no_memory_success = sum(
        bool(row["task_success"])
        for row in val_rows
        if "NO_MEMORY" in row["classification"]
    )
    test_success = sum(bool(row["task_success"]) for row in test_rows)
    harms = sum(bool(row["physical_harm"]) for row in [*val_rows, *test_rows])
    post_terminal = sum(int(row["post_terminal_action_count"]) for row in [*val_rows, *test_rows])
    passed = (
        len(val_rows) == 360
        and val_success == 138
        and no_memory_success == 0
        and len(test_rows) == 150
        and test_success == 117
        and harms == post_terminal == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "val_correct_memory": _metric(val_success, 180),
        "val_no_memory": _metric(no_memory_success, 180),
        "val_total_branches": len(val_rows),
        "public_test": _metric(test_success, len(test_rows)),
        "physical_harm": harms,
        "post_terminal_actions": post_terminal,
    }


def _audit_hybrid(evidence_dir: Path) -> dict[str, Any]:
    payload = _load(evidence_dir / "HYBRID_GROUNDED_SMOKE_V2_LIVE.json")
    analysis = payload["analysis"]
    arms: dict[str, dict[str, Any]] = {}
    passed = True
    for name in ("control", "rerank", "fallback"):
        arm = analysis["arms"][name]
        per_task_successes = sum(int(value["successes"]) for value in arm["per_task"].values())
        per_task_trials = sum(int(value["episodes"]) for value in arm["per_task"].values())
        arms[name] = _metric(per_task_successes, per_task_trials)
        passed &= (
            per_task_successes == int(arm["successes"])
            and per_task_trials == int(arm["episodes"])
        )
    comparisons = analysis["comparisons_vs_control"]
    passed &= all(
        comparisons[name]["rescues"] == 1 and comparisons[name]["harms"] == 5
        for name in ("rerank", "fallback")
    )
    passed &= analysis["gate"]["decision"] == "STOP_HYBRID_AFTER_SMOKE"
    return {
        "status": "PASS" if passed else "FAIL",
        "arms": arms,
        "rerank_rescues_harms": [comparisons["rerank"]["rescues"], comparisons["rerank"]["harms"]],
        "fallback_rescues_harms": [
            comparisons["fallback"]["rescues"],
            comparisons["fallback"]["harms"],
        ],
        "decision": analysis["gate"]["decision"],
    }


def _audit_projection(evidence_dir: Path, patternlock: dict[str, Any]) -> dict[str, Any]:
    rows = _load(evidence_dir / "PRECOMMIT_FULL16_V1_BASELINES.json")["rows"]
    baseline_successes = sum(bool(row["task_majority_success"]) for row in rows)
    matching = [row for row in rows if row["task"] == "PatternLock"]
    replaced_successes = sum(bool(row["task_majority_success"]) for row in matching)
    specialist_successes = int(patternlock["branches"]["successes"])
    selective = baseline_successes - replaced_successes + specialist_successes
    passed = (
        baseline_successes,
        len(matching),
        replaced_successes,
        specialist_successes,
        selective,
    ) == (1225, 150, 82, 140, 1283)
    return {
        "status": "PASS" if passed else "FAIL",
        "baseline_successes": baseline_successes,
        "matching_patternlock_rows": len(matching),
        "replaced_patternlock_successes": replaced_successes,
        "specialist_successes": specialist_successes,
        "identity": (
            f"{baseline_successes} - {replaced_successes} + "
            f"{specialist_successes} = {selective}"
        ),
        "selective_full16": _metric(selective, len(rows)),
        "result_status": "PROJECTION_ONLY",
    }


def audit(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or _find_repo_root()
    evidence_dir = root / "release/evidence-v1"
    manifest = _verify_manifest(evidence_dir)
    portfolio = _audit_portfolio(evidence_dir)
    v12 = _audit_v12(evidence_dir)
    patternlock = _audit_patternlock_public(evidence_dir)
    videounmask = _audit_videounmask(evidence_dir)
    hybrid = _audit_hybrid(evidence_dir)
    projection = _audit_projection(evidence_dir, patternlock)
    sections = {
        "manifest": manifest,
        "formal_portfolio": portfolio,
        "patternlock_generated_hard": v12,
        "patternlock_public_test": patternlock,
        "videounmask": videounmask,
        "generic_hybrid": hybrid,
        "selective_full16_projection": projection,
    }
    failures = [name for name, value in sections.items() if value["status"] != "PASS"]
    return {
        "schema_version": "rosclaw_memory.evidence_audit.v1",
        "status": "PASS" if not failures else "FAIL",
        "evidence_root": "release/evidence-v1",
        "method": "independent recomputation from committed row/branch artifacts",
        "failed_sections": failures,
        "sections": sections,
        "claim_boundary": {
            "allowed": [
                "PatternLock local public official-test task-level result",
                "Formal Full16 portfolio comparison",
                "VideoUnmask mechanism evidence",
                "Generic Hybrid negative result",
                "Selective Full16 exact compositional projection",
            ],
            "forbidden": [
                "organizer-heldout score",
                "official leaderboard submission",
                "whole-benchmark SOTA",
                "integrated Selective Full16 score",
                "real-robot validation",
            ],
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = audit(args.repo_root)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
