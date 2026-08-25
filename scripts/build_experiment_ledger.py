#!/usr/bin/env python3
"""Generate the sole release-v1 experiment ledger from the independent audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def ref(evidence: Path, name: str) -> str:
    return sha256(evidence / name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.repo_root.resolve()
    evidence = root / "release/evidence-v1"
    audit = load(root / "artifacts/evidence/audit_all.json")
    if audit["status"] != "PASS":
        raise SystemExit("refusing to build ledger from a failed evidence audit")
    sections = audit["sections"]
    public_result = load(evidence / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json")
    public_validation = load(evidence / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json")
    public_freeze = load(evidence / "patternlock_official_test_selective_v1r1.FROZEN.json")
    v12_result = load(evidence / "STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json")
    v12_freeze = load(evidence / "structured_trajectory_patternlock_hard_confirmation_v12.FROZEN.json")
    video_val = load(evidence / "ROBOMME_MEMORY_FINAL_V1_VAL_FORMAL_V4_RESULT.json")
    video_test = load(evidence / "ROBOMME_MEMORY_FINAL_V1_OFFICIAL_TEST_FORMAL_V2_RESULT.json")
    hybrid = load(evidence / "HYBRID_GROUNDED_SMOKE_V2_LIVE.json")
    portfolio = sections["formal_portfolio"]
    patternlock = sections["patternlock_public_test"]
    v12 = sections["patternlock_generated_hard"]
    video = sections["videounmask"]
    hybrid_audit = sections["generic_hybrid"]
    projection = sections["selective_full16_projection"]
    projection_stats = public_validation["selective_full16_projection"]

    common_forbidden = [
        "organizer-heldout score",
        "official leaderboard placement",
        "whole-benchmark SOTA",
        "real-robot validation",
    ]
    experiments: list[dict[str, Any]] = [
        {
            "experiment_id": "formal_full16_portfolio_v1",
            "question": "Does a frozen task-majority portfolio outperform matched FrameSamp?",
            "task": "RoboMME Full16",
            "dataset_split": "public test",
            "episodes": "16 tasks x 50 episodes",
            "rollout_seeds": [7, 42, 123],
            "algorithm_frozen_at": load(evidence / "PRECOMMIT_FULL16_V1_BASELINES.json")["sealed_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": None,
            "baseline": "matched FrameSamp",
            "treatment": "frozen task-majority portfolio",
            "successes": portfolio["formal_portfolio"]["successes"],
            "trials": portfolio["formal_portfolio"]["trials"],
            "cluster_unit": "task x episode after averaging three policy seeds",
            "confidence_interval": portfolio["paired_cluster_bootstrap_95"],
            "negative_controls": [],
            "harm": None,
            "technical_errors": 0,
            "timeouts": 0,
            "result_status": "ESTABLISHED",
            "authorized_claims": ["51.04% formal portfolio", "44.96% matched FrameSamp", "+6.08pp with CI strictly above zero"],
            "forbidden_claims": common_forbidden,
            "protocol_sha256": load(evidence / "PRECOMMIT_FULL16_V1_BASELINES.json")["semantic_protocol_sha256"],
            "code_sha256": load(evidence / "MANIFEST.json")["bindings"]["environment_source_tree_sha256"],
            "result_sha256": ref(evidence, "PRECOMMIT_FULL16_V1_BASELINES.json"),
            "validation_sha256": ref(evidence, "PORTFOLIO_FORMAL_AUDIT_LIVE.json"),
        },
        {
            "experiment_id": "patternlock_generated_hard_v12",
            "question": "Does correct ordered memory causally outperform reversed and wrong-session memory?",
            "task": "PatternLock",
            "dataset_split": "generated holdout hard",
            "episodes": 24,
            "rollout_seeds": "one frozen seed per episode/condition",
            "algorithm_frozen_at": v12_freeze["frozen_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": v12_result["generated_at"],
            "baseline": "reversed and wrong-session memory",
            "treatment": "correct structured trajectory memory",
            "successes": v12["correct"]["successes"],
            "trials": v12["correct"]["trials"],
            "cluster_unit": "episode",
            "confidence_interval": v12_result["metrics"]["success_rate_wilson_95"]["compiled_correct_public_rgb_closed_loop"],
            "negative_controls": {"reversed": v12["reversed"], "wrong_session": v12["wrong_session"]},
            "harm": 0,
            "technical_errors": v12["technical_errors"],
            "timeouts": 0,
            "result_status": "ESTABLISHED",
            "authorized_claims": ["18/24 correct", "0/24 reversed", "0/24 wrong-session", "content/order specificity"],
            "forbidden_claims": common_forbidden,
            "protocol_sha256": v12_result["protocol_sha256"],
            "code_sha256": v12_freeze["bindings"]["structured_compiler"]["sha256"],
            "result_sha256": ref(evidence, "STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12.json"),
            "validation_sha256": ref(evidence, "STRUCTURED_TRAJECTORY_PATTERNLOCK_HARD_CONFIRMATION_V12_VALIDATION.json"),
        },
        {
            "experiment_id": "patternlock_public_official_test_v1r1",
            "question": "Does the frozen qualified specialist remain strong on all public official-test PatternLock episodes?",
            "task": "PatternLock",
            "dataset_split": "public official-test",
            "episodes": 50,
            "rollout_seeds": [7, 42, 123],
            "algorithm_frozen_at": public_freeze["frozen_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": public_result["generated_at"],
            "baseline": "descriptive published non-oracle reference 53.56%",
            "treatment": "structured trajectory PatternLock specialist V1R1",
            "successes": patternlock["branches"]["successes"],
            "trials": patternlock["branches"]["trials"],
            "cluster_unit": "episode-majority across three policy seeds",
            "confidence_interval": patternlock["episode_majority_wilson_95"],
            "negative_controls": "qualified on V12 generated holdout, not public-test outcomes",
            "harm": None,
            "technical_errors": patternlock["technical_errors"],
            "timeouts": 0,
            "result_status": "ESTABLISHED",
            "authorized_claims": ["140/150 local public official-test branches", "46/50 episode-majority", "strong task-level candidate"],
            "forbidden_claims": [*common_forbidden, "pristine first access"],
            "protocol_sha256": public_result["protocol_sha256"],
            "code_sha256": load(evidence / "MANIFEST.json")["bindings"]["compiler_source_tree_sha256"],
            "result_sha256": ref(evidence, "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"),
            "validation_sha256": ref(evidence, "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json"),
        },
        {
            "experiment_id": "videounmask_val_formal_v4",
            "question": "Is memory necessary for complete-task VideoUnmask under a paired confirmatory protocol?",
            "task": "VideoUnmask",
            "dataset_split": "official val",
            "episodes": 30,
            "rollout_seeds": sorted(
                {int(row["policy_seed"]) for row in video_val["statistics"]["pair_receipts"]}
            ),
            "algorithm_frozen_at": video_val["started_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": video_val["completed_at"],
            "baseline": "No Memory",
            "treatment": "Correct Memory",
            "successes": video["val_correct_memory"]["successes"],
            "trials": video["val_correct_memory"]["trials"],
            "cluster_unit": "episode",
            "confidence_interval": video_val["statistics"]["cluster_bootstrap"],
            "negative_controls": {"no_memory": video["val_no_memory"]},
            "harm": video["physical_harm"],
            "technical_errors": 0,
            "timeouts": 0,
            "result_status": "ESTABLISHED",
            "authorized_claims": ["138/180 Correct Memory", "0/180 No Memory", "paired val mechanism evidence"],
            "forbidden_claims": common_forbidden,
            "protocol_sha256": video_val["contract_sha256"],
            "code_sha256": video_val["orchestrator_sha256"],
            "result_sha256": ref(evidence, "ROBOMME_MEMORY_FINAL_V1_VAL_FORMAL_V4_RESULT.json"),
            "validation_sha256": ref(evidence, "ROBOMME_MEMORY_FINAL_V1_VAL_FORMAL_V4_VALIDATION.json"),
        },
        {
            "experiment_id": "videounmask_public_test_v2",
            "question": "What complete-task success rate does the frozen VideoUnmask runtime achieve on public test?",
            "task": "VideoUnmask",
            "dataset_split": "public official-test",
            "episodes": 50,
            "rollout_seeds": [7, 42, 123],
            "algorithm_frozen_at": video_test["started_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": video_test["completed_at"],
            "baseline": None,
            "treatment": "VideoUnmask complete-task memory runtime",
            "successes": video["public_test"]["successes"],
            "trials": video["public_test"]["trials"],
            "cluster_unit": "episode",
            "confidence_interval": video_test["statistics"]["episode_cluster_bootstrap"],
            "negative_controls": [],
            "harm": video["physical_harm"],
            "technical_errors": 0,
            "timeouts": 0,
            "result_status": "ESTABLISHED",
            "authorized_claims": ["117/150 local public test", "78% task success", "not authority-qualified for registry v1"],
            "forbidden_claims": [*common_forbidden, "causal public-test delta"],
            "protocol_sha256": video_test["contract_sha256"],
            "code_sha256": video_test["orchestrator_sha256"],
            "result_sha256": ref(evidence, "ROBOMME_MEMORY_FINAL_V1_OFFICIAL_TEST_FORMAL_V2_RESULT.json"),
            "validation_sha256": ref(evidence, "ROBOMME_MEMORY_FINAL_V1_OFFICIAL_TEST_FORMAL_V2_VALIDATION.json"),
        },
        {
            "experiment_id": "generic_hybrid_grounded_smoke_v2",
            "question": "Does generic memory injection improve an already capable policy?",
            "task": "six-task smoke cohort",
            "dataset_split": "public test smoke",
            "episodes": 30,
            "rollout_seeds": [7],
            "algorithm_frozen_at": None,
            "source_first_access_at": None,
            "outcome_first_access_at": hybrid["generated_at"],
            "baseline": "Control 9/30",
            "treatment": "Rerank and Fallback, each 5/30",
            "successes": 5,
            "trials": 30,
            "cluster_unit": "task then episode paired bootstrap",
            "confidence_interval": hybrid["analysis"]["comparisons_vs_control"]["rerank"]["paired_delta_ci95"],
            "negative_controls": {"control": hybrid_audit["arms"]["control"]},
            "harm": {"rerank": 5, "fallback": 5, "rescues_each": 1},
            "technical_errors": 0,
            "timeouts": 0,
            "result_status": "NEGATIVE_RESULT",
            "authorized_claims": ["generic injection reduced observed SR", "memory can hurt", "Authority Plane is required"],
            "forbidden_claims": ["all memory is harmful", *common_forbidden],
            "protocol_sha256": hybrid["provenance"]["protocol_sha256"],
            "code_sha256": hybrid["provenance"]["implementation_sha256"],
            "result_sha256": ref(evidence, "HYBRID_GROUNDED_SMOKE_V2_LIVE.json"),
            "validation_sha256": ref(evidence, "HYBRID_GROUNDED_SMOKE_V2_COMPLETION.SEAL.json"),
        },
        {
            "experiment_id": "selective_full16_projection_v1",
            "question": "What exact sealed composition results if only PatternLock is replaced by its qualified specialist?",
            "task": "RoboMME Full16",
            "dataset_split": "matched sealed public-test branches",
            "episodes": "16 tasks x 50 episodes",
            "rollout_seeds": [7, 42, 123],
            "algorithm_frozen_at": public_freeze["frozen_at"],
            "source_first_access_at": None,
            "outcome_first_access_at": public_validation["generated_at"],
            "baseline": "frozen task-majority 1225/2400",
            "treatment": "replace PatternLock 82/150 with specialist 140/150",
            "successes": projection["selective_full16"]["successes"],
            "trials": projection["selective_full16"]["trials"],
            "cluster_unit": "task x episode hierarchical bootstrap",
            "confidence_interval": {
                "vs_framesamp": projection_stats["selective_minus_framesamp_hierarchical_bootstrap_95"],
                "vs_task_majority": projection_stats["selective_minus_task_majority_hierarchical_bootstrap_95"],
            },
            "negative_controls": [],
            "harm": None,
            "technical_errors": 0,
            "timeouts": 0,
            "result_status": "PROJECTION_ONLY",
            "authorized_claims": ["1283/2400 exact composition", "53.458% projection"],
            "forbidden_claims": [*common_forbidden, "integrated system execution"],
            "protocol_sha256": public_result["protocol_sha256"],
            "code_sha256": load(evidence / "selective_specialist_registry_v1.FROZEN.json")["registry_sha256"],
            "result_sha256": ref(evidence, "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"),
            "validation_sha256": ref(evidence, "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json"),
        },
        {
            "experiment_id": "critic_v2",
            "question": "Is the critic eligible for online intervention?",
            "task": "cross-task",
            "dataset_split": "offline development",
            "episodes": None,
            "rollout_seeds": None,
            "algorithm_frozen_at": None,
            "source_first_access_at": None,
            "outcome_first_access_at": None,
            "baseline": None,
            "treatment": "Critic-v2",
            "successes": None,
            "trials": None,
            "cluster_unit": None,
            "confidence_interval": None,
            "negative_controls": [],
            "harm": None,
            "technical_errors": None,
            "timeouts": None,
            "result_status": "DEVELOPMENT_ONLY",
            "authorized_claims": ["OFFLINE_ONLY"],
            "forbidden_claims": ["online eligibility", "paper efficacy result"],
            "protocol_sha256": None,
            "code_sha256": None,
            "result_sha256": None,
            "validation_sha256": None,
        },
        {
            "experiment_id": "selective_authority_integrated_full16_v1",
            "question": "Does the selective authority runtime reproduce the composition under one integrated runner?",
            "task": "RoboMME Full16",
            "dataset_split": "public test",
            "episodes": "planned 16 x 50",
            "rollout_seeds": [7, 42, 123],
            "algorithm_frozen_at": None,
            "source_first_access_at": None,
            "outcome_first_access_at": None,
            "baseline": "frozen task-majority",
            "treatment": "AuthorityRegistryV1 integrated runtime",
            "successes": None,
            "trials": 2400,
            "cluster_unit": "task x episode",
            "confidence_interval": None,
            "negative_controls": [],
            "harm": None,
            "technical_errors": None,
            "timeouts": None,
            "result_status": "FUTURE_WORK",
            "authorized_claims": ["not executed"],
            "forbidden_claims": ["53.458% integrated score", *common_forbidden],
            "protocol_sha256": None,
            "code_sha256": None,
            "result_sha256": None,
            "validation_sha256": None,
        },
    ]

    ledger = {
        "schema_version": "rosclaw_memory.experiment_ledger.v1",
        "status": "READY",
        "source_of_truth": "generated only after artifacts/evidence/audit_all.json PASS",
        "audit_sha256": sha256(root / "artifacts/evidence/audit_all.json"),
        "experiments": experiments,
    }
    json_path = root / "artifacts/evidence/experiment_ledger.json"
    json_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# Experiment Ledger",
        "",
        "> Generated from the independently recomputed evidence audit. The JSON ledger is the canonical machine-readable source.",
        "",
        "| Experiment | Status | Result | Authorized position |",
        "|---|---|---:|---|",
    ]
    for item in experiments:
        if item["successes"] is None or item["trials"] in (None, 0):
            result = "—"
        else:
            result = f"{item['successes']}/{item['trials']} = {item['successes']/item['trials']:.2%}"
        lines.append(
            f"| `{item['experiment_id']}` | {item['result_status']} | {result} | "
            f"{'<br>'.join(item['authorized_claims'])} |"
        )
    lines.extend(
        [
            "",
            "## Claim discipline",
            "",
            "- `ESTABLISHED` means independently recomputed from frozen row/branch artifacts.",
            "- `NEGATIVE_RESULT` is retained and must not be optimized away.",
            "- `PROJECTION_ONLY` is exact composition, not integrated execution.",
            "- `DEVELOPMENT_ONLY` and `FUTURE_WORK` do not authorize paper efficacy claims.",
            "- No entry authorizes organizer-heldout, official leaderboard, whole-benchmark SOTA, or real-robot claims.",
            "",
            f"Canonical JSON SHA-256: `{sha256(json_path)}`",
            "",
        ]
    )
    (root / "docs/evidence/EXPERIMENT_LEDGER.md").write_text("\n".join(lines))
    print(json.dumps({"status": "PASS", "experiments": len(experiments), "json": str(json_path)}, indent=2))


if __name__ == "__main__":
    main()
