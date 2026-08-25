#!/usr/bin/env python3
"""Build the canonical R2 GPU rehearsal technical report artifact."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GENERATED_AT = "2026-08-25T19:45:00+08:00"


PATHS = {
    "r2_result": "artifacts/repro/local_gpu_container_rehearsal_v1/LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json",
    "r2_validation": "artifacts/repro/local_gpu_container_rehearsal_v1/LOCAL_GPU_CONTAINER_REHEARSAL_V1_VALIDATION.json",
    "r2_attempt": "artifacts/repro/local_gpu_container_rehearsal_v1/EXECUTION_ATTEMPT.json",
    "permission_normalization": "artifacts/repro/local_gpu_container_rehearsal_v1/RESULT_PERMISSION_NORMALIZATION.json",
    "original_result": "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json",
    "image_receipt": "artifacts/repro/GPU_REPRO_IMAGE.json",
    "image_export": "artifacts/repro/GPU_REPRO_IMAGE_EXPORT.json",
    "runtime_preflight": "artifacts/repro/r2_runtime_preflight_v7/R2_RUNTIME_PREFLIGHT.json",
    "nonpublic_smoke": "artifacts/repro/r2_nonpublic_smoke_v6/NONPUBLIC_SMOKE_RESULT.json",
    "environment": "repro/manifests/patternlock_gpu_environment_v1.json",
    "checkpoint_manifest": "assets/checkpoints/patternlock_v1r1.manifest.json",
    "runtime_asset_manifest": "assets/runtime/patternlock_v1.runtime_assets.json",
    "certificate": "REPRODUCIBILITY_CERTIFICATE.json",
}


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def wilson(successes: int, trials: int) -> list[float]:
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator
    return [center - half, center + half]


def exact_mcnemar(gains: int, losses: int) -> float:
    discordant = gains + losses
    if discordant == 0:
        return 1.0
    lower = min(gains, losses)
    return min(1.0, 2 * sum(math.comb(discordant, i) for i in range(lower + 1)) / (2**discordant))


def source(source_id: str, label: str, path: str, description: str) -> dict[str, Any]:
    digest = sha(path)
    return {
        "id": source_id,
        "label": label,
        "query": {
            "engine": "sqlite",
            "language": "sql",
            "sql": f"SELECT '{path}' AS path, '{digest}' AS sha256;",
            "description": description,
            "executed_at": GENERATED_AT,
            "tables_used": [path],
            "filters": ["frozen local artifact", "no branch retry or replacement"],
            "metric_definitions": [
                "branch success rate = successful terminal branches / 150 scheduled branches",
                "episode-majority success = at least two successful seeds for one episode",
                "branch agreement = identical binary outcome across paired original and R2 branch keys / 150",
            ],
        },
    }


r2 = load(PATHS["r2_result"])
validation = load(PATHS["r2_validation"])
attempt = load(PATHS["r2_attempt"])
permission = load(PATHS["permission_normalization"])
original = load(PATHS["original_result"])
image = load(PATHS["image_receipt"])
image_export = load(PATHS["image_export"])
preflight = load(PATHS["runtime_preflight"])
smoke = load(PATHS["nonpublic_smoke"])
environment = load(PATHS["environment"])
checkpoint = load(PATHS["checkpoint_manifest"])
runtime_assets = load(PATHS["runtime_asset_manifest"])
certificate = load(PATHS["certificate"])


def branch_index(result: dict[str, Any]) -> dict[tuple[int, int, str], dict[str, Any]]:
    return {
        (row["rollout_seed"], row["episode"], row["condition"]): row
        for row in result["branches"]
    }


old_index = branch_index(original)
new_index = branch_index(r2)
assert len(old_index) == len(new_index) == 150
assert set(old_index) == set(new_index)

gains: list[tuple[int, int, str]] = []
losses: list[tuple[int, int, str]] = []
stable_success = 0
stable_failure = 0
for key in sorted(old_index):
    before = old_index[key]["success"] is True
    after = new_index[key]["success"] is True
    if not before and after:
        gains.append(key)
    elif before and not after:
        losses.append(key)
    elif before:
        stable_success += 1
    else:
        stable_failure += 1


def episode_counts(result: dict[str, Any]) -> dict[int, int]:
    values: defaultdict[int, int] = defaultdict(int)
    for row in result["branches"]:
        values[row["episode"]] += int(row["success"] is True)
    return dict(values)


old_episode = episode_counts(original)
new_episode = episode_counts(r2)
old_majority_failures = [episode for episode in sorted(old_episode) if old_episode[episode] < 2]
new_majority_failures = [episode for episode in sorted(new_episode) if new_episode[episode] < 2]

started = datetime.fromisoformat(attempt["started_at"])
finished = datetime.fromisoformat(attempt["finished_at"])
wall_seconds = (finished - started).total_seconds()

branch_root = ROOT / "artifacts/repro/local_gpu_container_rehearsal_v1/branches"
trace_count = sum(1 for _ in branch_root.rglob("*_trace.jsonl"))
video_count = sum(1 for _ in branch_root.rglob("*.mp4"))

new_metrics = r2["metrics"]
old_metrics = original["metrics"]
successes_by_seed_new = {int(key): value for key, value in new_metrics["successes_by_seed"].items()}
successes_by_seed_old = {int(key): value for key, value in old_metrics["successes_by_seed"].items()}
for seed in (7, 42, 123):
    assert sum(row["rollout_seed"] == seed for row in r2["branches"]) == 50

forbidden_access_total = sum(
    row["hidden_state_access_count"]
    + row["oracle_subgoal_access_count"]
    + row["outcome_access_for_model_input_count"]
    for row in r2["branches"]
)
technical_error_count = sum(row["technical_error"] is not None for row in r2["branches"])

checks = {
    "attempt_terminal_and_validation_pass": attempt["status"] == "TERMINAL" and attempt["validation"] == "PASS",
    "result_terminal_150": r2["completed_branch_count"] == r2["expected_branch_count"] == 150,
    "unique_paired_branch_keys_150": len(new_index) == 150,
    "three_seed_lanes_50_each": all(
        sum(row["rollout_seed"] == seed for row in r2["branches"]) == 50
        for seed in (7, 42, 123)
    ),
    "zero_retry_replacement_backfill": all(
        attempt[name] == 0 for name in ("retry_count", "replacement_count", "backfill_count")
    ),
    "zero_technical_error": technical_error_count == 0,
    "zero_forbidden_access": forbidden_access_total == 0,
    "trace_count_150": trace_count == 150,
    "video_count_150": video_count == 150,
    "preflight_execution_authorized": preflight["status"] == "PASS" and preflight["execution_authorized"] is True,
    "checkpoint_19_of_19_sha": preflight["checkpoint"]["hash_matches"] == preflight["checkpoint"]["files_expected"] == 19,
    "runtime_asset_sha": preflight["checks"]["runtime_asset:paligemma_tokenizer:runtime_sha256"] is True,
    "nonpublic_smoke_only": smoke["status"] == "PASS" and smoke["public_test_episode_executed"] is False,
    "image_is_same_host_r2": image["external_clean_room_claimed"] is False and image["labels"]["org.rosclaw.reproduction.level"] == "R2-same-host-rehearsal",
    "portable_image_export_pass": image_export["status"] == "PASS_LOCAL_EXPORT",
    "original_result_not_overwritten": validation["original_frozen_public_result_not_overwritten"] is True,
    "result_permission_bytes_unchanged": permission["status"] == "PASS_BYTES_UNCHANGED" and permission["content_changed"] is False,
    "external_certificate_still_pending": certificate["status"] == "PENDING_EXTERNAL_CLEAN_ROOM" and certificate["clean_room_result"] is None,
}
assert all(checks.values()), {key: value for key, value in checks.items() if not value}

data_validation = {
    "schema_version": "rosclaw_memory.r2_gpu_rehearsal_report_validation.v1",
    "status": "PASS",
    "generated_at": GENERATED_AT,
    "source_sha256": {key: sha(path) for key, path in PATHS.items()},
    "checks": checks,
    "r2": {
        "successes": new_metrics["successes"],
        "branches": new_metrics["branches"],
        "branch_success_rate": new_metrics["branch_success_rate"],
        "branch_wilson_95": wilson(new_metrics["successes"], new_metrics["branches"]),
        "episode_majority_successes": new_metrics["episode_majority_successes"],
        "episode_clusters": new_metrics["effective_episode_clusters"],
        "episode_majority_success_rate": new_metrics["episode_majority_success_rate"],
        "episode_majority_wilson_95": wilson(
            new_metrics["episode_majority_successes"], new_metrics["effective_episode_clusters"]
        ),
        "successes_by_seed": successes_by_seed_new,
        "majority_failure_episodes": new_majority_failures,
        "technical_error_count": technical_error_count,
        "forbidden_access_total": forbidden_access_total,
        "trace_count": trace_count,
        "video_count": video_count,
        "wall_seconds": wall_seconds,
    },
    "original": {
        "successes": old_metrics["successes"],
        "branches": old_metrics["branches"],
        "branch_success_rate": old_metrics["branch_success_rate"],
        "branch_wilson_95": wilson(old_metrics["successes"], old_metrics["branches"]),
        "episode_majority_successes": old_metrics["episode_majority_successes"],
        "episode_clusters": old_metrics["effective_episode_clusters"],
        "episode_majority_success_rate": old_metrics["episode_majority_success_rate"],
        "episode_majority_wilson_95": wilson(
            old_metrics["episode_majority_successes"], old_metrics["effective_episode_clusters"]
        ),
        "successes_by_seed": successes_by_seed_old,
        "majority_failure_episodes": old_majority_failures,
    },
    "paired": {
        "branch_agreement_count": stable_success + stable_failure,
        "branch_agreement_rate": (stable_success + stable_failure) / 150,
        "gains": [{"seed": seed, "episode": episode, "condition": condition} for seed, episode, condition in gains],
        "losses": [{"seed": seed, "episode": episode, "condition": condition} for seed, episode, condition in losses],
        "stable_success_count": stable_success,
        "stable_failure_count": stable_failure,
        "discordant_count": len(gains) + len(losses),
        "mcnemar_exact_two_sided_p": exact_mcnemar(len(gains), len(losses)),
        "branch_rate_delta": new_metrics["branch_success_rate"] - old_metrics["branch_success_rate"],
        "episode_majority_rate_delta": new_metrics["episode_majority_success_rate"] - old_metrics["episode_majority_success_rate"],
        "majority_gains": [
            episode for episode in old_majority_failures if new_episode[episode] >= 2
        ],
        "majority_losses": [
            episode for episode in new_majority_failures if old_episode[episode] >= 2
        ],
    },
    "identities": {
        "image_content_id": image["image_content_id"],
        "image_archive_sha256": image_export["archive_sha256"],
        "image_archive_size_bytes": image_export["archive_size_bytes"],
        "environment_manifest_sha256": image["frozen_inputs"]["environment_manifest_sha256"],
        "policy_source_tree_sha256": image["frozen_inputs"]["policy_source_tree_sha256"],
        "checkpoint_file_count": checkpoint["expected_file_count"],
        "checkpoint_total_bytes": checkpoint["expected_total_bytes"],
        "checkpoint_content_set_sha256": checkpoint["canonical_content_set_sha256"]["value"],
        "runtime_asset_file_count": runtime_assets["file_count"],
        "runtime_asset_total_bytes": runtime_assets["total_bytes"],
    },
    "claim_boundary": {
        "reproduction_level": "R2_SAME_HOST_GPU_CONTAINER_REHEARSAL",
        "external_clean_room_claimed": False,
        "leaderboard_submission_authorized": False,
        "sota_claim_authorized": False,
        "algorithm_retuning_after_result_authorized": False,
    },
}
atomic_json(OUT / "DATA_VALIDATION.json", data_validation)

run_comparison = [
    {
        "run": "Original frozen public run",
        "successes": old_metrics["successes"],
        "branches": 150,
        "branch_rate": old_metrics["branch_success_rate"],
        "majority_successes": old_metrics["episode_majority_successes"],
        "episodes": 50,
        "majority_rate": old_metrics["episode_majority_success_rate"],
        "seed_summary": "7:49, 42:46, 123:45",
    },
    {
        "run": "Same-host hardened GPU Docker R2",
        "successes": new_metrics["successes"],
        "branches": 150,
        "branch_rate": new_metrics["branch_success_rate"],
        "majority_successes": new_metrics["episode_majority_successes"],
        "episodes": 50,
        "majority_rate": new_metrics["episode_majority_success_rate"],
        "seed_summary": "7:49, 42:48, 123:45",
    },
]

seed_comparison = [
    {
        "seed": seed,
        "original_successes": successes_by_seed_old[seed],
        "r2_successes": successes_by_seed_new[seed],
        "delta": successes_by_seed_new[seed] - successes_by_seed_old[seed],
    }
    for seed in (7, 42, 123)
]

paired_changes = []
for seed, episode, condition in gains + losses:
    old_success = old_index[(seed, episode, condition)]["success"] is True
    new_success = new_index[(seed, episode, condition)]["success"] is True
    paired_changes.append(
        {
            "seed": seed,
            "episode": episode,
            "old_outcome": "success" if old_success else "failure",
            "r2_outcome": "success" if new_success else "failure",
            "transition": "gain" if new_success else "loss",
            "episode_majority_effect": (
                "majority recovered"
                if old_episode[episode] < 2 <= new_episode[episode]
                else "majority unchanged"
            ),
        }
    )

episode_changes = [
    {
        "episode": episode,
        "original_seed_successes": old_episode[episode],
        "r2_seed_successes": new_episode[episode],
        "original_majority": "pass" if old_episode[episode] >= 2 else "fail",
        "r2_majority": "pass" if new_episode[episode] >= 2 else "fail",
        "interpretation": (
            "majority recovered"
            if old_episode[episode] < 2 <= new_episode[episode]
            else "one seed regressed; majority retained"
        ),
    }
    for episode in sorted(set(old_majority_failures + new_majority_failures + [15]))
]

execution_gates = [
    {"gate": "Schedule terminality", "status": "PASS", "evidence": "150/150 terminal; three seed lanes 50 each"},
    {"gate": "Checkpoint identity", "status": "PASS", "evidence": "19/19 SHA-256; 11,549,674,596 bytes"},
    {"gate": "Runtime assets", "status": "PASS", "evidence": "30-byte selector plus one 4,264,023-byte tokenizer; exact SHA"},
    {"gate": "No historical-result visibility", "status": "PASS", "evidence": "preflight visible_forbidden_results=[]"},
    {"gate": "No retry/replacement/backfill", "status": "PASS", "evidence": "0 / 0 / 0 in terminal attempt"},
    {"gate": "No technical data loss", "status": "PASS", "evidence": "0 technical errors; 150 traces; 150 videos"},
    {"gate": "No forbidden model input", "status": "PASS", "evidence": "0 hidden-state, oracle-subgoal or outcome-input accesses"},
    {"gate": "Sanity health", "status": "PASS", "evidence": "overall >=85%; every seed >=80%"},
    {"gate": "Claim boundary", "status": "PASS", "evidence": "same-host R2 only; external_clean_room_claimed=false"},
]

r3_steps = [
    {"order": 1, "step": "Freeze release commit/tag", "status": "PENDING", "requirement": "Fresh clone must resolve exact release source; current worktree is not a final release commit."},
    {"order": 2, "step": "Transfer accepted image", "status": "READY", "requirement": f"Load archive and verify SHA {image_export['archive_sha256'][:16]}… plus image ID {image['image_content_id'][7:23]}…."},
    {"order": 3, "step": "Independently obtain checkpoint", "status": "READY_PROTOCOL", "requirement": "Different host retrieves 19 files and verifies the canonical content-set SHA before execution."},
    {"order": 4, "step": "Fresh different host/operator", "status": "PENDING_HOST", "requirement": "No old workspace/cache/result; ideally independent operator and similar Ampere GPU."},
    {"order": 5, "step": "One empty-output 150-branch run", "status": "PENDING_R3", "requirement": "No retry/replacement/backfill; preserve any observed score without retuning."},
    {"order": 6, "step": "Sign certificate", "status": "PENDING_R3", "requirement": "Populate external host/operator/result fields only after the different-host terminal validation passes."},
]

headline = [{
    "r2_branch_rate": new_metrics["branch_success_rate"],
    "original_branch_rate": old_metrics["branch_success_rate"],
    "branch_delta": new_metrics["branch_success_rate"] - old_metrics["branch_success_rate"],
    "r2_majority_rate": new_metrics["episode_majority_success_rate"],
    "original_majority_rate": old_metrics["episode_majority_success_rate"],
    "majority_delta": new_metrics["episode_majority_success_rate"] - old_metrics["episode_majority_success_rate"],
    "agreement_rate": (stable_success + stable_failure) / 150,
    "discordant_count": len(gains) + len(losses),
    "mcnemar_p": exact_mcnemar(len(gains), len(losses)),
    "terminal_coverage": 1.0,
    "technical_errors": technical_error_count,
    "retries": attempt["retry_count"],
}]

rate_comparison = [
    {"order": 1, "measure": "Original branch", "rate": old_metrics["branch_success_rate"], "successes": 140, "trials": 150, "run": "Original", "metric": "Branch success"},
    {"order": 2, "measure": "R2 branch", "rate": new_metrics["branch_success_rate"], "successes": 142, "trials": 150, "run": "R2", "metric": "Branch success"},
    {"order": 3, "measure": "Original majority", "rate": old_metrics["episode_majority_success_rate"], "successes": 46, "trials": 50, "run": "Original", "metric": "Episode majority"},
    {"order": 4, "measure": "R2 majority", "rate": new_metrics["episode_majority_success_rate"], "successes": 49, "trials": 50, "run": "R2", "metric": "Episode majority"},
]

data_source_path = "reports/r2_gpu_rehearsal_v1_20260825/DATA_VALIDATION.json"
sources = [
    source("data_validation", "R2 report calculation and validation receipt", data_source_path, "Recomputed paired outcomes, uncertainty, execution gates and immutable identities."),
    source("r2_result", "R2 terminal 150-branch result", PATHS["r2_result"], "New same-host hardened GPU container result generated from an empty output directory."),
    source("r2_validation", "R2 terminal validator", PATHS["r2_validation"], "Fail-closed health and claim-boundary validation."),
    source("original_result", "Original frozen PatternLock result", PATHS["original_result"], "Frozen comparison baseline; never mounted into the R2 execution container."),
    source("image_receipt", "Accepted GPU reproduction image", PATHS["image_receipt"], "Local image identity, frozen inputs and same-host R2 label."),
    source("image_export", "Portable image export receipt", PATHS["image_export"], "Archive SHA and image content identity for external transfer."),
    source("runtime_preflight", "R2 runtime preflight", PATHS["runtime_preflight"], "Checkpoint, runtime asset, source binding, environment and historical-absence checks."),
]

artifact = {
    "surface": "report",
    "manifest": {
        "version": 1,
        "surface": "report",
        "title": "ROSClaw-Memory R2 GPU 容器复演：150 分支完整再生与 94.67% 成绩",
        "description": "Same-host hardened Docker GPU rehearsal, paired reproducibility analysis and external R3 handoff boundary.",
        "generatedAt": GENERATED_AT,
        "cards": [
            {
                "id": "branch_card",
                "description": "150 scheduled branches; original frozen run shown as paired context.",
                "dataset": "headline",
                "sourceId": "data_validation",
                "metrics": [
                    {"label": "R2 branch success rate", "field": "r2_branch_rate", "format": "percent"},
                    {"label": "Original", "field": "original_branch_rate", "format": "percent"},
                    {"label": "Delta", "field": "branch_delta", "format": "percent", "signed": True},
                ],
            },
            {
                "id": "majority_card",
                "description": "At least two successful seeds among three for each of 50 episodes.",
                "dataset": "headline",
                "sourceId": "data_validation",
                "metrics": [
                    {"label": "R2 episode-majority", "field": "r2_majority_rate", "format": "percent"},
                    {"label": "Original", "field": "original_majority_rate", "format": "percent"},
                    {"label": "Delta", "field": "majority_delta", "format": "percent", "signed": True},
                ],
            },
            {
                "id": "agreement_card",
                "description": "Paired binary outcome agreement across identical seed/episode/condition keys.",
                "dataset": "headline",
                "sourceId": "data_validation",
                "metrics": [
                    {"label": "Branch agreement", "field": "agreement_rate", "format": "percent"},
                    {"label": "Discordant branches", "field": "discordant_count", "format": "number"},
                    {"label": "McNemar p", "field": "mcnemar_p", "format": "number"},
                ],
            },
            {
                "id": "health_card",
                "description": "Execution completeness and technical integrity, not scientific success.",
                "dataset": "headline",
                "sourceId": "data_validation",
                "metrics": [
                    {"label": "Terminal coverage", "field": "terminal_coverage", "format": "percent"},
                    {"label": "Technical errors", "field": "technical_errors", "format": "number"},
                    {"label": "Retries", "field": "retries", "format": "number"},
                ],
            },
        ],
        "charts": [
            {
                "id": "rate_comparison_chart",
                "title": "Original and R2 PatternLock success rates",
                "subtitle": "Branch denominator 150; episode-majority denominator 50; descriptive comparison only",
                "intent": "comparison",
                "question": "Do the original and R2 runs occupy the same high-performance range?",
                "rationale": "Four discrete same-unit rates are best shown as categorical bars; exact paired branch changes remain in tables.",
                "comparisonContext": {
                    "baseline": "Original frozen public run",
                    "denominator": "150 branches or 50 episode clusters, as labeled",
                    "grain": "run × metric",
                    "normalization": "successful units / scheduled units",
                    "semanticFamily": "reproducibility comparison",
                    "unit": "rate"
                },
                "type": "bar",
                "dataset": "rate_comparison",
                "sourceId": "data_validation",
                "valueFormat": "percent",
                "layout": "full",
                "palette": {"kind": "sequential", "name": "blue"},
                "labels": {"values": "all"},
                "settings": {"groupMode": "single", "orientation": "vertical", "showValues": True, "sort": "custom"},
                "surface": {"surface": "card", "viewMode": "both"},
                "encodings": {
                    "x": {"field": "measure", "type": "ordinal", "label": "Run and metric"},
                    "y": {"field": "rate", "type": "quantitative", "format": "percent", "label": "Success rate"},
                    "tooltip": [
                        {"field": "successes", "type": "quantitative", "label": "Successes"},
                        {"field": "trials", "type": "quantitative", "label": "Denominator"},
                        {"field": "run", "type": "nominal", "label": "Run"},
                        {"field": "metric", "type": "nominal", "label": "Metric"}
                    ]
                }
            }
        ],
        "tables": [
            {
                "id": "run_table",
                "title": "Original and R2 run comparison",
                "subtitle": "Identical 150 branch keys and 50 episode clusters",
                "dataset": "run_comparison",
                "sourceId": "data_validation",
                "defaultSort": {"field": "run", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "run", "label": "Run", "type": "text"},
                    {"field": "successes", "label": "Branch successes", "format": "number"},
                    {"field": "branch_rate", "label": "Branch rate", "format": "percent"},
                    {"field": "majority_successes", "label": "Majority episodes", "format": "number"},
                    {"field": "majority_rate", "label": "Majority rate", "format": "percent"},
                    {"field": "seed_summary", "label": "Seed successes", "type": "text"},
                ],
            },
            {
                "id": "seed_table",
                "title": "Seed-lane comparison",
                "subtitle": "Each lane contains exactly 50 terminal episodes",
                "dataset": "seed_comparison",
                "sourceId": "data_validation",
                "defaultSort": {"field": "seed", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "seed", "label": "Seed", "format": "number"},
                    {"field": "original_successes", "label": "Original", "format": "number"},
                    {"field": "r2_successes", "label": "R2", "format": "number"},
                    {"field": "delta", "label": "Delta", "format": "number", "movement": True},
                ],
            },
            {
                "id": "paired_table",
                "title": "Four discordant branch outcomes",
                "subtitle": "All other 146 paired branch outcomes are identical",
                "dataset": "paired_changes",
                "sourceId": "data_validation",
                "defaultSort": {"field": "episode", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "seed", "label": "Seed", "format": "number"},
                    {"field": "episode", "label": "Episode", "format": "number"},
                    {"field": "old_outcome", "label": "Original", "type": "text"},
                    {"field": "r2_outcome", "label": "R2", "type": "text"},
                    {"field": "transition", "label": "Transition", "type": "text"},
                    {"field": "episode_majority_effect", "label": "Majority effect", "type": "text"},
                ],
            },
            {
                "id": "episode_table",
                "title": "Majority-sensitive episodes",
                "subtitle": "Old hard failures, the remaining failure, and the single within-majority regression",
                "dataset": "episode_changes",
                "sourceId": "data_validation",
                "defaultSort": {"field": "episode", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "episode", "label": "Episode", "format": "number"},
                    {"field": "original_seed_successes", "label": "Original seeds", "format": "number"},
                    {"field": "r2_seed_successes", "label": "R2 seeds", "format": "number"},
                    {"field": "original_majority", "label": "Original majority", "type": "text"},
                    {"field": "r2_majority", "label": "R2 majority", "type": "text"},
                    {"field": "interpretation", "label": "Interpretation", "type": "text"},
                ],
            },
            {
                "id": "gate_table",
                "title": "R2 execution-integrity gates",
                "subtitle": "Scientific outcomes are separated from technical and anti-cheating checks",
                "dataset": "execution_gates",
                "sourceId": "data_validation",
                "defaultSort": {"field": "gate", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "gate", "label": "Gate", "type": "text"},
                    {"field": "status", "label": "Status", "type": "text"},
                    {"field": "evidence", "label": "Evidence", "type": "text"},
                ],
            },
            {
                "id": "r3_table",
                "title": "External R3 handoff gates",
                "subtitle": "Same-host Docker is the dress rehearsal, not the external certificate",
                "dataset": "r3_steps",
                "sourceId": "data_validation",
                "defaultSort": {"field": "order", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "order", "label": "Order", "format": "number"},
                    {"field": "step", "label": "Step", "type": "text"},
                    {"field": "status", "label": "Status", "type": "text"},
                    {"field": "requirement", "label": "Requirement", "type": "text"},
                ],
            },
        ],
        "sources": sources,
        "blocks": [
            {"id": "title", "type": "markdown", "layout": "full", "body": "# ROSClaw-Memory R2 GPU 容器复演：150 分支完整再生与 94.67% 成绩"},
            {"id": "summary", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 技术结论：R2 完整通过，强结论是可复现性而非显著提分\n\n**本机 hardened Docker 从空输出目录完整再生了 150/150 个 PatternLock branch，得到 142/150=94.67%，episode-majority 49/50=98%。** 三条 seed lane 为 49/50、48/50、45/50；0 technical error、0 retry、0 replacement、0 backfill，150 条 trace 与 150 个视频全部落盘。\n\n**与原冻结 140/150 run 配对后，146/150=97.33% branch outcome 一致。** 只有 4 个 discordant branch：3 gain、1 loss，净增 2；McNemar 精确双侧 p=0.625。因此 +1.33pp 不应写成显著算法突破，真正可发表价值是同一冻结系统在无网络、只读根文件系统、非 root、无历史结果可见的容器中仍保持约 95% 成绩。\n\n**这仍不是 external clean-room。** 镜像和可搬运 archive 已内容寻址，但同一 host、kernel、driver、GPU 与操作者仍共享；证书继续保持 PENDING_EXTERNAL_CLEAN_ROOM。"},
            {"id": "headline", "type": "metric-strip", "layout": "full", "cardIds": ["branch_card", "majority_card", "agreement_card", "health_card"]},
            {"id": "comparison_intro", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 新 run 更高，但统计上应解释为同一高性能区间内的复演\n\nR2 branch rate 比原 run 高 1.33pp，majority rate 高 6pp；其 95% Wilson 区间分别为 89.83%–97.27% 和 89.50%–99.65%。seed 7 完全保持 49/50，seed 42 增加 2 条，seed 123 总数不变但有一得一失。两次 run 的区间高度重叠，且配对检验不显著，故不能用本次复演声称新算法优于旧算法。"},
            {"id": "rate_comparison_chart_block", "type": "chart", "layout": "full", "chartId": "rate_comparison_chart"},
            {"id": "run_table_block", "type": "table", "layout": "full", "tableId": "run_table"},
            {"id": "seed_table_block", "type": "table", "layout": "full", "tableId": "seed_table"},
            {"id": "paired_intro", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 97.33% branch agreement 支持执行稳定性，4 个变化支持剩余误差是随机执行敏感\n\n原 run 与 R2 使用相同 seed/episode/condition 键。146 条二元 outcome 不变；变化集中为 seed42 的 episode 3/35 两个 gain、seed123 的 episode43 gain，以及 seed123 的 episode15 loss。这个结构更符合低层执行或终端敏感性，而不是 memory extraction/order/compiler 在复演中系统性改变。"},
            {"id": "paired_table_block", "type": "table", "layout": "full", "tableId": "paired_table"},
            {"id": "hard_intro", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 四个旧 majority failure 中三个恢复，episode 23 是唯一跨 run 的稳定难点\n\n旧 run 的 majority failures 是 3/23/35/43；R2 中 3/35/43 都从 1/3 升到 2/3，只有 episode 23 仍为 1/3。episode15 从 3/3 降到 2/3但仍 majority pass。这个结果增强了‘剩余错误 execution-bound’的描述性证据，却仍不能在没有干预与 geometry telemetry 的情况下把原因唯一归到 progress tracking、policy stochasticity、contact geometry 或 evaluator sensitivity。"},
            {"id": "episode_table_block", "type": "table", "layout": "full", "tableId": "episode_table"},
            {"id": "definitions", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 范围与指标定义\n\n**Cohort：** PatternLock public official-test 的 50 个冻结 episode；每个 episode 用 rollout seeds 7/42/123 运行一次，共 150 branch。**Branch success rate：** 150 个 terminal branch 中成功数占比。**Episode-majority：** 同 episode 三个 seed 至少两个成功。**Paired agreement：** 原 run 与 R2 对完全相同 branch key 的二元 outcome 一致率。**健康门：** 150 terminal、三 lane 各 50、0 retry/replacement/backfill、0 forbidden access、0 technical data loss；成绩 sanity gate 为 overall ≥85%、each seed ≥80%。"},
            {"id": "method", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 执行设计：冻结输入、断网容器、唯一 public schedule\n\n执行镜像 ID 为 `sha256:9d20b7bf…9500`，策略源码树为 `c856feaf…2cf9`，环境清单为 `234216ad…d3b`。checkpoint 严格验证 19/19 文件、11,549,674,596 字节；30 字节 history selector 与 4,264,023 字节 PaliGemma tokenizer 分开内容寻址。非 public train episode 0 smoke 完成后，public 150 schedule 只启动一次。运行约 20 分 6 秒，容器断网、只读 rootfs、UID 65532、删除全部 Linux capabilities；只挂载 checkpoint:ro 与启动前为空的 output:rw。"},
            {"id": "integrity_intro", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 执行完整性和反作弊 gate 全部通过\n\nscientific score 与 execution health 分开验收。模型输入没有 hidden state、oracle subgoal 或 outcome 回流；历史 PatternLock result、rollout、success matrix 和 failure taxonomy 在镜像内不可见。运行产生 150 个独立 trace 和 150 个 MP4，validator 与 attempt 均给出终态 PASS。"},
            {"id": "gate_table_block", "type": "table", "layout": "full", "tableId": "gate_table"},
            {"id": "limitations", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 限制与稳健性：R2 已完成，但外部有效性仍未建立\n\n本次同 host 复演仍共享 kernel、NVIDIA driver、4×RTX A6000、Docker cache 与操作者；它验证 recipe 可执行和结果处于同一高性能区间，不能替代不同 host 的 clean-room。+2 branch 的净改善仅来自 4 个 discordance，p=0.625；majority 从 46/50 到49/50 也受 2-of-3 阈值放大。public-test 已冻结并执行，后续不得根据本次 episode outcome 调整 specialist。没有 organizer-heldout、leaderboard rank、SOTA 或 real-robot claim。"},
            {"id": "next_steps", "type": "markdown", "layout": "full", "sourceId": "data_validation", "body": "## 下一步只剩外部 R3 与发布身份，不再扩张算法主线\n\n优先形成最终 release commit/tag，再把已经内容寻址的镜像 archive 与 checkpoint 独立获取说明交给另一台 fresh host。外部操作者从空输出目录运行同一 150 schedule，不获得预期成绩或 hard-episode 清单；无论成绩高低，都原样填写并签署 certificate。Integrated Full16 可作为后续补充，但不阻塞 PatternLock 外部复现和阶段性论文收官。"},
            {"id": "r3_table_block", "type": "table", "layout": "full", "tableId": "r3_table"},
            {"id": "questions", "type": "markdown", "layout": "full", "body": "## 外部 run 要回答的最后问题\n\n- 不同 host 加载同一 image/archive 与独立 checkpoint 后，能否保持约 93%–95% branch success？\n- branch agreement 在跨硬件/driver 条件下是否仍高，episode 23 是否继续是唯一 majority failure？\n- 若外部成绩明显低于 85%，差异来自 driver/renderer、资产身份、terminal evaluator 还是其它环境漂移？\n- organizer 是否接受系统/portfolio 级结果，以及最终应如何呈现 official benchmark claim？"},
        ],
    },
    "snapshot": {
        "version": 1,
        "generatedAt": GENERATED_AT,
        "status": "ready",
        "datasets": {
            "headline": headline,
            "rate_comparison": rate_comparison,
            "run_comparison": run_comparison,
            "seed_comparison": seed_comparison,
            "paired_changes": paired_changes,
            "episode_changes": episode_changes,
            "execution_gates": execution_gates,
            "r3_steps": r3_steps,
        },
        "accessIssues": [],
    },
    "sources": sources,
}
atomic_json(OUT / "artifact.json", artifact)
print(json.dumps({
    "status": "PASS",
    "artifact": str(OUT / "artifact.json"),
    "data_validation": str(OUT / "DATA_VALIDATION.json"),
    "new_successes": new_metrics["successes"],
    "branch_agreement": stable_success + stable_failure,
    "mcnemar_p": exact_mcnemar(len(gains), len(losses)),
}, indent=2))
