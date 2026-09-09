#!/usr/bin/env python3
"""Independently audit and decide VideoUnmask auto8 authority qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ID = "videounmask_auto8_authority_qualification_v1"
SEEDS = (7, 42, 123)
CONDITIONS = ("auto8_candidate", "memer_competitive")
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/robomme/videounmask_auto8_authority_qualification_v1.json"
)
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_OUTCOME_ROOT = (
    REPO_ROOT / "artifacts/experiments/videounmask_auto8_authority_v1/outcomes"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "artifacts/experiments/videounmask_auto8_authority_v1/QUALIFICATION_RESULT.json"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def one_sided_exact(rescues: int, harms: int) -> float:
    discordant = rescues + harms
    if discordant == 0:
        return 1.0
    return sum(
        math.comb(discordant, value) for value in range(rescues, discordant + 1)
    ) / (2**discordant)


def expected_keys() -> set[tuple[int, int, str]]:
    return {
        (seed, episode, condition)
        for seed in SEEDS
        for episode in range(30)
        for condition in CONDITIONS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--outcome-root", type=Path, default=DEFAULT_OUTCOME_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config_path = args.config.resolve()
    freeze_path = args.freeze.resolve()
    outcome_root = args.outcome_root.resolve()
    output_path = args.output.resolve()
    if output_path.exists() or output_path.with_suffix(".SEAL.json").exists():
        raise FileExistsError("qualification decision already exists")
    config = json.loads(config_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    q7 = bool(
        config.get("protocol_id") == PROTOCOL_ID
        and config.get("status") == "FROZEN_BEFORE_QUALIFICATION_OUTCOMES"
        and freeze.get("status") == "FROZEN_BEFORE_QUALIFICATION_OUTCOMES"
        and freeze.get("protocol_sha256") == file_sha256(config_path)
        and freeze.get("qualification_outcomes_before_freeze") == 0
        and freeze.get("retry_replacement_backfill_authorized") is False
    )
    branches: list[dict[str, Any]] = []
    seed_results: list[dict[str, Any]] = []
    file_errors: list[str] = []
    for seed in SEEDS:
        result_path = outcome_root / f"seed-{seed}/SEED_RESULT.json"
        if not result_path.is_file():
            file_errors.append(f"missing {result_path}")
            continue
        seed_result = json.loads(result_path.read_text())
        seed_results.append(
            {
                "seed": seed,
                "path": str(result_path),
                "sha256": file_sha256(result_path),
                "status": seed_result.get("status"),
            }
        )
        branches.extend(seed_result.get("branches", []))
    by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for row in branches:
        key = (int(row["policy_seed"]), int(row["episode"]), str(row["condition"]))
        if key in by_key:
            file_errors.append(f"duplicate branch {key}")
        by_key[key] = row
        branch_dir = (
            outcome_root
            / f"seed-{key[0]}"
            / f"episode-{key[1]:02d}"
            / key[2]
        )
        if not (branch_dir / "CONSUMED.json").is_file() or not (
            branch_dir / "TERMINAL.json"
        ).is_file():
            file_errors.append(f"missing durable receipts {key}")
        trace_hash = row.get("trace_sha256")
        video_hash = row.get("video_sha256")
        trace_path = branch_dir / f"VideoUnmask_ep{key[1]}_trace.jsonl"
        videos = sorted((branch_dir / "videos").glob("*.mp4"))
        if trace_hash is not None and (
            not trace_path.is_file() or file_sha256(trace_path) != trace_hash
        ):
            file_errors.append(f"trace hash differs {key}")
        if video_hash is not None and (
            len(videos) != 1 or file_sha256(videos[0]) != video_hash
        ):
            file_errors.append(f"video hash differs {key}")

    q0 = set(by_key) == expected_keys() and len(branches) == 180 and not file_errors
    q1 = q0 and all(
        row.get("technical_error") is None
        and row.get("retry_count") == 0
        and row.get("replacement_count") == 0
        and row.get("oracle_or_hidden_state_access_count") == 0
        and row.get("outcome_access_for_model_input_count") == 0
        and row.get("trace_sha256") is not None
        and row.get("video_sha256") is not None
        and row.get("video_count") == 1
        for row in branches
    )
    per_seed: list[dict[str, Any]] = []
    total_auto = total_memer = total_rescues = total_harms = 0
    for seed in SEEDS:
        auto = memer = rescues = harms = 0
        for episode in range(30):
            candidate = by_key.get((seed, episode, "auto8_candidate"), {}).get(
                "success"
            ) is True
            control = by_key.get((seed, episode, "memer_competitive"), {}).get(
                "success"
            ) is True
            auto += int(candidate)
            memer += int(control)
            rescues += int(candidate and not control)
            harms += int(control and not candidate)
        total_auto += auto
        total_memer += memer
        total_rescues += rescues
        total_harms += harms
        per_seed.append(
            {
                "policy_seed": seed,
                "auto8_successes": auto,
                "memer_successes": memer,
                "auto8_minus_memer": auto - memer,
                "rescues": rescues,
                "harms": harms,
            }
        )
    pvalue = one_sided_exact(total_rescues, total_harms)
    q2 = q1 and total_auto > total_memer
    q3 = q1 and total_rescues > total_harms
    q4 = q1 and pvalue <= 0.05
    q5 = q1 and all(row["auto8_minus_memer"] >= -2 for row in per_seed)
    q6 = q1 and total_auto / 90 >= 0.80
    checks = {
        "Q0_ALL_180_BRANCHES_UNIQUE_CONSUMED_AND_TERMINAL": q0,
        "Q1_ZERO_TECHNICAL_LOSS_RETRY_REPLACEMENT_OR_FORBIDDEN_ACCESS": q1,
        "Q2_AUTO8_AGGREGATE_STRICTLY_EXCEEDS_MEMER": q2,
        "Q3_PAIRED_RESCUES_STRICTLY_EXCEED_HARMS": q3,
        "Q4_ONE_SIDED_EXACT_P_LE_0_05": q4,
        "Q5_NO_SEED_LANE_WORSE_BY_MORE_THAN_2_OF_30": q5,
        "Q6_AUTO8_OVERALL_SUCCESS_RATE_AT_LEAST_0_80": q6,
        "Q7_FROZEN_BEFORE_QUALIFICATION_OUTCOMES": q7,
    }
    if not (q0 and q1 and q7):
        decision = "INVALID_QUALIFICATION"
    elif all(checks.values()):
        decision = "QUALIFIED_SECOND_AUTHORITY_SPECIALIST"
    else:
        decision = "DO_NOT_QUALIFY_SECOND_AUTHORITY_SPECIALIST"
    result = {
        "schema_version": "rosclaw_memory.videounmask_authority_qualification_result.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_at": datetime.now().astimezone().isoformat(),
        "status": decision,
        "decision": decision,
        "protocol_sha256": file_sha256(config_path),
        "freeze_sha256": file_sha256(freeze_path),
        "branch_count": len(branches),
        "unique_branch_count": len(by_key),
        "seed_results": seed_results,
        "file_errors": file_errors,
        "metrics": {
            "auto8_successes": total_auto,
            "memer_successes": total_memer,
            "trials_per_condition": 90,
            "auto8_success_rate": total_auto / 90,
            "memer_success_rate": total_memer / 90,
            "auto8_minus_memer_successes": total_auto - total_memer,
            "auto8_minus_memer_rate": (total_auto - total_memer) / 90,
            "rescues": total_rescues,
            "harms": total_harms,
            "discordant_pairs": total_rescues + total_harms,
            "one_sided_exact_pvalue": pvalue,
            "per_seed": per_seed,
        },
        "checks": checks,
        "registry_v2_authorized": decision
        == "QUALIFIED_SECOND_AUTHORITY_SPECIALIST",
        "claim_boundary": config["claim_boundary"],
    }
    atomic_json(output_path, result)
    atomic_json(
        output_path.with_suffix(".SEAL.json"),
        {
            "schema_version": "rosclaw_memory.result_seal.v1",
            "protocol_id": PROTOCOL_ID,
            "result_path": str(output_path),
            "result_sha256": file_sha256(output_path),
            "decision": decision,
            "registry_v2_authorized": result["registry_v2_authorized"],
        },
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if decision == "QUALIFIED_SECOND_AUTHORITY_SPECIALIST" else 2


if __name__ == "__main__":
    raise SystemExit(main())
