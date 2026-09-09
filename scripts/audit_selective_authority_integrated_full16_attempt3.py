#!/usr/bin/env python3
"""Independently audit the process-isolated Integrated Full16 attempt 3."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)
from run_selective_authority_integrated_full16_shard_v2 import (  # noqa: E402
    ALLOWED_SEEDS,
    DEFAULT_OUTPUT,
    FD_HARD_STOP,
    v1,
    verify_execution_boundary,
)

DEFAULT_RESULT = DEFAULT_OUTPUT / "INTEGRATED_RESULT_ATTEMPT3.json"
EXPECTED_BRANCHES = 2400


def _without(value: dict[str, Any], key: str) -> dict[str, Any]:
    copied = dict(value)
    copied.pop(key, None)
    return copied


def audit(output_root: Path, runtime_preflight: Path) -> dict[str, Any]:
    protocol, execution_freeze, execution_hash, _ = verify_execution_boundary(
        verify_model_trees=False,
        runtime_preflight=runtime_preflight,
    )
    mapping = json.loads(v1.MAPPING.read_text())["mapping"]
    tasks = sorted(mapping)
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    outcomes_by_task: dict[str, list[bool]] = defaultdict(list)
    outcomes_by_seed: dict[int, list[bool]] = defaultdict(list)
    provider_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    shard_fd_maxima: list[int] = []

    for seed in ALLOWED_SEEDS:
        for task in tasks:
            shard_path = (
                output_root / "shard-status" / f"seed-{seed}" / f"{task}.json"
            )
            if not shard_path.is_file():
                errors.append(f"missing shard status: {task}:{seed}")
            else:
                shard = json.loads(shard_path.read_text())
                fd_max = int(
                    shard.get("fd_maximum", {}).get("open_file_descriptors", -1)
                )
                shard_fd_maxima.append(fd_max)
                if not (
                    shard.get("status") == "COMPLETE_ZERO_TECHNICAL_ERROR"
                    and shard.get("expected_receipts") == 50
                    and shard.get("completed_receipts") == 50
                    and shard.get("terminal_errors") == 0
                    and shard.get("execution_freeze_sha256") == execution_hash
                    and shard.get("retry_replacement_or_backfill") == 0
                    and shard.get("scientific_metrics_computed") == []
                    and 0 <= fd_max < FD_HARD_STOP
                ):
                    errors.append(f"invalid shard status: {task}:{seed}")
            for episode in range(50):
                branch_id = f"{task}:{episode}:{seed}"
                receipt_path = (
                    output_root
                    / "receipts"
                    / f"seed-{seed}"
                    / task
                    / f"episode-{episode:02d}.json"
                )
                branch = (
                    output_root
                    / "branches"
                    / task
                    / f"seed-{seed}"
                    / f"episode-{episode:02d}"
                )
                consumed_path = branch / "CONSUMED.json"
                terminal_path = branch / "TERMINAL.json"
                error_path = branch / "TERMINAL_ERROR.json"
                if not receipt_path.is_file():
                    errors.append(f"missing integrated receipt: {branch_id}")
                    continue
                row = json.loads(receipt_path.read_text())
                rows.append(row)
                if row.get("branch_id") != branch_id:
                    errors.append(f"integrated branch identity differs: {branch_id}")
                if not consumed_path.is_file():
                    errors.append(f"missing consumption receipt: {branch_id}")
                    continue
                consumed = json.loads(consumed_path.read_text())
                if not (
                    consumed.get("branch_id") == branch_id
                    and consumed.get("execution_binding_sha256") == execution_hash
                    and consumed.get("retry_authorized") is False
                    and consumed.get("replacement_authorized") is False
                    and consumed.get("outcomes_visible_before_consumption") == 0
                ):
                    errors.append(f"invalid consumption receipt: {branch_id}")

                terminal_count = int(terminal_path.is_file()) + int(error_path.is_file())
                if terminal_count != 1:
                    errors.append(f"branch lacks one terminal record: {branch_id}")
                    continue
                route = row.get("route", {})
                expected_decision = "augment" if task == "PatternLock" else "bypass"
                expected_provider = (
                    "structured_trajectory_patternlock_v12"
                    if task == "PatternLock"
                    else mapping[task]
                )
                if not (
                    route.get("decision") == expected_decision
                    and route.get("provider_id") == expected_provider
                ):
                    errors.append(f"frozen route differs: {branch_id}")
                decision_counts[str(route.get("decision"))] += 1
                provider_counts[str(route.get("provider_id"))] += 1

                if error_path.is_file():
                    errors.append(f"terminal technical error present: {branch_id}")
                else:
                    terminal = json.loads(terminal_path.read_text())
                    terminal_hash = terminal.get("execution_receipt_hash")
                    if not (
                        terminal_hash
                        == canonical_sha256(_without(terminal, "execution_receipt_hash"))
                        and row.get("execution_receipt_hash") == terminal_hash
                        and row.get("technical_error") is None
                    ):
                        errors.append(f"execution receipt differs: {branch_id}")
                    result = terminal.get("result", {})
                    provider_path = branch / "PROVIDER.json"
                    if not provider_path.is_file():
                        errors.append(f"missing provider receipt: {branch_id}")
                    else:
                        provider = json.loads(provider_path.read_text())
                        provider_hash = provider.get("provider_receipt_sha256")
                        trace = branch / str(provider.get("trace_path", ""))
                        video = branch / str(provider.get("video_path", ""))
                        if not (
                            provider_hash
                            == canonical_sha256(
                                _without(provider, "provider_receipt_sha256")
                            )
                            and result.get("provider_receipt_sha256") == provider_hash
                            and trace.is_file()
                            and file_sha256(trace) == provider.get("trace_sha256")
                            and video.is_file()
                            and file_sha256(video) == provider.get("video_sha256")
                            and result.get("forbidden_state_access_count") == 0
                            and result.get("retry_count") == 0
                            and result.get("replacement_count") == 0
                        ):
                            errors.append(f"provider proof differs: {branch_id}")
                success = bool(row.get("success"))
                outcomes_by_task[task].append(success)
                outcomes_by_seed[seed].append(success)

        lane_path = output_root / "lane-results" / f"seed-{seed}.json"
        if not lane_path.is_file():
            errors.append(f"missing lane result: seed-{seed}")
        else:
            lane = json.loads(lane_path.read_text())
            if not (
                lane.get("schema_version")
                == "rosclaw_memory.integrated_full16_lane_result.v2"
                and lane.get("status") == "COMPLETE"
                and lane.get("terminal_branches") == 800
                and lane.get("technical_errors") == 0
                and lane.get("augment_count") == 50
                and lane.get("bypass_count") == 750
                and lane.get("abstain_count") == 0
                and lane.get("process_shards") == 16
                and lane.get("execution_freeze_sha256") == execution_hash
                and lane.get("retry_count") == 0
                and lane.get("replacement_count") == 0
            ):
                errors.append(f"invalid lane result: seed-{seed}")

    unexpected_receipts = sorted(
        path
        for path in (output_root / "receipts").rglob("*.json")
        if path.name.startswith("episode-") is False
    )
    if unexpected_receipts:
        errors.append(f"unexpected integrated receipt files: {len(unexpected_receipts)}")
    technical_errors = sum(int(row.get("technical_error") is not None) for row in rows)
    complete = (
        len(rows) == EXPECTED_BRANCHES
        and len({row.get("branch_id") for row in rows}) == EXPECTED_BRANCHES
        and not errors
        and technical_errors == 0
        and decision_counts["augment"] == 150
        and decision_counts["bypass"] == 2250
        and decision_counts["abstain"] == 0
        and len(shard_fd_maxima) == 48
        and max(shard_fd_maxima, default=FD_HARD_STOP) < FD_HARD_STOP
    )
    successes = sum(int(row.get("success")) for row in rows)
    return {
        "schema_version": "rosclaw_memory.integrated_full16_attempt3_result.v1",
        "protocol_id": protocol["protocol_id"],
        "attempt": 3,
        "status": (
            "PASS_INTEGRATED_FULL16_ATTEMPT3" if complete else "INVALID_ATTEMPT3"
        ),
        "valid": complete,
        "expected_branches": EXPECTED_BRANCHES,
        "terminal_integrated_receipts": len(rows),
        "unique_branch_identities": len({row.get("branch_id") for row in rows}),
        "successes": successes,
        "success_rate": successes / EXPECTED_BRANCHES if len(rows) == EXPECTED_BRANCHES else None,
        "technical_errors": technical_errors,
        "authority_decisions": dict(sorted(decision_counts.items())),
        "provider_counts": dict(sorted(provider_counts.items())),
        "per_seed": {
            str(seed): {
                "successes": sum(outcomes_by_seed[seed]),
                "trials": len(outcomes_by_seed[seed]),
            }
            for seed in ALLOWED_SEEDS
        },
        "per_task": {
            task: {
                "successes": sum(outcomes_by_task[task]),
                "trials": len(outcomes_by_task[task]),
            }
            for task in tasks
        },
        "process_isolation": {
            "expected_shards": 48,
            "observed_shards": len(shard_fd_maxima),
            "fd_hard_stop": FD_HARD_STOP,
            "maximum_observed_fd": max(shard_fd_maxima, default=None),
        },
        "execution_freeze_sha256": execution_hash,
        "execution_freeze_status": execution_freeze["status"],
        "retry_count": 0,
        "replacement_count": 0,
        "historical_result_inputs_supplied": 0,
        "errors": errors,
        "claim_boundary": (
            "Same-host native Integrated Full16 attempt 3 with deterministic "
            "simulator-process isolation. This is not an external clean-room or "
            "organizer-controlled leaderboard result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--runtime-preflight", type=Path, required=True)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()
    result = audit(args.output_root.resolve(), args.runtime_preflight.resolve())
    atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
