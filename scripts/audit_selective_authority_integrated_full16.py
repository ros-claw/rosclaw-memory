#!/usr/bin/env python3
"""Independently audit newly generated Integrated Full16 branch receipts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from run_selective_authority_integrated_full16_lane import (  # noqa: E402
    ALLOWED_SEEDS,
    DEFAULT_OUTPUT,
    MAPPING,
    verify_execution_boundary,
)

from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

DEFAULT_RESULT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1/"
    "INTEGRATED_RESULT.json"
)


def _without(value: dict[str, Any], key: str) -> dict[str, Any]:
    copied = dict(value)
    copied.pop(key, None)
    return copied


def audit(output_root: Path) -> dict[str, Any]:
    protocol, execution_freeze, execution_hash = verify_execution_boundary()
    mapping = json.loads(MAPPING.read_text())["mapping"]
    tasks = sorted(mapping)
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    outcomes_by_task: dict[str, list[bool]] = defaultdict(list)
    outcomes_by_seed: dict[int, list[bool]] = defaultdict(list)
    provider_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()

    for seed in ALLOWED_SEEDS:
        for task in tasks:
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
                expected_decision = "AUGMENT" if task == "PatternLock" else "BYPASS"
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
                    terminal_error = json.loads(error_path.read_text())
                    if row.get("technical_error") is None:
                        errors.append(f"provider error is absent from runner: {branch_id}")
                    if not (
                        terminal_error.get("retry_authorized") is False
                        and terminal_error.get("replacement_authorized") is False
                    ):
                        errors.append(f"provider error authorizes retry: {branch_id}")
                else:
                    terminal = json.loads(terminal_path.read_text())
                    terminal_hash = terminal.get("execution_receipt_hash")
                    if not (
                        terminal_hash == canonical_sha256(
                            _without(terminal, "execution_receipt_hash")
                        )
                        and row.get("execution_receipt_hash") == terminal_hash
                    ):
                        errors.append(f"execution receipt hash differs: {branch_id}")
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

    technical_errors = sum(int(row.get("technical_error") is not None) for row in rows)
    complete = (
        len(rows) == 2400
        and len({row.get("branch_id") for row in rows}) == 2400
        and not errors
        and technical_errors == 0
        and decision_counts["AUGMENT"] == 150
        and decision_counts["BYPASS"] == 2250
        and decision_counts["ABSTAIN"] == 0
    )
    successes = sum(int(row.get("success")) for row in rows)
    return {
        "schema_version": "rosclaw_memory.integrated_full16_result.v1",
        "protocol_id": protocol["protocol_id"],
        "status": "PASS_INTEGRATED_FULL16" if complete else "INVALID_INTEGRATED_FULL16",
        "valid": complete,
        "expected_branches": 2400,
        "terminal_integrated_receipts": len(rows),
        "unique_branch_identities": len({row.get("branch_id") for row in rows}),
        "successes": successes,
        "success_rate": successes / 2400 if len(rows) == 2400 else None,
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
        "execution_freeze_sha256": execution_hash,
        "execution_freeze_status": execution_freeze["status"],
        "retry_count": 0,
        "replacement_count": 0,
        "historical_result_inputs_supplied": 0,
        "errors": errors,
        "claim_boundary": (
            "This is a same-host native Integrated Full16 execution audit. It is "
            "not an external clean-room or organizer-controlled leaderboard result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()
    result = audit(args.output_root.resolve())
    atomic_json(args.result.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
