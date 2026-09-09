#!/usr/bin/env python3
"""Audit live Full16 receipt integrity without computing scientific outcomes.

This is an operational, concurrent-safe monitor.  It validates immutable
terminal artifacts and already-published integrated receipts, but never reads
or aggregates the ``success`` or ``outcome`` fields.  The final scientific
auditors remain the only programs authorized to compute benchmark metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.contracts.evidence import canonical_sha256  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
)

DEFAULT_OUTPUT_ROOT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1"
)
DEFAULT_RESULT = ROOT / (
    "artifacts/monitoring/INTEGRATED_FULL16_LIVE_INTEGRITY.json"
)
DEFAULT_EXECUTION_FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
)
DEFAULT_MAPPING = ROOT / "configs/robomme/task_majority_v1_frozen.json"
EXPECTED_BRANCHES = 2400
PUBLICATION_GRACE_SECONDS = 60.0


def _without(value: dict[str, Any], key: str) -> dict[str, Any]:
    copied = dict(value)
    copied.pop(key, None)
    return copied


def _load(path: Path, issues: list[str], label: str) -> dict[str, Any] | None:
    if not path.is_file():
        issues.append(f"missing {label}: {path}")
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        issues.append(f"unreadable {label}: {path}: {type(error).__name__}")
        return None
    if not isinstance(value, dict):
        issues.append(f"non-object {label}: {path}")
        return None
    return value


def _expected_route(task: str, mapping: dict[str, str]) -> tuple[str, str | None]:
    if task == "PatternLock":
        return "augment", "structured_trajectory_patternlock_v12"
    return "bypass", mapping.get(task)


def _branch_identity_from_row(row: dict[str, Any]) -> str:
    return f"{row.get('task_id')}:{row.get('episode')}:{row.get('rollout_seed')}"


def _age_seconds(path: Path, now_timestamp: float) -> float:
    try:
        return max(0.0, now_timestamp - path.stat().st_mtime)
    except OSError:
        return PUBLICATION_GRACE_SECONDS + 1.0


def audit(
    output_root: Path,
    *,
    execution_freeze: Path = DEFAULT_EXECUTION_FREEZE,
    mapping_path: Path = DEFAULT_MAPPING,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return a fail-closed integrity snapshot without outcome interpretation."""

    generated = now or datetime.now().astimezone()
    now_timestamp = generated.timestamp()
    issues: list[str] = []
    transient_publication_warnings: list[str] = []
    execution_hash = file_sha256(execution_freeze) if execution_freeze.is_file() else None
    if execution_hash is None:
        issues.append(f"missing execution freeze: {execution_freeze}")
    mapping_document = _load(mapping_path, issues, "frozen task mapping") or {}
    mapping = mapping_document.get("mapping", {})
    if not isinstance(mapping, dict) or len(mapping) != 16:
        issues.append("frozen task mapping does not contain exactly 16 tasks")
        mapping = {}

    consumed_paths = sorted(output_root.rglob("CONSUMED.json")) if output_root.is_dir() else []
    terminal_paths = sorted(output_root.rglob("TERMINAL.json")) if output_root.is_dir() else []
    terminal_error_paths = (
        sorted(output_root.rglob("TERMINAL_ERROR.json")) if output_root.is_dir() else []
    )
    receipt_paths = (
        sorted((output_root / "receipts").rglob("*.json"))
        if (output_root / "receipts").is_dir()
        else []
    )

    consumed_by_id: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in consumed_paths:
        value = _load(path, issues, "consumption receipt")
        if value is None:
            continue
        branch_id = str(value.get("branch_id"))
        if branch_id in consumed_by_id:
            issues.append(f"duplicate consumed branch identity: {branch_id}")
        consumed_by_id[branch_id] = (path, value)
        route = value.get("route", {})
        request = value.get("request", {})
        task = str(request.get("task_id"))
        expected_decision, expected_provider = _expected_route(task, mapping)
        if not (
            branch_id
            == f"{task}:{request.get('episode')}:{request.get('rollout_seed')}"
            and value.get("execution_binding_sha256") == execution_hash
            and value.get("outcomes_visible_before_consumption") == 0
            and value.get("retry_authorized") is False
            and value.get("replacement_authorized") is False
            and route.get("decision") == expected_decision
            and route.get("provider_id") == expected_provider
        ):
            issues.append(f"invalid consumption or frozen route receipt: {branch_id}")

    receipt_by_id: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in receipt_paths:
        value = _load(path, issues, "integrated receipt")
        if value is None:
            continue
        branch_id = str(value.get("branch_id"))
        if branch_id in receipt_by_id:
            issues.append(f"duplicate integrated branch identity: {branch_id}")
        receipt_by_id[branch_id] = (path, value)
        if branch_id != _branch_identity_from_row(value):
            issues.append(f"integrated branch identity differs from row: {branch_id}")

    terminal_ids: set[str] = set()
    for terminal_path in terminal_paths:
        branch = terminal_path.parent
        terminal = _load(terminal_path, issues, "terminal receipt")
        if terminal is None:
            continue
        branch_id = str(terminal.get("branch_id"))
        if branch_id in terminal_ids:
            issues.append(f"duplicate terminal branch identity: {branch_id}")
        terminal_ids.add(branch_id)
        if (branch / "TERMINAL_ERROR.json").exists():
            issues.append(f"branch has both terminal record types: {branch_id}")
        consumed_pair = consumed_by_id.get(branch_id)
        if consumed_pair is None:
            issues.append(f"terminal has no consumption receipt: {branch_id}")
            continue
        consumed = consumed_pair[1]
        receipt_pair = receipt_by_id.get(branch_id)
        if receipt_pair is None:
            message = f"terminal has no integrated receipt: {branch_id}"
            if _age_seconds(terminal_path, now_timestamp) <= PUBLICATION_GRACE_SECONDS:
                transient_publication_warnings.append(message)
            else:
                issues.append(message)
            continue
        row = receipt_pair[1]
        provider_path = branch / "PROVIDER.json"
        provider = _load(provider_path, issues, "provider receipt")
        if provider is None:
            continue
        result = terminal.get("result", {})
        route = row.get("route", {})
        task = str(row.get("task_id"))
        expected_decision, expected_provider = _expected_route(task, mapping)
        provider_hash = provider.get("provider_receipt_sha256")
        terminal_hash = terminal.get("execution_receipt_hash")
        trace = branch / str(provider.get("trace_path", ""))
        video = branch / str(provider.get("video_path", ""))
        checks = {
            "terminal_binding": terminal.get("execution_binding_sha256") == execution_hash,
            "terminal_hash": terminal_hash
            == canonical_sha256(_without(terminal, "execution_receipt_hash")),
            "terminal_authority_link": terminal.get("authority_receipt_hash")
            == route.get("authority_receipt_hash")
            == consumed.get("route", {}).get("authority_receipt_hash"),
            "terminal_provider_link": terminal.get("provider_id")
            == route.get("provider_id")
            == result.get("provider_id"),
            "integrated_execution_link": row.get("execution_receipt_hash")
            == terminal_hash,
            "integrated_technical_state": row.get("technical_error") is None,
            "frozen_route": route.get("decision") == expected_decision
            and route.get("provider_id") == expected_provider,
            "provider_hash": provider_hash
            == canonical_sha256(_without(provider, "provider_receipt_sha256")),
            "provider_result_link": result.get("provider_receipt_sha256")
            == provider_hash,
            "trace_hash": trace.is_file()
            and file_sha256(trace) == provider.get("trace_sha256")
            == result.get("trace_sha256"),
            "video_hash": video.is_file()
            and file_sha256(video) == provider.get("video_sha256")
            == result.get("video_sha256"),
            "forbidden_state": result.get("forbidden_state_access_count") == 0
            and provider.get("forbidden_state_access_count") == 0,
            "no_retry": result.get("retry_count") == 0
            and provider.get("retry_count") == 0,
            "no_replacement": result.get("replacement_count") == 0
            and provider.get("replacement_count") == 0,
        }
        failed = sorted(name for name, passed in checks.items() if not passed)
        if failed:
            issues.append(f"terminal integrity differs: {branch_id}: {','.join(failed)}")

    terminal_error_ids: set[str] = set()
    for error_path in terminal_error_paths:
        error = _load(error_path, issues, "terminal error receipt")
        if error is None:
            continue
        branch_id = str(error.get("branch_id"))
        if branch_id in terminal_error_ids:
            issues.append(f"duplicate terminal-error branch identity: {branch_id}")
        terminal_error_ids.add(branch_id)
        if branch_id in terminal_ids:
            issues.append(f"branch has both terminal record types: {branch_id}")
        consumed_pair = consumed_by_id.get(branch_id)
        receipt_pair = receipt_by_id.get(branch_id)
        if consumed_pair is None:
            issues.append(f"terminal error has no consumption receipt: {branch_id}")
        if receipt_pair is None:
            message = f"terminal error has no integrated receipt: {branch_id}"
            if _age_seconds(error_path, now_timestamp) <= PUBLICATION_GRACE_SECONDS:
                transient_publication_warnings.append(message)
            else:
                issues.append(message)
        else:
            row = receipt_pair[1]
            if row.get("technical_error") is None:
                issues.append(f"integrated receipt omits terminal error: {branch_id}")
        if not (
            error.get("execution_binding_sha256") == execution_hash
            and error.get("retry_authorized") is False
            and error.get("replacement_authorized") is False
            and error.get("error_receipt_hash")
            == canonical_sha256(_without(error, "error_receipt_hash"))
        ):
            issues.append(f"invalid terminal error receipt: {branch_id}")

    terminal_total = len(terminal_paths) + len(terminal_error_paths)
    if len(consumed_paths) > EXPECTED_BRANCHES:
        issues.append("consumed branch count exceeds frozen schedule")
    if len(receipt_paths) > terminal_total:
        issues.append("integrated receipt count exceeds terminal record count")
    missing_publications = terminal_total - len(receipt_paths)
    if missing_publications != len(transient_publication_warnings) and missing_publications > 0:
        issues.append("terminal/integrated receipt counts differ outside publication grace")

    if issues:
        status = "FAIL_CLOSED_LIVE_INTEGRITY"
    elif transient_publication_warnings:
        status = "TRANSIENT_RECEIPT_PUBLICATION_WINDOW"
    else:
        status = "PASS_LIVE_INTEGRITY"
    return {
        "schema_version": "rosclaw_memory.integrated_full16_live_integrity.v1",
        "generated_at": generated.isoformat(),
        "status": status,
        "valid_at_snapshot": not issues,
        "expected_branches": EXPECTED_BRANCHES,
        "execution_freeze_file_sha256": execution_hash,
        "consumed_receipts_checked": len(consumed_paths),
        "terminal_receipts_checked": len(terminal_paths),
        "terminal_error_receipts_checked": len(terminal_error_paths),
        "integrated_receipts_checked": len(receipt_paths),
        "unique_consumed_branch_identities": len(consumed_by_id),
        "unique_terminal_branch_identities": len(terminal_ids | terminal_error_ids),
        "unique_integrated_branch_identities": len(receipt_by_id),
        "inflight_consumed_not_terminal": len(consumed_paths) - terminal_total,
        "integrity_issue_count": len(issues),
        "integrity_issues": issues,
        "transient_publication_warning_count": len(transient_publication_warnings),
        "transient_publication_warnings": transient_publication_warnings,
        "scientific_outcome_values_interpreted_or_aggregated": 0,
        "scientific_metrics_computed": [],
        "automatic_retry_restart_replace_or_backfill": False,
        "claim_boundary": (
            "Concurrent operational integrity audit only. Content hashes cover complete "
            "receipts, but scientific outcome values are never accessed by name, "
            "interpreted, counted, or reported. This is not the final scientific audit."
        ),
    }


def audit_and_write(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    result_path: Path = DEFAULT_RESULT,
) -> dict[str, Any]:
    result = audit(output_root.resolve())
    atomic_json(result_path.resolve(), result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()
    result = audit_and_write(args.output_root, args.result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid_at_snapshot"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
