from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_integrated_full16_attempt3_final as final  # noqa: E402
from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256  # noqa: E402


def _freeze(path: Path) -> None:
    targets = {
        "analyzer": ROOT / "scripts/analyze_integrated_full16_attempt3_final.py",
        "tests": ROOT / "tests/authority/test_integrated_attempt3_final_analysis.py",
        "frozen_endpoint_library": ROOT / "scripts/analyze_integrated_full16_final_v1.py",
        "attempt3_auditor": ROOT / "scripts/audit_selective_authority_integrated_full16_attempt3.py",
        "baseline": ROOT / "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json",
        "patternlock": ROOT
        / "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json",
        "execution_freeze": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.ATTEMPT3.EXECUTION.FROZEN.json",
    }
    path.write_text(
        json.dumps(
            {
                "status": "FROZEN_ATTEMPT3_FINAL_ANALYSIS_BEFORE_COMPLETE_MATRIX",
                "attempt": 3,
                "expected_branches": 2400,
                "bindings": {
                    name: {"sha256": file_sha256(target)}
                    for name, target in targets.items()
                },
                "scientific_outcomes_aggregated_at_freeze": 0,
                "score_threshold": None,
                "running_experiment_change": False,
            }
        )
    )


def test_incomplete_gate_counts_filenames_without_parsing_receipts(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("deliberately invalid JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    result = final.preflight(output, freeze_path=freeze)
    assert result["status"] == "WAITING_FOR_2400_WITHOUT_OUTCOME_READ"
    assert result["integrated_receipt_files"] == 1
    assert result["integrated_outcome_values_read"] == 0
    assert result["integrated_scientific_metrics_computed"] == 0


def test_terminal_error_blocks_ready_gate_without_parsing_error(tmp_path: Path) -> None:
    output = tmp_path / "output"
    error = output / "branches/BinFill/seed-7/episode-00/TERMINAL_ERROR.json"
    error.parent.mkdir(parents=True)
    error.write_text("deliberately invalid JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    result = final.preflight(output, freeze_path=freeze)
    assert result["ready"] is False
    assert result["terminal_error_files"] == 1
    assert result["integrated_outcome_values_read"] == 0


def _complete_file_shape(output: Path) -> None:
    for index in range(2400):
        terminal = output / "branches" / f"branch-{index:04d}" / "TERMINAL.json"
        terminal.parent.mkdir(parents=True, exist_ok=True)
        terminal.write_text("{}")
        receipt = output / "receipts" / "seed-7" / f"episode-{index:04d}.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"row": index}))
    for index in range(48):
        status = output / "shard-status" / f"shard-{index:02d}.json"
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text("{}")
    for seed in (7, 42, 123):
        lane = output / "lane-results" / f"seed-{seed}.json"
        lane.parent.mkdir(parents=True, exist_ok=True)
        lane.write_text("{}")


def test_complete_valid_audit_opens_matrix_without_score_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    _complete_file_shape(output)
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "status": "PASS_INTEGRATED_FULL16_ATTEMPT3",
                "valid": True,
                "terminal_integrated_receipts": 2400,
                "unique_branch_identities": 2400,
                "technical_errors": 0,
                "retry_count": 0,
                "replacement_count": 0,
                "historical_result_inputs_supplied": 0,
                "errors": [],
            }
        )
    )
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    monkeypatch.setattr(
        final,
        "analyze_rows",
        lambda integrated, baseline, patternlock: {
            "overall": {"successes": 0, "trials": len(integrated), "rate": 0.0}
        },
    )
    result = final.analyze(output, audit_result=audit, freeze_path=freeze)
    assert result["status"] == "PASS_ATTEMPT3_FINAL_ANALYSIS"
    assert result["endpoints"]["overall"]["successes"] == 0
    assert result["score_acceptance_rule"] == (
        "ACCEPT_COMPLETE_VALID_MATRIX_REGARDLESS_OF_SCORE"
    )


def test_complete_matrix_rejects_nonpassing_attempt3_audit(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    _complete_file_shape(output)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"status": "INVALID_ATTEMPT3", "valid": False}))
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    with pytest.raises(ValueError, match="independent scientific audit"):
        final.analyze(output, audit_result=audit, freeze_path=freeze)


def test_preflight_has_no_named_scientific_field_access() -> None:
    tree = ast.parse(inspect.getsource(final.preflight))
    forbidden = {"success", "outcome"}
    accessed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
                if node.args[0].value in forbidden:
                    accessed.add(str(node.args[0].value))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if node.slice.value in forbidden:
                accessed.add(str(node.slice.value))
    assert accessed == set()
