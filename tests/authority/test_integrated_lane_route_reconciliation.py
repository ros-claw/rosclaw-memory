from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

from scripts.reconcile_integrated_full16_lane_route_counters import reconcile


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _disclosure(path: Path) -> None:
    _write(
        path,
        {
            "status": "DISCLOSED_BEFORE_ANY_LANE_RESULT_PUBLICATION",
            "detection_snapshot": {"lane_result_files": 0},
        },
    )


def test_incomplete_matrix_does_not_parse_invalid_receipt_or_lane_json(tmp_path: Path) -> None:
    root = tmp_path / "output"
    receipt = root / "receipts/seed-7/Task/episode-00.json"
    lane = root / "lane-results/seed-7.json"
    receipt.parent.mkdir(parents=True)
    lane.parent.mkdir(parents=True)
    receipt.write_text("not-json")
    lane.write_text("not-json")

    result = reconcile(
        root,
        status_path=tmp_path / "status.json",
        result_path=tmp_path / "result.json",
        disclosure_path=tmp_path / "disclosure.json",
        freeze_path=None,
        expected_seeds=(7,),
        expected_branches=2,
        expected_per_seed=2,
        expected_total_routes={"augment": 1, "bypass": 1, "abstain": 0},
        expected_per_seed_routes={"augment": 1, "bypass": 1, "abstain": 0},
    )

    assert result["status"] == "PENDING_COMPLETE_MATRIX_AND_LANE_RESULTS"
    assert result["scientific_success_or_outcome_values_read_interpreted_or_aggregated"] == 0
    assert not (tmp_path / "result.json").exists()


def _complete_fixture(tmp_path: Path, routes: tuple[str, str]) -> tuple[Path, Path]:
    root = tmp_path / "output"
    for episode, route in enumerate(routes):
        branch = root / f"branches/Task/seed-7/episode-{episode:02d}"
        _write(branch / "CONSUMED.json", {})
        _write(branch / "TERMINAL.json", {})
        _write(
            root / f"receipts/seed-7/Task/episode-{episode:02d}.json",
            {
                "branch_id": f"Task:{episode}:7",
                "rollout_seed": 7,
                "route": {"decision": route},
                "success": "deliberately opaque and ignored",
            },
        )
    _write(
        root / "lane-results/seed-7.json",
        {
            "policy_seed": 7,
            "status": "COMPLETE",
            "expected_branches": 2,
            "terminal_branches": 2,
            "augment_count": 0,
            "bypass_count": 0,
            "abstain_count": 0,
            "successes": "deliberately opaque and ignored",
        },
    )
    disclosure = tmp_path / "disclosure.json"
    _disclosure(disclosure)
    return root, disclosure


def _run_complete(tmp_path: Path, routes: tuple[str, str]) -> dict[str, object]:
    root, disclosure = _complete_fixture(tmp_path, routes)
    return reconcile(
        root,
        status_path=tmp_path / "status.json",
        result_path=tmp_path / "result.json",
        disclosure_path=disclosure,
        freeze_path=None,
        expected_seeds=(7,),
        expected_branches=2,
        expected_per_seed=2,
        expected_total_routes={"augment": 1, "bypass": 1, "abstain": 0},
        expected_per_seed_routes={"augment": 1, "bypass": 1, "abstain": 0},
    )


def test_complete_matrix_reconciles_receipts_and_preserves_zero_lane_counters(
    tmp_path: Path,
) -> None:
    result = _run_complete(tmp_path, ("augment", "bypass"))

    assert result["status"] == (
        "PASS_CANONICAL_RECEIPTS_WITH_DISCLOSED_NONCANONICAL_LANE_SUMMARIES"
    )
    assert result["valid"] is True
    assert result["canonical_route_counts"] == {
        "augment": 1,
        "bypass": 1,
        "abstain": 0,
    }
    assert result["scientific_success_or_outcome_values_read_interpreted_or_aggregated"] == 0


def test_complete_matrix_fails_closed_on_canonical_route_mismatch(tmp_path: Path) -> None:
    result = _run_complete(tmp_path, ("bypass", "bypass"))

    assert result["status"] == "INVALID_LANE_ROUTE_RECONCILIATION"
    assert result["valid"] is False
    assert "canonical total route counts differ" in result["errors"]


def test_reconciliation_does_not_access_named_scientific_outcome_fields() -> None:
    tree = ast.parse(inspect.getsource(reconcile))
    forbidden = {"success", "outcome"}
    accessed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in forbidden
            ):
                accessed.add(str(node.args[0].value))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if node.slice.value in forbidden:
                accessed.add(str(node.slice.value))
    assert accessed == set()
