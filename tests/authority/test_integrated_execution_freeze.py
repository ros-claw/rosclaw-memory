from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def test_execution_was_frozen_before_integrated_outcomes() -> None:
    freeze = json.loads(FREEZE.read_text())
    assert freeze["status"] == "EXECUTION_FROZEN_BEFORE_OUTCOMES"
    assert freeze["launch_authorized"] is True
    assert freeze["expected_branches"] == 2400
    assert freeze["integrated_outcomes_before_execution_freeze"] == 0
    assert freeze["historical_result_inputs_supplied_to_runner"] == 0
    assert freeze["retry_replacement_backfill_authorized"] is False


def test_all_execution_source_bindings_still_match() -> None:
    freeze = json.loads(FREEZE.read_text())
    assert len(freeze["bindings"]) == 58
    for binding in freeze["bindings"].values():
        path = resolve(binding["path"])
        assert path.is_file()
        assert file_sha256(path) == binding["sha256"]


def test_all_four_model_tree_identities_are_present() -> None:
    freeze = json.loads(FREEZE.read_text())
    assert set(freeze["model_trees"]) == {
        "framesamp_policy_checkpoint",
        "symbolic_policy_checkpoint",
        "memer_adapter",
        "qwen_base",
    }
    for model in freeze["model_trees"].values():
        assert Path(model["path"]).is_dir()
        assert len(model["tree_sha256"]) == 64
        assert model["file_count"] > 0
        assert model["total_bytes"] > 0


def test_formal_lane_runner_has_no_historical_outcome_input_path() -> None:
    source = (
        ROOT / "scripts/run_selective_authority_integrated_full16_lane.py"
    ).read_text()
    forbidden = (
        "runs/evaluation",
        "portfolio_framesamp_test",
        "portfolio_memer_test",
        "PRECOMMIT_FULL16_V1_BASELINES.json",
        "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json",
    )
    assert not any(value in source for value in forbidden)
