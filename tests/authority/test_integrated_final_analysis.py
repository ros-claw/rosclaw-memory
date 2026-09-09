from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_integrated_full16_final_v1 import (  # noqa: E402
    TASK_SUITES,
    TASK_TO_SUITE,
    _exact_mcnemar_two_sided,
    _wilson,
    analyze_rows,
    preflight,
)
from rosclaw_memory.integrations.robomme.runtime_providers import file_sha256  # noqa: E402


def _freeze(path: Path) -> None:
    bindings = {
        "scripts/analyze_integrated_full16_final_v1.py": file_sha256(
            ROOT / "scripts/analyze_integrated_full16_final_v1.py"
        ),
        "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json": file_sha256(
            ROOT / "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json"
        ),
        "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json": file_sha256(
            ROOT
            / "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"
        ),
        "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py": file_sha256(
            ROOT / "scripts/audit_selective_authority_integrated_full16_schema_amended_v2.py"
        ),
        "artifacts/evidence/integrated_full16_frozen_auditor_schema_amendment_v2.json": file_sha256(
            ROOT
            / "artifacts/evidence/integrated_full16_frozen_auditor_schema_amendment_v2.json"
        ),
        "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json": file_sha256(
            ROOT
            / "configs/robomme/selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
        ),
    }
    path.write_text(
        json.dumps(
            {
                "status": "FROZEN_FINAL_ANALYSIS_BEFORE_COMPLETE_MATRIX",
                "content_bindings": bindings,
                "bootstrap": {"replicates": 10000, "seed": 20260830},
                "scientific_outcomes_aggregated_at_freeze": 0,
                "running_experiment_change": False,
            }
        )
    )


def test_incomplete_gate_does_not_parse_integrated_receipts(tmp_path: Path) -> None:
    output = tmp_path / "output"
    bad_receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    bad_receipt.parent.mkdir(parents=True)
    bad_receipt.write_text("this is deliberately invalid JSON")
    freeze = tmp_path / "freeze.json"
    _freeze(freeze)
    result = preflight(output, freeze_path=freeze)
    assert result["status"] == "WAITING_FOR_2400_WITHOUT_OUTCOME_READ"
    assert result["integrated_receipts_counted_by_filename"] == 1
    assert result["integrated_outcome_values_read"] == 0
    assert result["integrated_scientific_metrics_computed"] == 0


def test_statistical_primitives_are_fixed() -> None:
    low, high = _wilson(140, 150)
    assert 0.88 < low < 0.89
    assert 0.96 < high < 0.98
    assert _exact_mcnemar_two_sided(0, 0) == 1.0
    assert _exact_mcnemar_two_sided(3, 1) == 0.625
    assert _exact_mcnemar_two_sided(18, 0) == 2 / (2**18)


def test_suite_mapping_is_exactly_four_by_four() -> None:
    assert set(TASK_SUITES) == {"Counting", "Persistent", "Referential", "Behavior"}
    assert all(len(tasks) == 4 for tasks in TASK_SUITES.values())
    assert len(TASK_TO_SUITE) == 16
    assert TASK_TO_SUITE["PatternLock"] == "Behavior"


def test_complete_low_score_matrix_is_accepted_without_score_gate() -> None:
    baseline = json.loads(
        (ROOT / "release/evidence-v1/PRECOMMIT_FULL16_V1_BASELINES.json").read_text()
    )["rows"]
    patternlock = json.loads(
        (
            ROOT
            / "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json"
        ).read_text()
    )["branches"]
    mapping = json.loads(
        (ROOT / "configs/robomme/task_majority_v1_frozen.json").read_text()
    )["mapping"]
    integrated = []
    for row in baseline:
        task = str(row["task"])
        is_patternlock = task == "PatternLock"
        integrated.append(
            {
                "task_id": task,
                "episode": int(row["episode_id"]),
                "rollout_seed": int(row["rollout_seed"]),
                "success": False,
                "steps": 1,
                "technical_error": None,
                "route": {
                    "decision": "augment" if is_patternlock else "bypass",
                    "provider_id": (
                        "structured_trajectory_patternlock_v12"
                        if is_patternlock
                        else mapping[task]
                    ),
                },
            }
        )
    result = analyze_rows(integrated, baseline, patternlock)
    assert result["overall"]["successes"] == 0
    assert result["overall"]["trials"] == 2400
    assert all(item["trials"] == 600 for item in result["per_suite"].values())
    assert result["authority_decisions"] == {"augment": 150, "bypass": 2250}
    assert result["runtime_harm_primary_endpoint"]["harms"] == 1283
    assert result["runtime_harm_primary_endpoint"]["rescues"] == 0
