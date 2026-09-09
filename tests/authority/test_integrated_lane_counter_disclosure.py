from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTE = ROOT / (
    "artifacts/evidence/"
    "integrated_full16_lane_result_counter_schema_note_v1.json"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_disclosure_matches_frozen_runner_defect() -> None:
    note = json.loads(NOTE.read_text())
    runner = ROOT / "scripts/run_selective_authority_integrated_full16_lane.py"
    source = runner.read_text()

    assert note["status"] == "DISCLOSED_BEFORE_ANY_LANE_RESULT_PUBLICATION"
    assert note["detection_snapshot"]["lane_result_files"] == 0
    assert (
        note["detection_snapshot"]
        ["scientific_outcome_values_read_interpreted_or_aggregated"]
        == 0
    )
    assert 'value["route"]["decision"] = receipt.route.decision.value' in source
    for field, uppercase in (
        ("augment_count", "AUGMENT"),
        ("bypass_count", "BYPASS"),
        ("abstain_count", "ABSTAIN"),
    ):
        assert field in source
        assert f'row["route"]["decision"] == "{uppercase}"' in source
    assert note["content_bindings"][str(runner.relative_to(ROOT))] == _sha256(
        runner
    )


def test_final_consumers_ignore_noncanonical_lane_route_counters() -> None:
    note = json.loads(NOTE.read_text())
    assert note["canonical_interpretation"][
        "final_consumers_read_lane_result_route_counters"
    ] is False
    assert note["canonical_interpretation"]["required_complete_matrix_counts"] == {
        "augment": 150,
        "bypass": 2250,
        "abstain": 0,
    }

    forbidden = ("lane-results", "lane_result", "augment_count", "bypass_count", "abstain_count")
    for relative in note["canonical_interpretation"]["final_consumers"]:
        path = ROOT / relative
        source = path.read_text()
        assert note["content_bindings"][relative] == _sha256(path)
        assert not any(token in source for token in forbidden)
