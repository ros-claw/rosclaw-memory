from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_selective_authority_integrated_full16_shard_v2 as shard  # noqa: E402
from rosclaw_memory.authority import MemoryAuthorityDecision  # noqa: E402
from rosclaw_memory.integrations.robomme.integrated_runner import (  # noqa: E402
    IntegratedBranchReceipt,
    ProviderRoute,
)


class _FakeRunner:
    technical_error: str | None = None

    def __init__(self, **kwargs):  # noqa: ANN003
        del kwargs

    def run_branch(self, request):  # noqa: ANN001
        return IntegratedBranchReceipt(
            branch_id=request.branch_id,
            task_id=request.task_id,
            episode=request.episode,
            rollout_seed=request.rollout_seed,
            route=ProviderRoute(
                decision=MemoryAuthorityDecision.BYPASS,
                provider_id="framesamp",
                specialist_id=None,
                authority_receipt_hash="a" * 64,
                authority_reason="test",
            ),
            success=False,
            technical_error=self.technical_error,
            steps=0,
            execution_receipt_hash="b" * 64,
        )


def _configure_fake_boundary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"mapping": {"BinFill": "framesamp"}}))
    monkeypatch.setattr(shard.v1, "MAPPING", mapping)
    monkeypatch.setattr(shard.v1, "build_executors", lambda **kwargs: {})
    monkeypatch.setattr(
        shard,
        "verify_execution_boundary",
        lambda **kwargs: (
            {"protocol_id": "selective_authority_integrated_full16_v1"},
            {"status": "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"},
            "c" * 64,
            {},
        ),
    )
    monkeypatch.setattr(
        shard,
        "process_fd_snapshot",
        lambda: {
            "open_file_descriptors": 32,
            "nvidia_or_dri_descriptors": 0,
            "device_descriptor_counts": {},
        },
    )
    monkeypatch.setattr(shard, "IntegratedFull16Runner", _FakeRunner)


def test_shard_runs_exactly_fifty_branches_without_scientific_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _FakeRunner.technical_error = None
    _configure_fake_boundary(monkeypatch, tmp_path)
    output = tmp_path / "output"
    status = shard.run_shard(
        output_root=output,
        runtime_preflight=tmp_path / "preflight.json",
        policy_seed=7,
        task_id="BinFill",
        framesamp_port=8707,
        symbolic_port=8807,
    )
    assert status["status"] == "COMPLETE_ZERO_TECHNICAL_ERROR"
    assert status["completed_receipts"] == 50
    assert status["scientific_metrics_computed"] == []
    assert "successes" not in status
    receipts = sorted((output / "receipts").rglob("episode-*.json"))
    assert len(receipts) == 50


def test_first_terminal_error_stops_shard_without_consuming_later_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _FakeRunner.technical_error = "RuntimeError: injected infrastructure failure"
    _configure_fake_boundary(monkeypatch, tmp_path)
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="first terminal technical error"):
        shard.run_shard(
            output_root=output,
            runtime_preflight=tmp_path / "preflight.json",
            policy_seed=42,
            task_id="BinFill",
            framesamp_port=8742,
            symbolic_port=8842,
        )
    receipts = sorted((output / "receipts").rglob("episode-*.json"))
    assert len(receipts) == 1
    failure = json.loads(
        (output / "shard-status/seed-42/BinFill.json").read_text()
    )
    assert failure["status"] == "FAIL_CLOSED_FIRST_TERMINAL_ERROR"
    assert failure["completed_receipts"] == 1
    assert failure["retry_replacement_or_backfill"] == 0
    assert failure["scientific_metrics_computed"] == []


def test_fd_guard_stops_before_schedule_continuation() -> None:
    with pytest.raises(RuntimeError, match="FD_HARD_STOP"):
        shard._guard_fd(  # noqa: SLF001
            {"open_file_descriptors": shard.FD_HARD_STOP},
            phase="test",
        )


def test_process_snapshot_is_internally_consistent() -> None:
    snapshot = shard.process_fd_snapshot()
    assert snapshot["open_file_descriptors"] > 0
    assert 0 <= snapshot["nvidia_or_dri_descriptors"] <= snapshot[
        "open_file_descriptors"
    ]


def test_attempt3_launcher_is_syntactically_valid_and_fail_fast() -> None:
    launcher = ROOT / "scripts/launch_selective_authority_integrated_full16_attempt3.sh"
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    source = launcher.read_text()
    assert "wait -n -p" in source
    assert "selective_authority_integrated_full16_v1_attempt3" in source
    assert "run_selective_authority_integrated_full16_shard_v2.py" in source
    assert "retry is forbidden" in source


def test_v1_receipt_conversion_used_by_shard_preserves_lowercase_route() -> None:
    request_receipt = _FakeRunner().run_branch(
        type(
            "Request",
            (),
            {
                "branch_id": "BinFill:0:7",
                "task_id": "BinFill",
                "episode": 0,
                "rollout_seed": 7,
            },
        )()
    )
    row = shard.v1.receipt_json(request_receipt)
    assert row["route"]["decision"] == "bypass"
    assert asdict(request_receipt)["route"]["decision"] is MemoryAuthorityDecision.BYPASS


def test_lane_finalizer_requires_all_sixteen_clean_shards_and_fixes_route_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        shard,
        "verify_execution_boundary",
        lambda **kwargs: (
            {"protocol_id": "selective_authority_integrated_full16_v1"},
            {"status": "ATTEMPT3_EXECUTION_FROZEN_BEFORE_OUTCOMES"},
            "c" * 64,
            {},
        ),
    )
    output = tmp_path / "output"
    mapping = json.loads(shard.v1.MAPPING.read_text())["mapping"]
    for task in sorted(mapping):
        status = output / "shard-status/seed-7" / f"{task}.json"
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text(
            json.dumps(
                {
                    "status": "COMPLETE_ZERO_TECHNICAL_ERROR",
                    "completed_receipts": 50,
                    "terminal_errors": 0,
                    "execution_freeze_sha256": "c" * 64,
                }
            )
        )
        for episode in range(50):
            receipt = output / "receipts/seed-7" / task / f"episode-{episode:02d}.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(
                json.dumps(
                    {
                        "branch_id": f"{task}:{episode}:7",
                        "task_id": task,
                        "episode": episode,
                        "rollout_seed": 7,
                        "technical_error": None,
                        "success": episode % 2 == 0,
                        "route": {
                            "decision": "augment" if task == "PatternLock" else "bypass"
                        },
                    }
                )
            )
    result_path = shard.finalize_lane(
        output_root=output,
        runtime_preflight=tmp_path / "preflight.json",
        policy_seed=7,
    )
    result = json.loads(result_path.read_text())
    assert result["status"] == "COMPLETE"
    assert result["terminal_branches"] == 800
    assert result["successes"] == 400
    assert result["augment_count"] == 50
    assert result["bypass_count"] == 750
    assert result["abstain_count"] == 0
    assert result["process_shards"] == 16
