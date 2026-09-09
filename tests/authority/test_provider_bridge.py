from __future__ import annotations

import json
from pathlib import Path

import pytest

from rosclaw_memory.authority import MemoryAuthorityDecision
from rosclaw_memory.integrations.robomme import (
    FrozenProviderBridge,
    IntegratedBranchRequest,
    ProviderResult,
    ProviderRoute,
)

SHA = "a" * 64


def request() -> IntegratedBranchRequest:
    return IntegratedBranchRequest(
        task_id="VideoUnmask",
        episode=3,
        rollout_seed=42,
        context_session_id="VideoUnmask:3:42",
        memory_session_id="VideoUnmask:3:42",
    )


def route(provider_id: str = "memer") -> ProviderRoute:
    return ProviderRoute(
        decision=MemoryAuthorityDecision.BYPASS,
        provider_id=provider_id,
        specialist_id=None,
        authority_receipt_hash="b" * 64,
        authority_reason="no evidence-qualified specialist for task",
    )


class SuccessProvider:
    def run_branch(self, branch, selected_route, branch_directory):  # noqa: ANN001
        assert branch.branch_id == "VideoUnmask:3:42"
        assert selected_route.provider_id == "memer"
        assert list(branch_directory.iterdir()) == [branch_directory / "CONSUMED.json"]
        return ProviderResult(
            success=True,
            steps=91,
            trace_sha256="c" * 64,
            video_sha256="d" * 64,
            provider_receipt_sha256="e" * 64,
        )


class FailingProvider:
    def run_branch(self, branch, selected_route, branch_directory):  # noqa: ANN001
        del branch, selected_route, branch_directory
        raise RuntimeError("simulator failed after consumption")


class ForbiddenProvider:
    def run_branch(self, branch, selected_route, branch_directory):  # noqa: ANN001
        del selected_route, branch_directory
        return {
            "branch_id": branch.branch_id,
            "provider_id": "memer",
            "success": True,
            "steps": 1,
            "trace_sha256": "c" * 64,
            "video_sha256": "d" * 64,
            "provider_receipt_sha256": "e" * 64,
            "forbidden_state_access_count": 1,
            "retry_count": 0,
            "replacement_count": 0,
        }


def bridge(tmp_path: Path, provider) -> FrozenProviderBridge:  # noqa: ANN001
    return FrozenProviderBridge(
        provider_id="memer",
        provider=provider,
        output_root=tmp_path,
        execution_binding_sha256=SHA,
    )


def branch_dir(root: Path) -> Path:
    return root / "branches/VideoUnmask/seed-42/episode-03"


def test_success_is_content_addressed_and_terminal(tmp_path: Path) -> None:
    execution = bridge(tmp_path, SuccessProvider()).execute(request(), route())
    assert execution.success is True
    assert execution.steps == 91
    assert len(execution.execution_receipt_hash or "") == 64
    consumed = json.loads((branch_dir(tmp_path) / "CONSUMED.json").read_text())
    terminal = json.loads((branch_dir(tmp_path) / "TERMINAL.json").read_text())
    assert consumed["outcomes_visible_before_consumption"] == 0
    assert terminal["execution_receipt_hash"] == execution.execution_receipt_hash


def test_consumption_survives_new_bridge_and_rejects_retry(tmp_path: Path) -> None:
    bridge(tmp_path, SuccessProvider()).execute(request(), route())
    with pytest.raises(ValueError, match="durably consumed branch"):
        bridge(tmp_path, SuccessProvider()).execute(request(), route())


def test_provider_failure_is_terminal_and_not_retryable(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="simulator failed"):
        bridge(tmp_path, FailingProvider()).execute(request(), route())
    error = json.loads((branch_dir(tmp_path) / "TERMINAL_ERROR.json").read_text())
    assert error["retry_authorized"] is False
    with pytest.raises(ValueError, match="durably consumed branch"):
        bridge(tmp_path, SuccessProvider()).execute(request(), route())


def test_forbidden_access_receipt_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="forbidden_state_access_count"):
        bridge(tmp_path, ForbiddenProvider()).execute(request(), route())
    assert (branch_dir(tmp_path) / "TERMINAL_ERROR.json").is_file()


def test_route_mismatch_is_rejected_before_consumption(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="route/provider mismatch"):
        bridge(tmp_path, SuccessProvider()).execute(request(), route("framesamp"))
    assert not branch_dir(tmp_path).exists()
