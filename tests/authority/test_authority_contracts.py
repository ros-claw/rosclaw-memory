from __future__ import annotations

import inspect
import json
from dataclasses import fields
from pathlib import Path

import pytest

from rosclaw_memory.authority import (
    AuthorityInput,
    MemoryAuthorityDecision,
    MemoryAuthorityPlane,
)
from rosclaw_memory.specialists import PolicyConditioning

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json"
ALGORITHM_SHA = "05d8e40ac8d5a27025f7538059e0800084ac2beb4b4f408ec52fd94c8f72d423"


def request(**overrides: object) -> AuthorityInput:
    values = {
        "task_identity": "PatternLock",
        "body_identity": "robomme_franka",
        "memory_identity": "sha256:memory",
        "context_session_id": "session-a",
        "memory_session_id": "session-a",
        "relevance": 1.0,
        "applicability": 1.0,
        "utility_evidence_id": "structured_trajectory_patternlock_hard_confirmation_v12",
        "runtime_safe": True,
        "specialist_id": "structured_trajectory_patternlock_v12",
        "specialist_sha256": ALGORITHM_SHA,
    }
    values.update(overrides)
    return AuthorityInput(**values)  # type: ignore[arg-type]


def plane() -> MemoryAuthorityPlane:
    return MemoryAuthorityPlane.from_file(REGISTRY)


def test_default_authority_is_bypass() -> None:
    result = plane().decide(
        request(
            task_identity="VideoUnmask",
            specialist_id=None,
            specialist_sha256=None,
        )
    )
    assert result.decision is MemoryAuthorityDecision.BYPASS


def test_qualified_patternlock_can_augment() -> None:
    assert plane().decide(request()).decision is MemoryAuthorityDecision.AUGMENT


@pytest.mark.parametrize(
    "change",
    [
        {"specialist_sha256": "0" * 64},
        {"utility_evidence_id": None},
        {"applicability": 0.99},
        {"relevance": 0.99},
    ],
)
def test_unqualified_specialist_cannot_augment(change: dict[str, object]) -> None:
    assert plane().decide(request(**change)).decision is MemoryAuthorityDecision.BYPASS


def test_wrong_session_rejected() -> None:
    result = plane().decide(request(memory_session_id="session-b"))
    assert result.decision is MemoryAuthorityDecision.BYPASS
    assert "session" in result.reason


def test_runtime_unsafe_abstains() -> None:
    assert plane().decide(request(runtime_safe=False)).decision is MemoryAuthorityDecision.ABSTAIN


def test_specialist_cannot_issue_motor_command() -> None:
    with pytest.raises(ValueError, match="motor-authority"):
        PolicyConditioning("v1", {"joint_command": [0.0]}, "a" * 64)


def test_authority_never_accepts_test_outcome() -> None:
    names = {field.name for field in fields(AuthorityInput)}
    assert "outcome" not in names
    assert "test_outcome" not in names


def test_no_hidden_actor_or_evaluator_state_access() -> None:
    names = {field.name for field in fields(AuthorityInput)}
    assert not names.intersection(
        {"actor_state", "hidden_state", "evaluator_state", "oracle_state"}
    )


def test_registry_frozen_and_selection_precedes_test_outcomes() -> None:
    registry = json.loads(REGISTRY.read_text())
    assert registry["status"] == "FROZEN_BEFORE_PATTERNLOCK_OFFICIAL_SPECIALIST_OUTCOMES"
    assert registry["test_outcomes_available_to_registry_selection"] is False
    assert registry["default_decision"] == "BYPASS"


def test_authority_source_has_no_policy_outcome_argument() -> None:
    signature = inspect.signature(MemoryAuthorityPlane.decide)
    assert tuple(signature.parameters) == ("self", "authority_input")
