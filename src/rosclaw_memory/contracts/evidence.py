"""Minimal public schemas for the history-to-outcome proof chain."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


def canonical_sha256(value: Any) -> str:
    """Hash JSON-compatible content with one stable serialization."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class MemoryEvidenceV1:
    history_sha256: str
    memory_sha256: str
    session_id: str
    evidence_refs: tuple[str, ...] = ()

    def receipt_hash(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class MemoryDecisionReceiptV1:
    memory_evidence_sha256: str
    relevance: float
    applicability: float
    utility_evidence_id: str | None
    decision_inputs_sha256: str

    def receipt_hash(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class AuthorityDecisionReceiptV1:
    memory_decision_sha256: str
    decision: str
    reason: str
    specialist_id: str | None
    specialist_sha256: str | None
    evidence_refs: tuple[str, ...] = ()

    def receipt_hash(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class ExecutionReceiptV1:
    authority_receipt_sha256: str
    policy_conditioning_sha256: str | None
    action_trace_sha256: str
    outcome: str
    technical_error: str | None = None

    def receipt_hash(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class PatchProofV1:
    memory_evidence: MemoryEvidenceV1
    memory_decision: MemoryDecisionReceiptV1
    authority_decision: AuthorityDecisionReceiptV1
    execution: ExecutionReceiptV1

    def verify(self) -> tuple[bool, tuple[str, ...]]:
        errors: list[str] = []
        memory_hash = self.memory_evidence.receipt_hash()
        if self.memory_decision.memory_evidence_sha256 != memory_hash:
            errors.append("memory decision does not bind MemoryEvidenceV1")
        decision_hash = self.memory_decision.receipt_hash()
        if self.authority_decision.memory_decision_sha256 != decision_hash:
            errors.append("authority decision does not bind MemoryDecisionReceiptV1")
        authority_hash = self.authority_decision.receipt_hash()
        if self.execution.authority_receipt_sha256 != authority_hash:
            errors.append("execution does not bind AuthorityDecisionReceiptV1")
        return not errors, tuple(errors)

    def receipt_hash(self) -> str:
        return canonical_sha256(
            {
                "memory_evidence": asdict(self.memory_evidence),
                "memory_decision": asdict(self.memory_decision),
                "authority_decision": asdict(self.authority_decision),
                "execution": asdict(self.execution),
            }
        )


def reject_motor_authority(payload: Mapping[str, Any]) -> None:
    """Fail if specialist conditioning tries to smuggle a motor command."""

    forbidden = {"action", "actions", "motor_command", "joint_command", "waypoint"}
    overlap = forbidden.intersection(payload)
    if overlap:
        raise ValueError(
            "specialist conditioning contains motor-authority fields: "
            f"{sorted(overlap)}"
        )
