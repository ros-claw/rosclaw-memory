"""Fail-closed authority semantics: relevance is not action authority."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from rosclaw_memory.contracts.evidence import canonical_sha256


class MemoryAuthorityDecision(str, Enum):
    BYPASS = "bypass"
    AUGMENT = "augment"
    ABSTAIN = "abstain"


@dataclass(frozen=True, slots=True)
class AuthorityInput:
    task_identity: str
    body_identity: str
    memory_identity: str
    context_session_id: str
    memory_session_id: str
    relevance: float
    applicability: float
    utility_evidence_id: str | None
    runtime_safe: bool
    specialist_id: str | None = None
    specialist_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class AuthorityResult:
    decision: MemoryAuthorityDecision
    reason: str
    evidence_refs: tuple[str, ...]
    specialist_id: str | None
    receipt_hash: str


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MemoryAuthorityPlane:
    """Evaluate a frozen registry with default BYPASS and unsafe ABSTAIN."""

    def __init__(self, registry: Mapping[str, Any], *, registry_file_sha256: str | None = None):
        if registry.get("schema_version") != "rosclaw.selective_specialist_registry.v1":
            raise ValueError("unsupported authority registry schema")
        if str(registry.get("default_decision", "")).upper() != "BYPASS":
            raise ValueError("registry default must be BYPASS")
        if registry.get("test_outcomes_available_to_registry_selection") is not False:
            raise ValueError("registry selection must not use test outcomes")
        self._registry = dict(registry)
        self.registry_file_sha256 = registry_file_sha256
        self._by_task: dict[str, dict[str, Any]] = {}
        for specialist in registry.get("specialists", []):
            if not specialist.get("qualified"):
                continue
            for task in specialist.get("task_ids", []):
                if task in self._by_task:
                    raise ValueError(f"multiple qualified specialists for {task}")
                self._by_task[str(task)] = specialist

    @classmethod
    def from_file(cls, path: str | Path) -> MemoryAuthorityPlane:
        source = Path(path)
        return cls(json.loads(source.read_text()), registry_file_sha256=_file_sha256(source))

    def decide(self, authority_input: AuthorityInput) -> AuthorityResult:
        evidence_refs: tuple[str, ...] = ()
        specialist = self._by_task.get(authority_input.task_identity)
        if not authority_input.runtime_safe:
            return self._result(
                MemoryAuthorityDecision.ABSTAIN,
                "runtime safety gate failed",
                evidence_refs,
                None,
                authority_input,
            )
        if authority_input.context_session_id != authority_input.memory_session_id:
            return self._result(
                MemoryAuthorityDecision.BYPASS,
                "memory session does not match current context",
                evidence_refs,
                None,
                authority_input,
            )
        if specialist is None:
            return self._result(
                MemoryAuthorityDecision.BYPASS,
                "no evidence-qualified specialist for task",
                evidence_refs,
                None,
                authority_input,
            )
        expected_id = specialist["specialist_id"]
        expected_sha = specialist["algorithm_sha256"]
        evidence = specialist.get("evidence", {})
        evidence_refs = tuple(str(value) for value in evidence.get("evidence_refs", []))
        checks = (
            authority_input.specialist_id == expected_id,
            authority_input.specialist_sha256 == expected_sha,
            authority_input.relevance >= float(specialist.get("min_relevance", 1.0)),
            authority_input.applicability >= 1.0,
            authority_input.utility_evidence_id == evidence.get("evidence_id"),
            evidence.get("gate_passed") is True,
            evidence.get("test_outcomes_used_for_selection") is False,
        )
        if not all(checks):
            return self._result(
                MemoryAuthorityDecision.BYPASS,
                "specialist identity, applicability, or utility qualification failed",
                evidence_refs,
                None,
                authority_input,
            )
        return self._result(
            MemoryAuthorityDecision.AUGMENT,
            "all frozen authority gates passed",
            evidence_refs,
            expected_id,
            authority_input,
        )

    @staticmethod
    def _result(
        decision: MemoryAuthorityDecision,
        reason: str,
        evidence_refs: tuple[str, ...],
        specialist_id: str | None,
        authority_input: AuthorityInput,
    ) -> AuthorityResult:
        receipt_hash = canonical_sha256(
            {
                "decision": decision.value,
                "reason": reason,
                "evidence_refs": evidence_refs,
                "specialist_id": specialist_id,
                "input": {
                    name: getattr(authority_input, name)
                    for name in authority_input.__dataclass_fields__
                },
            }
        )
        return AuthorityResult(decision, reason, evidence_refs, specialist_id, receipt_hash)
