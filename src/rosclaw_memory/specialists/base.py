"""The public specialist API deliberately excludes robot execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from rosclaw_memory.contracts.evidence import reject_motor_authority


@dataclass(frozen=True, slots=True)
class EmbodiedContext:
    task_identity: str
    body_identity: str
    session_id: str
    observation_sha256: str


@dataclass(frozen=True, slots=True)
class MemoryState:
    memory_identity: str
    session_id: str
    history_sha256: str
    content: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ApplicabilityEvidence:
    applicable: bool
    score: float
    reason: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("applicability score must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class PolicyConditioning:
    """Non-executable policy input produced by a specialist."""

    schema_version: str
    content: Mapping[str, Any]
    compiler_receipt_sha256: str

    def __post_init__(self) -> None:
        reject_motor_authority(self.content)


@runtime_checkable
class MemorySpecialist(Protocol):
    specialist_id: str
    version: str
    algorithm_sha256: str

    def applicability(
        self,
        context: EmbodiedContext,
        memory: MemoryState,
    ) -> ApplicabilityEvidence:
        ...

    def compile(
        self,
        context: EmbodiedContext,
        memory: MemoryState,
    ) -> PolicyConditioning:
        ...
