"""Evidence-governed authority for memory-conditioned policy specialists.

Relevance answers whether a memory concerns the current task.  Utility answers
whether using that memory has helped under an independently frozen comparison.
Authority is the separate, final permission to alter physical execution.

This module deliberately defaults to BYPASS.  It is a governance layer, not a
learned online router, and it never consumes evaluation outcomes at runtime.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_EVIDENCE_SPLITS = frozenset(
    {"train", "validation", "generated_holdout", "approved_online_physical"}
)
_ALLOWED_BOUNDARIES = frozenset(
    {"episode_start", "action_chunk_boundary", "pre_commit"}
)


class MemoryAuthorityDecision(str, Enum):
    """The only effects the authority plane may grant."""

    BYPASS = "BYPASS"
    AUGMENT = "AUGMENT"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True, slots=True)
class SpecialistEvidence:
    """Frozen paired evidence supporting one specialist registration."""

    evidence_id: str
    source_split: str
    paired_episode_count: int
    specialist_successes: int
    control_successes: int
    rescues: int
    harms: int
    algorithm_sha256: str
    evidence_refs: tuple[str, ...]
    gate_passed: bool
    selected_before_outcomes: bool = True
    test_outcomes_used_for_selection: bool = False

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("evidence_id must be non-empty")
        if self.source_split not in _ALLOWED_EVIDENCE_SPLITS:
            raise ValueError(
                "source_split must be train, validation, generated_holdout, "
                "or approved_online_physical"
            )
        if not _SHA256_RE.fullmatch(self.algorithm_sha256):
            raise ValueError("algorithm_sha256 must be 64 lowercase hexadecimal characters")
        if self.paired_episode_count <= 0:
            raise ValueError("paired_episode_count must be positive")
        for name in (
            "specialist_successes",
            "control_successes",
            "rescues",
            "harms",
        ):
            value = getattr(self, name)
            if value < 0 or value > self.paired_episode_count:
                raise ValueError(f"{name} must be in [0, paired_episode_count]")
        if self.rescues + self.harms > self.paired_episode_count:
            raise ValueError("rescues plus harms cannot exceed paired_episode_count")
        if not self.evidence_refs or any(not ref.strip() for ref in self.evidence_refs):
            raise ValueError("evidence_refs must contain non-empty content-addressed references")

    @property
    def harm_rate(self) -> float:
        return self.harms / self.paired_episode_count

    @property
    def net_rescues(self) -> int:
        return self.rescues - self.harms


@dataclass(frozen=True, slots=True)
class SpecialistRegistration:
    """Immutable authority grant candidate for a bounded task and boundary."""

    specialist_id: str
    provider_id: str
    policy_id: str
    task_ids: tuple[str, ...]
    algorithm_sha256: str
    evidence: SpecialistEvidence
    authority_boundaries: tuple[str, ...] = ("episode_start",)
    min_relevance: float = 1.0
    min_paired_episodes: int = 20
    max_harm_rate: float = 0.05
    fail_closed_on_invalid: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("specialist_id", "provider_id", "policy_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")
        if not self.task_ids or any(not task.strip() for task in self.task_ids):
            raise ValueError("task_ids must contain non-empty task identifiers")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        if not _SHA256_RE.fullmatch(self.algorithm_sha256):
            raise ValueError("algorithm_sha256 must be 64 lowercase hexadecimal characters")
        if self.algorithm_sha256 != self.evidence.algorithm_sha256:
            raise ValueError("registration algorithm does not match frozen evidence")
        if not self.authority_boundaries or any(
            boundary not in _ALLOWED_BOUNDARIES for boundary in self.authority_boundaries
        ):
            raise ValueError("authority_boundaries contain an unsupported decision boundary")
        if not 0.0 <= self.min_relevance <= 1.0:
            raise ValueError("min_relevance must be in [0, 1]")
        if self.min_paired_episodes <= 0:
            raise ValueError("min_paired_episodes must be positive")
        if not 0.0 <= self.max_harm_rate <= 1.0:
            raise ValueError("max_harm_rate must be in [0, 1]")

    def qualification_failures(self) -> tuple[str, ...]:
        failures: list[str] = []
        evidence = self.evidence
        if not evidence.gate_passed:
            failures.append("evidence gate did not pass")
        if evidence.paired_episode_count < self.min_paired_episodes:
            failures.append("insufficient independent paired episodes")
        if evidence.net_rescues <= 0:
            failures.append("paired evidence has no positive net rescues")
        if evidence.harm_rate > self.max_harm_rate:
            failures.append("paired harm rate exceeds registration limit")
        if not evidence.selected_before_outcomes:
            failures.append("specialist was selected after observing evaluation outcomes")
        if evidence.test_outcomes_used_for_selection:
            failures.append("test outcomes were used for specialist selection")
        return tuple(failures)

    @property
    def qualified(self) -> bool:
        return not self.qualification_failures()


class SelectiveSpecialistRegistry:
    """Frozen, deterministic task-to-specialist registry.

    A task may have at most one registered specialist.  Ambiguous authority is
    rejected at construction instead of resolved using evaluation outcomes.
    """

    def __init__(self, registrations: Iterable[SpecialistRegistration] = ()) -> None:
        self._by_task: dict[str, SpecialistRegistration] = {}
        self._by_id: dict[str, SpecialistRegistration] = {}
        for registration in registrations:
            self.register(registration)

    def register(self, registration: SpecialistRegistration) -> None:
        if registration.specialist_id in self._by_id:
            raise ValueError(f"duplicate specialist_id: {registration.specialist_id}")
        collisions = sorted(task for task in registration.task_ids if task in self._by_task)
        if collisions:
            raise ValueError(f"ambiguous specialist authority for tasks: {collisions}")
        self._by_id[registration.specialist_id] = registration
        for task in registration.task_ids:
            self._by_task[task] = registration

    def for_task(self, task_id: str) -> SpecialistRegistration | None:
        return self._by_task.get(task_id)

    def registrations(self) -> tuple[SpecialistRegistration, ...]:
        return tuple(self._by_id[key] for key in sorted(self._by_id))


@dataclass(frozen=True, slots=True)
class MemoryAuthorityRequest:
    """Runtime facts available before memory may affect physical actions."""

    task_id: str
    base_policy_id: str
    decision_boundary: str
    memory_available: bool
    relevance_score: float
    identity_bound: bool
    applicability_matched: bool
    runtime_safe: bool
    observed_algorithm_sha256: str | None = None
    requested_specialist_id: str | None = None
    action_commitment_started: bool = False

    def __post_init__(self) -> None:
        if not self.task_id.strip() or not self.base_policy_id.strip():
            raise ValueError("task_id and base_policy_id must be non-empty")
        if self.decision_boundary not in _ALLOWED_BOUNDARIES:
            raise ValueError("authority decisions are forbidden in the control hot path")
        if not 0.0 <= self.relevance_score <= 1.0:
            raise ValueError("relevance_score must be in [0, 1]")
        if self.observed_algorithm_sha256 is not None and not _SHA256_RE.fullmatch(
            self.observed_algorithm_sha256
        ):
            raise ValueError(
                "observed_algorithm_sha256 must be 64 lowercase hexadecimal characters"
            )


@dataclass(frozen=True, slots=True)
class MemoryAuthorityVerdict:
    decision: MemoryAuthorityDecision
    task_id: str
    selected_policy_id: str
    base_policy_id: str
    specialist_id: str | None
    provider_id: str | None
    relevance_established: bool
    utility_established: bool
    authority_granted: bool
    reason: str
    evidence_refs: tuple[str, ...] = ()
    qualification_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["decision"] = self.decision.value
        return value


class MemoryApplicabilityGateV1:
    """Grant memory authority only when relevance, utility, and safety all hold."""

    def __init__(self, registry: SelectiveSpecialistRegistry) -> None:
        self._registry = registry

    def decide(self, request: MemoryAuthorityRequest) -> MemoryAuthorityVerdict:
        registration = self._registry.for_task(request.task_id)
        relevance_threshold = registration.min_relevance if registration else 1.0
        relevance = bool(
            request.memory_available
            and request.identity_bound
            and request.applicability_matched
            and request.relevance_score >= relevance_threshold
        )
        failures = registration.qualification_failures() if registration else ()
        utility = bool(registration and not failures)

        if registration is None:
            return self._bypass(request, relevance, utility, "no specialist is registered")
        if request.requested_specialist_id not in {None, registration.specialist_id}:
            return self._invalid(
                request,
                registration,
                relevance,
                utility,
                "requested specialist does not match the frozen task registry",
            )
        if request.action_commitment_started:
            return self._bypass(
                request,
                relevance,
                utility,
                "authority cannot change after an action commitment starts",
                registration,
            )
        if request.decision_boundary not in registration.authority_boundaries:
            return self._bypass(
                request,
                relevance,
                utility,
                "specialist has no authority at this decision boundary",
                registration,
            )
        if not request.runtime_safe:
            return self._invalid(
                request, registration, relevance, utility, "runtime safety check failed"
            )
        if not request.memory_available:
            return self._bypass(
                request, relevance, utility, "required memory is unavailable", registration
            )
        if not request.identity_bound:
            return self._invalid(
                request, registration, relevance, utility, "memory identity is not bound"
            )
        if not request.applicability_matched:
            return self._bypass(
                request,
                relevance,
                utility,
                "memory applicability does not match the current state",
                registration,
            )
        if request.relevance_score < registration.min_relevance:
            return self._bypass(
                request,
                relevance,
                utility,
                "memory relevance is below the frozen threshold",
                registration,
            )
        if failures:
            return self._bypass(
                request,
                relevance,
                utility,
                "specialist lacks independent positive-utility evidence",
                registration,
                failures,
            )
        if request.observed_algorithm_sha256 != registration.algorithm_sha256:
            return self._invalid(
                request,
                registration,
                relevance,
                utility,
                "runtime algorithm hash does not match frozen specialist evidence",
            )
        return MemoryAuthorityVerdict(
            decision=MemoryAuthorityDecision.AUGMENT,
            task_id=request.task_id,
            selected_policy_id=registration.policy_id,
            base_policy_id=request.base_policy_id,
            specialist_id=registration.specialist_id,
            provider_id=registration.provider_id,
            relevance_established=True,
            utility_established=True,
            authority_granted=True,
            reason="relevance, independent utility, identity, applicability, and hash gates passed",
            evidence_refs=registration.evidence.evidence_refs,
        )

    def _invalid(
        self,
        request: MemoryAuthorityRequest,
        registration: SpecialistRegistration,
        relevance: bool,
        utility: bool,
        reason: str,
    ) -> MemoryAuthorityVerdict:
        if registration.fail_closed_on_invalid:
            return MemoryAuthorityVerdict(
                decision=MemoryAuthorityDecision.ABSTAIN,
                task_id=request.task_id,
                selected_policy_id="",
                base_policy_id=request.base_policy_id,
                specialist_id=registration.specialist_id,
                provider_id=registration.provider_id,
                relevance_established=relevance,
                utility_established=utility,
                authority_granted=False,
                reason=reason,
                evidence_refs=registration.evidence.evidence_refs,
            )
        return self._bypass(request, relevance, utility, reason, registration)

    @staticmethod
    def _bypass(
        request: MemoryAuthorityRequest,
        relevance: bool,
        utility: bool,
        reason: str,
        registration: SpecialistRegistration | None = None,
        failures: tuple[str, ...] = (),
    ) -> MemoryAuthorityVerdict:
        return MemoryAuthorityVerdict(
            decision=MemoryAuthorityDecision.BYPASS,
            task_id=request.task_id,
            selected_policy_id=request.base_policy_id,
            base_policy_id=request.base_policy_id,
            specialist_id=registration.specialist_id if registration else None,
            provider_id=registration.provider_id if registration else None,
            relevance_established=relevance,
            utility_established=utility,
            authority_granted=False,
            reason=reason,
            evidence_refs=registration.evidence.evidence_refs if registration else (),
            qualification_failures=failures,
        )


__all__ = [
    "MemoryApplicabilityGateV1",
    "MemoryAuthorityDecision",
    "MemoryAuthorityRequest",
    "MemoryAuthorityVerdict",
    "SelectiveSpecialistRegistry",
    "SpecialistEvidence",
    "SpecialistRegistration",
]
