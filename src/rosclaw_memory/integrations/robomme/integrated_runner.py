"""Single-path selective Authority runner contract for RoboMME Full16."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from rosclaw_memory.authority import (
    AuthorityInput,
    MemoryAuthorityDecision,
    MemoryAuthorityPlane,
)

ALLOWED_SEEDS = (7, 42, 123)
EPISODE_RANGE = range(50)


@dataclass(frozen=True, slots=True)
class IntegratedBranchRequest:
    task_id: str
    episode: int
    rollout_seed: int
    context_session_id: str
    memory_session_id: str
    runtime_safe: bool = True
    body_identity: str = "RoboMME-default-body"
    memory_identity: str = "active-session-memory"

    @property
    def branch_id(self) -> str:
        return f"{self.task_id}:{self.episode}:{self.rollout_seed}"


@dataclass(frozen=True, slots=True)
class ProviderRoute:
    decision: MemoryAuthorityDecision
    provider_id: str | None
    specialist_id: str | None
    authority_receipt_hash: str
    authority_reason: str


@dataclass(frozen=True, slots=True)
class BranchExecution:
    success: bool
    steps: int | None = None
    execution_receipt_hash: str | None = None


@dataclass(frozen=True, slots=True)
class IntegratedBranchReceipt:
    branch_id: str
    task_id: str
    episode: int
    rollout_seed: int
    route: ProviderRoute
    success: bool
    technical_error: str | None
    steps: int | None
    execution_receipt_hash: str | None


@runtime_checkable
class BranchExecutor(Protocol):
    """Concrete provider adapter; it receives no evaluator or previous outcome."""

    def execute(
        self, request: IntegratedBranchRequest, route: ProviderRoute
    ) -> BranchExecution: ...


class IntegratedFull16Runner:
    """Route every branch once through the frozen Authority Plane.

    A branch identity is consumed before calling the provider. Therefore an exception
    cannot be retried or replaced within the same runner instance.
    """

    def __init__(
        self,
        *,
        registry_path: str | Path,
        task_mapping_path: str | Path,
        executors: Mapping[str, BranchExecutor],
    ) -> None:
        registry_file = Path(registry_path)
        mapping_file = Path(task_mapping_path)
        registry = json.loads(registry_file.read_text())
        mapping = json.loads(mapping_file.read_text())
        self._authority = MemoryAuthorityPlane.from_file(registry_file)
        self._task_mapping = {
            str(task): str(provider) for task, provider in mapping["mapping"].items()
        }
        self._specialists = {
            str(task): specialist
            for specialist in registry.get("specialists", [])
            if specialist.get("qualified") is True
            for task in specialist.get("task_ids", [])
        }
        self._executors = dict(executors)
        self._seen: set[str] = set()

    @property
    def seen_branch_count(self) -> int:
        return len(self._seen)

    def run_branch(self, request: IntegratedBranchRequest) -> IntegratedBranchReceipt:
        self._validate_request(request)
        if request.branch_id in self._seen:
            raise ValueError(f"duplicate/retry branch rejected: {request.branch_id}")
        self._seen.add(request.branch_id)

        specialist = self._specialists.get(request.task_id)
        evidence = specialist.get("evidence", {}) if specialist else {}
        authority_result = self._authority.decide(
            AuthorityInput(
                task_identity=request.task_id,
                body_identity=request.body_identity,
                memory_identity=request.memory_identity,
                context_session_id=request.context_session_id,
                memory_session_id=request.memory_session_id,
                relevance=1.0 if specialist else 0.0,
                applicability=1.0 if specialist else 0.0,
                utility_evidence_id=evidence.get("evidence_id") if specialist else None,
                runtime_safe=request.runtime_safe,
                specialist_id=specialist.get("specialist_id") if specialist else None,
                specialist_sha256=(
                    specialist.get("algorithm_sha256") if specialist else None
                ),
            )
        )
        provider_id: str | None
        if authority_result.decision is MemoryAuthorityDecision.AUGMENT:
            provider_id = authority_result.specialist_id
        elif authority_result.decision is MemoryAuthorityDecision.BYPASS:
            provider_id = self._task_mapping[request.task_id]
        else:
            provider_id = None
        route = ProviderRoute(
            decision=authority_result.decision,
            provider_id=provider_id,
            specialist_id=authority_result.specialist_id,
            authority_receipt_hash=authority_result.receipt_hash,
            authority_reason=authority_result.reason,
        )
        if provider_id is None:
            return self._receipt(request, route, success=False, technical_error=None)
        executor = self._executors.get(provider_id)
        if executor is None:
            return self._receipt(
                request,
                route,
                success=False,
                technical_error=f"missing frozen provider executor: {provider_id}",
            )
        try:
            execution = executor.execute(request, route)
        except Exception as error:  # provider failure becomes a terminal branch receipt
            return self._receipt(
                request,
                route,
                success=False,
                technical_error=f"{type(error).__name__}: {error}",
            )
        return self._receipt(
            request,
            route,
            success=execution.success,
            technical_error=None,
            steps=execution.steps,
            execution_receipt_hash=execution.execution_receipt_hash,
        )

    def run_frozen_schedule(self) -> list[IntegratedBranchReceipt]:
        receipts = []
        for task_id in sorted(self._task_mapping):
            for rollout_seed in ALLOWED_SEEDS:
                for episode in EPISODE_RANGE:
                    session_id = f"{task_id}:{episode}:{rollout_seed}"
                    receipts.append(
                        self.run_branch(
                            IntegratedBranchRequest(
                                task_id=task_id,
                                episode=episode,
                                rollout_seed=rollout_seed,
                                context_session_id=session_id,
                                memory_session_id=session_id,
                            )
                        )
                    )
        if len(receipts) != 2400:
            raise RuntimeError(f"frozen schedule size changed: {len(receipts)}")
        return receipts

    def _validate_request(self, request: IntegratedBranchRequest) -> None:
        if request.task_id not in self._task_mapping:
            raise ValueError(f"task is outside frozen Full16: {request.task_id}")
        if request.episode not in EPISODE_RANGE:
            raise ValueError(f"episode is outside frozen range: {request.episode}")
        if request.rollout_seed not in ALLOWED_SEEDS:
            raise ValueError(f"rollout seed is not frozen: {request.rollout_seed}")

    @staticmethod
    def _receipt(
        request: IntegratedBranchRequest,
        route: ProviderRoute,
        *,
        success: bool,
        technical_error: str | None,
        steps: int | None = None,
        execution_receipt_hash: str | None = None,
    ) -> IntegratedBranchReceipt:
        return IntegratedBranchReceipt(
            branch_id=request.branch_id,
            task_id=request.task_id,
            episode=request.episode,
            rollout_seed=request.rollout_seed,
            route=route,
            success=success,
            technical_error=technical_error,
            steps=steps,
            execution_receipt_hash=execution_receipt_hash,
        )
