"""Fail-closed bridge from an Authority route to one concrete RoboMME provider.

The bridge deliberately owns the durable branch-consumption boundary.  Creating
the branch directory consumes the branch before provider code is called, so a
crash, exception, or malformed result cannot be retried by constructing a new
runner instance.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rosclaw_memory.contracts.evidence import canonical_sha256
from rosclaw_memory.integrations.robomme.integrated_runner import (
    BranchExecution,
    IntegratedBranchRequest,
    ProviderRoute,
)

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_PROVIDER_RESULT_KEYS = frozenset(
    {
        "schema_version",
        "branch_id",
        "provider_id",
        "success",
        "steps",
        "trace_sha256",
        "video_sha256",
        "provider_receipt_sha256",
        "forbidden_state_access_count",
        "retry_count",
        "replacement_count",
    }
)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """Minimal result returned by provider code after one terminal rollout."""

    success: bool
    steps: int
    trace_sha256: str
    video_sha256: str
    provider_receipt_sha256: str
    forbidden_state_access_count: int = 0
    retry_count: int = 0
    replacement_count: int = 0


@runtime_checkable
class RoboMMEBranchProvider(Protocol):
    """Stateful provider implementation with no access to prior outcomes."""

    def run_branch(
        self,
        request: IntegratedBranchRequest,
        route: ProviderRoute,
        branch_directory: Path,
    ) -> ProviderResult | Mapping[str, Any]: ...


class FrozenProviderBridge:
    """Persistently consume and validate one provider's branches.

    The provider receives only the Authority request, the current route, and an
    empty branch-local output directory.  Historical results are not parameters
    of this interface and must remain absent from the execution container.
    """

    def __init__(
        self,
        *,
        provider_id: str,
        provider: RoboMMEBranchProvider,
        output_root: str | Path,
        execution_binding_sha256: str,
    ) -> None:
        self.provider_id = self._validate_identifier(provider_id, "provider_id")
        self.provider = provider
        self.output_root = Path(output_root)
        if not re.fullmatch(r"[0-9a-f]{64}", execution_binding_sha256):
            raise ValueError("execution_binding_sha256 must be lowercase SHA-256")
        self.execution_binding_sha256 = execution_binding_sha256

    def execute(
        self, request: IntegratedBranchRequest, route: ProviderRoute
    ) -> BranchExecution:
        if route.provider_id != self.provider_id:
            raise ValueError(
                f"route/provider mismatch: {route.provider_id!r} != {self.provider_id!r}"
            )
        task = self._validate_identifier(request.task_id, "task_id")
        branch_directory = (
            self.output_root
            / "branches"
            / task
            / f"seed-{request.rollout_seed}"
            / f"episode-{request.episode:02d}"
        )
        try:
            branch_directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise ValueError(
                f"durably consumed branch cannot be retried: {request.branch_id}"
            ) from error

        consumed = {
            "schema_version": "rosclaw_memory.integrated_branch_consumed.v1",
            "branch_id": request.branch_id,
            "request": asdict(request),
            "route": {
                "decision": route.decision.value,
                "provider_id": route.provider_id,
                "specialist_id": route.specialist_id,
                "authority_receipt_hash": route.authority_receipt_hash,
                "authority_reason": route.authority_reason,
            },
            "execution_binding_sha256": self.execution_binding_sha256,
            "outcomes_visible_before_consumption": 0,
            "retry_authorized": False,
            "replacement_authorized": False,
        }
        _atomic_json(branch_directory / "CONSUMED.json", consumed)

        try:
            raw = self.provider.run_branch(request, route, branch_directory)
            if isinstance(raw, ProviderResult):
                result = {
                    "schema_version": "rosclaw_memory.robomme_provider_result.v1",
                    "branch_id": request.branch_id,
                    "provider_id": self.provider_id,
                    **asdict(raw),
                }
            else:
                result = dict(raw)
            normalized = self._validate_result(request, result)
            receipt_material = {
                "schema_version": "rosclaw_memory.integrated_branch_execution.v1",
                "branch_id": request.branch_id,
                "provider_id": self.provider_id,
                "authority_receipt_hash": route.authority_receipt_hash,
                "execution_binding_sha256": self.execution_binding_sha256,
                "result": normalized,
            }
            execution_receipt_hash = canonical_sha256(receipt_material)
            receipt_material["execution_receipt_hash"] = execution_receipt_hash
            _atomic_json(branch_directory / "TERMINAL.json", receipt_material)
            return BranchExecution(
                success=bool(normalized["success"]),
                steps=int(normalized["steps"]),
                execution_receipt_hash=execution_receipt_hash,
            )
        except BaseException as error:
            terminal_error = {
                "schema_version": "rosclaw_memory.integrated_branch_error.v1",
                "branch_id": request.branch_id,
                "provider_id": self.provider_id,
                "authority_receipt_hash": route.authority_receipt_hash,
                "execution_binding_sha256": self.execution_binding_sha256,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "retry_authorized": False,
                "replacement_authorized": False,
            }
            terminal_error["error_receipt_hash"] = canonical_sha256(terminal_error)
            _atomic_json(branch_directory / "TERMINAL_ERROR.json", terminal_error)
            raise

    def _validate_result(
        self, request: IntegratedBranchRequest, result: Mapping[str, Any]
    ) -> dict[str, Any]:
        unknown = set(result).difference(_PROVIDER_RESULT_KEYS)
        if unknown:
            raise ValueError(f"provider returned unapproved result fields: {sorted(unknown)}")
        expected = {
            "schema_version": "rosclaw_memory.robomme_provider_result.v1",
            "branch_id": request.branch_id,
            "provider_id": self.provider_id,
            "forbidden_state_access_count": 0,
            "retry_count": 0,
            "replacement_count": 0,
        }
        for name, value in expected.items():
            if result.get(name, value if name == "schema_version" else None) != value:
                raise ValueError(f"provider result failed {name}: expected {value!r}")
        if type(result.get("success")) is not bool:
            raise ValueError("provider success must be a bool")
        steps = result.get("steps")
        if type(steps) is not int or steps < 0:
            raise ValueError("provider steps must be a non-negative int")
        for name in ("trace_sha256", "video_sha256", "provider_receipt_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(result.get(name, ""))):
                raise ValueError(f"provider {name} must be lowercase SHA-256")
        return {
            "schema_version": expected["schema_version"],
            "branch_id": request.branch_id,
            "provider_id": self.provider_id,
            "success": result["success"],
            "steps": steps,
            "trace_sha256": result["trace_sha256"],
            "video_sha256": result["video_sha256"],
            "provider_receipt_sha256": result["provider_receipt_sha256"],
            "forbidden_state_access_count": 0,
            "retry_count": 0,
            "replacement_count": 0,
        }

    @staticmethod
    def _validate_identifier(value: str, label: str) -> str:
        normalized = str(value)
        if not _SAFE_ID.fullmatch(normalized):
            raise ValueError(f"unsafe {label}: {value!r}")
        return normalized


__all__ = [
    "FrozenProviderBridge",
    "ProviderResult",
    "RoboMMEBranchProvider",
]
