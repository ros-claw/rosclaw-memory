"""Train-only deterministic action-prefix replay for branch rollouts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

_RUNTIME_ACTOR_KEY = re.compile(
    r"^(?P<prefix>highlight_disk)_(?P<runtime_id>[0-9]+)_(?P<slot>[0-9]+)$"
)
_RUNTIME_ACTOR_BUCKET = "__rosclaw_runtime_named_actors__"


class BranchRestoreError(RuntimeError):
    """Raised when an action prefix cannot restore the requested branch point."""


@dataclass(frozen=True, slots=True)
class BranchPoint:
    task_id: str
    episode_id: int
    source_split: str
    action_prefix: tuple[tuple[float, ...], ...]
    source_artifact_sha256: str

    def __post_init__(self) -> None:
        if not self.task_id.strip() or self.episode_id < 0:
            raise ValueError("branch point requires task_id and non-negative episode_id")
        if self.source_split != "train":
            raise ValueError("branch rollout state may only come from the train split")
        if len(self.source_artifact_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.source_artifact_sha256
        ):
            raise ValueError("source artifact requires a lowercase sha256 digest")
        if any(
            not action or any(not math.isfinite(value) for value in action)
            for action in self.action_prefix
        ):
            raise ValueError("action prefix must contain non-empty finite actions")

    @property
    def action_prefix_sha256(self) -> str:
        payload = json.dumps(
            self.action_prefix,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["action_prefix_sha256"] = self.action_prefix_sha256
        result["prefix_steps"] = len(self.action_prefix)
        return result


@dataclass(frozen=True, slots=True)
class ReplayTransition:
    terminated: bool
    truncated: bool
    status: str


@dataclass(frozen=True, slots=True)
class ReplaySignature:
    physics_sha256: str
    observation_sha256: str
    task_state_sha256: str
    elapsed_steps: int
    status: str

    @property
    def combined_sha256(self) -> str:
        return digest_nested(asdict(self))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["combined_sha256"] = self.combined_sha256
        return result


class ReplayEnvironment(Protocol):
    def reset(self) -> None: ...

    def step(self, action: tuple[float, ...]) -> ReplayTransition: ...

    def signature(self) -> ReplaySignature: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class BranchRestoreAudit:
    branch_point: BranchPoint
    signatures: tuple[ReplaySignature, ...]
    deterministic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_point": self.branch_point.to_dict(),
            "signatures": [signature.to_dict() for signature in self.signatures],
            "deterministic": self.deterministic,
        }


def restore_by_action_prefix(
    factory: Callable[[BranchPoint], ReplayEnvironment],
    point: BranchPoint,
) -> ReplaySignature:
    """Rebuild an episode and replay the exact executed prefix to a branch point."""
    environment = factory(point)
    try:
        environment.reset()
        final_index = len(point.action_prefix) - 1
        for index, action in enumerate(point.action_prefix):
            transition = environment.step(action)
            if (transition.terminated or transition.truncated) and index != final_index:
                raise BranchRestoreError(
                    f"episode ended at prefix step {index + 1} of "
                    f"{len(point.action_prefix)} with status={transition.status}"
                )
        return environment.signature()
    finally:
        environment.close()


def audit_branch_restore(
    factory: Callable[[BranchPoint], ReplayEnvironment],
    point: BranchPoint,
    *,
    repeats: int = 2,
) -> BranchRestoreAudit:
    if repeats < 2:
        raise ValueError("determinism audit requires at least two independent restores")
    signatures = tuple(restore_by_action_prefix(factory, point) for _ in range(repeats))
    digests = {signature.combined_sha256 for signature in signatures}
    return BranchRestoreAudit(point, signatures, deterministic=len(digests) == 1)


def digest_nested(value: Any) -> str:
    """Hash nested scalar/array payloads without lossy string conversion."""
    digest = hashlib.sha256()
    _update_digest(digest, value)
    return digest.hexdigest()


def canonicalize_physics_state(value: Any) -> Any:
    """Remove non-physical runtime IDs while retaining complete actor state.

    RoboMME's highlight helper names actors with ``id(obj)``. The decimal object
    address changes between otherwise identical environment instances and is
    therefore not part of physical state. Matching actors are represented as a
    content-sorted multiset under their stable name template. No actor payload,
    multiplicity, dtype, shape, or numerical value is discarded.
    """
    if isinstance(value, Mapping):
        if _RUNTIME_ACTOR_BUCKET in value:
            raise ValueError(
                f"physics state contains reserved key {_RUNTIME_ACTOR_BUCKET}"
            )
        stable: dict[Any, Any] = {}
        runtime_groups: dict[str, list[Any]] = {}
        for key, item in value.items():
            match = _RUNTIME_ACTOR_KEY.fullmatch(key) if isinstance(key, str) else None
            canonical_item = canonicalize_physics_state(item)
            if match is None:
                stable[key] = canonical_item
                continue
            template = (
                f"{match.group('prefix')}_<runtime_id>_{match.group('slot')}"
            )
            runtime_groups.setdefault(template, []).append(canonical_item)
        if runtime_groups:
            stable[_RUNTIME_ACTOR_BUCKET] = {
                template: sorted(items, key=digest_nested)
                for template, items in sorted(runtime_groups.items())
            }
        return stable
    if (
        isinstance(value, Sequence)
        and not isinstance(value, str | bytes)
        and not _is_array_like(value)
    ):
        return [canonicalize_physics_state(item) for item in value]
    return value


def digest_physics_state(value: Any) -> str:
    """Hash physical state after canonicalizing runtime-only actor names."""
    return digest_nested(canonicalize_physics_state(value))


def _update_digest(digest: Any, value: Any) -> None:
    if value is None:
        digest.update(b"n")
    elif isinstance(value, bool):
        digest.update(b"b1" if value else b"b0")
    elif isinstance(value, int):
        digest.update(b"i" + str(value).encode() + b";")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("cannot digest non-finite floats")
        digest.update(b"f" + struct.pack(">d", value))
    elif isinstance(value, str):
        encoded = value.encode()
        digest.update(b"s" + str(len(encoded)).encode() + b":" + encoded)
    elif isinstance(value, bytes):
        digest.update(b"y" + str(len(value)).encode() + b":" + value)
    elif isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value, key=str):
            _update_digest(digest, str(key))
            _update_digest(digest, value[key])
        digest.update(b"}")
    elif _is_array_like(value):
        array = _to_numpy(value)
        digest.update(b"a")
        _update_digest(digest, str(array.dtype))
        _update_digest(digest, tuple(int(item) for item in array.shape))
        raw = array.tobytes(order="C")
        digest.update(str(len(raw)).encode() + b":" + raw)
    elif isinstance(value, Sequence):
        digest.update(b"[")
        for item in value:
            _update_digest(digest, item)
        digest.update(b"]")
    else:
        raise TypeError(f"unsupported digest value: {type(value).__name__}")


def _is_array_like(value: Any) -> bool:
    return hasattr(value, "dtype") and hasattr(value, "shape") and (
        hasattr(value, "tobytes") or hasattr(value, "detach")
    )


def _to_numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return value
