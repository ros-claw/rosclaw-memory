"""Fail-closed metadata override for a frozen multi-task RoboMME source cohort."""

from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from collections.abc import Iterator


_LOGICAL_SPLIT = re.compile(r"^blind_[a-z0-9_]*v[1-9][0-9]*$")
_TASK_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


class BoundMultiTaskSourceRuntimeError(RuntimeError):
    """Raised when the frozen multi-task metadata boundary cannot be enforced."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_filename(task_id: str) -> str:
    if _TASK_ID.fullmatch(task_id) is None:
        raise BoundMultiTaskSourceRuntimeError(f"unsafe task id: {task_id!r}")
    return f"record_dataset_{task_id}_metadata.json"


def multitask_builder_kwargs_bound_v1(
    *,
    env_id: str,
    dataset: str,
    logical_source_split: str,
    official_source_split: str,
    metadata_root: Path,
    authorized_task_ids: Sequence[str],
    expected_metadata_sha256s: Mapping[str, str],
    explicit_override: str | Path | None = None,
) -> dict[str, Any]:
    """Validate one frozen task/metadata pair and translate only the builder enum."""

    tasks = tuple(str(value) for value in authorized_task_ids)
    if not tasks or len(set(tasks)) != len(tasks):
        raise BoundMultiTaskSourceRuntimeError("authorized task roster is empty or duplicated")
    if any(_TASK_ID.fullmatch(task) is None for task in tasks):
        raise BoundMultiTaskSourceRuntimeError("authorized task roster contains an unsafe id")
    if set(expected_metadata_sha256s) != set(tasks):
        raise BoundMultiTaskSourceRuntimeError("metadata SHA roster differs from task roster")
    if env_id not in tasks:
        raise BoundMultiTaskSourceRuntimeError(f"runtime does not authorize task {env_id!r}")
    if _LOGICAL_SPLIT.fullmatch(logical_source_split) is None:
        raise BoundMultiTaskSourceRuntimeError("logical source split is not named/versioned")
    if dataset != logical_source_split:
        raise BoundMultiTaskSourceRuntimeError(
            f"runtime requires dataset={logical_source_split!r}, got {dataset!r}"
        )
    if official_source_split not in {"val", "test"}:
        raise BoundMultiTaskSourceRuntimeError("official source split must be val or test")
    if explicit_override is not None:
        raise BoundMultiTaskSourceRuntimeError("nested metadata override is forbidden")

    root = metadata_root.resolve()
    metadata_path = root / metadata_filename(env_id)
    observed = sha256_file(metadata_path) if metadata_path.is_file() else None
    expected = expected_metadata_sha256s[env_id]
    if observed != expected:
        raise BoundMultiTaskSourceRuntimeError(
            f"metadata SHA differs for {env_id}: expected={expected} observed={observed}"
        )
    return {
        "dataset": "train",
        "override_metadata_path": root,
        "logical_source_split": logical_source_split,
        "official_source_split": official_source_split,
        "metadata_path": metadata_path,
        "metadata_sha256": observed,
    }


@contextmanager
def multitask_source_capture_context_bound_v1(
    metadata_root: Path,
    *,
    logical_source_split: str,
    official_source_split: str,
    authorized_task_ids: Sequence[str],
    expected_metadata_sha256s: Mapping[str, str],
) -> Iterator[dict[str, Any]]:
    """Bind a frozen multi-task metadata roster through RoboMME's override API."""

    from robomme import env_record_wrapper as wrapper_package
    from robomme.env_record_wrapper import episode_config_resolver as resolver

    root = metadata_root.resolve()
    tasks = tuple(str(value) for value in authorized_task_ids)
    # Validate every bound file before mutating runtime aliases.
    metadata_receipts: dict[str, dict[str, str]] = {}
    for task_id in tasks:
        translated = multitask_builder_kwargs_bound_v1(
            env_id=task_id,
            dataset=logical_source_split,
            logical_source_split=logical_source_split,
            official_source_split=official_source_split,
            metadata_root=root,
            authorized_task_ids=tasks,
            expected_metadata_sha256s=expected_metadata_sha256s,
        )
        metadata_receipts[task_id] = {
            "path": str(translated["metadata_path"]),
            "sha256": str(translated["metadata_sha256"]),
        }

    original_package_builder = wrapper_package.BenchmarkEnvBuilder
    original_resolver_builder = resolver.BenchmarkEnvBuilder

    class BoundMultiTaskBenchmarkEnvBuilder(original_resolver_builder):
        def __init__(
            self,
            env_id: str,
            dataset: str = logical_source_split,
            action_space: str = "joint_angle",
            gui_render: bool = False,
            override_metadata_path: str | Path | None = None,
            max_steps: int = 10000,
        ) -> None:
            translated = multitask_builder_kwargs_bound_v1(
                env_id=env_id,
                dataset=dataset,
                logical_source_split=logical_source_split,
                official_source_split=official_source_split,
                metadata_root=root,
                authorized_task_ids=tasks,
                expected_metadata_sha256s=expected_metadata_sha256s,
                explicit_override=override_metadata_path,
            )
            super().__init__(
                env_id=env_id,
                dataset=translated["dataset"],
                action_space=action_space,
                gui_render=gui_render,
                override_metadata_path=translated["override_metadata_path"],
                max_steps=max_steps,
            )
            self.dataset = logical_source_split
            self.logical_source_split = logical_source_split
            self.official_source_split = official_source_split
            self.bound_metadata_path = translated["metadata_path"]

    wrapper_package.BenchmarkEnvBuilder = BoundMultiTaskBenchmarkEnvBuilder
    resolver.BenchmarkEnvBuilder = BoundMultiTaskBenchmarkEnvBuilder
    receipt = {
        "logical_source_split": logical_source_split,
        "builder_dataset_enum": "train",
        "official_source_split": official_source_split,
        "override_metadata_root": str(root),
        "authorized_task_ids": list(tasks),
        "metadata_receipts": metadata_receipts,
        "official_override_api_used": True,
        "generic_adapter": "robomme-multitask-source-runtime-bound-v1",
    }
    try:
        yield receipt
    finally:
        resolver.BenchmarkEnvBuilder = original_resolver_builder
        wrapper_package.BenchmarkEnvBuilder = original_package_builder


__all__ = [
    "BoundMultiTaskSourceRuntimeError",
    "metadata_filename",
    "multitask_builder_kwargs_bound_v1",
    "multitask_source_capture_context_bound_v1",
    "sha256_file",
]
