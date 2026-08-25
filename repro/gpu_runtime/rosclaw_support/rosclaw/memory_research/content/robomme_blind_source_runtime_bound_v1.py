"""Generic fail-closed RoboMME metadata override for future blind cohorts."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator


TASK_ID = "VideoUnmask"
METADATA_FILENAME = "record_dataset_VideoUnmask_metadata.json"


class BoundBlindSourceRuntimeError(RuntimeError):
    """Raised when a blind metadata boundary cannot be enforced exactly."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def blind_builder_kwargs_bound(
    *,
    env_id: str,
    dataset: str,
    logical_source_split: str,
    metadata_root: Path,
    explicit_override: str | Path | None = None,
) -> dict[str, Any]:
    """Validate one logical blind split and translate only the builder enum."""

    root = metadata_root.resolve()
    metadata_path = root / METADATA_FILENAME
    if env_id != TASK_ID:
        raise BoundBlindSourceRuntimeError(f"runtime only authorizes {TASK_ID}")
    if not logical_source_split.startswith("blind_v"):
        raise BoundBlindSourceRuntimeError("logical source split must be blind_vN")
    if dataset != logical_source_split:
        raise BoundBlindSourceRuntimeError(
            f"runtime requires dataset={logical_source_split!r}, got {dataset!r}"
        )
    if explicit_override is not None:
        raise BoundBlindSourceRuntimeError("nested metadata override is forbidden")
    if not metadata_path.is_file():
        raise BoundBlindSourceRuntimeError(
            f"bound blind metadata is missing: {metadata_path}"
        )
    return {
        "dataset": "train",
        "override_metadata_path": root,
        "logical_source_split": logical_source_split,
        "metadata_path": metadata_path,
    }


@contextmanager
def blind_source_capture_context_bound(
    metadata_root: Path,
    *,
    logical_source_split: str,
    expected_metadata_sha256: str,
) -> Iterator[dict[str, Any]]:
    """Bind one frozen blind metadata file through the official override API."""

    from robomme import env_record_wrapper as wrapper_package
    from robomme.env_record_wrapper import episode_config_resolver as resolver

    from rosclaw.memory_research.content import upstream_mn1_oracle_label_adapter as oracle_v1
    from rosclaw.memory_research.content.upstream_mn1_oracle_label_adapter_v2 import (
        relabel_visual_slot_receipt_v2,
    )

    root = metadata_root.resolve()
    metadata_path = root / METADATA_FILENAME
    observed_sha256 = sha256_file(metadata_path) if metadata_path.is_file() else None
    if observed_sha256 != expected_metadata_sha256:
        raise BoundBlindSourceRuntimeError(
            "blind metadata SHA differs: "
            f"expected={expected_metadata_sha256} observed={observed_sha256}"
        )
    original_package_builder = wrapper_package.BenchmarkEnvBuilder
    original_resolver_builder = resolver.BenchmarkEnvBuilder
    original_oracle_capture = oracle_v1.capture_simulator_visual_slot

    class BoundBlindBenchmarkEnvBuilder(original_resolver_builder):
        def __init__(
            self,
            env_id: str,
            dataset: str = logical_source_split,
            action_space: str = "joint_angle",
            gui_render: bool = False,
            override_metadata_path: str | Path | None = None,
            max_steps: int = 10000,
        ) -> None:
            translated = blind_builder_kwargs_bound(
                env_id=env_id,
                dataset=dataset,
                logical_source_split=logical_source_split,
                metadata_root=root,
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
            self.bound_metadata_path = translated["metadata_path"]

    def capture_bound(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], Any]:
        receipt, segmentation = original_oracle_capture(*args, **kwargs)
        return relabel_visual_slot_receipt_v2(receipt), segmentation

    wrapper_package.BenchmarkEnvBuilder = BoundBlindBenchmarkEnvBuilder
    resolver.BenchmarkEnvBuilder = BoundBlindBenchmarkEnvBuilder
    oracle_v1.capture_simulator_visual_slot = capture_bound
    receipt = {
        "logical_source_split": logical_source_split,
        "builder_dataset_enum": "train",
        "override_metadata_root": str(root),
        "metadata_path": str(metadata_path),
        "metadata_sha256": observed_sha256,
        "official_override_api_used": True,
        "oracle_label_adapter": "canonical_integer_bbox_v2",
        "generic_adapter": "robomme-blind-source-runtime-bound-v1",
    }
    try:
        yield receipt
    finally:
        oracle_v1.capture_simulator_visual_slot = original_oracle_capture
        resolver.BenchmarkEnvBuilder = original_resolver_builder
        wrapper_package.BenchmarkEnvBuilder = original_package_builder


__all__ = [
    "BoundBlindSourceRuntimeError",
    "METADATA_FILENAME",
    "TASK_ID",
    "blind_builder_kwargs_bound",
    "blind_source_capture_context_bound",
    "sha256_file",
]
