"""Pre-source thin bindings for the frozen blind_v5 cohort."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .blind_writer_source_split_adapter_bound_v1 import (
    blind_writer_source_split_context_bound,
)
from .robomme_blind_source_runtime_bound_v1 import (
    blind_source_capture_context_bound,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


SOURCE_SPLIT = "blind_v5"


@contextmanager
def blind_source_capture_context_v5(
    metadata_root: Path,
    *,
    expected_metadata_sha256: str,
) -> Iterator[dict[str, Any]]:
    with blind_source_capture_context_bound(
        metadata_root,
        logical_source_split=SOURCE_SPLIT,
        expected_metadata_sha256=expected_metadata_sha256,
    ) as receipt:
        yield receipt


@contextmanager
def blind_writer_source_split_context_v5(
    authorized_blind_manifests: dict[str, str],
) -> Iterator[dict[str, Any]]:
    with blind_writer_source_split_context_bound(
        authorized_blind_manifests,
        logical_source_split=SOURCE_SPLIT,
    ) as receipt:
        yield receipt


__all__ = [
    "SOURCE_SPLIT",
    "blind_source_capture_context_v5",
    "blind_writer_source_split_context_v5",
]
