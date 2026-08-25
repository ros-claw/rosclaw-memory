"""Generic fail-closed Writer loader adapter for future blind cohorts."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any


class BoundBlindWriterSourceSplitError(RuntimeError):
    """Raised when a Writer source is outside the sealed blind inventory."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_authorized_history_source_bound(
    manifest_path: str | Path,
    *,
    logical_source_split: str,
    expected_manifest_sha256: str,
    current_observation_array: str,
    authorized_blind_manifests: dict[str, str],
    original_loader: Callable[..., Any],
) -> Any:
    """Translate only one exact path/SHA-bound logical blind split."""

    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("source_split") == "train":
        return original_loader(
            path,
            expected_manifest_sha256=expected_manifest_sha256,
            current_observation_array=current_observation_array,
        )
    if not logical_source_split.startswith("blind_v"):
        raise BoundBlindWriterSourceSplitError("logical split must be blind_vN")
    if manifest.get("source_split") != logical_source_split:
        raise BoundBlindWriterSourceSplitError(
            f"only train or {logical_source_split} sources are accepted"
        )
    authorized = authorized_blind_manifests.get(str(path))
    observed = sha256_file(path)
    if authorized != expected_manifest_sha256 or observed != expected_manifest_sha256:
        raise BoundBlindWriterSourceSplitError(
            "blind manifest is outside the authoritative source inventory"
        )

    translated = dict(manifest)
    translated["source_split"] = "train"
    with tempfile.TemporaryDirectory(
        prefix="rosclaw_bound_blind_writer_split_"
    ) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(
            json.dumps(translated, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
        loaded = original_loader(
            temporary,
            expected_manifest_sha256=sha256_file(temporary),
            current_observation_array=current_observation_array,
        )
    return replace(
        loaded,
        source_split=logical_source_split,
        manifest_path=str(path),
        manifest_sha256=expected_manifest_sha256,
    )


@contextmanager
def blind_writer_source_split_context_bound(
    authorized_blind_manifests: dict[str, str],
    *,
    logical_source_split: str,
) -> Iterator[dict[str, Any]]:
    """Patch the legacy loader for one pre-bound blind Writer run."""

    from rosclaw.memory_research.content import upstream_mn1_retrieval as content

    authorized = {
        str(Path(path).resolve()): digest
        for path, digest in authorized_blind_manifests.items()
    }
    original = content.load_history_source
    calls: list[dict[str, Any]] = []

    def bound_loader(
        manifest_path: str | Path,
        *,
        expected_manifest_sha256: str,
        current_observation_array: str,
    ) -> Any:
        path = Path(manifest_path).resolve()
        observed_split = json.loads(path.read_text()).get("source_split")
        value = load_authorized_history_source_bound(
            path,
            logical_source_split=logical_source_split,
            expected_manifest_sha256=expected_manifest_sha256,
            current_observation_array=current_observation_array,
            authorized_blind_manifests=authorized,
            original_loader=original,
        )
        if observed_split == logical_source_split:
            calls.append(
                {
                    "manifest_path": str(path),
                    "manifest_sha256": expected_manifest_sha256,
                    "logical_source_split": logical_source_split,
                    "legacy_loader_enum": "train",
                    "returned_source_split": value.source_split,
                }
            )
        return value

    content.load_history_source = bound_loader
    receipt: dict[str, Any] = {
        "provider": "blind-writer-source-split-adapter-bound-v1",
        "authorized_manifest_count": len(authorized),
        "translated_call_count": 0,
        "translated_calls": calls,
        "rgb_or_array_mutations": 0,
        "persistent_manifest_mutations": 0,
        "logical_source_split": logical_source_split,
        "legacy_loader_enum": "train",
        "implemented_before_bound_cohort_source": True,
    }
    try:
        yield receipt
    finally:
        receipt["translated_call_count"] = len(calls)
        content.load_history_source = original


__all__ = [
    "BoundBlindWriterSourceSplitError",
    "blind_writer_source_split_context_bound",
    "load_authorized_history_source_bound",
]
