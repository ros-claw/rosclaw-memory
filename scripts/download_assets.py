#!/usr/bin/env python3
"""Explain the non-redistributable asset contract without guessing a download URL."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    manifest = json.loads(Path("assets/model_manifest.json").read_text())
    print(
        "The release does not invent or embed a checkpoint download URL.\n"
        "Obtain the RoboMME MME-VLA checkpoint under its upstream terms, set\n"
        "ROSCLAW_PATTERNLOCK_CHECKPOINT, then run `make verify-assets`.\n"
        f"Required revision: {manifest['revision']}\n"
        f"Expected files: {manifest['expected_file_count']}\n"
        f"Tree SHA-256: {manifest['tree_sha256']}"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
