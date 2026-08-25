#!/usr/bin/env python3
"""Reproduce PatternLock evidence or launch the exact external GPU runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from rosclaw_memory.repro.audit_all import audit


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_replay(root: Path) -> int:
    result = audit(root)
    output = root / "results/patternlock_evidence_replay"
    output.mkdir(parents=True, exist_ok=True)
    evidence = root / "release/evidence-v1"
    shutil.copy2(evidence / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json", output / "result.json")
    shutil.copy2(evidence / "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json", output / "validation.json")
    environment = {
        "schema_version": "rosclaw_memory.local_replay_environment.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "evidence_only_not_clean_room_execution",
        "python": sys.version,
        "platform": platform.platform(),
        "audit_status": result["status"],
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    files = [output / name for name in ("result.json", "validation.json", "environment.json")]
    (output / "sha256sums.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in files)
    )
    print(json.dumps({"status": result["status"], "mode": "evidence_only", "output": str(output)}, indent=2))
    return 0 if result["status"] == "PASS" else 1


def execute(root: Path) -> int:
    workspace_value = os.environ.get("ROSCLAW_EXPERIMENT_WORKSPACE")
    if not workspace_value:
        print("GPU execution gate blocked: set ROSCLAW_EXPERIMENT_WORKSPACE to an exact reconstructed experiment workspace.", file=sys.stderr)
        return 2
    workspace = Path(workspace_value).resolve()
    expected_root = Path("/code/rosclaw/rosclaw_memory")
    if workspace != expected_root:
        print(
            "GPU execution gate blocked: the frozen runner binds /code/rosclaw/rosclaw_memory; "
            "use the pinned container/mount layout instead of patching frozen source.",
            file=sys.stderr,
        )
        return 2
    migration = json.loads((root / "MIGRATION_MAP.json").read_text())
    if migration["status"] != "PASS":
        print("GPU execution gate blocked: frozen source migration audit failed.", file=sys.stderr)
        return 2
    checkpoint = os.environ.get("ROSCLAW_PATTERNLOCK_CHECKPOINT")
    if not checkpoint:
        print("GPU execution gate blocked: set ROSCLAW_PATTERNLOCK_CHECKPOINT.", file=sys.stderr)
        return 2
    verify = subprocess.run(
        [sys.executable, str(root / "scripts/verify_assets.py"), "--checkpoint", checkpoint],
        cwd=root,
        check=False,
    )
    if verify.returncode:
        return verify.returncode
    launcher = workspace / "scripts/memory_research/launch_patternlock_official_test_selective_v1r1.sh"
    if not launcher.is_file():
        print(f"GPU execution gate blocked: missing exact launcher {launcher}", file=sys.stderr)
        return 2
    return subprocess.run(["bash", str(launcher)], cwd=workspace, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evidence-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.repo_root.resolve()
    return evidence_replay(root) if args.evidence_only else execute(root)


if __name__ == "__main__":
    raise SystemExit(main())
