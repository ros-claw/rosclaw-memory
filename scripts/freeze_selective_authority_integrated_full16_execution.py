#!/usr/bin/env python3
"""Create the second-layer execution freeze before Integrated Full16 outcomes."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
ROBOMME_REPO = POLICY_REPO / "third_party/robomme_benchmark"
sys.path.insert(0, str(ROOT / "src"))

from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
    tree_sha256,
)

OUTPUT = ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
)
EXPERIMENT_ROOT = ROOT / (
    "artifacts/experiments/selective_authority_integrated_full16_v1"
)
TASKS = (
    "BinFill",
    "ButtonUnmask",
    "ButtonUnmaskSwap",
    "InsertPeg",
    "MoveCube",
    "PatternLock",
    "PickHighlight",
    "PickXtimes",
    "RouteStick",
    "StopCube",
    "SwingXtimes",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "VideoRepick",
    "VideoUnmask",
    "VideoUnmaskSwap",
)


def git_value(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def binding(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise ValueError(f"execution binding is missing: {path}")
    try:
        rendered = path.relative_to(ROOT).as_posix()
    except ValueError:
        rendered = str(path)
    return {"path": rendered, "sha256": file_sha256(path)}


def model_tree(path: Path) -> dict[str, Any]:
    files = [entry for entry in path.rglob("*") if entry.is_file()]
    return {
        "path": str(path),
        "tree_sha256": tree_sha256(path),
        "file_count": len(files),
        "total_bytes": sum(entry.stat().st_size for entry in files),
    }


def main() -> int:
    if OUTPUT.exists():
        raise ValueError(f"execution freeze already exists: {OUTPUT}")
    if EXPERIMENT_ROOT.exists():
        raise ValueError("Integrated Full16 outcomes/output root already exists")

    paths = {
        "scientific_protocol": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.json",
        "scientific_freeze": ROOT
        / "configs/robomme/selective_authority_integrated_full16_v1.FROZEN.json",
        "authority_registry": ROOT
        / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json",
        "task_majority_mapping": ROOT
        / "configs/robomme/task_majority_v1_frozen.json",
        "integrated_runner": ROOT
        / "src/rosclaw_memory/integrations/robomme/integrated_runner.py",
        "durable_provider_bridge": ROOT
        / "src/rosclaw_memory/integrations/robomme/provider_bridge.py",
        "runtime_providers": ROOT
        / "src/rosclaw_memory/integrations/robomme/runtime_providers.py",
        "lane_runner": ROOT
        / "scripts/run_selective_authority_integrated_full16_lane.py",
        "launcher": ROOT
        / "scripts/launch_selective_authority_integrated_full16.sh",
        "independent_auditor": ROOT
        / "scripts/audit_selective_authority_integrated_full16.py",
        "execution_freezer": Path(__file__).resolve(),
        "official_client": POLICY_REPO / "examples/robomme/eval.py",
        "official_env_runner": POLICY_REPO / "examples/robomme/env_runner.py",
        "official_client_utils": POLICY_REPO / "examples/robomme/utils.py",
        "official_subgoal_predictor": POLICY_REPO
        / "examples/robomme/subgoal_predictor.py",
        "official_memer_api": POLICY_REPO
        / "examples/robomme/subgoal_prediction/qwenvl/api_memer.py",
        "policy_server": POLICY_REPO / "scripts/serve_policy.py",
        "policy_implementation": POLICY_REPO
        / "src/mme_vla_suite/policies/policy.py",
        "robomme_policy_implementation": POLICY_REPO
        / "src/mme_vla_suite/policies/robomme_policy.py",
        "policy_config": POLICY_REPO
        / "src/mme_vla_suite/policies/policy_config.py",
        "patternlock_config": WORKSPACE
        / "configs/robomme/patternlock_official_test_selective_v1r1.json",
        "patternlock_freeze": WORKSPACE
        / "configs/robomme/patternlock_official_test_selective_v1r1.FROZEN.json",
        "patternlock_source_preflight": ROOT
        / "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_PREFLIGHT.json",
        "patternlock_predictor": WORKSPACE
        / "scripts/memory_research/run_structured_trajectory_closed_loop_patternlock_screen_v9.py",
        "checkpoint_manifest": ROOT
        / "assets/checkpoints/patternlock_v1r1.manifest.json",
        "gpu_environment_manifest": ROOT
        / "repro/manifests/patternlock_gpu_environment_v1.json",
    }
    environment_root = ROBOMME_REPO / "src/robomme/robomme_env"
    metadata_root = ROBOMME_REPO / "src/robomme/env_metadata/test"
    for task in TASKS:
        paths[f"environment_{task}"] = environment_root / f"{task}.py"
        paths[f"test_metadata_{task}"] = (
            metadata_root / f"record_dataset_{task}_metadata.json"
        )

    models = {
        "framesamp_policy_checkpoint": POLICY_REPO
        / "runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999",
        "symbolic_policy_checkpoint": POLICY_REPO
        / "runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999",
        "memer_adapter": POLICY_REPO
        / "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300",
        "qwen_base": Path(
            "/data/liruhao/starVLA/playground/Pretrained_model/Qwen3-VL-4B-Instruct"
        ),
    }
    payload = {
        "schema_version": "rosclaw_memory.integrated_full16_execution_freeze.v1",
        "protocol_id": "selective_authority_integrated_full16_v1",
        "status": "EXECUTION_FROZEN_BEFORE_OUTCOMES",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "launch_authorized": True,
        "expected_branches": 2400,
        "integrated_outcomes_before_execution_freeze": 0,
        "historical_result_inputs_supplied_to_runner": 0,
        "retry_replacement_backfill_authorized": False,
        "overwrite_authorized": False,
        "provider_bridge_contract": {
            "branch_consumed_before_provider_call": True,
            "terminal_error_is_not_retryable": True,
            "provider_receipts_content_addressed": True,
            "trace_and_video_content_addressed": True,
            "forbidden_outcome_or_evaluator_inputs": True,
        },
        "ports": {
            "7": {"framesamp": 8707, "symbolic": 8807},
            "42": {"framesamp": 8742, "symbolic": 8842},
            "123": {"framesamp": 8723, "symbolic": 8823},
        },
        "models": {
            "framesamp": "perceptual-framesamp-modul/79999",
            "memer": "symbolic-grounded-subgoal/79999 + MemER checkpoint-1300",
            "patternlock": "symbolic-grounded-subgoal/79999 + frozen V1R1 structured trajectory",
            "action_chunk_horizon": 16,
            "base_maximum_steps": 1300,
            "patternlock_maximum_steps": 700,
            "dataset": "test",
        },
        "repositories": {
            "policy": {
                "path": str(POLICY_REPO),
                "commit": git_value(POLICY_REPO, "rev-parse", "HEAD"),
                "dirty_at_freeze": bool(
                    git_value(POLICY_REPO, "status", "--porcelain")
                ),
                "note": "Relevant modified files are individually content-addressed.",
            },
            "robomme": {
                "path": str(ROBOMME_REPO),
                "commit": git_value(ROBOMME_REPO, "rev-parse", "HEAD"),
                "dirty_at_freeze": bool(
                    git_value(ROBOMME_REPO, "status", "--porcelain")
                ),
            },
        },
        "bindings": {name: binding(path) for name, path in paths.items()},
        "model_trees": {name: model_tree(path) for name, path in models.items()},
        "claim_boundary": (
            "This freezes same-host native Integrated Full16 execution before its "
            "outcomes. It does not claim an external clean-room or organizer result."
        ),
    }
    atomic_json(OUTPUT, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(OUTPUT),
                "bindings": len(payload["bindings"]),
                "model_trees": payload["model_trees"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
