#!/usr/bin/env python3
"""Run one seed lane of the frozen, single-path Integrated Full16 system."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

RELEASE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RELEASE_ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
POLICY_EXAMPLES = POLICY_REPO / "examples/robomme"
MEMORY_SCRIPTS = WORKSPACE_ROOT / "scripts/memory_research"
sys.path[:0] = [
    str(RELEASE_ROOT / "src"),
    str(POLICY_EXAMPLES),
    str(POLICY_REPO / "packages/openpi-client/src"),
    str(MEMORY_SCRIPTS),
    str(WORKSPACE_ROOT / "rosclaw/src"),
]

from rosclaw_memory.integrations.robomme import (  # noqa: E402
    EpisodeProviderConfig,
    EpisodeRolloutProvider,
    FrozenProviderBridge,
    IntegratedBranchRequest,
    IntegratedFull16Runner,
    PatternLockPredictorFactory,
    PersistentMemERPredictor,
)
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
    file_sha256,
    tree_sha256,
)

PROTOCOL = RELEASE_ROOT / "configs/robomme/selective_authority_integrated_full16_v1.json"
PROTOCOL_FREEZE = PROTOCOL.with_suffix(".FROZEN.json")
EXECUTION_FREEZE = RELEASE_ROOT / (
    "configs/robomme/"
    "selective_authority_integrated_full16_v1.EXECUTION.FROZEN.json"
)
REGISTRY = RELEASE_ROOT / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json"
MAPPING = RELEASE_ROOT / "configs/robomme/task_majority_v1_frozen.json"
PATTERN_CONFIG = WORKSPACE_ROOT / "configs/robomme/patternlock_official_test_selective_v1r1.json"
PATTERN_FREEZE = PATTERN_CONFIG.with_suffix(".FROZEN.json")
PATTERN_PREFLIGHT = RELEASE_ROOT / (
    "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_PREFLIGHT.json"
)
DEFAULT_OUTPUT = RELEASE_ROOT / "artifacts/experiments/selective_authority_integrated_full16_v1"
ALLOWED_SEEDS = (7, 42, 123)


def resolve_binding(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else RELEASE_ROOT / value


def verify_execution_boundary() -> tuple[dict[str, Any], dict[str, Any], str]:
    protocol = json.loads(PROTOCOL.read_text())
    protocol_freeze = json.loads(PROTOCOL_FREEZE.read_text())
    execution_freeze = json.loads(EXECUTION_FREEZE.read_text())
    if not (
        protocol.get("protocol_id") == "selective_authority_integrated_full16_v1"
        and protocol.get("status") == "FROZEN_BEFORE_INTEGRATED_OUTCOMES"
        and protocol.get("dimensions", {}).get("expected_branches") == 2400
        and protocol_freeze.get("status") == "FROZEN_BEFORE_INTEGRATED_OUTCOMES"
        and protocol_freeze.get("launch_authorized") is False
        and execution_freeze.get("status") == "EXECUTION_FROZEN_BEFORE_OUTCOMES"
        and execution_freeze.get("launch_authorized") is True
        and execution_freeze.get("integrated_outcomes_before_execution_freeze") == 0
        and execution_freeze.get("historical_result_inputs_supplied_to_runner") == 0
        and execution_freeze.get("retry_replacement_backfill_authorized") is False
    ):
        raise ValueError("Integrated Full16 execution boundary is not launchable")
    for name, binding in protocol_freeze["bindings"].items():
        path = resolve_binding(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"scientific binding differs: {name}/{path}")
    for name, binding in execution_freeze["bindings"].items():
        path = resolve_binding(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"execution binding differs: {name}/{path}")
    model_trees = execution_freeze["model_trees"]
    for name, binding in model_trees.items():
        path = Path(binding["path"])
        if not path.is_dir() or tree_sha256(path) != binding["tree_sha256"]:
            raise ValueError(f"model tree differs: {name}/{path}")
    return protocol, execution_freeze, file_sha256(EXECUTION_FREEZE)


def load_patternlock_factory() -> tuple[PatternLockPredictorFactory, int]:
    import run_structured_trajectory_closed_loop_patternlock_screen_v9 as v9

    specialist_config = json.loads(PATTERN_CONFIG.read_text())
    specialist_freeze = json.loads(PATTERN_FREEZE.read_text())
    preflight = json.loads(PATTERN_PREFLIGHT.read_text())
    if not (
        specialist_freeze.get("protocol_sha256") == file_sha256(PATTERN_CONFIG)
        and preflight.get("valid") is True
        and preflight.get("policy_execution_authorized") is True
        and preflight.get("protocol_sha256") == file_sha256(PATTERN_CONFIG)
        and preflight.get("freeze_sha256") == file_sha256(PATTERN_FREEZE)
        and preflight.get("scope_receipt", {}).get(
            "exact_specialist_test_policy_outcomes_observed"
        )
        == 0
        and len(preflight.get("source_rows", [])) == 50
        and len(preflight.get("condition_rows", [])) == 50
    ):
        raise ValueError("PatternLock V1R1 source boundary differs")
    source_rows = {int(row["episode"]): row for row in preflight["source_rows"]}
    condition_rows = {
        int(row["episode"]): row["conditions"]
        for row in preflight["condition_rows"]
    }
    factory = PatternLockPredictorFactory(
        predictor_type=v9.StructuredTrajectoryPredictor,
        specialist_config=specialist_config,
        source_rows=source_rows,
        condition_rows=condition_rows,
    )
    return factory, int(specialist_config["execution"]["maximum_steps_per_branch"])


def build_executors(
    *,
    output_root: Path,
    policy_seed: int,
    framesamp_port: int,
    symbolic_port: int,
    execution_binding_sha256: str,
) -> dict[str, FrozenProviderBridge]:
    import eval as official_eval
    from env_runner import EnvRunner
    from subgoal_prediction.qwenvl.api_memer import Qwen3VLModelMemER
    from subgoal_predictor import NullSubgoalPredictor

    memer_adapter = (
        POLICY_REPO
        / "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    )
    memer_api = Qwen3VLModelMemER(adapter_path=str(memer_adapter))
    pattern_factory, pattern_max_steps = load_patternlock_factory()

    framesamp = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="framesamp",
            policy_port=framesamp_port,
            policy_seed=policy_seed,
            policy_name=f"integrated_full16_framesamp_seed{policy_seed}",
            maximum_steps=1300,
        ),
        args_type=official_eval.Args,
        evaluator_type=official_eval.EpisodeEvaluator,
        env_runner_type=EnvRunner,
        predictor_factory=lambda branch, request: NullSubgoalPredictor(
            official_eval.Args(), branch
        ),
    )
    memer = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="memer",
            policy_port=symbolic_port,
            policy_seed=policy_seed,
            policy_name=f"integrated_full16_memer_seed{policy_seed}",
            maximum_steps=1300,
            subgoal_type="grounded_subgoal",
        ),
        args_type=official_eval.Args,
        evaluator_type=official_eval.EpisodeEvaluator,
        env_runner_type=EnvRunner,
        predictor_factory=lambda branch, request: PersistentMemERPredictor(
            api=memer_api, branch_directory=branch
        ),
    )
    patternlock = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="structured_trajectory_patternlock_v12",
            policy_port=symbolic_port,
            policy_seed=policy_seed,
            policy_name=f"integrated_full16_patternlock_seed{policy_seed}",
            maximum_steps=pattern_max_steps,
            subgoal_type="grounded_subgoal",
        ),
        args_type=official_eval.Args,
        evaluator_type=official_eval.EpisodeEvaluator,
        env_runner_type=EnvRunner,
        predictor_factory=pattern_factory,
    )
    return {
        provider_id: FrozenProviderBridge(
            provider_id=provider_id,
            provider=provider,
            output_root=output_root,
            execution_binding_sha256=execution_binding_sha256,
        )
        for provider_id, provider in {
            "framesamp": framesamp,
            "memer": memer,
            "structured_trajectory_patternlock_v12": patternlock,
        }.items()
    }


def receipt_json(receipt: Any) -> dict[str, Any]:
    value = asdict(receipt)
    value["route"]["decision"] = receipt.route.decision.value
    return value


def run_lane(
    *,
    output_root: Path,
    policy_seed: int,
    framesamp_port: int,
    symbolic_port: int,
) -> dict[str, Any]:
    protocol, execution_freeze, execution_hash = verify_execution_boundary()
    if policy_seed not in ALLOWED_SEEDS:
        raise ValueError(f"seed is outside the frozen schedule: {policy_seed}")
    lane_receipts = output_root / "receipts" / f"seed-{policy_seed}"
    lane_result = output_root / "lane-results" / f"seed-{policy_seed}.json"
    branch_seed_matches = list(
        (output_root / "branches").glob(f"*/seed-{policy_seed}")
    )
    if lane_receipts.exists() or lane_result.exists() or branch_seed_matches:
        raise ValueError("seed lane is already consumed; resume/retry is forbidden")

    executors = build_executors(
        output_root=output_root,
        policy_seed=policy_seed,
        framesamp_port=framesamp_port,
        symbolic_port=symbolic_port,
        execution_binding_sha256=execution_hash,
    )
    system = IntegratedFull16Runner(
        registry_path=REGISTRY,
        task_mapping_path=MAPPING,
        executors=executors,
    )
    mapping = json.loads(MAPPING.read_text())["mapping"]
    started = datetime.now().astimezone()
    receipts: list[dict[str, Any]] = []
    for task_id in sorted(mapping):
        for episode in range(50):
            session = f"{task_id}:{episode}:{policy_seed}"
            receipt = system.run_branch(
                IntegratedBranchRequest(
                    task_id=task_id,
                    episode=episode,
                    rollout_seed=policy_seed,
                    context_session_id=session,
                    memory_session_id=session,
                )
            )
            row = receipt_json(receipt)
            receipt_path = lane_receipts / task_id / f"episode-{episode:02d}.json"
            atomic_json(receipt_path, row)
            receipts.append(row)

    finished = datetime.now().astimezone()
    result = {
        "schema_version": "rosclaw_memory.integrated_full16_lane_result.v1",
        "protocol_id": protocol["protocol_id"],
        "status": "COMPLETE" if len(receipts) == 800 else "INVALID_INCOMPLETE",
        "policy_seed": policy_seed,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "expected_branches": 800,
        "terminal_branches": len(receipts),
        "successes": sum(int(row["success"]) for row in receipts),
        "technical_errors": sum(
            int(row["technical_error"] is not None) for row in receipts
        ),
        "augment_count": sum(
            int(row["route"]["decision"] == "AUGMENT") for row in receipts
        ),
        "bypass_count": sum(
            int(row["route"]["decision"] == "BYPASS") for row in receipts
        ),
        "abstain_count": sum(
            int(row["route"]["decision"] == "ABSTAIN") for row in receipts
        ),
        "execution_freeze_sha256": execution_hash,
        "execution_freeze_status": execution_freeze["status"],
        "retry_count": 0,
        "replacement_count": 0,
        "historical_result_inputs_supplied": 0,
    }
    atomic_json(lane_result, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--framesamp-port", type=int, required=True)
    parser.add_argument("--symbolic-port", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    protocol, execution_freeze, execution_hash = verify_execution_boundary()
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "status": "READY",
                    "protocol_id": protocol["protocol_id"],
                    "execution_freeze_sha256": execution_hash,
                    "execution_status": execution_freeze["status"],
                    "policy_models_loaded": 0,
                    "simulator_resets": 0,
                    "outcomes_observed": 0,
                },
                indent=2,
            )
        )
        return 0
    result = run_lane(
        output_root=args.output_root.resolve(),
        policy_seed=args.policy_seed,
        framesamp_port=args.framesamp_port,
        symbolic_port=args.symbolic_port,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
