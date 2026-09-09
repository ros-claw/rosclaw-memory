#!/usr/bin/env python3
"""Non-public TRAIN smoke for the frozen Full16 provider/bridge path."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
POLICY_REPO = Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning")
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(POLICY_REPO / "examples/robomme"),
    str(POLICY_REPO / "packages/openpi-client/src"),
    str(WORKSPACE / "rosclaw/src"),
]

from run_selective_authority_integrated_full16_lane import (  # noqa: E402
    MAPPING,
    REGISTRY,
    verify_execution_boundary,
)

from rosclaw_memory.integrations.robomme import (  # noqa: E402
    EpisodeProviderConfig,
    EpisodeRolloutProvider,
    FrozenProviderBridge,
    IntegratedBranchRequest,
    IntegratedFull16Runner,
)
from rosclaw_memory.integrations.robomme.runtime_providers import (  # noqa: E402
    atomic_json,
)

OUTPUT = ROOT / "artifacts/smoke/selective_authority_integrated_provider_train_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8907)
    args = parser.parse_args()
    _, _, execution_hash = verify_execution_boundary()
    if OUTPUT.exists():
        raise FileExistsError("TRAIN smoke output already exists")

    import eval as official_eval
    from env_runner import EnvRunner
    from subgoal_predictor import NullSubgoalPredictor

    provider = EpisodeRolloutProvider(
        config=EpisodeProviderConfig(
            provider_id="framesamp",
            policy_port=args.port,
            policy_seed=7,
            policy_name="integrated_provider_train_smoke",
            maximum_steps=1300,
            dataset="train",
        ),
        args_type=official_eval.Args,
        evaluator_type=official_eval.EpisodeEvaluator,
        env_runner_type=EnvRunner,
        predictor_factory=lambda branch, request: NullSubgoalPredictor(
            official_eval.Args(), branch
        ),
    )
    executor = FrozenProviderBridge(
        provider_id="framesamp",
        provider=provider,
        output_root=OUTPUT,
        execution_binding_sha256=execution_hash,
    )
    runner = IntegratedFull16Runner(
        registry_path=REGISTRY,
        task_mapping_path=MAPPING,
        executors={"framesamp": executor},
    )
    receipt = runner.run_branch(
        IntegratedBranchRequest(
            task_id="InsertPeg",
            episode=0,
            rollout_seed=7,
            context_session_id="train-smoke-insertpeg-0-7",
            memory_session_id="train-smoke-insertpeg-0-7",
        )
    )
    value = asdict(receipt)
    value["route"]["decision"] = receipt.route.decision.value
    result = {
        "schema_version": "rosclaw_memory.integrated_provider_train_smoke.v1",
        "status": "PASS" if receipt.technical_error is None else "FAIL",
        "source_split": "train",
        "public_or_test_branches_consumed": 0,
        "formal_integrated_branches_consumed": 0,
        "receipt": value,
    }
    atomic_json(OUTPUT / "RESULT.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
