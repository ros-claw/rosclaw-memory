from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from rosclaw_memory.authority import MemoryAuthorityDecision
from rosclaw_memory.integrations.robomme import (
    BranchExecution,
    IntegratedBranchRequest,
    IntegratedFull16Runner,
)

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "release/evidence-v1/selective_specialist_registry_v1.FROZEN.json"
MAPPING = ROOT / "configs/robomme/task_majority_v1_frozen.json"


class SuccessExecutor:
    def execute(self, request, route):  # noqa: ANN001
        return BranchExecution(success=True, steps=7, execution_receipt_hash="a" * 64)


class FailingExecutor:
    def execute(self, request, route):  # noqa: ANN001
        raise RuntimeError("terminal provider failure")


def runner(**executors) -> IntegratedFull16Runner:
    defaults = {
        "framesamp": SuccessExecutor(),
        "memer": SuccessExecutor(),
        "structured_trajectory_patternlock_v12": SuccessExecutor(),
    }
    defaults.update(executors)
    return IntegratedFull16Runner(
        registry_path=REGISTRY,
        task_mapping_path=MAPPING,
        executors=defaults,
    )


def request(task: str = "PatternLock", episode: int = 0, seed: int = 7):
    session = f"{task}:{episode}:{seed}"
    return IntegratedBranchRequest(
        task_id=task,
        episode=episode,
        rollout_seed=seed,
        context_session_id=session,
        memory_session_id=session,
    )


def test_patternlock_augments_and_other_tasks_bypass() -> None:
    system = runner()
    pattern = system.run_branch(request())
    other = system.run_branch(request(task="MoveCube"))
    assert pattern.route.decision is MemoryAuthorityDecision.AUGMENT
    assert pattern.route.provider_id == "structured_trajectory_patternlock_v12"
    assert other.route.decision is MemoryAuthorityDecision.BYPASS
    assert other.route.provider_id == "memer"


def test_duplicate_or_retry_is_rejected() -> None:
    system = runner()
    system.run_branch(request())
    try:
        system.run_branch(request())
    except ValueError as error:
        assert "duplicate/retry" in str(error)
    else:
        raise AssertionError("duplicate branch was accepted")


def test_provider_failure_is_terminal_and_not_retried() -> None:
    system = runner(structured_trajectory_patternlock_v12=FailingExecutor())
    receipt = system.run_branch(request())
    assert receipt.success is False
    assert receipt.technical_error == "RuntimeError: terminal provider failure"
    assert system.seen_branch_count == 1


def test_unsafe_runtime_abstains_without_executor() -> None:
    base = request()
    unsafe = IntegratedBranchRequest(
        task_id=base.task_id,
        episode=base.episode,
        rollout_seed=base.rollout_seed,
        context_session_id=base.context_session_id,
        memory_session_id=base.memory_session_id,
        runtime_safe=False,
    )
    receipt = runner().run_branch(unsafe)
    assert receipt.route.decision is MemoryAuthorityDecision.ABSTAIN
    assert receipt.route.provider_id is None
    assert receipt.success is False


def test_frozen_schedule_is_2400_with_150_augments() -> None:
    receipts = runner().run_frozen_schedule()
    decisions = [receipt.route.decision for receipt in receipts]
    assert len(receipts) == 2400
    assert decisions.count(MemoryAuthorityDecision.AUGMENT) == 150
    assert decisions.count(MemoryAuthorityDecision.BYPASS) == 2250
    assert len({receipt.branch_id for receipt in receipts}) == 2400


def test_request_has_no_outcome_or_evaluator_inputs() -> None:
    names = {field.name for field in fields(IntegratedBranchRequest)}
    assert not names.intersection(
        {"outcome", "success", "evaluator_state", "hidden_state", "oracle_state"}
    )
