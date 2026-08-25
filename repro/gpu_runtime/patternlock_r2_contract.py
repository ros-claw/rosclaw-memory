"""Execution-only V1R1 adapter that excludes historical outcome bindings.

The specialist, compiler, schedule, thresholds and checkpoint are unchanged.
This adapter changes only the reproduction boundary: files containing prior
public outcomes are intentionally absent from the R2 runtime image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import patternlock_official_test_selective_v1r1_contract as frozen


ROOT = frozen.ROOT
PROTOCOL_ID = frozen.PROTOCOL_ID
CONDITION = frozen.CONDITION
EPISODES = frozen.EPISODES
ROLLOUT_SEEDS = frozen.ROLLOUT_SEEDS
DEFAULT_CONFIG = ROOT / "configs/robomme/patternlock_official_test_selective_v1r1.json"
DEFAULT_FREEZE = DEFAULT_CONFIG.with_suffix(".FROZEN.json")
DEFAULT_PREFLIGHT = ROOT / "reports/repro-input/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_PREFLIGHT.json"
DEFAULT_RESULT = Path("/repro-output/LOCAL_GPU_CONTAINER_REHEARSAL_V1_RESULT.json")
DEFAULT_VALIDATION = Path("/repro-output/LOCAL_GPU_CONTAINER_REHEARSAL_V1_VALIDATION.json")
DEFAULT_RUN_ROOT = Path("/repro-output/branches")
REGISTRY_PATH = ROOT / "configs/robomme/selective_specialist_registry_v1.FROZEN.json"
REGISTRY_VALIDATION_PATH = frozen.REGISTRY_VALIDATION_PATH
TEST_METADATA_PATH = frozen.TEST_METADATA_PATH

file_sha256 = frozen.file_sha256
canonical_sha256 = frozen.canonical_sha256
read_json = frozen.read_json
atomic_json = frozen.atomic_json
resolve = frozen.resolve
schedule = frozen.schedule
key = frozen.key
wilson = frozen.wilson
analyze_branches = frozen.analyze_branches

EXPECTED_CONFIG_SHA256 = "d5fc2b4fdda538c585b60c80875f0169198e28b369d3c1d775f9df13bff2d12b"
EXPECTED_FREEZE_SHA256 = "a14db7e16f445e8b1d982585653d16a386b1960bf02b6bcc26ab77c9f91b7435"
EXCLUDED_HISTORICAL_BINDINGS = {
    "full16_baselines",
    "v12_result",
    "v12_validation",
    "specialist_registry_validation",
    "v1_config",
    "v1_freeze",
    "v1_preflight_failure",
}


def verify_frozen_boundary(
    config_path: Path = DEFAULT_CONFIG, freeze_path: Path = DEFAULT_FREEZE
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(config_path)
    freeze = read_json(freeze_path)
    if file_sha256(config_path) != EXPECTED_CONFIG_SHA256:
        raise ValueError("V1R1 protocol bytes differ")
    if file_sha256(freeze_path) != EXPECTED_FREEZE_SHA256:
        raise ValueError("V1R1 freeze bytes differ")
    if config.get("protocol_id") != PROTOCOL_ID or config.get("schedule") != schedule():
        raise ValueError("V1R1 protocol id or 150-branch schedule differs")
    if freeze.get("status") != "FROZEN_AFTER_ONE_SOURCE_RESET_BEFORE_POLICY_OUTCOMES":
        raise ValueError("V1R1 freeze status differs")
    if freeze.get("protocol_sha256") != EXPECTED_CONFIG_SHA256:
        raise ValueError("V1R1 frozen protocol commitment differs")
    if freeze.get("exact_specialist_test_source_resets_before_freeze") != 1:
        raise ValueError("V1R1 disclosed source exposure differs")
    if freeze.get("exact_specialist_test_policy_outcomes_before_freeze") != 0:
        raise ValueError("V1R1 outcome boundary differs")
    if freeze.get("retry_replacement_backfill_authorized") is not False:
        raise ValueError("V1R1 retry/replacement/backfill boundary differs")
    if file_sha256(TEST_METADATA_PATH) != config["metadata_binding"]["sha256"]:
        raise ValueError("official PatternLock test metadata differs")
    for name, binding in freeze.get("bindings", {}).items():
        if name in EXCLUDED_HISTORICAL_BINDINGS:
            continue
        path = resolve(binding["path"])
        if not path.is_file() or file_sha256(path) != binding["sha256"]:
            raise ValueError(f"R2 implementation binding differs: {name}/{path}")
    return config, freeze


__all__ = [
    "CONDITION",
    "DEFAULT_CONFIG",
    "DEFAULT_FREEZE",
    "DEFAULT_PREFLIGHT",
    "DEFAULT_RESULT",
    "DEFAULT_RUN_ROOT",
    "DEFAULT_VALIDATION",
    "EPISODES",
    "PROTOCOL_ID",
    "REGISTRY_PATH",
    "REGISTRY_VALIDATION_PATH",
    "ROLLOUT_SEEDS",
    "ROOT",
    "TEST_METADATA_PATH",
    "analyze_branches",
    "atomic_json",
    "canonical_sha256",
    "file_sha256",
    "key",
    "read_json",
    "resolve",
    "schedule",
    "verify_frozen_boundary",
    "wilson",
]
