#!/usr/bin/env python3
"""Fail-closed R2/R3 preflight for the 150-branch PatternLock execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from verify_checkpoint import verify_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENVIRONMENT = REPO_ROOT / "repro/manifests/patternlock_gpu_environment_v1.json"
DEFAULT_SUPPORT = REPO_ROOT / "repro/manifests/patternlock_gpu_support_files_v1.json"
DEFAULT_CHECKPOINT_COMPANION = (
    REPO_ROOT / "assets/checkpoints/patternlock_v1r1.execution_companion.json"
)
DEFAULT_RUNTIME_ASSET_MANIFEST = (
    REPO_ROOT / "assets/runtime/patternlock_v1.runtime_assets.json"
)
EXPECTED_HISTORY_CONFIG_RUNTIME_PATH = Path(
    "/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/runs/ckpts/"
    "mme_vla_suite/symbolic-grounded-subgoal/history_config.txt"
)
EXPECTED_CONFIG_SHA256 = "d5fc2b4fdda538c585b60c80875f0169198e28b369d3c1d775f9df13bff2d12b"
EXPECTED_FREEZE_SHA256 = "a14db7e16f445e8b1d982585653d16a386b1960bf02b6bcc26ab77c9f91b7435"
EXPECTED_PREFLIGHT_SHA256 = "743a7f55948cd640a201927a4cc078c4d64d65ff2377e6e833fac1ae42eac6ce"
EXCLUDED_HISTORICAL_BINDINGS = {
    "full16_baselines",
    "v12_result",
    "v12_validation",
    "specialist_registry_validation",
    "v1_config",
    "v1_freeze",
    "v1_preflight_failure",
}
FORBIDDEN_RUNTIME_NAMES = {
    "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json",
    "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.json",
    "PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_VALIDATION.SEAL.json",
    "PATTERNLOCK_HARD_FAILURE_TAXONOMY_V1.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_equal(checks: dict[str, bool], name: str, observed: Any, expected: Any) -> None:
    checks[name] = observed == expected


def python_probe(python: Path, kind: str) -> dict[str, Any]:
    if kind == "server":
        code = (
            "import json,sys,numpy,torch,jax,jaxlib,flax,orbax.checkpoint,pytest,openpi;"
            "from mme_vla_suite.policies import policy;"
            "print(json.dumps({'python':sys.version.split()[0],'numpy':numpy.__version__,"
            "'torch':torch.__version__,'torch_cuda_build':torch.version.cuda,"
            "'jax':jax.__version__,'jaxlib':jaxlib.__version__,'flax':flax.__version__,"
            "'orbax_checkpoint':orbax.checkpoint.__version__,'pytest':pytest.__version__,"
            "'root_project_importable':True,'policy_module_importable':True,"
            "'cuda_available':torch.cuda.is_available()}))"
        )
    else:
        code = (
            "import json,sys,numpy,torch,mani_skill,sapien,mplib,scipy,trimesh,gymnasium,pydantic,pydantic_core;"
            "print(json.dumps({'python':sys.version.split()[0],'numpy':numpy.__version__,"
            "'torch':torch.__version__,'torch_cuda_build':torch.version.cuda,"
            "'mani_skill':mani_skill.__version__,'sapien':sapien.__version__,"
            "'mplib':mplib.__version__,'scipy':scipy.__version__,"
            "'trimesh':trimesh.__version__,'gymnasium':gymnasium.__version__,"
            "'pydantic':pydantic.__version__,'pydantic_core':pydantic_core.__version__,"
            "'cuda_available':torch.cuda.is_available()}))"
        )
    output = subprocess.check_output([str(python), "-c", code], text=True, stderr=subprocess.STDOUT)
    return json.loads(output.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("source", "runtime"), default="runtime")
    parser.add_argument("--environment", type=Path, default=DEFAULT_ENVIRONMENT)
    parser.add_argument("--support-manifest", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/code/rosclaw/rosclaw_memory/configs/robomme/patternlock_official_test_selective_v1r1.json"),
    )
    parser.add_argument("--freeze", type=Path, default=Path("/code/rosclaw/rosclaw_memory/configs/robomme/patternlock_official_test_selective_v1r1.FROZEN.json"))
    parser.add_argument("--protocol-preflight", type=Path, default=Path("/code/rosclaw/rosclaw_memory/reports/repro-input/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_PREFLIGHT.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path, default=REPO_ROOT / "assets/checkpoints/patternlock_v1r1.manifest.json")
    parser.add_argument(
        "--checkpoint-companion-manifest",
        type=Path,
        default=DEFAULT_CHECKPOINT_COMPANION,
    )
    parser.add_argument(
        "--runtime-asset-manifest",
        type=Path,
        default=DEFAULT_RUNTIME_ASSET_MANIFEST,
    )
    parser.add_argument("--output-root", type=Path, default=Path("/repro-output"))
    parser.add_argument("--experiment-root", type=Path, default=Path("/code/rosclaw/rosclaw_memory"))
    parser.add_argument("--server-python", type=Path, default=Path("/code/rosclaw_mme_vla_zero_ft/robomme_policy_learning/.venv/bin/python"))
    parser.add_argument("--client-python", type=Path, default=Path("/opt/robomme-client/bin/python"))
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()

    checks: dict[str, bool] = {}
    errors: list[str] = []
    environment = json.loads(args.environment.read_text(encoding="utf-8"))
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocol_preflight = json.loads(args.protocol_preflight.read_text(encoding="utf-8"))

    check_equal(checks, "config_sha256", sha256_file(args.config), EXPECTED_CONFIG_SHA256)
    check_equal(checks, "freeze_sha256", sha256_file(args.freeze), EXPECTED_FREEZE_SHA256)
    check_equal(
        checks, "protocol_preflight_sha256", sha256_file(args.protocol_preflight), EXPECTED_PREFLIGHT_SHA256
    )
    schedule = config.get("schedule", [])
    schedule_keys = {
        (row.get("rollout_seed"), row.get("episode"), row.get("condition")) for row in schedule
    }
    checks["schedule_150_unique"] = len(schedule) == len(schedule_keys) == 150
    checks["schedule_exact_seed_lanes"] = sorted({row[0] for row in schedule_keys}) == [7, 42, 123]
    checks["schedule_exact_episodes"] = sorted({row[1] for row in schedule_keys}) == list(range(50))
    checks["retry_replacement_backfill_forbidden"] = (
        config.get("selection_boundary", {}).get("retry_replacement_backfill") is False
        and freeze.get("retry_replacement_backfill_authorized") is False
    )
    checks["preflight_policy_execution_authorized"] = (
        protocol_preflight.get("valid") is True
        and protocol_preflight.get("policy_execution_authorized") is True
        and protocol_preflight.get("protocol_sha256") == EXPECTED_CONFIG_SHA256
        and len(protocol_preflight.get("source_rows", [])) == 50
        and len(protocol_preflight.get("condition_rows", [])) == 50
    )

    verified_bindings = 0
    for name, binding in freeze.get("bindings", {}).items():
        if name in EXCLUDED_HISTORICAL_BINDINGS or name.startswith("checkpoint_"):
            continue
        path = Path(binding["path"])
        okay = path.is_file() and not path.is_symlink() and sha256_file(path) == binding["sha256"]
        checks[f"binding:{name}"] = okay
        verified_bindings += int(okay)

    support = json.loads(args.support_manifest.read_text(encoding="utf-8"))
    support_root = args.experiment_root / "rosclaw/src"
    for item in support["files"]:
        path = support_root / item["path"]
        checks[f"support:{item['path']}"] = (
            path.is_file() and not path.is_symlink() and sha256_file(path) == item["sha256"]
        )

    checkpoint_receipt = None
    checkpoint_companion_receipt = None
    runtime_asset_receipt = None
    if args.phase == "runtime":
        if args.checkpoint is None:
            errors.append("runtime phase requires --checkpoint")
        else:
            checkpoint_receipt = verify_checkpoint(
                args.checkpoint_manifest, args.checkpoint, hash_files=True
            )
            checks["checkpoint_19_file_full_sha256"] = checkpoint_receipt["execution_authorized"]
        companion_manifest = json.loads(
            args.checkpoint_companion_manifest.read_text(encoding="utf-8")
        )
        check_equal(
            checks,
            "checkpoint_companion_manifest_sha256",
            sha256_file(args.checkpoint_companion_manifest),
            environment["checkpoint"]["execution_companion_manifest_sha256"],
        )
        companion_files = companion_manifest.get("files", [])
        checks["checkpoint_companion_exactly_one_file"] = len(companion_files) == 1
        checks["checkpoint_tree_file_count_remains_19"] = (
            companion_manifest.get("checkpoint_tree_file_count_unchanged") == 19
        )
        companion_rows = []
        for item in companion_files:
            content = item.get("content_utf8", "").encode(item.get("encoding", "utf-8"))
            runtime_path = Path(item.get("runtime_path", ""))
            content_sha256 = hashlib.sha256(content).hexdigest()
            declared_content_ok = (
                item.get("trailing_newline") is False
                and len(content) == item.get("size_bytes")
                and content_sha256 == item.get("sha256")
            )
            runtime_path_ok = runtime_path == EXPECTED_HISTORY_CONFIG_RUNTIME_PATH
            runtime_bytes_ok = (
                runtime_path_ok
                and runtime_path.is_file()
                and not runtime_path.is_symlink()
                and runtime_path.stat().st_size == item.get("size_bytes")
                and sha256_file(runtime_path) == item.get("sha256")
            )
            name = str(item.get("name", "unnamed"))
            checks[f"checkpoint_companion:{name}:declared_content"] = declared_content_ok
            checks[f"checkpoint_companion:{name}:runtime_path"] = runtime_path_ok
            checks[f"checkpoint_companion:{name}:runtime_sha256"] = runtime_bytes_ok
            companion_rows.append(
                {
                    "name": name,
                    "runtime_path": str(runtime_path),
                    "size_bytes": len(content),
                    "sha256": content_sha256,
                    "declared_content_ok": declared_content_ok,
                    "runtime_path_ok": runtime_path_ok,
                    "runtime_sha256_ok": runtime_bytes_ok,
                }
            )
        checkpoint_companion_receipt = {
            "manifest": str(args.checkpoint_companion_manifest),
            "manifest_sha256": sha256_file(args.checkpoint_companion_manifest),
            "files": companion_rows,
        }
        runtime_asset_manifest = json.loads(
            args.runtime_asset_manifest.read_text(encoding="utf-8")
        )
        check_equal(
            checks,
            "runtime_asset_manifest_sha256",
            sha256_file(args.runtime_asset_manifest),
            environment["runtime_assets"]["manifest_sha256"],
        )
        runtime_asset_files = runtime_asset_manifest.get("files", [])
        checks["runtime_asset_exactly_one_file"] = (
            runtime_asset_manifest.get("file_count") == 1 and len(runtime_asset_files) == 1
        )
        runtime_asset_rows = []
        for item in runtime_asset_files:
            runtime_path = Path(item.get("runtime_path", ""))
            runtime_ok = (
                runtime_path.is_file()
                and not runtime_path.is_symlink()
                and runtime_path.stat().st_size == item.get("size_bytes")
                and sha256_file(runtime_path) == item.get("sha256")
            )
            name = str(item.get("name", "unnamed"))
            checks[f"runtime_asset:{name}:runtime_sha256"] = runtime_ok
            runtime_asset_rows.append(
                {
                    "name": name,
                    "source_uri": item.get("source_uri"),
                    "runtime_path": str(runtime_path),
                    "size_bytes": item.get("size_bytes"),
                    "sha256": item.get("sha256"),
                    "runtime_sha256_ok": runtime_ok,
                }
            )
        check_equal(
            checks,
            "runtime_asset_openpi_data_home",
            environment["runtime_assets"]["openpi_data_home"],
            "/opt/rosclaw-repro/runtime-assets",
        )
        runtime_asset_receipt = {
            "manifest": str(args.runtime_asset_manifest),
            "manifest_sha256": sha256_file(args.runtime_asset_manifest),
            "files": runtime_asset_rows,
        }
        checks["output_directory_exists"] = args.output_root.is_dir()
        checks["output_directory_initially_empty"] = (
            args.output_root.is_dir() and not any(args.output_root.iterdir())
        )
        visible_forbidden = []
        if args.experiment_root.is_dir():
            for path in args.experiment_root.rglob("*"):
                if path.is_file() and path.name in FORBIDDEN_RUNTIME_NAMES:
                    visible_forbidden.append(str(path))
        checks["historical_patternlock_results_absent"] = not visible_forbidden
        try:
            gpu_rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.STDOUT,
            ).splitlines()
        except (FileNotFoundError, subprocess.CalledProcessError) as caught:
            gpu_rows = []
            errors.append(f"nvidia-smi failed: {caught}")
        checks["nvidia_gpu_visible"] = bool(gpu_rows)
        try:
            server_probe = python_probe(args.server_python, "server")
            client_probe = python_probe(args.client_python, "client")
        except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError) as caught:
            server_probe = {}
            client_probe = {}
            errors.append(f"Python environment probe failed: {caught}")
        for key in (
            "python",
            "numpy",
            "torch",
            "torch_cuda_build",
            "jax",
            "jaxlib",
            "flax",
            "orbax_checkpoint",
            "pytest",
        ):
            check_equal(checks, f"server_env:{key}", server_probe.get(key), environment["policy_server"][key])
        for key in ("python", "numpy", "torch", "torch_cuda_build", "mani_skill", "sapien", "mplib", "scipy", "trimesh", "gymnasium", "pydantic", "pydantic_core"):
            check_equal(checks, f"client_env:{key}", client_probe.get(key), environment["simulator_client"][key])
        checks["server_torch_cuda_available"] = server_probe.get("cuda_available") is True
        checks["server_root_project_importable"] = (
            server_probe.get("root_project_importable") is True
        )
        checks["server_policy_module_importable"] = (
            server_probe.get("policy_module_importable") is True
        )
        checks["client_torch_cuda_available"] = client_probe.get("cuda_available") is True
    else:
        gpu_rows = []
        visible_forbidden = []
        server_probe = {}
        client_probe = {}

    failed = sorted(name for name, passed in checks.items() if not passed)
    errors.extend(f"failed check: {name}" for name in failed)
    receipt = {
        "schema_version": "rosclaw_memory.patternlock_gpu_preflight_receipt.v1",
        "status": "PASS" if not errors else "FAIL",
        "phase": args.phase,
        "execution_authorized": args.phase == "runtime" and not errors,
        "checks": checks,
        "failed_checks": failed,
        "verified_nonhistorical_binding_count": verified_bindings,
        "checkpoint": checkpoint_receipt,
        "checkpoint_execution_companion": checkpoint_companion_receipt,
        "runtime_assets": runtime_asset_receipt,
        "gpu_inventory": gpu_rows,
        "server_environment": server_probe,
        "client_environment": client_probe,
        "visible_forbidden_results": visible_forbidden,
        "errors": errors,
    }
    rendered = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
