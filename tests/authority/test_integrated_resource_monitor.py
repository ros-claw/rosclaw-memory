from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from monitor_integrated_full16_resources import collect  # noqa: E402

GPU_ROWS = [
    {
        "index": index,
        "memory_used_mib": 16000,
        "memory_free_mib": 32000,
        "temperature_c": 72,
        "utilization_percent": 50,
    }
    for index in range(4)
]


def test_resource_monitor_uses_metadata_without_parsing_invalid_results(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    branch = output / "branches/BinFill/seed-7/episode-00"
    branch.mkdir(parents=True)
    (branch / "CONSUMED.json").write_text("invalid consumed JSON")
    (branch / "TERMINAL.json").write_text("invalid terminal JSON")
    (branch / "trace.bin").write_bytes(b"x" * 1024)
    receipt = output / "receipts/seed-7/BinFill/episode-00.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("invalid integrated receipt")

    result = collect(
        output,
        now=1000.0,
        gpu_rows=GPU_ROWS,
        runner_process_count=2,
        policy_process_count=4,
        code_free_bytes=100 * 1024**3,
        data_free_bytes=200 * 1024**3,
    )

    assert result["status"] == "PASS_RESOURCE_HEALTH"
    assert result["consumed_branches"] == 1
    assert result["terminal_branches"] == 1
    assert result["integrated_receipts"] == 1
    assert result["scientific_outcome_values_read_interpreted_or_aggregated"] == 0
    assert result["automatic_process_stop_start_retry_replace_backfill_or_cleanup"] is False


def test_stale_zero_file_warns_but_recent_publication_window_does_not(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    workspace = output / "branches/BinFill/seed-7/episode-00/memer-workspace"
    workspace.mkdir(parents=True)
    zero = workspace / "step_0_image.png"
    zero.write_bytes(b"")
    os.utime(zero, (1.0, 1.0))

    stale = collect(
        output,
        now=1000.0,
        gpu_rows=GPU_ROWS,
        runner_process_count=1,
        policy_process_count=2,
        code_free_bytes=100 * 1024**3,
        data_free_bytes=200 * 1024**3,
    )
    recent = collect(
        output,
        now=100.0,
        gpu_rows=GPU_ROWS,
        runner_process_count=1,
        policy_process_count=2,
        code_free_bytes=100 * 1024**3,
        data_free_bytes=200 * 1024**3,
    )

    assert stale["status"] == "RESOURCE_WARNING"
    assert stale["filesystem"]["stale_zero_length_file_count"] == 1
    assert recent["status"] == "PASS_RESOURCE_HEALTH"
    assert recent["filesystem"]["zero_length_file_count"] == 1
    assert recent["filesystem"]["stale_zero_length_file_count"] == 0


def test_disk_or_gpu_headroom_failure_is_observational_only(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    constrained_gpu = [{**GPU_ROWS[0], "memory_free_mib": 1024}]

    result = collect(
        output,
        gpu_rows=constrained_gpu,
        runner_process_count=1,
        policy_process_count=2,
        code_free_bytes=1024,
        data_free_bytes=200 * 1024**3,
    )

    assert result["status"] == "RESOURCE_ALERT_REQUIRES_DIAGNOSIS"
    assert "code_disk_headroom" in result["hard_failure_checks"]
    assert "gpu_free_memory_headroom" in result["hard_failure_checks"]
    assert result["automatic_process_stop_start_retry_replace_backfill_or_cleanup"] is False
