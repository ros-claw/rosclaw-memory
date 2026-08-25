#!/usr/bin/env python3
"""Produce the frozen, post-hoc PatternLock hard-failure taxonomy."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

EXPECTED_MAJORITY_FAILURES = (3, 23, 35, 43)
CLASS_LABELS = {
    "A": "memory extraction failure",
    "B": "temporal/order reconstruction failure",
    "C": "trajectory compilation failure",
    "D": "visual progress tracking failure",
    "E": "geometry / collision failure",
    "F": "low-level policy stochasticity",
    "G": "evaluator/task terminal mismatch",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _records(document: dict[str, Any]) -> list[dict[str, Any]]:
    branches = document["branches"]
    return branches if isinstance(branches, list) else branches["records"]


def analyze(result_path: Path) -> dict[str, Any]:
    source = json.loads(result_path.read_text())
    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for branch in _records(source):
        by_episode[int(branch["episode"])].append(branch)

    majority_failures = tuple(
        episode
        for episode, rows in sorted(by_episode.items())
        if sum(bool(row["success"]) for row in rows) < 2
    )
    if majority_failures != EXPECTED_MAJORITY_FAILURES:
        raise ValueError(
            f"majority-failure identity changed: {majority_failures} != "
            f"{EXPECTED_MAJORITY_FAILURES}"
        )

    episode_notes = {
        3: {
            "classification": ["D", "F"],
            "interpretation": (
                "Two seeds stop after reaching segment 3/5 while the identical memory and "
                "compiled sequence succeeds under seed 7; this is a late execution/progress stall."
            ),
        },
        23: {
            "classification": ["D", "F", "G"],
            "interpretation": (
                "One failure stops at 3/6; another reaches 5/6, the same tracker index as the "
                "successful seed. Execution and terminal sensitivity remain unresolved."
            ),
        },
        35: {
            "classification": ["D", "F", "G"],
            "interpretation": (
                "One failure never advances from segment 0/7; another reaches 6/7 like the "
                "successful seed. This is mixed early execution/progress and near-terminal failure."
            ),
        },
        43: {
            "classification": ["F", "G"],
            "interpretation": (
                "All seeds reach segment 2/3, yet only seed 7 succeeds. The evidence isolates "
                "seed-sensitive final execution or evaluator termination, not memory identity."
            ),
        },
    }

    episodes = []
    for episode in EXPECTED_MAJORITY_FAILURES:
        rows = sorted(by_episode[episode], key=lambda row: int(row["rollout_seed"]))
        receipts = [row["memory_receipt"]["compiler_receipt"] for row in rows]
        identities = {
            (
                receipt["events_sha256"],
                tuple(receipt["directions"]),
                int(receipt["event_count"]),
                int(receipt["segment_count"]),
            )
            for receipt in receipts
        }
        if len(identities) != 1:
            raise ValueError(f"episode {episode} did not reuse one memory/compiled plan")
        identity = next(iter(identities))
        seeds = []
        for row, receipt in zip(rows, receipts, strict=True):
            trace = row["progress_trace"]
            seeds.append(
                {
                    "seed": int(row["rollout_seed"]),
                    "success": bool(row["success"]),
                    "technical_error": row["technical_error"],
                    "max_segment_after": max(
                        (int(point["segment_index_after"]) for point in trace),
                        default=None,
                    ),
                    "segment_count": int(receipt["segment_count"]),
                    "last_observed_step": max(
                        (int(point["step"]) for point in trace), default=None
                    ),
                }
            )
        episodes.append(
            {
                "episode": episode,
                "difficulty": rows[0]["difficulty"],
                "memory_and_compilation_identical_across_seeds": True,
                "events_sha256": identity[0],
                "directions": list(identity[1]),
                "event_count": identity[2],
                "segment_count": identity[3],
                "seed_outcomes": seeds,
                **episode_notes[episode],
            }
        )

    return {
        "schema_version": "rosclaw_memory.patternlock_failure_taxonomy.v1",
        "status": "POST_HOC_DIAGNOSTIC_COMPLETE",
        "source": result_path.name,
        "source_sha256": sha256(result_path),
        "scope": {
            "majority_failure_episodes": list(EXPECTED_MAJORITY_FAILURES),
            "algorithm_modified": False,
            "reruns_performed": False,
            "public_test_score_changed": False,
        },
        "class_labels": CLASS_LABELS,
        "episodes": episodes,
        "aggregate": {
            "majority_failure_count": 4,
            "all_hard": all(item["difficulty"] == "hard" for item in episodes),
            "episodes_failed_3_of_3": 0,
            "technical_errors": sum(
                seed["technical_error"] is not None
                for item in episodes
                for seed in item["seed_outcomes"]
            ),
            "classes_ruled_out_as_shared_primary_cause": ["A", "B", "C"],
            "unobservable_from_frozen_trace": ["E"],
            "remaining_supported_classes": ["D", "F", "G"],
        },
        "conclusion": (
            "The four majority failures share valid, seed-invariant memory extraction, ordering, "
            "and compilation, while the same compiled plan succeeds under another seed. Remaining "
            "errors are execution-bound rather than memory-bound; the frozen trace cannot uniquely "
            "separate tracking, low-level stochasticity, geometry, and terminal sensitivity."
        ),
        "claim_boundary": (
            "This is a post-hoc taxonomy of frozen V1R1 traces. It is not a causal intervention, "
            "does not diagnose exact geometry without video/contact telemetry, and did not tune or "
            "rerun the public test."
        ),
    }


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# PatternLock hard-failure taxonomy v1",
        "",
        "> Post-hoc diagnosis only. V1R1 was not modified or rerun.",
        "",
        "## Conclusion",
        "",
        result["conclusion"],
        "",
        "All four majority failures are hard episodes; none fails under all three seeds, and no "
        "technical error occurred. The memory event hash, order, and compiled directions are "
        "identical across seeds within each episode.",
        "",
        "| Episode | Seed outcomes | Furthest tracker progress | Diagnostic classes |",
        "|---:|---|---|---|",
    ]
    for item in result["episodes"]:
        outcomes = ", ".join(
            f"{seed['seed']}={'S' if seed['success'] else 'F'}"
            for seed in item["seed_outcomes"]
        )
        progress = ", ".join(
            f"{seed['seed']}={seed['max_segment_after']}/{seed['segment_count']}"
            for seed in item["seed_outcomes"]
        )
        lines.append(
            f"| {item['episode']} | {outcomes} | {progress} | "
            f"{'/'.join(item['classification'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    for item in result["episodes"]:
        lines.extend([f"- **ep{item['episode']}** — {item['interpretation']}", ""])
    lines.extend(
        [
            "## Taxonomy boundary",
            "",
            "A/B/C are ruled out only as a *shared primary cause* because identical extracted and "
            "compiled memory succeeds under another rollout seed. E cannot be identified from the "
            "frozen trace because collision/contact video telemetry was not retained. D/F/G remain "
            "supported but are not uniquely identifiable from observational traces.",
            "",
            result["claim_boundary"],
            "",
            f"Source SHA-256: `{result['source_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        type=Path,
        default=root
        / "release/evidence-v1/PATTERNLOCK_OFFICIAL_TEST_SELECTIVE_V1R1_RESULT.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=root / "reports/failure_analysis"
    )
    args = parser.parse_args()
    result = analyze(args.result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "patternlock_hard_failure_taxonomy_v1.json"
    md_path = args.output_dir / "patternlock_hard_failure_taxonomy_v1.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    md_path.write_text(markdown(result))
    print(
        json.dumps(
            {
                "status": result["status"],
                "majority_failures": result["scope"]["majority_failure_episodes"],
                "json": str(json_path),
                "markdown": str(md_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
