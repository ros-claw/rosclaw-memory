#!/usr/bin/env python3
"""Build the canonical data artifact for the ROSClaw-Memory V3 closeout report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GENERATED_AT = "2026-08-24T17:18:00+08:00"


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text())


def sha(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def source(source_id: str, label: str, path: str, description: str) -> dict[str, Any]:
    digest = sha(path)
    return {
        "id": source_id,
        "label": label,
        "query": {
            "engine": "sqlite",
            "language": "sql",
            "sql": f"SELECT '{path}' AS path, '{digest}' AS sha256;",
            "description": description,
            "executed_at": GENERATED_AT,
            "tables_used": [path],
            "filters": ["frozen local artifact", "no outcome backfill"],
            "metric_definitions": ["success rate=successful branches / all scheduled branches"],
        },
    }


audit = load("artifacts/evidence/audit_all.json")
ledger = load("artifacts/evidence/experiment_ledger.json")
migration = load("MIGRATION_MAP.json")
readiness = load("artifacts/evidence/integrated_full16_readiness.json")
taxonomy = load("reports/failure_analysis/patternlock_hard_failure_taxonomy_v1.json")
rehearsal = load("reports/repro/local_packaging_rehearsal_v1.json")
container_rehearsal = load("reports/repro/local_container_rehearsal_v1.json")
external = load("docs/external_validation/STATUS.json")

sections = audit["sections"]
formal = sections["formal_portfolio"]
pattern = sections["patternlock_public_test"]
pattern_hard = sections["patternlock_generated_hard"]
video = sections["videounmask"]
hybrid = sections["generic_hybrid"]
projection = sections["selective_full16_projection"]

headline = {
    "pattern_public_rate": pattern["branches"]["rate"],
    "pattern_public_successes": pattern["branches"]["successes"],
    "pattern_public_trials": pattern["branches"]["trials"],
    "pattern_majority_rate": pattern["episode_majority"]["rate"],
    "formal_delta": formal["paired_delta"],
    "evidence_files": sections["manifest"]["checked_files"],
    "release_tests": 28,
}

result_rates = [
    {
        "order": 1,
        "evidence": "PatternLock public test",
        "successes": 140,
        "trials": 150,
        "success_rate": 140 / 150,
        "status": "Established local public test",
    },
    {
        "order": 2,
        "evidence": "VideoUnmask official val",
        "successes": 138,
        "trials": 180,
        "success_rate": 138 / 180,
        "status": "Established paired val",
    },
    {
        "order": 3,
        "evidence": "VideoUnmask public test",
        "successes": 117,
        "trials": 150,
        "success_rate": 117 / 150,
        "status": "Established local public test",
    },
    {
        "order": 4,
        "evidence": "Full16 task-majority",
        "successes": 1225,
        "trials": 2400,
        "success_rate": 1225 / 2400,
        "status": "Established Full16 formal",
    },
    {
        "order": 5,
        "evidence": "Full16 FrameSamp",
        "successes": 1079,
        "trials": 2400,
        "success_rate": 1079 / 2400,
        "status": "Established comparator",
    },
]

hybrid_arms = [
    {
        "arm": name.title(),
        "successes": values["successes"],
        "trials": values["trials"],
        "success_rate": values["rate"],
        "rescues": 0 if name == "control" else 1,
        "harms": 0 if name == "control" else 5,
    }
    for name, values in hybrid["arms"].items()
]

evidence_table = [
    {
        "order": 1,
        "experiment": "Formal Full16 portfolio",
        "result": "1225/2400 = 51.04%",
        "control": "FrameSamp 1079/2400 = 44.96%",
        "uncertainty": "paired cluster bootstrap 95%: +3.29 to +8.92pp",
        "status": "ESTABLISHED",
        "evidence_summary": "1225/2400 (51.04%) vs 1079/2400; delta +6.08pp, CI +3.29 to +8.92pp",
    },
    {
        "order": 2,
        "experiment": "PatternLock generated hard",
        "result": "Correct 18/24 = 75%",
        "control": "Reversed 0/24; wrong-session 0/24",
        "uncertainty": "paired content/order controls",
        "status": "ESTABLISHED",
        "evidence_summary": "Correct 18/24 vs Reversed 0/24 and Wrong-session 0/24",
    },
    {
        "order": 3,
        "experiment": "PatternLock public test",
        "result": "140/150 = 93.33%; majority 46/50 = 92%",
        "control": "seeds 49/50, 46/50, 45/50",
        "uncertainty": "majority Wilson 95%: 81.16% to 96.85%",
        "status": "ESTABLISHED LOCAL PUBLIC TEST",
        "evidence_summary": "140/150 (93.33%); majority 46/50; Wilson 81.16% to 96.85%",
    },
    {
        "order": 4,
        "experiment": "VideoUnmask official val",
        "result": "Correct 138/180 = 76.67%",
        "control": "No-Memory 0/180",
        "uncertainty": "paired mechanism evidence",
        "status": "ESTABLISHED",
        "evidence_summary": "Correct 138/180 (76.67%) vs No-Memory 0/180",
    },
    {
        "order": 5,
        "experiment": "VideoUnmask public test",
        "result": "117/150 = 78%",
        "control": "no causal test control",
        "uncertainty": "absolute local public-test SR",
        "status": "ESTABLISHED LOCAL PUBLIC TEST",
        "evidence_summary": "117/150 (78%); absolute local public-test SR, no causal test control",
    },
    {
        "order": 6,
        "experiment": "Hybrid Grounded V2",
        "result": "Control 9/30; rerank/fallback 5/30",
        "control": "each memory arm: 1 rescue, 5 harms",
        "uncertainty": "negative smoke gate",
        "status": "NEGATIVE_RESULT",
        "evidence_summary": "Control 9/30 vs rerank/fallback 5/30; each 1 rescue and 5 harms",
    },
    {
        "order": 7,
        "experiment": "Selective Full16 composition",
        "result": "1225 - 82 + 140 = 1283/2400 = 53.458%",
        "control": "not executed through one runner",
        "uncertainty": "none; deterministic arithmetic",
        "status": "PROJECTION_ONLY",
        "evidence_summary": "1283/2400 by 1225 - 82 + 140; not integrated execution",
    },
]
for row in evidence_table:
    row["result_and_design"] = f"{row['result']}; {row['uncertainty']}"

claims = [
    {
        "order": 1,
        "claim": "PatternLock local public-test 93.33%",
        "status": "VERIFIED",
        "evidence_or_gap": "V1R1 + independent recomputation",
    },
    {
        "order": 2,
        "claim": "Ordered/session-correct memory is causal on generated hard PatternLock",
        "status": "VERIFIED",
        "evidence_or_gap": "18/24 vs 0/24 reversed and 0/24 wrong-session",
    },
    {
        "order": 3,
        "claim": "Generic memory is universally beneficial",
        "status": "REJECTED",
        "evidence_or_gap": "Hybrid fell from 9/30 to 5/30 with 5 harms",
    },
    {
        "order": 4,
        "claim": "Selective Full16 integrated score is 53.458%",
        "status": "NOT VERIFIED",
        "evidence_or_gap": "projection only; execution preflight blocked",
    },
    {
        "order": 5,
        "claim": "Organizer-heldout SOTA or official leaderboard rank",
        "status": "NOT VERIFIED",
        "evidence_or_gap": "package prepared, no submission/acceptance",
    },
    {
        "order": 6,
        "claim": "Independent clean-room reproduction",
        "status": "NOT VERIFIED",
        "evidence_or_gap": "same-host venv and hardened-container rehearsals passed; external operator/host and fresh GPU execution pending",
    },
    {
        "order": 7,
        "claim": "Real-robot validation",
        "status": "NOT VERIFIED",
        "evidence_or_gap": "simulation only",
    },
]

gates = [
    {
        "order": 1,
        "gate": "Immutable evidence + independent audit",
        "status": audit["status"],
        "evidence": f"{sections['manifest']['checked_files']} files; all headline sections recomputed",
        "implication": "paper numbers are locally auditable",
    },
    {
        "order": 2,
        "gate": "Source migration identity",
        "status": migration["status"],
        "evidence": f"{migration['exact_copy_entry_count']} exact copies + 1 disclosed semantic refactor",
        "implication": "frozen experiment identity is traceable",
    },
    {
        "order": 3,
        "gate": "Release contracts/tests/package",
        "status": "PASS",
        "evidence": "28 tests; ruff/compile PASS; wheel and sdist built",
        "implication": "v0.1.0rc1 package is buildable",
    },
    {
        "order": 4,
        "gate": "Same-host isolated rehearsal",
        "status": rehearsal["status"],
        "evidence": "fresh uv env; byte-identical evidence replay",
        "implication": "packaging confidence only; not clean-room",
    },
    {
        "order": 5,
        "gate": "Same-host hardened Docker audit",
        "status": container_rehearsal["status"],
        "evidence": "no network; read-only; UID 65534; no capabilities; 30-file audit PASS; GPU passthrough PASS",
        "implication": "container portability confidence only; 10.756 GiB checkpoint absent, so no GPU branches ran",
    },
    {
        "order": 6,
        "gate": "Release commit/tag identity",
        "status": "PENDING_RELEASE_COMMIT",
        "evidence": "REPRODUCIBILITY_CERTIFICATE.release_commit and environment_hash remain null",
        "implication": "external clone cannot yet bind a final release identity",
    },
    {
        "order": 7,
        "gate": "Integrated Selective Full16",
        "status": readiness["status"],
        "evidence": readiness["blockers"][0],
        "implication": "no integrated score; projection remains projection",
    },
    {
        "order": 8,
        "gate": "External clean-room PatternLock",
        "status": "PENDING_EXTERNAL_CLEAN_ROOM",
        "evidence": "certificate external fields remain null; same-host Docker is insufficient and the exact checkpoint is absent",
        "implication": "blocks v0.1.0 final credibility tag",
    },
    {
        "order": 9,
        "gate": "RoboMME organizer validation",
        "status": external["status"],
        "evidence": "system/portfolio eligibility question drafted; not sent",
        "implication": "no official rank or heldout claim",
    },
]
for row in gates:
    row["evidence_and_implication"] = (
        f"{row['evidence']}; implication: {row['implication']}"
    )

failure_rows = []
for item in taxonomy["episodes"]:
    outcomes = ", ".join(
        f"{row['seed']}={'S' if row['success'] else 'F'}" for row in item["seed_outcomes"]
    )
    progress = ", ".join(
        f"{row['seed']}={row['max_segment_after']}/{row['segment_count']}"
        for row in item["seed_outcomes"]
    )
    failure_rows.append(
        {
            "episode": item["episode"],
            "difficulty": item["difficulty"],
            "seed_outcomes": outcomes,
            "furthest_progress": progress,
            "outcomes_and_progress": f"{outcomes}; progress {progress}",
            "classes": "/".join(item["classification"]),
            "diagnosis": (
                f"{'/'.join(item['classification'])}: {item['interpretation']}"
            ),
            "interpretation": item["interpretation"],
        }
    )

manifest_sources = [
    {
        "id": "evidence_audit",
        "label": "Independent release evidence audit",
        "path": "artifacts/evidence/audit_all.json",
    },
    {
        "id": "experiment_ledger",
        "label": "Canonical experiment ledger",
        "path": "artifacts/evidence/experiment_ledger.json",
    },
    {
        "id": "migration_map",
        "label": "Source migration audit",
        "path": "MIGRATION_MAP.json",
    },
    {
        "id": "integrated_readiness",
        "label": "Integrated Full16 readiness",
        "path": "artifacts/evidence/integrated_full16_readiness.json",
    },
    {
        "id": "failure_taxonomy",
        "label": "PatternLock hard failure taxonomy",
        "path": "reports/failure_analysis/patternlock_hard_failure_taxonomy_v1.json",
    },
    {
        "id": "local_rehearsal",
        "label": "Local packaging rehearsal",
        "path": "reports/repro/local_packaging_rehearsal_v1.json",
    },
    {
        "id": "local_container_rehearsal",
        "label": "Local hardened-container rehearsal",
        "path": "reports/repro/local_container_rehearsal_v1.json",
    },
]

cards = [
    {
        "id": "pattern_card",
        "description": "150 scheduled public official-test branches; no retry/replacement.",
        "dataset": "headline",
        "sourceId": "evidence_audit",
        "metrics": [
            {"label": "PatternLock public test", "field": "pattern_public_rate", "format": "percent"},
            {"label": "Successes", "field": "pattern_public_successes", "format": "number"},
            {"label": "Branches", "field": "pattern_public_trials", "format": "number"},
        ],
    },
    {
        "id": "portfolio_card",
        "description": "Paired Full16 task-majority minus matched FrameSamp.",
        "dataset": "headline",
        "sourceId": "evidence_audit",
        "metrics": [
            {"label": "Paired delta", "field": "formal_delta", "format": "percent"},
            {"label": "Evidence files", "field": "evidence_files", "format": "number"},
            {"label": "Release tests", "field": "release_tests", "format": "number"},
        ],
    },
]

charts = [
    {
        "id": "result_rate_chart",
        "title": "Established local task and portfolio success rates",
        "subtitle": "Descriptive comparison only; cohorts have different tasks and denominators and are not pooled",
        "type": "bar",
        "dataset": "result_rates",
        "sourceId": "evidence_audit",
        "valueFormat": "percent",
        "encodings": {
            "x": {"field": "evidence", "type": "nominal", "label": "Evidence cohort"},
            "y": {"field": "success_rate", "type": "quantitative", "label": "Task success rate"},
            "tooltip": [
                {"field": "successes", "type": "quantitative", "label": "Successes"},
                {"field": "trials", "type": "quantitative", "label": "Denominator"},
                {"field": "status", "type": "nominal", "label": "Evidence status"},
            ],
        },
    },
    {
        "id": "hybrid_chart",
        "title": "Hybrid Grounded V2 arm success rates",
        "subtitle": "6 tasks × 5 episodes per arm; memory arms each produced 1 rescue and 5 harms",
        "type": "bar",
        "dataset": "hybrid_arms",
        "sourceId": "evidence_audit",
        "valueFormat": "percent",
        "encodings": {
            "x": {"field": "arm", "type": "nominal", "label": "Arm"},
            "y": {"field": "success_rate", "type": "quantitative", "label": "Task success rate"},
            "tooltip": [
                {"field": "successes", "type": "quantitative", "label": "Successes"},
                {"field": "trials", "type": "quantitative", "label": "Episodes"},
                {"field": "rescues", "type": "quantitative", "label": "Rescues"},
                {"field": "harms", "type": "quantitative", "label": "Harms"},
            ],
        },
    },
]


def table(table_id: str, title: str, subtitle: str, dataset: str, columns: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": table_id,
        "title": title,
        "subtitle": subtitle,
        "dataset": dataset,
        "sourceId": "evidence_audit",
        "defaultSort": {"field": columns[0]["field"], "direction": "asc"},
        "density": "spacious",
        "layout": "full",
        "columns": columns,
    }


tables = [
    table(
        "evidence_table",
        "Frozen evidence ledger",
        "Exact results, controls, uncertainty and evidence status",
        "evidence_table",
        [
            {"field": "experiment", "label": "Experiment", "type": "text"},
            {"field": "evidence_summary", "label": "Result, design and comparator", "type": "text"},
            {"field": "status", "label": "Status", "type": "text"},
        ],
    ),
    table(
        "gate_table",
        "Closeout gate status",
        "Passing local gates are separated from external and integrated-execution gaps",
        "gates",
        [
            {"field": "gate", "label": "Gate", "type": "text"},
            {"field": "status", "label": "Status", "type": "text"},
            {"field": "evidence_and_implication", "label": "Evidence and implication", "type": "text"},
        ],
    ),
    table(
        "claim_table",
        "Claim boundary",
        "Verified, rejected and not-yet-verified statements",
        "claims",
        [
            {"field": "claim", "label": "Claim", "type": "text"},
            {"field": "status", "label": "Status", "type": "text"},
            {"field": "evidence_or_gap", "label": "Evidence or gap", "type": "text"},
        ],
    ),
    table(
        "failure_table",
        "PatternLock majority-failure taxonomy",
        "Post-hoc diagnosis only; memory/compiler identity is fixed across seeds",
        "failure_taxonomy",
        [
            {"field": "episode", "label": "Episode", "format": "number"},
            {"field": "outcomes_and_progress", "label": "Outcomes and progress", "type": "text"},
            {"field": "diagnosis", "label": "Diagnostic classes and interpretation", "type": "text"},
        ],
    ),
]

blocks = [
    {"id": "title", "type": "markdown", "layout": "full", "body": "# ROSClaw-Memory 收官实施 V3：冻结、审计、复现与未完成门"},
    {
        "id": "summary",
        "type": "markdown",
        "layout": "full",
        "body": (
            "## 结论先行\n\n"
            "**本阶段真正完成的是‘可信收官’，不是又一次公开测试调分。** 30 个冻结证据文件、"
            "19 个 checkpoint 文件及核心实验源码已经内容寻址；独立审计从 branch/row 级原始"
            "记录复算全部主数字且 PASS。PatternLock public official-test 为 **140/150="
            "93.33%**，50 个 episode-majority 为 **46/50=92%**；Formal Full16 portfolio 为 "
            "**1225/2400=51.04%**，相对 matched FrameSamp **+6.08pp**，固定 episode-cluster "
            "bootstrap 95% CI 为 **+3.29 至 +8.92pp**。\n\n"
            "**科学主张是 selective memory，而非 universal memory。** PatternLock generated-hard "
            "Correct 为 18/24，Reversed 与 Wrong-session 均 0/24；VideoUnmask val 为 138/180 "
            "对 0/180。相反，Hybrid 的 rerank/fallback 从 control 9/30 降到 5/30，且各 1 rescue、"
            "5 harms。这一正一负证据共同逼出了 `Relevance ≠ Utility ≠ Authority`。\n\n"
            "**两个关键外部缺口仍然诚实保留。** Integrated Selective Full16 的 53.458% 仍是 "
            "`1225-82+140` 的 exact projection；虽然协议、registry、映射和统一 Authority runner "
            "已冻结并通过 2400 分支路由测试，但具体 RoboMME provider bridge/第二层 execution "
            "freeze 缺失，预检为 `BLOCKED_PRE_EXECUTION`。外部 clean-room 与 organizer submission "
            "均尚未发生，因此没有 official leaderboard/SOTA 主张。"
        ),
    },
    {"id": "headline", "type": "metric-strip", "layout": "full", "cardIds": ["pattern_card", "portfolio_card"]},
    {
        "id": "results_intro",
        "type": "markdown",
        "layout": "full",
        "sourceId": "evidence_audit",
        "body": (
            "## 冻结结果：任务级强结果与全任务组合基线同时成立\n\n"
            "下图只作描述性并列，不把不同任务、split 或分母合并成一个统计检验。PatternLock/"
            "VideoUnmask 是历史依赖任务的专项系统证据；Formal portfolio/FrameSamp 是 16 任务的"
            "匹配全矩阵比较。"
        ),
    },
    {"id": "results_chart", "type": "chart", "layout": "full", "chartId": "result_rate_chart"},
    {"id": "evidence_block", "type": "table", "layout": "full", "tableId": "evidence_table"},
    {
        "id": "hybrid_intro",
        "type": "markdown",
        "layout": "full",
        "sourceId": "evidence_audit",
        "body": (
            "## 负结果是 Authority Plane 的必要证据\n\n"
            "Generic Hybrid 在相同的 30 个 task/episode 对上稳定伤害已有能力：两个 memory arm "
            "均只救回 1 个 episode，却各破坏 5 个 control 成功 episode。预注册 gate 因此正确"
            "触发 `STOP_HYBRID_AFTER_SMOKE`，本项目不再扩跑或调同一策略。"
        ),
    },
    {"id": "hybrid_block", "type": "chart", "layout": "full", "chartId": "hybrid_chart"},
    {
        "id": "implementation",
        "type": "markdown",
        "layout": "full",
        "body": (
            "## 实施收官：发布候选已经可审计、可安装、可失败关闭\n\n"
            "仓库身份已切换为 `rosclaw-memory 0.1.0rc1`，新增 Evidence/Decision/Execution/PatchProof "
            "合约、默认 BYPASS 的 Authority Plane、specialist 接口、RoboMME 统一分支 runner、"
            "31 份冻结源码/配置的 migration map、一键 CPU 审计、checkpoint manifest、Docker/CI "
            "及提交材料。28 项 release tests 覆盖反 outcome/hidden-state 泄漏、session/hash/registry "
            "不匹配、motor-authority 字段拒绝、PatchProof tamper、无 retry/replacement、2400 唯一"
            "分支和 150/2250 AUGMENT/BYPASS 计数。同机 hardened Docker 复演还实际发现了非 root "
            "用户无法读取部分冻结证据的可移植性缺陷；修正权限而不改变证据字节后，30 文件审计"
            "在无网络、只读根文件系统、无 capabilities 条件下通过。"
        ),
    },
    {"id": "gates_block", "type": "table", "layout": "full", "tableId": "gate_table"},
    {
        "id": "failure_intro",
        "type": "markdown",
        "layout": "full",
        "sourceId": "failure_taxonomy",
        "body": (
            "## 四个 hard majority failures 更像执行边界，而非记忆边界\n\n"
            "ep3/23/35/43 在同 episode 的三个 seed 中具有完全相同的 memory event hash、顺序和"
            "编译方向，而且每个 episode 至少有一个 seed 成功。因此 A/B/C（提取、时序重建、"
            "轨迹编译）不能作为共同主因；D/F/G（视觉进度、低层随机执行、终止判定）仍受证据"
            "支持但不能唯一分离，E（几何/碰撞）因未保留接触遥测不可直接判定。该分析没有改"
            "算法或重跑 public test。"
        ),
    },
    {"id": "failure_block", "type": "table", "layout": "full", "tableId": "failure_table"},
    {
        "id": "claims_intro",
        "type": "markdown",
        "layout": "full",
        "body": (
            "## 论文可以写什么、不能写什么\n\n"
            "可以写：结构化、顺序特异且 session-bound 的记忆能在历史依赖任务上改变完整物理"
            "成功；通用注入会伤害，因而记忆必须接受 applicability/utility/authority 三重约束；"
            "Frozen portfolio 相对 matched FrameSamp 有正的配对增益。不能写：organizer-heldout "
            "SOTA、Integrated 53.458% 已复现、real robot 已验证或 clean-room 已完成。"
        ),
    },
    {"id": "claims_block", "type": "table", "layout": "full", "tableId": "claim_table"},
    {
        "id": "method",
        "type": "markdown",
        "layout": "full",
        "sourceId": "evidence_audit",
        "body": (
            "## 方法与复核范围\n\n"
            "审计不信任既有报告汇总值，而是从冻结 row/branch artifacts 重建 2400 个 Full16 "
            "paired contexts、150 个 PatternLock public branches、72 个 generated-hard branches、"
            "VideoUnmask paired/test 分母与 Hybrid paired harms/rescues；固定排序重放 bootstrap，"
            "并验证每个证据文件 SHA-256。Same-host rehearsal 使用全新 uv Python 3.10 环境，"
            "得到 byte-identical result/validation 并构建 wheel/sdist。Docker 复演进一步在 UID 65534、"
            "无网络、只读根文件系统、`NoNewPrivs` 和零 capabilities 下重放相同审计；二者都没有"
            "重跑 GPU simulator，也不满足不同 host/独立 operator 的外部 clean-room 定义。"
        ),
    },
    {
        "id": "limitations",
        "type": "markdown",
        "layout": "full",
        "body": (
            "## 局限与最终行动\n\n"
            "1. **P0 外部增信：** 在不同 host、独立 operator、无旧缓存环境完成 PatternLock 150 "
            "分支 GPU clean-room；本机 Docker 只作为配方预演，不能替代该门。无论分数高低都"
            "原样签署 certificate。本机已有 4×RTX A6000 且 GPU 透传 PASS，但当前缺少经 manifest "
            "绑定的 19 文件、10.756 GiB checkpoint 树，也尚无匹配 Ubuntu 22.04/Python 3.10.12/"
            "NumPy 2.2.6/Torch 2.12.1/CUDA 13.0 的完整 simulator 镜像，因此 execution gate 正确"
            "失败关闭，尚未启动任何分支。\n"
            "2. **Organizer clarification：** 询问 RoboMME 是否接受冻结 system/portfolio；若只接受"
            "单 multi-task checkpoint，则不硬凑 leaderboard。\n"
            "3. **Integrated Full16：** 只有在 concrete provider bridge 完成、hash 绑定、第二层 execution "
            "freeze 形成后才可运行；结果不以 53.458% 为调试目标。它有价值，但不是论文 blocker。\n"
            "4. **停止项：** 不再调 PatternLock public cohort，不复活 Generic Hybrid/Critic，不把"
            "projection、同机 rehearsal 或本地 public test 升格为外部成绩。"
        ),
    },
]

artifact_sources = [
    source(
        "evidence_audit",
        "Independent release evidence audit",
        "artifacts/evidence/audit_all.json",
        "Branch/row-level independent recomputation of every release headline.",
    ),
    source(
        "experiment_ledger",
        "Canonical experiment ledger",
        "artifacts/evidence/experiment_ledger.json",
        "Frozen experiment statuses, authorized claims and forbidden claims.",
    ),
    source(
        "migration_map",
        "Source migration audit",
        "MIGRATION_MAP.json",
        "Byte-identity map from original research source to release paths.",
    ),
    source(
        "integrated_readiness",
        "Integrated Full16 readiness",
        "artifacts/evidence/integrated_full16_readiness.json",
        "Fail-closed protocol and execution readiness gate.",
    ),
    source(
        "failure_taxonomy",
        "PatternLock hard failure taxonomy",
        "reports/failure_analysis/patternlock_hard_failure_taxonomy_v1.json",
        "Post-hoc no-rerun analysis of the four episode-majority failures.",
    ),
    source(
        "local_rehearsal",
        "Local packaging rehearsal",
        "reports/repro/local_packaging_rehearsal_v1.json",
        "Same-host isolated packaging and deterministic evidence replay status.",
    ),
    source(
        "local_container_rehearsal",
        "Local hardened-container rehearsal",
        "reports/repro/local_container_rehearsal_v1.json",
        "Same-host no-network, read-only, non-root container audit and claim boundary.",
    ),
]

artifact = {
    "surface": "report",
    "manifest": {
        "version": 1,
        "surface": "report",
        "title": "ROSClaw-Memory 收官实施 V3：冻结、审计、复现与未完成门",
        "description": "截至 2026-08-24 的最终技术收官报告，严格区分成立证据、负结果、投影和外部待验证项。",
        "generatedAt": GENERATED_AT,
        "cards": cards,
        "charts": charts,
        "tables": tables,
        "sources": manifest_sources,
        "blocks": blocks,
    },
    "snapshot": {
        "version": 1,
        "generatedAt": GENERATED_AT,
        "status": "ready",
        "datasets": {
            "headline": [headline],
            "result_rates": result_rates,
            "hybrid_arms": hybrid_arms,
            "evidence_table": evidence_table,
            "claims": claims,
            "gates": gates,
            "failure_taxonomy": failure_rows,
        },
    },
    "sources": artifact_sources,
}

validation = {
    "schema_version": "rosclaw_memory.final_closeout_data_validation.v1",
    "status": "READY_TO_SHARE_WITH_MANDATORY_CAVEATS",
    "validated_at": GENERATED_AT,
    "checks": {
        "independent_evidence_audit": audit["status"],
        "manifest_files_checked": sections["manifest"]["checked_files"],
        "experiment_ledger": ledger["status"],
        "migration_audit": migration["status"],
        "local_packaging_rehearsal": rehearsal["status"],
        "local_container_rehearsal": container_rehearsal["status"],
        "local_container_audit": container_rehearsal["evidence_audit"]["status"],
        "local_container_gpu_passthrough": container_rehearsal["gpu_execution_readiness"]["hardened_container_gpu_passthrough"],
        "local_gpu_execution": container_rehearsal["gpu_execution_readiness"]["status"],
        "release_commit_present": False,
        "integrated_result_present": readiness["integrated_result"] is not None,
        "external_clean_room_present": False,
        "organizer_validation_present": external["status"] != "PREPARED_NOT_SENT",
    },
    "mandatory_caveats": [
        "PatternLock and VideoUnmask public-test results are local public-test evidence, not organizer-heldout scores.",
        "Selective Full16 1283/2400 is an exact projection, not an integrated execution.",
        "The local rehearsal is not an external clean-room reproduction.",
        "The hardened local Docker rehearsal is same-host CPU evidence replay, not a fresh external GPU execution.",
        "Local GPU execution is blocked because both the exact manifest-bound checkpoint tree and a matching frozen full simulator image are absent; no branch was started.",
        "The worktree has no bound release commit/tag yet, so external reproduction cannot cite a final code identity.",
        "Hybrid Grounded V2 is a negative result and must remain visible.",
        "No real-robot result exists.",
    ],
}

notes = f"""# Source notes and chart map

Generated: {GENERATED_AT}

## Source hierarchy

- `artifacts/evidence/audit_all.json` is the primary numerical source; SHA-256 `{sha('artifacts/evidence/audit_all.json')}`.
- `artifacts/evidence/experiment_ledger.json` is the status/claim authority.
- `MIGRATION_MAP.json`, Integrated readiness, failure taxonomy, local packaging rehearsal and hardened-container rehearsal supply engineering-state evidence.
- `reports/repro/local_container_rehearsal_v1.json` records the exact local image/base IDs, runtime isolation, the permission defect and the successful retest; SHA-256 `{sha('reports/repro/local_container_rehearsal_v1.json')}`.
- Official RoboMME submission rules were checked against the official repository on 2026-08-24. System/portfolio eligibility remains unresolved; no message or PR was sent.

## Chart map

1. **Established local task and portfolio success rates** — question: what are the frozen descriptive rates? Horizontal/nominal bar, five rows, one quantitative field; single-root palette and direct tooltip denominators. It supports comparison only, not pooling.
2. **Hybrid Grounded V2 arm success rates** — question: did generic memory preserve control performance? Bar, three paired arms; single-root palette, exact rescues/harms in tooltip. It supports the negative result.

The 53.458% projection is deliberately not charted as an observed success-rate bar. It appears only in text/table with `PROJECTION_ONLY` status.
"""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
(OUT / "DATA_VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
(OUT / "SOURCE_NOTES.md").write_text(notes)
print(
    json.dumps(
        {
            "status": validation["status"],
            "artifact": str(OUT / "artifact.json"),
            "datasets": {name: len(rows) for name, rows in artifact["snapshot"]["datasets"].items()},
        },
        ensure_ascii=False,
        indent=2,
    )
)
