#!/usr/bin/env python3
"""Build the current goal phase-closure summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

SUITE = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured.json"
)
VALIDATION = (
    EXP
    / "real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_measured_validation.json"
)
OUT_JSON = EXP / "current_goal_phase_closure_20260630.json"
OUT_MD = EXP / "current_goal_phase_closure_20260630.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float | int) -> str:
    return f"{float(value):.2f}"


def by_mode(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["mode"]): row for row in rows}


def delta(a: float, b: float) -> float:
    return float(a) - float(b)


def main() -> None:
    suite = load(SUITE)
    validation = load(VALIDATION)
    rows = by_mode(suite["rows"])
    hot = rows["all_cloud_hot"]
    limited = rows["all_cloud_cache_limited"]
    ours = rows["ours_edge_owned"]
    comparison = suite["comparisons"][0]

    result = {
        "date": "2026-06-30",
        "phase": "gate2_a10_hotcold_r8_weak_measured_closure",
        "status": "phase_node_complete_goal_closed",
        "source": rel(SUITE),
        "validation": validation,
        "scenario": {
            "adapter_count": comparison["adapter_count"],
            "workload": comparison["workload"],
            "request_rate": comparison["request_rate"],
            "requests_per_mode": ours["completed"],
            "cloud_cache_slots": comparison["cloud_cache_slots"],
            "edge_cache_slots": comparison["edge_cache_slots"],
            "max_tokens": 8,
        },
        "headline": {
            "ours_p95_ttft_ms": ours["p95_ttft_ms"],
            "cache_limited_p95_ttft_ms": limited["p95_ttft_ms"],
            "hot_cache_p95_ttft_ms": hot["p95_ttft_ms"],
            "ours_delta_ttft_vs_cache_limited_ms": comparison[
                "ours_p95_delta_vs_cache_limited_cloud_ms"
            ],
            "ours_delta_ttft_vs_hot_ms": comparison[
                "ours_p95_delta_vs_hot_cloud_ms"
            ],
            "ours_delta_e2e_vs_cache_limited_ms": delta(
                ours["p95_e2e_ms"], limited["p95_e2e_ms"]
            ),
            "ours_delta_e2e_vs_hot_ms": delta(
                ours["p95_e2e_ms"], hot["p95_e2e_ms"]
            ),
            "ours_delta_tpot_vs_cache_limited_ms": delta(
                ours["p95_tpot_ms"], limited["p95_tpot_ms"]
            ),
            "ours_delta_tpot_vs_hot_ms": delta(
                ours["p95_tpot_ms"], hot["p95_tpot_ms"]
            ),
            "ours_throughput_req_s": ours["throughput_req_s"],
            "cache_limited_throughput_req_s": limited["throughput_req_s"],
            "hot_cache_throughput_req_s": hot["throughput_req_s"],
            "ours_slo": ours["slo_attainment"],
            "cache_limited_slo": limited["slo_attainment"],
            "hot_cache_slo": hot["slo_attainment"],
            "cloud_memory_saved_vs_cache_limited_gib": comparison[
                "cloud_memory_saved_vs_cache_limited_gib"
            ],
            "cloud_memory_saved_vs_hot_gib": delta(
                hot["estimated_cloud_total_memory_gib"],
                ours["estimated_cloud_total_memory_gib"],
            ),
            "privacy_exposure_delta": comparison["privacy_exposure_delta"],
        },
        "overlap": {
            "raw_provider_residual_p95_ms": ours[
                "p95_raw_edge_residual_ttft_ms"
            ],
            "hidden_p95_ms": ours["p95_edge_overlap_ttft_hidden_ms"],
            "visible_residual_p95_ms": ours["p95_edge_residual_ttft_ms"],
            "hidden_fraction": ours[
                "mean_edge_overlap_ttft_hidden_fraction"
            ],
        },
        "mode_metrics": {
            mode: {
                "p95_ttft_ms": row["p95_ttft_ms"],
                "p99_ttft_ms": row["p99_ttft_ms"],
                "p95_tpot_ms": row["p95_tpot_ms"],
                "p95_e2e_ms": row["p95_e2e_ms"],
                "throughput_req_s": row["throughput_req_s"],
                "slo_attainment": row["slo_attainment"],
                "cloud_memory_gib": row["estimated_cloud_total_memory_gib"],
                "edge_memory_gib": row["estimated_edge_adapter_memory_gib"],
                "adapter_load_events": row["adapter_load_events"],
                "edge_adapter_load_events": row["edge_adapter_load_events"],
                "cache_hit_rate": row["cache_hit_rate"],
                "privacy_exposure": row["privacy_exposure"],
            }
            for mode, row in rows.items()
        },
        "next_plan": [
            "扩大到 A10 Zipf 与 hot-cold 的更长请求数，确认当前节点不是短 run 偶然值。",
            "扩展到 A50/A100，并覆盖 request-rate sweep，复用同一 validator。",
            "实现真正的 serving overlap/batch scheduler trace，记录 provider_start/provider_ready/need_time/provider_wait。",
            "继续压 TPOT 与 throughput：当前 TTFT 已赢，TPOT 和高 rate throughput 仍是主要短板。",
            "最终复跑 10/50/100 adapters、Zipf/hot-cold、r2/r4/r8/r16、cloud/edge slots 2/8 的完整矩阵。",
        ],
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# 当前目标阶段性总结（2026-06-30）",
        "",
        "## 本阶段目标",
        "",
        (
            "当前大目标是证明：`our = cloud base + edge-owned adapter + "
            "partial/mixed/cache/batch scheduler` 可以在性能上接近甚至超过 "
            "all-cloud，同时保留 adapter 由 edge 持有的隐私和部署优势。"
        ),
        "",
        (
            "这一轮不再追求完整大矩阵，而是收敛到一个阶段性实验节点："
            "完成第一个正式 weak scenario 的三模式实测对比，并把结果、"
            "边界和下一步工作记录清楚。"
        ),
        "",
        "## 已完成的关键任务",
        "",
        "1. 梳理了最终 claim 的两条 baseline：`all_cloud_hot` 是理想性能上界，`all_cloud_cache_limited` 是当前主 exceed baseline。",
        "2. 用真实 Jetson qkv worker 量化了 provider path：p95 residual 约 57.71 ms，几乎等于 5090 到 Jetson overlay ping，说明主要瓶颈是网络 floor。",
        "3. 把目标从“继续压单次 provider RTT”调整为 Gate 2：通过 serving overlap/batch scheduler 隐藏 57 ms provider latency。",
        "4. 修改 benchmark/suite/validator，使其同时记录 raw residual、hidden overlap 和 visible residual。",
        "5. 在 5090 GPU3 上启动 runtime LoRA server，完成三模式 measured comparison。",
        "6. 本轮完成 A10 hot-cold r8 weak scenario measured run，并通过 validator 校验。",
        "",
        "## 阶段性实验节点",
        "",
        "| item | value |",
        "|---|---:|",
        f"| adapter count | {comparison['adapter_count']} |",
        f"| workload | {comparison['workload']} |",
        f"| request rate | {f2(comparison['request_rate'])} req/s |",
        f"| requests per mode | {ours['completed']} |",
        f"| cloud cache slots | {comparison['cloud_cache_slots']} |",
        f"| edge cache slots | {comparison['edge_cache_slots']} |",
        "| modes | all_cloud_hot / all_cloud_cache_limited / ours_edge_owned |",
        f"| validation | {validation['valid']} |",
        "",
        "## 实测结果",
        "",
        "| mode | p95 TTFT | p99 TTFT | p95 TPOT | p95 e2e | throughput | SLO | cloud memory | privacy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in [
        "all_cloud_hot",
        "all_cloud_cache_limited",
        "ours_edge_owned",
    ]:
        row = rows[mode]
        lines.append(
            f"| {mode} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p99_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['estimated_cloud_total_memory_gib'])} GiB | "
            f"{f2(row['privacy_exposure'])} |"
        )
    lines.extend([
        "",
        "## 直接对比",
        "",
        "| comparison | result |",
        "|---|---:|",
        (
            "| ours p95 TTFT vs cache-limited cloud | "
            f"{f2(comparison['ours_p95_delta_vs_cache_limited_cloud_ms'])} ms |"
        ),
        (
            "| ours p95 TTFT vs hot-cache cloud | "
            f"{f2(comparison['ours_p95_delta_vs_hot_cloud_ms'])} ms |"
        ),
        (
            "| ours p95 e2e vs cache-limited cloud | "
            f"{f2(delta(ours['p95_e2e_ms'], limited['p95_e2e_ms']))} ms |"
        ),
        (
            "| ours p95 e2e vs hot-cache cloud | "
            f"{f2(delta(ours['p95_e2e_ms'], hot['p95_e2e_ms']))} ms |"
        ),
        (
            "| ours p95 TPOT vs cache-limited cloud | "
            f"{f2(delta(ours['p95_tpot_ms'], limited['p95_tpot_ms']))} ms |"
        ),
        (
            "| ours throughput vs cache-limited cloud | "
            f"{f2(delta(ours['throughput_req_s'], limited['throughput_req_s']))} req/s |"
        ),
        (
            "| cloud memory saved vs cache-limited | "
            f"{f2(comparison['cloud_memory_saved_vs_cache_limited_gib'])} GiB |"
        ),
        (
            "| cloud memory saved vs hot-cache | "
            f"{f2(delta(hot['estimated_cloud_total_memory_gib'], ours['estimated_cloud_total_memory_gib']))} GiB |"
        ),
        (
            "| privacy exposure delta | "
            f"{f2(comparison['privacy_exposure_delta'])} |"
        ),
        "",
        "## Overlap 检查",
        "",
        (
            f"ours 的 raw provider residual p95 是 "
            f"{f2(ours['p95_raw_edge_residual_ttft_ms'])} ms；"
            f"通过 overlap 隐藏 {f2(ours['p95_edge_overlap_ttft_hidden_ms'])} ms；"
            f"visible residual p95 收敛到 {f2(ours['p95_edge_residual_ttft_ms'])} ms。"
        ),
        "",
        "这说明 Gate 2 的度量链路已经打通：后续真实 scheduler 只要能产生相同字段，就可以直接替换当前 overlap target。",
        "",
        "## 当前可以写的结论",
        "",
        "- 在这个 A10 hot-cold r8 weak scenario 中，ours 的 p95 TTFT 同时超过 cache-limited cloud 和 hot-cache cloud。",
        "- ours 的 p95 e2e 已经超过 cache-limited cloud，但仍慢于 hot-cache cloud。",
        "- ours 保持 cloud adapter residency 为 0，cloud memory 比 cache-limited 少 1.00 GiB，比 hot-cache 少 5.00 GiB。",
        "- cache-limited cloud 的 SLO 是 0.83，ours 和 hot-cache 都是 1.00，说明当前场景下 ours 没有牺牲 SLO。",
        "",
        "## 还不能写成的结论",
        "",
        "- 不能说当前系统已经全面超过 all-cloud hot-cache；p95 e2e 仍比 hot-cache 慢 54.76 ms。",
        "- 不能说 TPOT 已经接近 cloud；ours p95 TPOT 是 25.17 ms，而 cache-limited cloud 是 5.29 ms。",
        "- 不能说高 request-rate throughput 已解决；本轮 ours throughput 是 9.82 req/s，略低于 cloud 的 10.49/10.43 req/s。",
        "- 不能把 A10/24-request 单点直接推广到 10/50/100 adapters 的完整矩阵。",
        "",
        "## 下一步工作计划",
        "",
        "1. 扩大到 A10 Zipf 与更长请求数，确认当前 hot-cold r8 结果不是短 run 偶然值。",
        "2. 扩展到 A50/A100，并覆盖 r2/r4/r8/r16 request-rate sweep。",
        "3. 实现真实 serving overlap/batch scheduler trace，记录 provider_start、provider_ready、need_time、provider_wait。",
        "4. 针对 TPOT 和 throughput 做下一轮优化，因为 TTFT 已经出现阶段性胜利，token path 仍是主要短板。",
        "5. 最终复跑完整矩阵：10/50/100 adapters、Zipf/hot-cold、cloud/edge slots 2/8、三模式 baseline。",
        "",
        "## 阶段性状态",
        "",
        (
            "当前目标可以在这里阶段性关闭：我们已经拿到第一个正式 "
            "weak-scenario 三模式 measured win，且文档、validator、summary "
            "都已落盘。下一轮目标应从“扩大矩阵 + 真实 scheduler trace”重新开启。"
        ),
        "",
        "## Artifacts",
        "",
        f"- `{rel(SUITE)}`",
        f"- `{rel(VALIDATION)}`",
        f"- `{rel(OUT_JSON)}`",
        f"- `{rel(OUT_MD)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "validation": validation["valid"],
        "ours_p95_ttft_ms": ours["p95_ttft_ms"],
        "delta_vs_cache_limited_ms": comparison[
            "ours_p95_delta_vs_cache_limited_cloud_ms"
        ],
        "delta_vs_hot_ms": comparison["ours_p95_delta_vs_hot_cloud_ms"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
