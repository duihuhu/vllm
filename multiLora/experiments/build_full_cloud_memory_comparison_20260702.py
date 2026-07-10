#!/usr/bin/env python3
"""Summarize full-cloud hot/cache-limited baselines against high-KV proxy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

OUT_JSON = EXP / "full_cloud_memory_comparison_20260702.json"
OUT_MD = EXP / "full_cloud_memory_comparison_20260702.md"

RUNS = [
    {
        "rate": 32,
        "profile": "all-cloud hot-cache low-KV",
        "kind": "hot_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_hot_lowkv_a10_r32_t128_reprewarm_"
            "20260702.json"
        ),
    },
    {
        "rate": 32,
        "profile": "all-cloud cache-limited low-KV",
        "kind": "cache_limited_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_cache_limited_lowkv_a10_r32_t128_"
            "20260702.json"
        ),
    },
    {
        "rate": 32,
        "profile": "high-KV base proxy",
        "kind": "highkv_proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r32_t128_20260702.json",
    },
    {
        "rate": 64,
        "profile": "all-cloud hot-cache low-KV",
        "kind": "hot_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_hot_lowkv_a10_r64_t128_reprewarm_"
            "20260702.json"
        ),
    },
    {
        "rate": 64,
        "profile": "all-cloud cache-limited low-KV",
        "kind": "cache_limited_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_cache_limited_lowkv_a10_r64_t128_"
            "20260702.json"
        ),
    },
    {
        "rate": 64,
        "profile": "high-KV base proxy",
        "kind": "highkv_proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r64_t128_20260702.json",
    },
    {
        "rate": 96,
        "profile": "all-cloud hot-cache low-KV",
        "kind": "hot_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_hot_lowkv_a10_r96_t128_reprewarm_"
            "20260702.json"
        ),
    },
    {
        "rate": 96,
        "profile": "all-cloud cache-limited low-KV",
        "kind": "cache_limited_lowkv",
        "path": EXP / (
            "openai_8018_full_cloud_cache_limited_lowkv_a10_r96_t128_"
            "20260702.json"
        ),
    },
    {
        "rate": 96,
        "profile": "high-KV base proxy",
        "kind": "highkv_proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r96_t128_20260702.json",
    },
]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def summarize(spec: dict[str, Any]) -> dict[str, Any]:
    data = load(spec["path"])
    summary = data["summary"]
    cloud_resident_loras = int(summary["cloud_resident_loras"])
    cache_hit_rate = float(summary["cache_hit_rate"])
    if spec["kind"] == "highkv_proxy":
        cloud_resident_loras = 0
        cache_hit_rate = 0.0
    return {
        "rate": int(spec["rate"]),
        "profile": str(spec["profile"]),
        "kind": str(spec["kind"]),
        "source": rel(spec["path"]),
        "requests": int(summary["requests"]),
        "completed": int(summary["completed"]),
        "throughput_req_s": float(summary["throughput_req_s"]),
        "slo": float(summary["slo_attainment"]),
        "slo_goodput_req_s": (
            float(summary["throughput_req_s"])
            * float(summary["slo_attainment"])
        ),
        "p95_ttft_ms": float(summary["p95_ttft_ms"]),
        "p95_tpot_ms": float(summary["p95_tpot_ms"]),
        "p95_e2e_ms": float(summary["p95_e2e_ms"]),
        "cloud_adapter_memory_gib": float(
            summary["estimated_cloud_adapter_memory_gib"]),
        "cloud_total_memory_gib": float(
            summary["estimated_cloud_total_memory_gib"]),
        "cloud_resident_loras": cloud_resident_loras,
        "adapter_load_events": int(summary["adapter_load_events"]),
        "cache_hit_rate": cache_hit_rate,
        "p95_adapter_load_path_ms": float(
            summary["p95_adapter_load_path_ms"]),
        "mean_generated_token_count": float(
            summary["mean_generated_token_count"]),
    }


def delta(
    *,
    rate: int,
    lhs: dict[str, Any],
    rhs: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    return {
        "rate": rate,
        "comparison": label,
        "throughput_delta_req_s": (
            lhs["throughput_req_s"] - rhs["throughput_req_s"]),
        "throughput_delta_pct": (
            lhs["throughput_req_s"] / rhs["throughput_req_s"] - 1.0) * 100.0,
        "slo_goodput_delta_req_s": (
            lhs["slo_goodput_req_s"] - rhs["slo_goodput_req_s"]),
        "slo_goodput_delta_pct": (
            lhs["slo_goodput_req_s"] / rhs["slo_goodput_req_s"] - 1.0)
        * 100.0,
        "p95_ttft_delta_ms": lhs["p95_ttft_ms"] - rhs["p95_ttft_ms"],
        "p95_tpot_delta_ms": lhs["p95_tpot_ms"] - rhs["p95_tpot_ms"],
        "p95_e2e_delta_ms": lhs["p95_e2e_ms"] - rhs["p95_e2e_ms"],
        "cloud_memory_delta_gib": (
            lhs["cloud_total_memory_gib"] - rhs["cloud_total_memory_gib"]),
        "cloud_adapter_memory_delta_gib": (
            lhs["cloud_adapter_memory_gib"]
            - rhs["cloud_adapter_memory_gib"]
        ),
    }


def main() -> None:
    rows = [summarize(spec) for spec in RUNS]
    by_rate_kind = {(row["rate"], row["kind"]): row for row in rows}
    deltas = []
    for rate in [32, 64, 96]:
        high = by_rate_kind[(rate, "highkv_proxy")]
        hot = by_rate_kind[(rate, "hot_lowkv")]
        cache = by_rate_kind[(rate, "cache_limited_lowkv")]
        deltas.append(delta(
            rate=rate,
            lhs=high,
            rhs=hot,
            label="high-KV proxy vs all-cloud hot-cache low-KV",
        ))
        deltas.append(delta(
            rate=rate,
            lhs=high,
            rhs=cache,
            label="high-KV proxy vs all-cloud cache-limited low-KV",
        ))

    result = {
        "date": "2026-07-02",
        "experiment": "full_cloud_memory_comparison",
        "scope": (
            "Same workload and Qwen3-0.6B base. all-cloud hot/cache-limited "
            "run on 8018 low-KV cloud server; high-KV base proxy runs on 8017 "
            "with cloud LoRA memory removed and KV/admission increased."
        ),
        "rows": rows,
        "deltas": deltas,
        "boundary": (
            "high-KV base proxy proves cloud-side memory/KV/admission benefit, "
            "not the full Jetson provider path. Full ours provider still needs "
            "provider timeout/readiness repair before end-to-end rerun."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Full Cloud Baselines vs High-KV Proxy（2026-07-02）",
        "",
        "## Goal",
        "",
        (
            "补齐完整云端性能对比：同一 Qwen3-0.6B workload 下，对比 "
            "all-cloud hot-cache、all-cloud cache-limited，以及把云侧 LoRA "
            "显存转成 KV/admission 后的 high-KV proxy。"
        ),
        "",
        "## Compared Modes",
        "",
        "| mode | server | cloud LoRA policy | cloud LoRA memory | KV/admission policy | meaning |",
        "|---|---|---|---:|---|---|",
        (
            "| all-cloud hot-cache low-KV | 8018 | 10 logical LoRA 全部常驻 | "
            "5.00 GiB | `max_model_len=512`, `gpu_memory_utilization=0.35` | "
            "完整云端、理想 hot-cache，但 adapter 占云侧显存 |"
        ),
        (
            "| all-cloud cache-limited low-KV | 8018 | cloud slots=2, LRU load/evict | "
            "1.00 GiB | 同 8018 low-KV | 完整云端、cache 受限 baseline |"
        ),
        (
            "| high-KV base proxy | 8017 | 云侧不常驻 LoRA | 0.00 GiB | "
            "`max_model_len=2048`, `gpu_memory_utilization=0.70`, "
            "`max_num_seqs=256`, `max_num_batched_tokens=8192` | "
            "ours 的 cloud-side memory benefit proxy |"
        ),
        "",
        "## Results",
        "",
        "| rate | mode | completed | cloud mem | adapter mem | resident LoRA | load events | hit rate | p95 load | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rate']} | {row['profile']} | "
            f"{row['completed']}/{row['requests']} | "
            f"{f2(row['cloud_total_memory_gib'])} GiB | "
            f"{f2(row['cloud_adapter_memory_gib'])} GiB | "
            f"{row['cloud_resident_loras']} | "
            f"{row['adapter_load_events']} | "
            f"{f2(row['cache_hit_rate'])} | "
            f"{f2(row['p95_adapter_load_path_ms'])} ms | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo'])} | "
            f"{f2(row['slo_goodput_req_s'])} req/s |"
        )

    lines.extend([
        "",
        "## Deltas",
        "",
        "| rate | comparison | throughput delta | throughput delta | SLO-goodput delta | SLO-goodput delta | p95 TTFT delta | p95 TPOT delta | p95 e2e delta | cloud mem delta | adapter mem delta |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in deltas:
        lines.append(
            f"| {row['rate']} | {row['comparison']} | "
            f"{f2(row['throughput_delta_req_s'])} req/s | "
            f"{f2(row['throughput_delta_pct'])}% | "
            f"{f2(row['slo_goodput_delta_req_s'])} req/s | "
            f"{f2(row['slo_goodput_delta_pct'])}% | "
            f"{f2(row['p95_ttft_delta_ms'])} ms | "
            f"{f2(row['p95_tpot_delta_ms'])} ms | "
            f"{f2(row['p95_e2e_delta_ms'])} ms | "
            f"{f2(row['cloud_memory_delta_gib'])} GiB | "
            f"{f2(row['cloud_adapter_memory_delta_gib'])} GiB |"
        )

    lines.extend([
        "",
        "## Readout",
        "",
        (
            "1. 对 all-cloud hot-cache：high-KV proxy 在 r32/r96 上 raw throughput "
            "更高，在 r64 上基本接近；r96 下 SLO-goodput 从 38.74 req/s 提升到 "
            "58.87 req/s。说明 hot-cache 全常驻 LoRA 在高压长输出下会占用云侧"
            "显存/调度余量，释放后重配 KV/admission 能把收益转成 SLO-goodput。"
        ),
        (
            "2. 对 all-cloud cache-limited：cache-limited 的 adapter load events 很多 "
            "（r96 为 131 次，hit rate 0.32），但由于只常驻 2 个 LoRA，它的云侧"
            " adapter 显存压力小于 hot-cache。在这组 10-adapter workload 中，"
            "cache-limited 的 r64/r96 throughput 和 p95 e2e 反而优于 high-KV "
            "proxy，说明 cache-limited cloud 仍是强 baseline。"
        ),
        (
            "3. 因此当前结论不是“ours 全面优于所有 cloud baseline”。更准确的结论是："
            "当 cloud hot-cache 因多 LoRA 常驻挤占 KV/admission 时，edge-owned "
            "adapter 释放云侧显存并重配 high-KV，可以显著提升高压 SLO-goodput；"
            "而 cache-limited cloud 仍是强 baseline，需要继续用完整 provider path "
            "和更大 LoRA catalog/多租户工作集复跑。"
        ),
        "",
        "更完整的比较框架见：",
        "",
        "- `cloud_cache_tradeoff_analysis_20260702.md`",
        "- `cloud_cache_tradeoff_analysis_20260702.json`",
        "",
        (
            "核心是同时看四个轴：cloud adapter memory、cold load tail、"
            "decode/TPOT、以及 LoRA working-set scaling。hot-cache 用更多云侧"
            "显存换无 cold miss；cache-limited 用 cold miss 换更低云侧 adapter "
            "显存；ours 的目标是在云侧 adapter memory 接近 0 的同时，通过 edge "
            "prewarm/cache/fallback/overlap 控制 cold/residual path，并把显存"
            "转给 KV/admission。"
        ),
        "",
        (
            "特别地，ours 相比 cache-limited 在当前 slots=2 口径下只额外释放 "
            "1.00 GiB 云侧 adapter memory，约等于 9,362 个 Qwen3-0.6B BF16 KV "
            "tokens。它只有在 cache-limited 已经被 KV/admission 卡住，且 vLLM "
            "重启/profile 后把这 1 GiB 分给 KV cache 与 admission 时，才会直接转成"
            "更高吞吐；如果瓶颈是 decode/TPOT，则不会自动胜出。"
        ),
        "",
        "## Fairness Notes",
        "",
        (
            "- all-cloud hot-cache 和 cache-limited 都是完整云端 LoRA serving；"
            "cache-limited 在每轮前清理残留 LoRA，启动时只 warm slots=2。"
        ),
        (
            "- high-KV proxy 不跑 Jetson provider，所以它只回答“云侧省下来的显存能否"
            "转成 KV/admission 吞吐”，不回答完整 edge-owned adapter 的端到端性能。"
        ),
        (
            "- 下一步完整 ours 需要先修 8017 provider timeout/prewarm gate，然后用相同 "
            "r32/r64/r96 和 cache-limited/hot-cache baselines 同场复跑。"
        ),
        "",
        "## Artifacts",
        "",
    ])
    for row in rows:
        lines.append(f"- `{row['source']}`")
    lines.append(f"- `{rel(OUT_JSON)}`")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    r96_hot = by_rate_kind[(96, "hot_lowkv")]
    r96_cache = by_rate_kind[(96, "cache_limited_lowkv")]
    r96_high = by_rate_kind[(96, "highkv_proxy")]
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "r96_hot_slo_goodput": r96_hot["slo_goodput_req_s"],
        "r96_cache_slo_goodput": r96_cache["slo_goodput_req_s"],
        "r96_highkv_slo_goodput": r96_high["slo_goodput_req_s"],
        "r96_cache_load_events": r96_cache["adapter_load_events"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
