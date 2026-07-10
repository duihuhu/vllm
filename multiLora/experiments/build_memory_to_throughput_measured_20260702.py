#!/usr/bin/env python3
"""Build measured memory-to-throughput summary for the 8017/8018 sweep."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

OUT_JSON = EXP / "memory_to_throughput_measured_20260702.json"
OUT_MD = EXP / "memory_to_throughput_measured_20260702.md"

RUNS = [
    {
        "rate": 32,
        "mode": "hot-cache cloud, low-KV",
        "path": EXP / "openai_8018_memory_hot_lowkv_a10_r32_t128_20260702.json",
        "port": 8018,
        "max_model_len": 512,
        "gpu_memory_utilization": 0.35,
        "cloud_adapter_memory_gib": 5.0,
        "kv_profile": "low_kv",
    },
    {
        "rate": 32,
        "mode": "base high-KV proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r32_t128_20260702.json",
        "port": 8017,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "cloud_adapter_memory_gib": 0.0,
        "kv_profile": "high_kv",
    },
    {
        "rate": 64,
        "mode": "hot-cache cloud, low-KV",
        "path": EXP / "openai_8018_memory_hot_lowkv_a10_r64_t128_20260702.json",
        "port": 8018,
        "max_model_len": 512,
        "gpu_memory_utilization": 0.35,
        "cloud_adapter_memory_gib": 5.0,
        "kv_profile": "low_kv",
    },
    {
        "rate": 64,
        "mode": "base high-KV proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r64_t128_20260702.json",
        "port": 8017,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "cloud_adapter_memory_gib": 0.0,
        "kv_profile": "high_kv",
    },
    {
        "rate": 96,
        "mode": "hot-cache cloud, low-KV",
        "path": EXP / "openai_8018_memory_hot_lowkv_a10_r96_t128_20260702.json",
        "port": 8018,
        "max_model_len": 512,
        "gpu_memory_utilization": 0.35,
        "cloud_adapter_memory_gib": 5.0,
        "kv_profile": "low_kv",
    },
    {
        "rate": 96,
        "mode": "base high-KV proxy",
        "path": EXP / "openai_8017_memory_base_highkv_a10_r96_t128_20260702.json",
        "port": 8017,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "cloud_adapter_memory_gib": 0.0,
        "kv_profile": "high_kv",
    },
]

KV_LOGS = {
    "low_kv": EXP / "openai_8018_memory_hot_lowkv_server_20260702.log",
    "high_kv": EXP / "openai_8017_memory_ours_highkv_server_20260702.log",
}

OURS_PROVIDER_BOUNDARY = (
    EXP / "openai_8017_memory_ours_highkv_a10_r32_t128_20260702.json"
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def parse_kv_profile(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    memory_match = re.search(r"Available KV cache memory: ([0-9.]+) GiB", text)
    tokens_match = re.search(r"GPU KV cache size: ([0-9,]+) tokens", text)
    concurrency_match = re.search(
        r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x",
        text,
    )
    if not memory_match or not tokens_match or not concurrency_match:
        raise ValueError(f"Cannot parse KV profile from {path}")
    return {
        "source": rel(path),
        "available_kv_cache_memory_gib": float(memory_match.group(1)),
        "gpu_kv_cache_tokens": int(tokens_match.group(1).replace(",", "")),
        "concurrency_request_tokens": int(
            concurrency_match.group(1).replace(",", "")),
        "maximum_concurrency_x": float(concurrency_match.group(2)),
    }


def summarize_run(spec: dict[str, Any]) -> dict[str, Any]:
    data = load(spec["path"])
    summary = data["summary"]
    return {
        "rate": spec["rate"],
        "mode": spec["mode"],
        "source": rel(spec["path"]),
        "port": spec["port"],
        "max_model_len": spec["max_model_len"],
        "gpu_memory_utilization": spec["gpu_memory_utilization"],
        "kv_profile": spec["kv_profile"],
        "requests": int(summary["requests"]),
        "completed": int(summary["completed"]),
        "cloud_adapter_memory_gib": float(
            summary["estimated_cloud_adapter_memory_gib"]),
        "cloud_total_memory_gib": float(
            summary["estimated_cloud_total_memory_gib"]),
        "throughput_req_s": float(summary["throughput_req_s"]),
        "slo_attainment": float(summary["slo_attainment"]),
        "slo_goodput_req_s": (
            float(summary["throughput_req_s"])
            * float(summary["slo_attainment"])
        ),
        "p95_ttft_ms": float(summary["p95_ttft_ms"]),
        "p95_tpot_ms": float(summary["p95_tpot_ms"]),
        "p95_e2e_ms": float(summary["p95_e2e_ms"]),
        "mean_generated_token_count": float(
            summary["mean_generated_token_count"]),
        "p95_generated_token_count": float(
            summary["p95_generated_token_count"]),
    }


def pair_delta(
    rate: int,
    hot: dict[str, Any],
    high: dict[str, Any],
) -> dict[str, Any]:
    return {
        "rate": rate,
        "throughput_delta_req_s": (
            high["throughput_req_s"] - hot["throughput_req_s"]),
        "throughput_improvement_pct": (
            high["throughput_req_s"] / hot["throughput_req_s"] - 1.0) * 100.0,
        "slo_goodput_delta_req_s": (
            high["slo_goodput_req_s"] - hot["slo_goodput_req_s"]),
        "slo_goodput_improvement_pct": (
            high["slo_goodput_req_s"] / hot["slo_goodput_req_s"] - 1.0)
        * 100.0,
        "p95_ttft_delta_ms": high["p95_ttft_ms"] - hot["p95_ttft_ms"],
        "p95_tpot_delta_ms": high["p95_tpot_ms"] - hot["p95_tpot_ms"],
        "p95_e2e_delta_ms": high["p95_e2e_ms"] - hot["p95_e2e_ms"],
        "cloud_adapter_memory_delta_gib": (
            high["cloud_adapter_memory_gib"]
            - hot["cloud_adapter_memory_gib"]
        ),
    }


def main() -> None:
    kv_profiles = {
        name: parse_kv_profile(path)
        for name, path in KV_LOGS.items()
    }
    runs = [summarize_run(spec) for spec in RUNS]
    by_rate_mode = {(row["rate"], row["mode"]): row for row in runs}
    deltas = []
    for rate in [32, 64, 96]:
        deltas.append(pair_delta(
            rate,
            by_rate_mode[(rate, "hot-cache cloud, low-KV")],
            by_rate_mode[(rate, "base high-KV proxy")],
        ))

    boundary_data = load(OURS_PROVIDER_BOUNDARY)
    provider_boundary = {
        "source": rel(OURS_PROVIDER_BOUNDARY),
        "measured_skipped": bool(boundary_data["measured_skipped"]),
        "prewarm_gate_passed": bool(boundary_data["prewarm_gate"]["passed"]),
        "prewarm_reasons": boundary_data["prewarm_gate"]["reasons"],
        "fallback_events": int(
            boundary_data["prewarm_provider_trace_summary"]["fallback_events"]),
        "fallback_error_types": (
            boundary_data["prewarm_provider_trace_summary"]
            ["fallback_error_types"]
        ),
        "prewarm_p95_ttft_ms": float(
            boundary_data["prewarm_summary"]["p95_ttft_ms"]),
        "prewarm_p95_e2e_ms": float(
            boundary_data["prewarm_summary"]["p95_e2e_ms"]),
    }

    result = {
        "date": "2026-07-02",
        "experiment": "memory_to_throughput_measured",
        "question": (
            "Can cloud adapter memory savings become measured throughput/"
            "SLO-goodput when vLLM is restarted with more KV/admission budget?"
        ),
        "kv_profiles": kv_profiles,
        "runs": runs,
        "deltas": deltas,
        "provider_boundary": provider_boundary,
        "interpretation": [
            (
                "Moving cloud-resident LoRAs out of the cloud does not change "
                "throughput by itself. The measured gain appears only after the "
                "cloud server is restarted/reprofiled with more KV cache and "
                "larger admission limits."
            ),
            (
                "The 8017 high-KV run is a cloud-side proxy for the memory "
                "benefit of edge-owned adapters: cloud adapter memory is 0 GiB "
                "and the freed memory is assigned to KV/admission. It is not a "
                "full end-to-end Jetson-provider result."
            ),
            (
                "The true ours provider path on 8017 did not pass prewarm "
                "because the provider timed out. That is a separate provider "
                "readiness issue, not a negative result for cloud KV capacity."
            ),
        ],
    }

    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    low = kv_profiles["low_kv"]
    high = kv_profiles["high_kv"]
    kv_token_ratio = (
        high["gpu_kv_cache_tokens"] / low["gpu_kv_cache_tokens"])

    lines = [
        "# Memory to Throughput Measured Sweep（2026-07-02）",
        "",
        "## Goal",
        "",
        (
            "验证一个更精确的结论：ours 把 LoRA 从云侧移走以后，释放的云侧显存"
            "不会自动提高吞吐；只有在重启/reprofile vLLM，把显存显式分给 KV cache、"
            "`max_num_seqs` 和 `max_num_batched_tokens` 后，才可能转成吞吐和 "
            "SLO-goodput 收益。"
        ),
        "",
        "## Setup",
        "",
        "| profile | port | max model len | gpu memory util | max num seqs | max batched tokens | cloud LoRA memory | KV cache | KV tokens | max concurrency log |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            "| hot-cache cloud, low-KV | 8018 | 512 | 0.35 | default | default | "
            f"5.00 GiB | {f2(low['available_kv_cache_memory_gib'])} GiB | "
            f"{low['gpu_kv_cache_tokens']:,} | "
            f"{f2(low['maximum_concurrency_x'])}x @ "
            f"{low['concurrency_request_tokens']} tokens |"
        ),
        (
            "| base high-KV proxy | 8017 | 2048 | 0.70 | 256 | 8192 | "
            f"0.00 GiB | {f2(high['available_kv_cache_memory_gib'])} GiB | "
            f"{high['gpu_kv_cache_tokens']:,} | "
            f"{f2(high['maximum_concurrency_x'])}x @ "
            f"{high['concurrency_request_tokens']} tokens |"
        ),
        "",
        (
            f"直接 profile 结果显示，high-KV proxy 的 GPU KV tokens 是 low-KV "
            f"hot-cache 配置的 {f2(kv_token_ratio)}x。这里的 8017 不是完整 "
            "Jetson-provider ours，而是 cloud-side memory benefit proxy："
            "云侧不再常驻 LoRA，把显存预算交给 KV/admission。"
        ),
        "",
        "## Measured Results",
        "",
        "| rate | profile | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | SLO | SLO-goodput | mean gen tokens |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in runs:
        lines.append(
            f"| {row['rate']} | {row['mode']} | "
            f"{row['completed']}/{row['requests']} | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['slo_goodput_req_s'])} req/s | "
            f"{f2(row['mean_generated_token_count'])} |"
        )

    lines.extend([
        "",
        "## Delta: high-KV proxy vs hot-cache low-KV",
        "",
        "| rate | throughput delta | throughput gain | SLO-goodput delta | SLO-goodput gain | p95 TTFT delta | p95 TPOT delta | p95 e2e delta | cloud adapter memory delta |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in deltas:
        lines.append(
            f"| {row['rate']} | "
            f"{f2(row['throughput_delta_req_s'])} req/s | "
            f"{f2(row['throughput_improvement_pct'])}% | "
            f"{f2(row['slo_goodput_delta_req_s'])} req/s | "
            f"{f2(row['slo_goodput_improvement_pct'])}% | "
            f"{f2(row['p95_ttft_delta_ms'])} ms | "
            f"{f2(row['p95_tpot_delta_ms'])} ms | "
            f"{f2(row['p95_e2e_delta_ms'])} ms | "
            f"{f2(row['cloud_adapter_memory_delta_gib'])} GiB |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        (
            "1. r32 下 high-KV proxy 已经有明显收益：throughput 从 24.63 到 "
            "28.60 req/s，p95 e2e 从 1201.82 到 643.33 ms。"
        ),
        (
            "2. r64 下 raw throughput 只小幅增加：43.26 到 44.73 req/s，说明这个点"
            "已经部分进入 decode/调度瓶颈；但 p95 TPOT 和 p95 e2e 仍明显更低。"
        ),
        (
            "3. r96 下差异最清楚：hot-cache low-KV 的 SLO 掉到 0.526，"
            "SLO-goodput 只有 26.30 req/s；high-KV proxy 保持 SLO=1.0，"
            "throughput 58.87 req/s，SLO-goodput 58.87 req/s。"
        ),
        (
            "4. 因此，“释放 LoRA 云侧显存 -> 更高吞吐”的正确路径不是运行时卸载，"
            "而是重启/reprofile 后把显存转成 KV cache 和 admission headroom。"
        ),
        "",
        "## Fair Comparison Design",
        "",
        (
            "要比较 LoRA 数量不断增多时的收益，建议同时报告两类 baseline："
        ),
        "",
        "- **hot-cache cloud, fixed hardware**：云侧必须常驻全部 active LoRA；随着 LoRA 数增加，adapter memory 挤占 KV cache，能 hot-cache 的数量受到单卡显存限制。",
        "- **hot-cache cloud, scaled hardware**：如果 cloud 也要保持同等 KV/admission 和全部 LoRA hot-cache，就需要更多/更大 GPU；这用于成本对比。",
        "- **ours edge-owned**：云侧只放 base + KV/admission，adapter 在 Jetson/edge 预热和持有；LoRA 数增加主要增加端侧 adapter footprint 和 provider/cache 管理，而不是云侧 LoRA 常驻显存。",
        "",
        (
            "指标上不要只看 raw throughput。更公平的表应同时给出：cloud GPU memory、"
            "cloud adapter memory、KV tokens、max admitted seqs、throughput、SLO-goodput、"
            "p95 TTFT、p95 TPOT、p95 e2e、adapter exposure 和硬件成本/每 req 成本。"
        ),
        "",
        "## Boundary",
        "",
        (
            "完整 8017 ours edge-owned provider 路径在这轮没有通过 prewarm gate："
            f"fallback_events={provider_boundary['fallback_events']}，"
            f"error_types={provider_boundary['fallback_error_types']}，"
            f"reasons={provider_boundary['prewarm_reasons']}。"
        ),
        (
            "所以本文件证明的是 cloud-side memory/KV/admission 收益，而不是完整 "
            "Jetson provider path 的端到端收益。完整 ours 仍需要继续修 provider "
            "readiness/fallback 后再复跑。"
        ),
        "",
        "## Artifacts",
        "",
    ])
    for row in runs:
        lines.append(f"- `{row['source']}`")
    lines.extend([
        f"- `{low['source']}`",
        f"- `{high['source']}`",
        f"- `{provider_boundary['source']}`",
        f"- `{rel(OUT_JSON)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "kv_token_ratio": kv_token_ratio,
        "r96_throughput_gain_pct": deltas[-1]["throughput_improvement_pct"],
        "r96_slo_goodput_gain_pct": deltas[-1][
            "slo_goodput_improvement_pct"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
