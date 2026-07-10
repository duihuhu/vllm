#!/usr/bin/env python3
"""Estimate how cloud memory savings can become serving throughput headroom."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

OUT_JSON = EXP / "memory_to_throughput_sensitivity_20260702.json"
OUT_MD = EXP / "memory_to_throughput_sensitivity_20260702.md"

HOT = EXP / "openai_8016_bounded_v6_pressure_a10_all_cloud_hot_r64_t32_20260702.json"
OURS = EXP / "openai_8016_bounded_v6_pressure_a10_ours_edge_owned_r64_t32_20260702.json"
CACHE_LIMITED = EXP / (
    "openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_"
    "r64_t32_20260702.json"
)

QWEN3_0P6B_CONFIG = {
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "torch_dtype": "bfloat16",
    "dtype_bytes": 2,
}

SERVER_CONFIG = {
    "port": 8016,
    "gpu_memory_utilization": 0.35,
    "max_model_len": 512,
    "max_loras": 16,
    "max_lora_rank": 64,
    "explicit_max_num_seqs": None,
    "explicit_max_num_batched_tokens": None,
    "source": (
        "5090 ps output, 2026-07-02: vllm OpenAI api_server "
        "--max-model-len 512 --gpu-memory-utilization 0.35 "
        "--enable-lora --max-loras 16 --max-lora-rank 64"
    ),
}

SEQUENCE_LENGTH_SCENARIOS = [64, 128, 256, 512, 1024, 2048]
SCALING_ADAPTER_COUNTS = [10, 50, 100, 200, 500]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def kv_bytes_per_token(config: dict[str, Any]) -> int:
    return (
        int(config["num_hidden_layers"])
        * 2
        * int(config["num_key_value_heads"])
        * int(config["head_dim"])
        * int(config["dtype_bytes"])
    )


def gib_to_bytes(value: float) -> float:
    return value * 1024**3


def summarize_run(path: Path) -> dict[str, Any]:
    data = load(path)
    summary = data["summary"]
    return {
        "source": rel(path),
        "cloud_total_memory_gib": float(
            summary["estimated_cloud_total_memory_gib"]),
        "cloud_adapter_memory_gib": float(
            summary["estimated_cloud_adapter_memory_gib"]),
        "edge_adapter_memory_gib": float(
            summary["estimated_edge_adapter_memory_gib"]),
        "throughput_req_s": float(summary["throughput_req_s"]),
        "slo_attainment": float(summary["slo_attainment"]),
        "slo_goodput_req_s": (
            float(summary["throughput_req_s"])
            * float(summary["slo_attainment"])
        ),
        "p95_ttft_ms": float(summary["p95_ttft_ms"]),
        "p95_tpot_ms": float(summary["p95_tpot_ms"]),
        "p95_e2e_ms": float(summary["p95_e2e_ms"]),
    }


def main() -> None:
    hot = summarize_run(HOT)
    ours = summarize_run(OURS)
    cache_limited = summarize_run(CACHE_LIMITED)
    freed_vs_hot_gib = (
        hot["cloud_total_memory_gib"] - ours["cloud_total_memory_gib"])
    freed_vs_cache_limited_gib = (
        cache_limited["cloud_total_memory_gib"]
        - ours["cloud_total_memory_gib"]
    )
    bytes_per_token = kv_bytes_per_token(QWEN3_0P6B_CONFIG)
    adapter_memory_gib = hot["cloud_adapter_memory_gib"] / 10.0
    tokens_from_hot_saving = gib_to_bytes(freed_vs_hot_gib) / bytes_per_token
    tokens_from_cache_saving = (
        gib_to_bytes(freed_vs_cache_limited_gib) / bytes_per_token)
    extra_sequence_capacity = []
    for seq_len in SEQUENCE_LENGTH_SCENARIOS:
        extra_sequence_capacity.append({
            "sequence_length_tokens": seq_len,
            "extra_sequences_vs_hot": int(tokens_from_hot_saving // seq_len),
            "extra_sequences_vs_cache_limited": int(
                tokens_from_cache_saving // seq_len),
        })
    adapter_scaling_rows = []
    for adapter_count in SCALING_ADAPTER_COUNTS:
        freed_gib = adapter_count * adapter_memory_gib
        extra_tokens = gib_to_bytes(freed_gib) / bytes_per_token
        adapter_scaling_rows.append({
            "resident_lora_count": adapter_count,
            "hot_cache_cloud_adapter_memory_gib": freed_gib,
            "ours_cloud_adapter_memory_gib": 0.0,
            "cloud_memory_saved_gib": freed_gib,
            "extra_kv_tokens": extra_tokens,
            "extra_sequences_512_tokens": int(extra_tokens // 512),
            "extra_sequences_1024_tokens": int(extra_tokens // 1024),
        })

    result = {
        "date": "2026-07-02",
        "experiment": "memory_to_throughput_sensitivity",
        "boundary": (
            "Analytical capacity model over measured r64/t32 serving results. "
            "It converts cloud adapter memory savings into possible KV-cache "
            "token capacity for Qwen3-0.6B. It does not prove throughput gains "
            "unless the server is reprofiled/restarted so the freed memory is "
            "actually allocated to KV cache and the workload is KV/admission "
            "limited rather than compute limited."
        ),
        "model_config": QWEN3_0P6B_CONFIG,
        "server_config": SERVER_CONFIG,
        "sources": {
            "all_cloud_hot": hot,
            "all_cloud_cache_limited": cache_limited,
            "ours_edge_owned": ours,
        },
        "derived": {
            "kv_bytes_per_token": bytes_per_token,
            "kv_kib_per_token": bytes_per_token / 1024.0,
            "freed_cloud_memory_vs_hot_gib": freed_vs_hot_gib,
            "freed_cloud_memory_vs_cache_limited_gib": (
                freed_vs_cache_limited_gib),
            "extra_kv_tokens_vs_hot": tokens_from_hot_saving,
            "extra_kv_tokens_vs_cache_limited": tokens_from_cache_saving,
            "extra_sequence_capacity": extra_sequence_capacity,
            "adapter_memory_gib_per_resident_lora_estimate": (
                adapter_memory_gib),
            "adapter_scaling_rows": adapter_scaling_rows,
            "current_raw_throughput_delta_vs_hot_req_s": (
                ours["throughput_req_s"] - hot["throughput_req_s"]),
            "current_slo_goodput_delta_vs_hot_req_s": (
                ours["slo_goodput_req_s"] - hot["slo_goodput_req_s"]),
        },
        "how_to_turn_memory_into_throughput": [
            {
                "mechanism": "Increase KV cache budget",
                "required_action": (
                    "Restart/reprofile vLLM with higher "
                    "--gpu-memory-utilization or explicit "
                    "--kv-cache-memory-bytes after moving adapters off cloud."),
                "works_when": (
                    "Workload is KV/admission limited: longer prompts, longer "
                    "outputs, larger concurrent sequences, or queueing caused "
                    "by insufficient KV blocks."),
            },
            {
                "mechanism": "Raise scheduler admission limits",
                "required_action": (
                    "Increase --max-num-seqs and/or --max-num-batched-tokens "
                    "so the extra KV blocks can be admitted into larger batches."),
                "works_when": (
                    "GPU still has decode compute headroom and current batch "
                    "size is capped by memory/admission rather than kernels."),
            },
            {
                "mechanism": "Support more adapter owners per cloud GPU",
                "required_action": (
                    "Keep adapters edge-owned and let cloud memory hold more "
                    "KV state instead of hot-caching every tenant's LoRA."),
                "works_when": (
                    "Many users have distinct adapters; hot-cache cloud would "
                    "spend memory on resident LoRA weights."),
            },
            {
                "mechanism": "Use SLO-aware admission/goodput",
                "required_action": (
                    "Admit requests up to the point where p95 TTFT/e2e SLO "
                    "holds; report SLO-goodput, not just raw throughput."),
                "works_when": (
                    "Higher concurrency increases raw throughput but can also "
                    "hurt tail latency."),
            },
        ],
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Memory to Throughput Sensitivity（2026-07-02）",
        "",
        "## Question",
        "",
        (
            "相比 all-cloud hot-cache，ours 把云侧 adapter 常驻显存释放出来。"
            "这部分显存怎样才能转化成吞吐收益？"
        ),
        "",
        "## Measured Memory Gap",
        "",
        "| mode | cloud total memory | cloud adapter memory | throughput | SLO-goodput | p95 e2e |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| all-cloud hot-cache | {f2(hot['cloud_total_memory_gib'])} GiB | "
            f"{f2(hot['cloud_adapter_memory_gib'])} GiB | "
            f"{f2(hot['throughput_req_s'])} req/s | "
            f"{f2(hot['slo_goodput_req_s'])} req/s | "
            f"{f2(hot['p95_e2e_ms'])} ms |"
        ),
        (
            f"| all-cloud cache-limited | "
            f"{f2(cache_limited['cloud_total_memory_gib'])} GiB | "
            f"{f2(cache_limited['cloud_adapter_memory_gib'])} GiB | "
            f"{f2(cache_limited['throughput_req_s'])} req/s | "
            f"{f2(cache_limited['slo_goodput_req_s'])} req/s | "
            f"{f2(cache_limited['p95_e2e_ms'])} ms |"
        ),
        (
            f"| ours edge-owned | {f2(ours['cloud_total_memory_gib'])} GiB | "
            f"{f2(ours['cloud_adapter_memory_gib'])} GiB | "
            f"{f2(ours['throughput_req_s'])} req/s | "
            f"{f2(ours['slo_goodput_req_s'])} req/s | "
            f"{f2(ours['p95_e2e_ms'])} ms |"
        ),
        "",
        (
            f"在 r64/t32 结果中，ours 相比 hot-cache cloud 释放 "
            f"{f2(freed_vs_hot_gib)} GiB 云侧显存；相比 cache-limited cloud "
            f"释放 {f2(freed_vs_cache_limited_gib)} GiB。"
        ),
        (
            f"当前 benchmark 的估算口径是每个 resident LoRA 约 "
            f"{f2(adapter_memory_gib)} GiB，因此 hot-cache cloud 的 adapter "
            "显存会随 resident LoRA 数量近似线性增长。"
        ),
        "",
        "## KV Capacity Conversion",
        "",
        (
            "Qwen3-0.6B config: 28 layers, 8 KV heads, head_dim=128, BF16 KV。"
            "KV cache 每 token 约为："
        ),
        "",
        "```text",
        "layers * 2(K,V) * num_kv_heads * head_dim * dtype_bytes",
        (
            f"= 28 * 2 * 8 * 128 * 2 = {bytes_per_token} bytes "
            f"= {f2(bytes_per_token / 1024.0)} KiB/token"
        ),
        "```",
        "",
        "| freed memory source | extra KV tokens |",
        "|---|---:|",
        (
            f"| vs hot-cache cloud | "
            f"{tokens_from_hot_saving:,.0f} tokens |"
        ),
        (
            f"| vs cache-limited cloud | "
            f"{tokens_from_cache_saving:,.0f} tokens |"
        ),
        "",
        "| sequence length | extra seqs vs hot-cache | extra seqs vs cache-limited |",
        "|---:|---:|---:|",
    ]
    for row in extra_sequence_capacity:
        lines.append(
            f"| {row['sequence_length_tokens']} | "
            f"{row['extra_sequences_vs_hot']} | "
            f"{row['extra_sequences_vs_cache_limited']} |"
        )
    lines.extend([
        "",
        "## Scaling with LoRA Count",
        "",
        (
            "是的，LoRA 数量越多，这部分显存收益通常越大。原因是："
            "真正的 all-cloud hot-cache 需要在云侧常驻每个 active/resident LoRA，"
            "而 ours 把 adapter ownership 放到 edge，云侧这部分 adapter memory "
            "基本不随 LoRA catalog 增大。"
        ),
        "",
        "| resident LoRAs | hot-cache cloud adapter memory | cloud memory saved by ours | extra KV tokens | extra 512-token seqs | extra 1024-token seqs |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in adapter_scaling_rows:
        lines.append(
            f"| {row['resident_lora_count']} | "
            f"{f2(row['hot_cache_cloud_adapter_memory_gib'])} GiB | "
            f"{f2(row['cloud_memory_saved_gib'])} GiB | "
            f"{row['extra_kv_tokens']:,.0f} | "
            f"{row['extra_sequences_512_tokens']} | "
            f"{row['extra_sequences_1024_tokens']} |"
        )
    lines.extend([
        "",
        (
            "注意：这张 scaling table 使用当前 benchmark 的 `adapter_mb=512` 估算。"
            "真实 LoRA footprint 取决于 rank、target modules、dtype、vLLM LoRA "
            "slot/metadata 开销，以及是否真的需要全部 hot-cache。如果真实 LoRA "
            "更大或更多 active tenants 同时在线，斜率会更陡；如果 LoRA 更小或 "
            "cloud 只缓存少量 hot adapters，斜率会降低。"
        ),
        "",
        (
            "所以这个收益不是固定的 5 GiB，而是和 cloud 侧要 hot-cache 的 LoRA "
            "数量相关。10 个 LoRA 是 5 GiB 级别；100 个 LoRA 就是 50 GiB 级别，"
            "已经超过单张 32 GiB 5090 能承受的 hot-cache 范围。这正是 ours 在 "
            "large-catalog / many-tenant 场景中的扩展性论点。"
        ),
        "",
        "## How It Becomes Throughput",
        "",
        "释放显存本身不会自动变成 throughput。它必须通过以下路径进入 serving scheduler：",
        "",
        "1. **分配给 KV cache**：重启/reprofile vLLM，提高 `--gpu-memory-utilization`，或显式设置 `--kv-cache-memory-bytes`，让 freed memory 变成更多 KV blocks。",
        "2. **提高 admission 上限**：增大 `--max-num-seqs` / `--max-num-batched-tokens`，否则 KV blocks 多了也不会进入更大的 batch。",
        "3. **构造 KV/admission-limited workload**：长 prompt、长 output、多并发、多租户请求，才能让额外 KV 容量变成更高 throughput。",
        "4. **用 SLO-goodput 计量**：更大 batch 可能提高 raw throughput，但也可能拉高 TTFT/e2e；因此应比较满足 SLO 的 throughput。",
        "",
        "## Important Boundary",
        "",
        (
            "当前 8016 server 启动参数是 "
            "`--max-model-len 512 --gpu-memory-utilization 0.35`，且没有显式 "
            "`--max-num-seqs` / `--max-num-batched-tokens`。因此 hot-cache 到 ours 的 "
            "5 GiB 云侧显存节省，在当前已经启动的 server 中不会自动增加 KV cache；"
            "必须重启并重新 profile 才可能转化成吞吐收益。"
        ),
        "",
        (
            "如果 workload 已经是 decode compute limited，而不是 KV/admission limited，"
            "额外显存也不会显著提高 throughput；它只会增加可承载的上下文长度、并发请求数"
            "或 adapter owners。"
        ),
        "",
        "## Measured Follow-up",
        "",
        "已经补充了 measured sweep：",
        "",
        "- `memory_to_throughput_measured_20260702.md`",
        "- `memory_to_throughput_measured_20260702.json`",
        "",
        (
            "结果显示：将 cloud LoRA memory 从 5.00 GiB 降到 0.00 GiB，并"
            "重启/reprofile 到 high-KV 配置后，GPU KV tokens 从 68,848 增至 "
            "171,488，约 2.49x。r96/t128 压力下，hot-cache low-KV 的 "
            "SLO-goodput 为 26.29 req/s，而 high-KV proxy 为 58.87 req/s，"
            "提升 123.97%。这说明显存收益确实可以转成 KV/admission-limited "
            "workload 下的 SLO-goodput，但前提是启动时显式把显存交给 KV cache "
            "和 scheduler。"
        ),
        "",
        (
            "注意：这组 measured sweep 的 high-KV proxy 是 cloud-side memory "
            "benefit proxy；完整 Jetson provider path 在 8017 上仍因 provider "
            "timeout 没有通过 prewarm gate，需要单独修复后再做端到端复跑。"
        ),
        "",
        "## Boundary",
        "",
        result["boundary"],
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "freed_cloud_memory_vs_hot_gib": freed_vs_hot_gib,
        "extra_kv_tokens_vs_hot": tokens_from_hot_saving,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
