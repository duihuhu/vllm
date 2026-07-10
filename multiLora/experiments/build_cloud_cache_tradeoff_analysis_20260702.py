#!/usr/bin/env python3
"""Build a tradeoff analysis for hot-cache, cache-limited, and ours."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

INPUT = EXP / "full_cloud_memory_comparison_20260702.json"
OUT_JSON = EXP / "cloud_cache_tradeoff_analysis_20260702.json"
OUT_MD = EXP / "cloud_cache_tradeoff_analysis_20260702.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def main() -> None:
    data = load(INPUT)
    rows = data["rows"]
    by_kind_rate = {
        (row["kind"], int(row["rate"])): row
        for row in rows
    }

    rates = [32, 64, 96]
    tradeoff_rows: list[dict[str, Any]] = []
    for rate in rates:
        hot = by_kind_rate[("hot_lowkv", rate)]
        cache = by_kind_rate[("cache_limited_lowkv", rate)]
        ours = by_kind_rate[("highkv_proxy", rate)]
        tradeoff_rows.append({
            "rate": rate,
            "hot_minus_cache_adapter_memory_gib": (
                hot["cloud_adapter_memory_gib"]
                - cache["cloud_adapter_memory_gib"]
            ),
            "hot_minus_ours_adapter_memory_gib": (
                hot["cloud_adapter_memory_gib"]
                - ours["cloud_adapter_memory_gib"]
            ),
            "cache_cold_p95_load_ms": cache["p95_adapter_load_path_ms"],
            "cache_load_events": cache["adapter_load_events"],
            "cache_hit_rate": cache["cache_hit_rate"],
            "hot_slo_goodput_req_s": hot["slo_goodput_req_s"],
            "cache_slo_goodput_req_s": cache["slo_goodput_req_s"],
            "ours_slo_goodput_req_s": ours["slo_goodput_req_s"],
            "winner_by_slo_goodput": max(
                [
                    ("hot-cache", hot["slo_goodput_req_s"]),
                    ("cache-limited", cache["slo_goodput_req_s"]),
                    ("ours/high-KV proxy", ours["slo_goodput_req_s"]),
                ],
                key=lambda item: item[1],
            )[0],
            "hot_p95_tpot_ms": hot["p95_tpot_ms"],
            "cache_p95_tpot_ms": cache["p95_tpot_ms"],
            "ours_p95_tpot_ms": ours["p95_tpot_ms"],
        })

    result = {
        "date": "2026-07-02",
        "experiment": "cloud_cache_tradeoff_analysis",
        "source": rel(INPUT),
        "conceptual_model": {
            "hot_cache": (
                "Cloud keeps more/all adapters resident. This removes cold "
                "adapter load latency but consumes more cloud GPU memory, "
                "leaving less headroom for KV cache, admission, and batching."
            ),
            "cache_limited": (
                "Cloud keeps fewer adapters resident. This saves adapter "
                "memory and can improve KV/admission headroom, but requests "
                "that miss the adapter cache pay load/evict latency."
            ),
            "ours": (
                "Edge owns/prewarms adapters; cloud keeps base model and "
                "KV/admission headroom. It tries to avoid both cloud adapter "
                "memory growth and cloud adapter cold load, but must pay or "
                "hide edge-provider residual cost."
            ),
        },
        "tradeoff_rows": tradeoff_rows,
        "comparison_rule": [
            (
                "If adapter cold-load tail dominates the request, ours should "
                "beat cache-limited by avoiding cloud misses."
            ),
            (
                "If cloud adapter memory pressure dominates, ours/high-KV "
                "should beat hot-cache by converting adapter memory into "
                "KV/admission headroom."
            ),
            (
                "If decode/TPOT dominates and cache-limited keeps enough KV "
                "headroom, cache-limited can beat a high-KV proxy despite "
                "having cold misses."
            ),
            (
                "The fair headline metric should be SLO-goodput under fixed "
                "hardware and fixed workload, with separate columns for "
                "adapter memory, KV tokens, cold load events, TTFT, TPOT, and "
                "e2e."
            ),
        ],
        "ours_vs_cache_limited_memory_conversion": {
            "freed_cloud_adapter_memory_gib": 1.0,
            "kv_bytes_per_token_qwen3_0p6b_bf16": 114688,
            "extra_kv_tokens": 9362.285714285714,
            "extra_128_token_sequences": 73,
            "extra_512_token_sequences": 18,
            "interpretation": (
                "The 1 GiB saved against cache-limited can increase "
                "KV/admission capacity only after vLLM is reprofiled or "
                "configured to use it. It improves throughput only when the "
                "cache-limited baseline is KV/admission-limited, not when the "
                "bottleneck is decode compute or when cache-limited already "
                "has enough KV headroom."
            ),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Cloud Cache Tradeoff Analysis（2026-07-02）",
        "",
        "## Core Correction",
        "",
        (
            "这里需要把概念说清楚：hot-cache 不是减少云侧显存使用，"
            "而是为了避免 adapter cold load，把更多 LoRA 常驻在云侧，因此"
            "增加 cloud adapter memory，占用本来可以给 KV cache、admission、"
            "batching 的显存。cache-limited 则相反：常驻更少 LoRA，cloud "
            "adapter memory 更低，但会出现 adapter miss/load/evict 的 cold tail。"
        ),
        "",
        "## Three-Way Tradeoff",
        "",
        "| mode | cloud adapter memory | cold path | benefit | cost | when it wins |",
        "|---|---|---|---|---|---|",
        (
            "| all-cloud hot-cache | high, grows with resident LoRA count | none/low | "
            "避免 adapter cold miss，TTFT 更稳 | 挤占 KV/admission/batch 显存，"
            "large catalog 下需要更多 GPU | cold load 很贵且 LoRA working set 能放下 |"
        ),
        (
            "| all-cloud cache-limited | low, bounded by cache slots | high on miss | "
            "保留更多 KV/admission headroom | miss 时有 load/evict tail，TTFT/SLO "
            "可能掉 | output 较长、cold load 被摊薄，或 hot-cache 显存压力更严重 |"
        ),
        (
            "| ours edge-owned | cloud side near zero; edge holds adapters | edge "
            "provider/residual path | 云侧显存留给 base + KV/admission，同时 adapter "
            "隐私留在 edge | provider residual/cache 必须足够快或可 overlap | "
            "large LoRA catalog、多租户、cloud adapter memory 或 cloud cold miss 成为瓶颈 |"
        ),
        "",
        "## Current Measured Decomposition",
        "",
        "| rate | hot-cache extra adapter memory vs cache-limited | hot-cache extra adapter memory vs ours | cache p95 cold load | cache load events | cache hit rate | hot SLO-goodput | cache SLO-goodput | ours/high-KV SLO-goodput | SLO-goodput winner | hot/cache/ours p95 TPOT |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in tradeoff_rows:
        lines.append(
            f"| {row['rate']} | "
            f"{f2(row['hot_minus_cache_adapter_memory_gib'])} GiB | "
            f"{f2(row['hot_minus_ours_adapter_memory_gib'])} GiB | "
            f"{f2(row['cache_cold_p95_load_ms'])} ms | "
            f"{row['cache_load_events']} | "
            f"{f2(row['cache_hit_rate'])} | "
            f"{f2(row['hot_slo_goodput_req_s'])} req/s | "
            f"{f2(row['cache_slo_goodput_req_s'])} req/s | "
            f"{f2(row['ours_slo_goodput_req_s'])} req/s | "
            f"{row['winner_by_slo_goodput']} | "
            f"{f2(row['hot_p95_tpot_ms'])}/"
            f"{f2(row['cache_p95_tpot_ms'])}/"
            f"{f2(row['ours_p95_tpot_ms'])} ms |"
        )

    lines.extend([
        "",
        "## How to Compare Fairly",
        "",
        (
            "不要只问某个模式是否“更快”。这三个模式解决的是不同瓶颈，"
            "应该按四个轴拆开比较："
        ),
        "",
        "1. **memory axis**：cloud adapter memory 占多少？剩多少 KV tokens / max admitted seqs / batch headroom？",
        "2. **cold axis**：adapter miss/load/evict 发生多少次？p95 load path 多大？它主要打到 TTFT 还是 e2e？",
        "3. **decode axis**：当 output 变长后，TPOT 是否主导？如果 TPOT 主导，cold load 可能被摊薄，cache-limited 会变强。",
        "4. **scale axis**：LoRA working set 从 10 增到 50/100 时，hot-cache 的 adapter memory 线性增长；cache-limited 的 cold miss 增多；ours 的云侧 adapter memory 仍接近 0，但 provider/cache 压力增大。",
        "",
        "因此对比表应该固定硬件和 workload，然后同时报告：",
        "",
        "- cloud adapter memory / cloud total memory / KV tokens；",
        "- cache slots、resident LoRA、load events、hit rate、p95 load path；",
        "- TTFT、TPOT、e2e、throughput、SLO-goodput；",
        "- adapter privacy exposure 和单位硬件成本。",
        "",
        "## Interpreting Current Results",
        "",
        (
            "当前 r96/t128 中，cache-limited 有 131 次 load events，p95 cold load "
            "171.04 ms，但它只常驻 2 个 LoRA，cloud adapter memory 为 1.00 GiB，"
            "TPOT 也只有 6.49 ms。因此它的 SLO-goodput 达到 65.66 req/s，"
            "高于 high-KV proxy 的 58.87 req/s。"
        ),
        "",
        (
            "这不否定之前 ours 超过 cache-limited 的结果。之前的 r64/t32 属于短输出、"
            "cold miss tail 占比更大的场景，cache-limited 的 SLO-goodput 为 "
            "42.28 req/s，ours 为 58.33 req/s。换到 t128 后，decode/TPOT 和 "
            "KV/admission 的影响变大，cache-limited 的低 adapter-memory 优势显现。"
        ),
        "",
        "## Ours vs Cache-Limited: How the Extra 1 GiB Becomes Throughput",
        "",
        (
            "相对 cache-limited，ours 不是省 5 GiB，而是省 cloud cache slots 对应的 "
            "adapter memory。当前 slots=2、adapter_mb=512 的口径下，cache-limited "
            "云侧 adapter memory 为 1.00 GiB，ours 为 0.00 GiB，所以差额是 1.00 GiB。"
        ),
        "",
        (
            "对 Qwen3-0.6B BF16 KV，KV cache 每 token 约 114,688 bytes。"
            "因此 1.00 GiB 约等于 9,362 个额外 KV tokens："
        ),
        "",
        "| sequence length | extra sequences from 1 GiB |",
        "|---:|---:|",
        "| 128 | 73 |",
        "| 256 | 36 |",
        "| 512 | 18 |",
        "| 1024 | 9 |",
        "",
        (
            "这部分容量转成吞吐需要三个条件同时成立："
        ),
        "",
        "1. vLLM 启动/profile 时真的把这 1 GiB 分给 KV cache，例如提高 `gpu_memory_utilization` 或设置 `kv_cache_memory_bytes`。",
        "2. scheduler admission 允许使用更多 KV，例如提高 `max_num_seqs` / `max_num_batched_tokens`。",
        "3. 当前 workload 的瓶颈确实是 KV/admission，而不是 decode compute、TPOT kernel、网络或 provider residual。",
        "",
        (
            "当前 r64/r96、t128 中，cache-limited 的 p95 TPOT 只有 5.97/6.49 ms，"
            "而 high-KV proxy 是 9.43/12.68 ms。这说明这轮 high-KV proxy 的主要短板"
            "不是少了 1 GiB KV，而是 decode/TPOT 路径更慢；所以 ours 相比 "
            "cache-limited 省下的 1 GiB 没有直接转成更高吞吐。"
        ),
        "",
        (
            "要让这 1 GiB 体现出来，需要设计 cache-limited 已经被 KV/admission 卡住的实验："
            "更长 prompt、更高并发、更多同时 active sequences，或者固定 TPOT 路径后只改变 "
            "KV/admission budget。那时 ours 比 cache-limited 多出来的 9,362 KV tokens "
            "才会表现为更高 admitted sequences、更低 queueing、更高 SLO-goodput。"
        ),
        "",
        "## Correct Claim",
        "",
        (
            "当前应写成：ours/edge-owned adapter 的目标不是只打败某一个固定 "
            "cache-limited 配置，而是在 hot-cache 的 memory pressure 和 "
            "cache-limited 的 cold tail 之间取得 Pareto 改善。它应该在云侧 "
            "adapter memory 接近 0 的同时，通过 edge prewarm/cache/fallback/overlap "
            "把 cold path 控制住，并把释放的显存转成 KV/admission/SLO-goodput。"
        ),
        "",
        (
            "实验上，最终要证明的是：随着 LoRA working set 增大，hot-cache 被 "
            "adapter memory 挤压，cache-limited 的 miss/load tail 增加，而 ours "
            "可以在 cloud memory、cold tail、SLO-goodput 和 privacy 上形成更好的 "
            "综合 tradeoff。"
        ),
        "",
        "## Artifacts",
        "",
        f"- `{rel(INPUT)}`",
        f"- `{rel(OUT_JSON)}`",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "source": rel(INPUT),
        "rates": rates,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
