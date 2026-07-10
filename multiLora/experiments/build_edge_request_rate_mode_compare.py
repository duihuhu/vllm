#!/usr/bin/env python3
"""Compare base/local/edge modes in the request-rate bridge harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
INPUTS = [
    (
        "base_only",
        EXP / "vllm_base_only_request_rate_qwen3_0p6b_warm_r4_b2_20260629.json",
    ),
    (
        "local_lora",
        EXP / "vllm_local_lora_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629.json",
    ),
    (
        "edge_residual",
        EXP / "vllm_edge_residual_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629.json",
    ),
]
OUT_JSON = EXP / "vllm_edge_request_rate_mode_compare_20260629.json"
OUT_MD = EXP / "vllm_edge_request_rate_mode_compare_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def summarize(label: str, path: Path) -> dict[str, Any]:
    data = load(path)
    summary = data["summary"]
    provider = data.get("provider_trace_summary", {})
    return {
        "mode": label,
        "source": str(path.relative_to(ROOT)),
        "status": data["status"],
        "requests": data["requests"],
        "batch_size": data["batch_size"],
        "warmup_batches": data.get("warmup_batches", 0),
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "p95_tpot_ms": summary["p95_tpot_ms"],
        "throughput_req_s": summary["throughput_req_s"],
        "slo_attainment": summary["slo_attainment"],
        "provider_calls": int(provider.get("provider_calls", 0)),
        "provider_compute_ms": float(provider.get("server_compute_ms", 0.0)),
        "mean_provider_compute_ms": float(
            provider.get("mean_provider_compute_ms", 0.0)),
        "validation_errors": data["validation_errors"],
    }


def main() -> None:
    rows = [summarize(label, path) for label, path in INPUTS]
    by_mode = {row["mode"]: row for row in rows}
    base = by_mode["base_only"]
    local = by_mode["local_lora"]
    edge = by_mode["edge_residual"]
    result = {
        "date": "2026-06-29",
        "experiment": "vllm_edge_request_rate_mode_compare",
        "rows": rows,
        "deltas": {
            "local_lora_vs_base_p95_ttft_ms": (
                local["p95_ttft_ms"] - base["p95_ttft_ms"]
            ),
            "edge_residual_vs_local_lora_p95_ttft_ms": (
                edge["p95_ttft_ms"] - local["p95_ttft_ms"]
            ),
            "edge_residual_vs_base_p95_ttft_ms": (
                edge["p95_ttft_ms"] - base["p95_ttft_ms"]
            ),
        },
        "takeaway": (
            "The same in-process request-rate harness is not inherently "
            "multi-second: base-only p95 TTFT is 162.52 ms and local LoRA p95 "
            "TTFT is 290.74 ms. Edge residual p95 TTFT is 3654.42 ms, so the "
            "dominant gap is the current edge provider/RPC synchronization path."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Request-Rate Mode Compare",
        "",
        "## Same-Harness Results",
        "",
        "| mode | p95 TTFT | p95 TPOT | throughput | SLO | provider calls | provider compute |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{row['slo_attainment']:.3f} | "
            f"{row['provider_calls']} | "
            f"{f2(row['provider_compute_ms'])} ms |"
        )
    lines.extend([
        "",
        "## Deltas",
        "",
        "| comparison | p95 TTFT delta |",
        "|---|---:|",
        (
            "| local LoRA - base | "
            f"{f2(result['deltas']['local_lora_vs_base_p95_ttft_ms'])} ms |"
        ),
        (
            "| edge residual - local LoRA | "
            f"{f2(result['deltas']['edge_residual_vs_local_lora_p95_ttft_ms'])} ms |"
        ),
        (
            "| edge residual - base | "
            f"{f2(result['deltas']['edge_residual_vs_base_p95_ttft_ms'])} ms |"
        ),
        "",
        "## Reading",
        "",
        "- 同一个 in-process request-rate harness 下，base/local LoRA 都是百毫秒级，不是 3 秒级。",
        "- edge residual 比 local LoRA 慢 3363.68 ms，说明当前瓶颈主要来自 edge provider/RPC 同步路径。",
        "- provider compute 总量只有 19.21 ms，因此继续优化 Jetson GEMM 不是主线；应做 grouped provider、serving-level batching 或 fused resident worker。",
        "- 这个对照仍不是 production OpenAI streaming benchmark，但它把真实 edge path 的性能缺口定位得更准。",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "edge_vs_local_p95_delta_ms": result["deltas"][
            "edge_residual_vs_local_lora_p95_ttft_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
