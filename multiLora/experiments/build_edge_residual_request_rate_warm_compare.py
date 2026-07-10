#!/usr/bin/env python3
"""Compare cold and warm real edge residual request-rate bridge runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
COLD = (
    EXP /
    "vllm_edge_residual_request_rate_qwen3_0p6b_meow_smoke_r2_b2_20260629.json"
)
WARM = (
    EXP /
    "vllm_edge_residual_request_rate_qwen3_0p6b_meow_warm_r4_b2_20260629.json"
)
OUT_JSON = EXP / "vllm_edge_residual_request_rate_warm_compare_20260629.json"
OUT_MD = EXP / "vllm_edge_residual_request_rate_warm_compare_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def summarize(path: Path, label: str) -> dict[str, Any]:
    data = load(path)
    rows = data["request_rows"]
    elapsed = [float(row["e2e_ms"]) for row in rows]
    provider = data["provider_trace_summary"]
    summary = data["summary"]
    return {
        "label": label,
        "source": str(path.relative_to(ROOT)),
        "status": data["status"],
        "requests": data["requests"],
        "warmup_batches": data.get("warmup_batches", 0),
        "batch_size": data["batch_size"],
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "mean_ttft_ms": summary["mean_ttft_ms"],
        "p95_tpot_ms": summary["p95_tpot_ms"],
        "throughput_req_s": summary["throughput_req_s"],
        "slo_attainment": summary["slo_attainment"],
        "request_elapsed_ms": elapsed,
        "provider_calls": provider["provider_calls"],
        "provider_compute_ms": provider["server_compute_ms"],
        "mean_provider_compute_ms": provider["mean_provider_compute_ms"],
        "p95_provider_compute_ms": provider["p95_provider_compute_ms"],
        "validation_errors": data["validation_errors"],
        "boundary": data["boundary"],
    }


def main() -> None:
    cold = summarize(COLD, "cold bridge")
    warm = summarize(WARM, "warm bridge")
    result = {
        "date": "2026-06-29",
        "experiment": "vllm_edge_residual_request_rate_warm_compare",
        "rows": [cold, warm],
        "takeaway": (
            "Warmup removes the first LoRA/Triton JIT spike from the measured "
            "rows, but the real residual bridge still has multi-second p95 TTFT. "
            "Provider compute falls below 1 ms per call, so the missing piece is "
            "serving-level grouped batching/fused resident execution rather than "
            "more Jetson GEMM optimization."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Edge Residual Request-Rate Warm Compare",
        "",
        "## Results",
        "",
        "| run | requests | warmup batches | p95 TTFT | p95 TPOT | throughput | SLO | provider compute | mean provider call |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['label']} | {row['requests']} | "
            f"{row['warmup_batches']} | {f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{row['slo_attainment']:.3f} | "
            f"{f2(row['provider_compute_ms'])} ms | "
            f"{f2(row['mean_provider_compute_ms'])} ms |"
        )
    lines.extend([
        "",
        "## Reading",
        "",
        "- warmup 后正式请求仍然是 2.30-3.65 s 级别，不是单纯首次 LoRA/Triton JIT 导致。",
        "- warm run 的 provider compute 总和为 19.21 ms，mean provider call 只有 0.53 ms。",
        "- 因此真实 request-rate path 的瓶颈仍在 vLLM eager/in-process generate、RPC/同步、未 grouped 的 provider 调用和缺少 serving-level batching。",
        "- 这个结果强化了下一步方向：不要继续只优化 Jetson GEMM；要做 grouped/fused resident worker 或 serving-level scheduler batching。",
        "",
        "## Boundary",
        "",
        "这里的 TTFT 是 in-process `LLM.generate` micro-batch 近似指标，不是 OpenAI streaming server 的真实 TTFT；它用于 bridge production proof 缺口，而不是最终性能 claim。",
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "warm_p95_ttft_ms": warm["p95_ttft_ms"],
        "warm_provider_compute_ms": warm["provider_compute_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
