#!/usr/bin/env python3
"""Summarize the real edge residual request-rate bridge smoke."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
RESULT = (
    EXP /
    "vllm_edge_residual_request_rate_qwen3_0p6b_meow_smoke_r2_b2_20260629.json"
)
TRACE = RESULT.with_suffix(".provider_trace.jsonl")
OUT_JSON = EXP / "vllm_edge_residual_request_rate_bridge_summary_20260629.json"
OUT_MD = EXP / "vllm_edge_residual_request_rate_bridge_summary_20260629.md"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip())


def f2(value: float) -> str:
    return f"{value:.2f}"


def main() -> None:
    result = load_json(RESULT)
    summary = result["summary"]
    provider = result["provider_trace_summary"]
    output = {
        "date": "2026-06-29",
        "experiment": "vllm_edge_residual_request_rate_bridge",
        "source": str(RESULT.relative_to(ROOT)),
        "trace_source": str(TRACE.relative_to(ROOT)),
        "status": result["status"],
        "requests": result["requests"],
        "request_rate": result["request_rate"],
        "batch_size": result["batch_size"],
        "max_tokens": result["max_tokens"],
        "summary": summary,
        "provider_trace_summary": provider,
        "provider_trace_rows": count_lines(TRACE),
        "validation_errors": result["validation_errors"],
        "environment_requirements": [
            "CUDA_VISIBLE_DEVICES=1 or another free 5090 GPU",
            "VLLM_USE_FLASHINFER_SAMPLER=0 for the current CUDA/SM12 stack",
            "Jetson workers listening on ports 9210-9213 with Qwen3 Meow layer0 real weights",
        ],
        "boundary": result["boundary"],
        "interpretation": [
            (
                "This is the first request-rate shaped run that uses the real "
                "vLLM forward path plus Jetson real-weight residual provider."
            ),
            (
                "The run passes provider validation: 12 provider calls, 3 per "
                "layer/module, with qkv/gate_up INT8, o_proj INT4, down_proj FP16."
            ),
            (
                "End-to-end latency is still far from the all-cloud target: "
                "p95 TTFT is about 3.0 s and SLO attainment is 0.0."
            ),
            (
                "Provider-side compute is only 12.31 ms total, so the current "
                "bottleneck is not Jetson GEMM. The next implementation target "
                "is serving-level batching/grouping and a fused resident worker."
            ),
        ],
    }
    OUT_JSON.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Edge Residual Request-Rate Bridge Summary",
        "",
        "## What Ran",
        "",
        "| item | value |",
        "|---|---:|",
        f"| status | {output['status']} |",
        f"| requests | {output['requests']} |",
        f"| request rate | {output['request_rate']} req/s |",
        f"| micro-batch size | {output['batch_size']} |",
        f"| max tokens | {output['max_tokens']} |",
        f"| provider trace rows | {output['provider_trace_rows']} |",
        "",
        "## Request Metrics",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| p95 TTFT | {f2(summary['p95_ttft_ms'])} ms |",
        f"| p99 TTFT | {f2(summary['p99_ttft_ms'])} ms |",
        f"| p95 TPOT | {f2(summary['p95_tpot_ms'])} ms |",
        f"| throughput | {f2(summary['throughput_req_s'])} req/s |",
        f"| SLO attainment | {summary['slo_attainment']:.3f} |",
        "",
        "## Provider Metrics",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| provider calls | {provider['provider_calls']} |",
        f"| server compute | {f2(provider['server_compute_ms'])} ms |",
        f"| mean provider compute | {f2(provider['mean_provider_compute_ms'])} ms |",
        f"| p95 provider compute | {f2(provider['p95_provider_compute_ms'])} ms |",
        f"| activation bytes | {provider['activation_bytes']} |",
        f"| delta bytes | {provider['delta_bytes']} |",
        "",
        "## Interpretation",
        "",
        "- 这是第一条带 request-rate 口径的真实 vLLM forward -> Jetson real-weight residual bridge。",
        "- provider validation 已通过：四个 layer0 runtime modules 都被调用，wire dtype 分别为 qkv/gate_up INT8、o_proj INT4、down_proj FP16。",
        "- 当前 p95 TTFT 约 3.0 s，SLO 为 0，不能支持最终性能 claim。",
        "- Jetson provider compute 总和只有 12.31 ms，说明瓶颈主要不在 Jetson GEMM，而在当前 in-process eager path、RPC/同步、缺少 serving-level grouped batching。",
        "",
        "## Boundary",
        "",
        output["boundary"],
        "",
        "## Repro Notes",
        "",
        "- 5090 需要选择空闲 GPU，例如 `CUDA_VISIBLE_DEVICES=1`。",
        "- 当前 RTX 5090/CUDA 组合需要 `VLLM_USE_FLASHINFER_SAMPLER=0`。",
        "- Jetson 需要 9210-9213 四个 real-weight worker 常驻。",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "status": output["status"],
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "provider_compute_ms": provider["server_compute_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
