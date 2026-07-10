"""Build a concise summary for repeated edge residual generate benchmark."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
SOURCE = EXP / "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_20260629.json"
TRACE = EXP / (
    "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_20260629"
    ".provider_trace.jsonl"
)
OUT_JSON = EXP / "vllm_edge_residual_repeated_generate_summary_20260629.json"
OUT_MD = EXP / "vllm_edge_residual_repeated_generate_summary_20260629.md"


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    trace_rows = [
        json.loads(line)
        for line in TRACE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steady_rounds = data["round_rows"][1:]
    steady_generate = [float(row["elapsed_ms"]) for row in steady_rounds]
    steady_compute = [
        float(row["trace"]["server_compute_ms"]) for row in steady_rounds
    ]
    summary = {
        "date": "2026-06-29",
        "experiment": "vllm_edge_residual_repeated_generate",
        "source": str(SOURCE.relative_to(ROOT)),
        "trace_source": str(TRACE.relative_to(ROOT)),
        "status": data["status"],
        "rounds": data["rounds"],
        "request_interval_s": data["request_interval_s"],
        "prompts_per_round": data["prompts_per_round"],
        "max_tokens": data["max_tokens"],
        "engine_init_s": data["engine_init_s"],
        "mean_generate_ms": data["summary"]["mean_generate_ms"],
        "p95_generate_ms": data["summary"]["p95_generate_ms"],
        "total_provider_trace_rows": len(trace_rows),
        "expected_provider_calls_per_round": data["summary"][
            "expected_provider_calls_per_round"],
        "total_server_compute_ms": data["summary"]["total_server_compute_ms"],
        "steady_rounds_excluding_first": {
            "rounds": len(steady_rounds),
            "mean_generate_ms": (
                sum(steady_generate) / len(steady_generate)
                if steady_generate else 0.0
            ),
            "max_generate_ms": max(steady_generate) if steady_generate else 0.0,
            "mean_server_compute_ms": (
                sum(steady_compute) / len(steady_compute)
                if steady_compute else 0.0
            ),
            "max_server_compute_ms": max(steady_compute) if steady_compute else 0.0,
        },
        "round_rows": [
            {
                "round_id": row["round_id"],
                "elapsed_ms": row["elapsed_ms"],
                "provider_calls": row["trace"]["provider_calls"],
                "server_compute_ms": row["trace"]["server_compute_ms"],
                "activation_bytes": row["trace"]["activation_bytes"],
                "delta_bytes": row["trace"]["delta_bytes"],
            }
            for row in data["round_rows"]
        ],
        "claim_boundary": (
            "This benchmark initializes one LLM engine and repeatedly calls "
            "generate with real Jetson residual workers. It proves repeated "
            "in-process requests can reuse the same worker connections and "
            "produce complete provider traces. It is not yet an OpenAI serving "
            "request-rate benchmark and should not be reported as TTFT/TPOT."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Repeated Generate Edge Residual Summary",
        "",
        "这个实验只初始化一次 vLLM engine，然后连续 6 轮调用 `generate`，"
        "每轮 3 个 prompts、4 个 decode tokens，并通过同一组 Jetson "
        "real-weight CUDA workers 执行 layer0 四个 LoRA runtime modules。",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| status | {summary['status']} |",
        f"| rounds | {summary['rounds']} |",
        f"| request interval | {summary['request_interval_s']} s |",
        f"| provider trace rows | {summary['total_provider_trace_rows']} |",
        f"| expected calls per round | "
        f"{summary['expected_provider_calls_per_round']} |",
        f"| mean generate | {summary['mean_generate_ms']:.2f} ms |",
        f"| p95 generate | {summary['p95_generate_ms']:.2f} ms |",
        f"| total server compute | {summary['total_server_compute_ms']:.2f} ms |",
        f"| steady mean generate, excluding first | "
        f"{summary['steady_rounds_excluding_first']['mean_generate_ms']:.2f} ms |",
        f"| steady mean server compute, excluding first | "
        f"{summary['steady_rounds_excluding_first']['mean_server_compute_ms']:.2f} ms |",
        "",
        "## Per Round",
        "",
        "| round | generate | provider calls | server compute | activation bytes | delta bytes |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["round_rows"]:
        lines.append(
            f"| {row['round_id']} | {row['elapsed_ms']:.2f} ms | "
            f"{row['provider_calls']} | {row['server_compute_ms']:.2f} ms | "
            f"{row['activation_bytes']} | {row['delta_bytes']} |"
        )
    lines.extend([
        "",
        "## Claim Boundary",
        "",
        summary["claim_boundary"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "status": summary["status"],
        "provider_trace_rows": summary["total_provider_trace_rows"],
        "steady_mean_generate_ms": summary[
            "steady_rounds_excluding_first"]["mean_generate_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
