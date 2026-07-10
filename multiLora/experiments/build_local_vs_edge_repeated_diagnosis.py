"""Diagnose local vs edge repeated-generate latency."""

from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
LOCAL = EXP / "vllm_local_lora_repeated_generate_qwen3_0p6b_meow_r6_i0p2_20260629.json"
EDGE = EXP / "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_roundtrip_20260629.json"
TRACE = EXP / (
    "vllm_edge_residual_repeated_generate_qwen3_0p6b_meow_r6_i0p2_roundtrip_"
    "20260629.provider_trace.jsonl"
)
OUT_JSON = EXP / "vllm_local_vs_edge_repeated_diagnosis_20260629.json"
OUT_MD = EXP / "vllm_local_vs_edge_repeated_diagnosis_20260629.md"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def main() -> None:
    local = json.loads(LOCAL.read_text(encoding="utf-8"))
    edge = json.loads(EDGE.read_text(encoding="utf-8"))
    trace = [
        json.loads(line)
        for line in TRACE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rts = [float(row["provider_roundtrip_ms"]) for row in trace]
    per_round = []
    calls_per_round = edge["summary"]["expected_provider_calls_per_round"]
    for round_id, row in enumerate(edge["round_rows"]):
        chunk = trace[round_id * calls_per_round:(round_id + 1) * calls_per_round]
        roundtrips = [float(item["provider_roundtrip_ms"]) for item in chunk]
        per_round.append({
            "round_id": round_id,
            "local_generate_ms": local["round_rows"][round_id]["elapsed_ms"],
            "edge_generate_ms": row["elapsed_ms"],
            "edge_server_compute_ms": row["trace"]["server_compute_ms"],
            "edge_rpc_roundtrip_sum_ms": sum(roundtrips),
            "edge_rpc_roundtrip_mean_ms": statistics.mean(roundtrips),
            "edge_rpc_roundtrip_p95_ms": percentile(roundtrips, 95),
            "edge_rpc_roundtrip_max_ms": max(roundtrips),
            "edge_provider_calls": len(chunk),
        })

    result = {
        "date": "2026-06-29",
        "experiment": "vllm_local_vs_edge_repeated_diagnosis",
        "local_source": str(LOCAL.relative_to(ROOT)),
        "edge_source": str(EDGE.relative_to(ROOT)),
        "trace_source": str(TRACE.relative_to(ROOT)),
        "local_summary": local["summary"],
        "edge_summary": edge["summary"],
        "provider_roundtrip_summary": {
            "calls": len(rts),
            "total_ms": sum(rts),
            "mean_ms": statistics.mean(rts),
            "p95_ms": percentile(rts, 95),
            "p99_ms": percentile(rts, 99),
            "max_ms": max(rts),
        },
        "payload_summary": {
            "request_payload_bytes": sum(
                int(row.get("request_payload_bytes", 0)) for row in trace),
            "response_payload_bytes": sum(
                int(row.get("response_payload_bytes", 0)) for row in trace),
        },
        "per_round": per_round,
        "diagnosis": (
            "Local LoRA repeated generate is sub-second, while edge residual "
            "repeated generate is multi-second. The edge provider RPC "
            "roundtrip sum accounts for most of the edge generate latency, "
            "whereas Jetson server compute is about 10 ms per steady round. "
            "The next optimization should reduce serial fine-grained RPCs by "
            "grouping module calls, parallelizing providers, or moving toward "
            "a serving-level batched scheduler."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Local vs Edge Repeated Generate Diagnosis",
        "",
        "| metric | local LoRA | edge residual |",
        "|---|---:|---:|",
        f"| mean generate | {local['summary']['mean_generate_ms']:.2f} ms | "
        f"{edge['summary']['mean_generate_ms']:.2f} ms |",
        f"| p95 generate | {local['summary']['p95_generate_ms']:.2f} ms | "
        f"{edge['summary']['p95_generate_ms']:.2f} ms |",
        f"| throughput rounds/s | "
        f"{local['summary']['throughput_rounds_per_s']:.3f} | "
        f"{edge['summary']['throughput_rounds_per_s']:.3f} |",
        "",
        "## Edge RPC Breakdown",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| provider calls | {len(rts)} |",
        f"| provider roundtrip total | {sum(rts):.2f} ms |",
        f"| provider roundtrip mean | {statistics.mean(rts):.2f} ms |",
        f"| provider roundtrip p95 | {percentile(rts, 95):.2f} ms |",
        f"| provider roundtrip p99 | {percentile(rts, 99):.2f} ms |",
        f"| provider roundtrip max | {max(rts):.2f} ms |",
        f"| edge total server compute | "
        f"{edge['summary']['total_server_compute_ms']:.2f} ms |",
        "",
        "## Per Round",
        "",
        "| round | local generate | edge generate | RPC sum | server compute | provider calls |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_round:
        lines.append(
            f"| {row['round_id']} | {row['local_generate_ms']:.2f} ms | "
            f"{row['edge_generate_ms']:.2f} ms | "
            f"{row['edge_rpc_roundtrip_sum_ms']:.2f} ms | "
            f"{row['edge_server_compute_ms']:.2f} ms | "
            f"{row['edge_provider_calls']} |"
        )
    lines.extend([
        "",
        "## Diagnosis",
        "",
        result["diagnosis"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "local_mean_generate_ms": local["summary"]["mean_generate_ms"],
        "edge_mean_generate_ms": edge["summary"]["mean_generate_ms"],
        "provider_roundtrip_total_ms": sum(rts),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
