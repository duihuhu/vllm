#!/usr/bin/env python3
"""Summarize module RPC parallelism probe results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
ROWS3 = EXP / "remote_lora_module_parallelism_probe_synthetic_persistent_rows3_20260629.json"
ROWS23 = EXP / "remote_lora_module_parallelism_probe_synthetic_persistent_rows23_20260629.json"
DIAGNOSIS = EXP / "vllm_local_vs_edge_repeated_diagnosis_20260629.json"
OUT_JSON = EXP / "remote_lora_module_parallelism_probe_summary_20260629.json"
OUT_MD = EXP / "remote_lora_module_parallelism_probe_summary_20260629.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def row_summary(data: dict) -> dict:
    summary = data["summary"]
    sequential = summary["sequential"]
    parallel = summary["parallel"]
    return {
        "rows": data["rows"],
        "connection_mode": data["connection_mode"],
        "sequential_mean_wall_ms": sequential["mean_wall_ms"],
        "parallel_mean_wall_ms": parallel["mean_wall_ms"],
        "speedup": summary["parallel_speedup_vs_sequential"],
        "sequential_p95_wall_ms": sequential["p95_wall_ms"],
        "parallel_p95_wall_ms": parallel["p95_wall_ms"],
        "sequential_mean_rpc_ms": sequential["mean_rpc_roundtrip_ms"],
        "parallel_mean_rpc_ms": parallel["mean_rpc_roundtrip_ms"],
        "sequential_compute_ms": sequential["total_compute_ms"],
        "parallel_compute_ms": parallel["total_compute_ms"],
    }


def main() -> None:
    rows3 = load(ROWS3)
    rows23 = load(ROWS23)
    diagnosis = load(DIAGNOSIS)
    summaries = [row_summary(rows3), row_summary(rows23)]
    result = {
        "date": "2026-06-29",
        "experiment": "remote_lora_module_parallelism_probe_summary",
        "sources": [
            str(ROWS3.relative_to(ROOT)),
            str(ROWS23.relative_to(ROOT)),
            str(DIAGNOSIS.relative_to(ROOT)),
        ],
        "probe_rows": summaries,
        "local_vs_edge_context": {
            "local_mean_generate_ms": diagnosis["local_summary"][
                "mean_generate_ms"],
            "edge_mean_generate_ms": diagnosis["edge_summary"][
                "mean_generate_ms"],
            "provider_roundtrip_total_ms": diagnosis[
                "provider_roundtrip_summary"]["total_ms"],
            "provider_roundtrip_mean_ms": diagnosis[
                "provider_roundtrip_summary"]["mean_ms"],
            "edge_total_server_compute_ms": diagnosis["edge_summary"][
                "total_server_compute_ms"],
        },
        "conclusion": (
            "Direct parallel dispatch across qkv/o/gate_up/down module workers "
            "does not improve wall time in the current socket/overlay setup. "
            "Rows=3 is slower than sequential, and rows=23 is roughly tied but "
            "still slightly slower. This rules out naive module parallelism as "
            "the next end-to-end optimization and points to grouped/coalesced "
            "RPC: one scheduler/provider operation should pack multiple module "
            "segments, amortize request/response overhead, and reduce the "
            "number of round trips observed in the vLLM repeated-generate trace."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Module RPC Parallelism Probe",
        "",
        "This probe isolates qkv/o/gate_up/down worker RPC scheduling from the "
        "vLLM decode dependency chain. Workers use synthetic CUDA weights with "
        "the same module shapes and mixed wire dtypes as the layer0 Meow path.",
        "",
        "| rows | sequential mean wall | parallel mean wall | speedup | sequential p95 wall | parallel p95 wall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['rows']} | {row['sequential_mean_wall_ms']:.2f} ms | "
            f"{row['parallel_mean_wall_ms']:.2f} ms | "
            f"{row['speedup']:.3f}x | "
            f"{row['sequential_p95_wall_ms']:.2f} ms | "
            f"{row['parallel_p95_wall_ms']:.2f} ms |"
        )
    context = result["local_vs_edge_context"]
    lines.extend([
        "",
        "## Context",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| local repeated generate mean | "
        f"{context['local_mean_generate_ms']:.2f} ms |",
        f"| edge repeated generate mean | "
        f"{context['edge_mean_generate_ms']:.2f} ms |",
        f"| provider roundtrip total | "
        f"{context['provider_roundtrip_total_ms']:.2f} ms |",
        f"| provider roundtrip mean | "
        f"{context['provider_roundtrip_mean_ms']:.2f} ms |",
        f"| edge total server compute | "
        f"{context['edge_total_server_compute_ms']:.2f} ms |",
        "",
        "## Conclusion",
        "",
        result["conclusion"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "rows": summaries,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
