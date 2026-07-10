#!/usr/bin/env python3
"""Summarize the coalesced proxy protocol probe."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
ROWS3 = EXP / "remote_lora_coalesced_proxy_probe_rows3_20260629.json"
ROWS23 = EXP / "remote_lora_coalesced_proxy_probe_rows23_20260629.json"
PROJECTION = EXP / "coalesced_rpc_projection_20260629.json"
OUT_JSON = EXP / "remote_lora_coalesced_proxy_probe_summary_20260629.json"
OUT_MD = EXP / "remote_lora_coalesced_proxy_probe_summary_20260629.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_row(data: dict) -> dict:
    direct = data["summary"]["direct_remote_sequential"]
    proxy = data["summary"]["coalesced_proxy"]
    return {
        "rows": data["rows"],
        "direct_mean_wall_ms": direct["mean_wall_ms"],
        "proxy_mean_wall_ms": proxy["mean_wall_ms"],
        "speedup": data["summary"]["coalesced_speedup_vs_direct"],
        "direct_p95_wall_ms": direct["p95_wall_ms"],
        "proxy_p95_wall_ms": proxy["p95_wall_ms"],
        "direct_max_wall_ms": direct["max_wall_ms"],
        "proxy_max_wall_ms": proxy["max_wall_ms"],
    }


def main() -> None:
    rows3 = load(ROWS3)
    rows23 = load(ROWS23)
    projection = load(PROJECTION)
    rows = [summarize_row(rows3), summarize_row(rows23)]
    result = {
        "date": "2026-06-29",
        "experiment": "remote_lora_coalesced_proxy_probe_summary",
        "sources": [
            str(ROWS3.relative_to(ROOT)),
            str(ROWS23.relative_to(ROOT)),
            str(PROJECTION.relative_to(ROOT)),
        ],
        "rows": rows,
        "projection_context": {
            "current_provider_calls_per_round": projection["call_structure"][
                "current_calls_per_round"],
            "coalesced_calls_per_round_target": projection["call_structure"][
                "coalesced_calls_per_round_target"],
            "projected_b8_grouped_mean_generate_ms": projection[
                "generate_summary"][
                    "projected_coalesced_b8_grouped_mean_anchor"]["mean_ms"],
            "current_edge_mean_generate_ms": projection["generate_summary"][
                "current_edge"]["mean_ms"],
        },
        "conclusion": (
            "The Python coalesced proxy validates the one-external-frame/"
            "multi-module protocol shape, but it does not improve mean wall "
            "time because it still performs four local socket forwards inside "
            "Jetson. Rows=3 is slower than direct remote sequential, and "
            "rows=23 is roughly tied with a slightly better p95. The next "
            "implementation should move coalescing into the C++/CUDA worker "
            "itself instead of using a Python proxy."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Coalesced Proxy Probe Summary",
        "",
        "The proxy accepts one external frame carrying qkv/o/gate_up/down "
        "subrequests, forwards them to local Jetson CUDA workers, and returns "
        "one grouped response. This validates the protocol shape but still "
        "keeps four local socket calls.",
        "",
        "| rows | direct mean wall | proxy mean wall | speedup | direct p95 wall | proxy p95 wall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rows']} | {row['direct_mean_wall_ms']:.2f} ms | "
            f"{row['proxy_mean_wall_ms']:.2f} ms | {row['speedup']:.3f}x | "
            f"{row['direct_p95_wall_ms']:.2f} ms | "
            f"{row['proxy_p95_wall_ms']:.2f} ms |"
        )
    context = result["projection_context"]
    lines.extend([
        "",
        "## Projection Context",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| current provider calls / round | "
        f"{context['current_provider_calls_per_round']} |",
        f"| coalesced target calls / round | "
        f"{context['coalesced_calls_per_round_target']} |",
        f"| current edge repeated mean | "
        f"{context['current_edge_mean_generate_ms']:.2f} ms |",
        f"| projected b8 grouped mean | "
        f"{context['projected_b8_grouped_mean_generate_ms']:.2f} ms |",
        "",
        "## Conclusion",
        "",
        result["conclusion"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "rows": rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
