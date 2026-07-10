#!/usr/bin/env python3
"""Summarize the C++ coalesced multi-module worker probe."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
ROWS3 = EXP / "remote_lora_cxx_coalesced_worker_probe_rows3_20260629.json"
ROWS23 = EXP / "remote_lora_cxx_coalesced_worker_probe_rows23_20260629.json"
POOL_ROWS3 = EXP / (
    "remote_lora_cxx_coalesced_pool_worker_probe_rows3_20260629.json"
)
POOL_ROWS23 = EXP / (
    "remote_lora_cxx_coalesced_pool_worker_probe_rows23_20260629.json"
)
PROXY = EXP / "remote_lora_coalesced_proxy_probe_summary_20260629.json"
PROJECTION = EXP / "coalesced_rpc_projection_20260629.json"
OUT_JSON = EXP / "remote_lora_cxx_coalesced_worker_probe_summary_20260629.json"
OUT_MD = EXP / "remote_lora_cxx_coalesced_worker_probe_summary_20260629.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def row(data: dict) -> dict:
    direct = data["summary"]["direct_remote_sequential"]
    cxx = data["summary"]["cxx_worker"]
    return {
        "rows": data["rows"],
        "direct_mean_wall_ms": direct["mean_wall_ms"],
        "cxx_mean_wall_ms": cxx["mean_wall_ms"],
        "speedup": data["summary"]["coalesced_speedup_vs_direct"],
        "direct_p95_wall_ms": direct["p95_wall_ms"],
        "cxx_p95_wall_ms": cxx["p95_wall_ms"],
        "direct_max_wall_ms": direct["max_wall_ms"],
        "cxx_max_wall_ms": cxx["max_wall_ms"],
    }


def main() -> None:
    rows = [row(load(ROWS3)), row(load(ROWS23))]
    pool_rows = [row(load(POOL_ROWS3)), row(load(POOL_ROWS23))]
    proxy = load(PROXY)
    projection = load(PROJECTION)
    result = {
        "date": "2026-06-29",
        "experiment": "remote_lora_cxx_coalesced_worker_probe_summary",
        "sources": [
            str(ROWS3.relative_to(ROOT)),
            str(ROWS23.relative_to(ROOT)),
            str(POOL_ROWS3.relative_to(ROOT)),
            str(POOL_ROWS23.relative_to(ROOT)),
            str(PROXY.relative_to(ROOT)),
            str(PROJECTION.relative_to(ROOT)),
        ],
        "rows": rows,
        "buffer_pool_rows": pool_rows,
        "projection_context": {
            "current_edge_mean_generate_ms": projection["generate_summary"][
                "current_edge"]["mean_ms"],
            "projected_b8_grouped_mean_generate_ms": projection[
                "generate_summary"][
                    "projected_coalesced_b8_grouped_mean_anchor"]["mean_ms"],
            "roundtrip_count_reduction": projection["call_structure"][
                "roundtrip_count_reduction"],
        },
        "proxy_probe_rows": proxy["rows"],
        "conclusion": (
            "The C++ dtype_id=6 coalesced worker validates that one external "
            "request can carry multiple qkv/o/gate_up/down segments and execute "
            "them inside a single CUDA worker process. It still does not improve "
            "mean wall time over direct remote sequential calls. A follow-up "
            "buffer-pool variant keeps separate Buffers objects per segment, "
            "but it also does not win. This means external frame coalescing "
            "alone is not enough for these multi-shape module calls: the system "
            "still pays per-module compute/encode and returns the full "
            "per-module delta payloads. The next worker design should either "
            "fuse/co-schedule module execution with resident real weights and "
            "module-specific state, or shift the performance proof to "
            "serving-level adapter cache/batch scheduling where the existing "
            "b8 grouped anchor is a more appropriate cost model."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# C++ Coalesced Worker Probe Summary",
        "",
        "This probe adds `dtype_id=6` to the CUDA worker: one external request "
        "contains qkv/o/gate_up/down segments with different shapes. The worker "
        "executes them in one process and returns one grouped response.",
        "",
        "| rows | direct mean wall | C++ coalesced mean wall | speedup | direct p95 wall | C++ p95 wall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in rows:
        lines.append(
            f"| {item['rows']} | {item['direct_mean_wall_ms']:.2f} ms | "
            f"{item['cxx_mean_wall_ms']:.2f} ms | {item['speedup']:.3f}x | "
            f"{item['direct_p95_wall_ms']:.2f} ms | "
            f"{item['cxx_p95_wall_ms']:.2f} ms |"
        )
    lines.extend([
        "",
        "## Buffer Pool Variant",
        "",
        "| rows | direct mean wall | buffer-pool mean wall | speedup | direct p95 wall | buffer-pool p95 wall |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for item in pool_rows:
        lines.append(
            f"| {item['rows']} | {item['direct_mean_wall_ms']:.2f} ms | "
            f"{item['cxx_mean_wall_ms']:.2f} ms | {item['speedup']:.3f}x | "
            f"{item['direct_p95_wall_ms']:.2f} ms | "
            f"{item['cxx_p95_wall_ms']:.2f} ms |"
        )
    context = result["projection_context"]
    lines.extend([
        "",
        "## Projection Context",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| roundtrip count reduction target | "
        f"{context['roundtrip_count_reduction']:.1f}x |",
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
        "buffer_pool_rows": pool_rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
