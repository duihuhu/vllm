#!/usr/bin/env python3
"""Summarize Experiment 1 concurrency and capacity frontiers."""

from __future__ import annotations

from collections import defaultdict

from experiment_common import PROCESSED_ROOT, ensure_layout, read_json, write_json


def main() -> None:
    ensure_layout()
    exp1 = read_json(PROCESSED_ROOT / "experiment1_summary.json")
    rows = exp1["rows"]

    peak_concurrent = max(int(row["concurrent_distinct_loras_peak"]) for row in rows)
    peak_rows = [
        {
            "working_set_size": row["working_set_size"],
            "zipf_alpha": row["zipf_alpha"],
            "cache_slots": row["cache_slots"],
            "mode": row["mode"],
            "concurrent_distinct_loras_peak": row["concurrent_distinct_loras_peak"],
        }
        for row in rows
        if int(row["concurrent_distinct_loras_peak"]) == peak_concurrent
    ]

    grouped: dict[tuple[int, float, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["working_set_size"]), float(row["zipf_alpha"]), str(row["mode"]))].append(row)

    capacity_frontier = []
    for (ws, alpha, mode), candidates in sorted(grouped.items()):
        passed = [row for row in candidates if row["capacity_pass"]]
        best = max(candidates, key=lambda row: float(row["throughput_req_s"]))
        best_pass = max(passed, key=lambda row: float(row["throughput_req_s"])) if passed else None
        capacity_frontier.append(
            {
                "working_set_size": ws,
                "zipf_alpha": alpha,
                "mode": mode,
                "best_observed_throughput_req_s": float(best["throughput_req_s"]),
                "best_observed_cache_slots": int(best["cache_slots"]),
                "best_p95_latency_ms": float(best["p95_latency_ms"]),
                "max_sustainable_throughput_req_s": (
                    float(best_pass["throughput_req_s"]) if best_pass else 0.0
                ),
                "sustainable_cache_slots": int(best_pass["cache_slots"]) if best_pass else None,
                "sustainable_p95_latency_ms": (
                    float(best_pass["p95_latency_ms"]) if best_pass else None
                ),
                "cloud_hbm_bytes_at_sustainable_point": (
                    float(best_pass["max_gpu_hbm_usage_bytes"]) if best_pass else None
                ),
                "cloud_cpu_bytes_at_sustainable_point": (
                    float(best_pass["max_cpu_ram_usage_bytes"]) if best_pass else None
                ),
            }
        )

    improvement_rows = []
    index = {(r["working_set_size"], r["zipf_alpha"], r["mode"]): r for r in capacity_frontier}
    for ws in sorted({r["working_set_size"] for r in capacity_frontier}):
        for alpha in sorted({r["zipf_alpha"] for r in capacity_frontier}):
            gpu = index[(ws, alpha, "pure_cloud_gpu_resident")]
            cpu = index[(ws, alpha, "pure_cloud_vllm_omni_cpu_cache")]
            edge = index[(ws, alpha, "cloud_edge_ideal")]
            gpu_thr = gpu["max_sustainable_throughput_req_s"]
            cpu_thr = cpu["max_sustainable_throughput_req_s"]
            edge_thr = edge["max_sustainable_throughput_req_s"]
            improvement_rows.append(
                {
                    "working_set_size": ws,
                    "zipf_alpha": alpha,
                    "gpu_resident_req_s": gpu_thr,
                    "cpu_cache_req_s": cpu_thr,
                    "cloud_edge_req_s": edge_thr,
                    "edge_vs_gpu_req_s_gain": edge_thr - gpu_thr,
                    "edge_vs_gpu_req_s_gain_pct": ((edge_thr / gpu_thr - 1.0) * 100.0) if gpu_thr else None,
                    "edge_vs_cpu_req_s_gain": edge_thr - cpu_thr,
                    "edge_vs_cpu_req_s_gain_pct": ((edge_thr / cpu_thr - 1.0) * 100.0) if cpu_thr else None,
                    "gpu_resident_hbm_bytes": gpu["cloud_hbm_bytes_at_sustainable_point"],
                    "cpu_cache_hbm_bytes": cpu["cloud_hbm_bytes_at_sustainable_point"],
                    "cloud_edge_hbm_bytes": edge["cloud_hbm_bytes_at_sustainable_point"],
                }
            )

    payload = {
        "source_run_id": exp1["run_id"],
        "peak_concurrent_distinct_loras": peak_concurrent,
        "peak_examples": peak_rows[:20],
        "capacity_frontier": capacity_frontier,
        "improvement_rows": improvement_rows,
    }
    out = PROCESSED_ROOT / "experiment1_capacity_summary.json"
    write_json(out, payload)
    print(out)


if __name__ == "__main__":
    main()
