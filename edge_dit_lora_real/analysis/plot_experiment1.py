#!/usr/bin/env python3
"""Plot Experiment 1 summary figures via gnuplot."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from scripts.experiment_common import FIGURES_ROOT, PROCESSED_ROOT, ensure_layout, read_json


def write_table(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write("\t".join(str(x) for x in row))
            f.write("\n")


def run_gnuplot(script: str) -> None:
    subprocess.run(["gnuplot", "-e", script], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--summary",
        type=Path,
        default=PROCESSED_ROOT / "experiment1_summary.json",
    )
    args = ap.parse_args()
    ensure_layout()
    payload = read_json(args.summary)
    rows = payload["rows"]
    out_dir = FIGURES_ROOT / "exp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    def subset(mode: str, alpha: float) -> list[dict]:
        return [
            row
            for row in rows
            if row["mode"] == mode and abs(float(row["zipf_alpha"]) - alpha) < 1e-9
        ]
    fig1 = []
    fig2 = []
    fig3 = []
    fig4 = []
    cap_rows = payload.get("capacity_rows", [])
    for row in subset("pure_cloud_gpu_resident", 1.2):
        if abs(float(row["arrival_rate"]) - 0.1) < 1e-9:
            fig1.append((row["cache_slots"], row["working_set_size"], row["cache_hit_rate"]))
            fig2.append((row["cache_slots"], row["working_set_size"], row["p95_latency_ms"]))
    for row in rows:
        if abs(float(row["zipf_alpha"]) - 1.2) < 1e-9 and abs(float(row["arrival_rate"]) - 0.1) < 1e-9:
            if row["mode"] in {"pure_cloud_gpu_resident", "pure_cloud_vllm_omni_cpu_cache"}:
                fig3.append((row["mode"], row["working_set_size"], row["max_gpu_hbm_usage_bytes"] / (1024**3)))
    for row in cap_rows:
        if abs(float(row["zipf_alpha"]) - 1.2) < 1e-9 and row["cache_slots"] == 4:
            fig4.append((row["mode"], row["working_set_size"], row["max_sustainable_arrival_rate"]))

    write_table(out_dir / "fig1.tsv", sorted(fig1))
    write_table(out_dir / "fig2.tsv", sorted(fig2))
    write_table(out_dir / "fig3.tsv", sorted(fig3))
    write_table(out_dir / "fig4.tsv", sorted(fig4))

    prefix = str(out_dir.resolve())
    run_gnuplot(
        f"""
set datafile separator '\\t';
set term pngcairo size 1000,650;
set output '{prefix}/working_set_vs_hit_rate.png';
set title 'Experiment 1: Working-set Size vs Cache Hit Rate';
set xlabel 'Working-set size';
set ylabel 'Cache hit rate';
set key outside;
plot for [slot in '1 4 8 16 32'] '{prefix}/fig1.tsv' using ($1==int(slot)?$2:1/0):($1==int(slot)?$3:1/0) with linespoints title sprintf('cache=%s', slot);
set term pdfcairo size 10,6.5;
set output '{prefix}/working_set_vs_hit_rate.pdf';
replot;
"""
    )
    run_gnuplot(
        f"""
set datafile separator '\\t';
set term pngcairo size 1000,650;
set output '{prefix}/working_set_vs_p95_latency.png';
set title 'Experiment 1: Working-set Size vs p95 Latency';
set xlabel 'Working-set size';
set ylabel 'p95 latency (ms)';
set key outside;
plot for [slot in '1 4 8 16 32'] '{prefix}/fig2.tsv' using ($1==int(slot)?$2:1/0):($1==int(slot)?$3:1/0) with linespoints title sprintf('cache=%s', slot);
set term pdfcairo size 10,6.5;
set output '{prefix}/working_set_vs_p95_latency.pdf';
replot;
"""
    )
    run_gnuplot(
        f"""
set datafile separator '\\t';
set term pngcairo size 1000,650;
set output '{prefix}/adapter_count_vs_hbm.png';
set title 'Experiment 1: Adapter Count vs Cloud HBM Usage';
set xlabel 'Working-set size';
set ylabel 'Peak cloud HBM (GiB)';
set key outside;
plot '{prefix}/fig3.tsv' using ($1 eq 'pure_cloud_gpu_resident' ? $2 : 1/0):($1 eq 'pure_cloud_gpu_resident' ? $3 : 1/0) with linespoints title 'GPU HBM baseline', \
     '{prefix}/fig3.tsv' using ($1 eq 'pure_cloud_vllm_omni_cpu_cache' ? $2 : 1/0):($1 eq 'pure_cloud_vllm_omni_cpu_cache' ? $3 : 1/0) with linespoints title 'vLLM-Omni GPU active buffer';
set term pdfcairo size 10,6.5;
set output '{prefix}/adapter_count_vs_hbm.pdf';
replot;
"""
    )
    run_gnuplot(
        f"""
set datafile separator '\\t';
set term pngcairo size 1000,650;
set output '{prefix}/offload_vs_throughput.png';
set title 'Experiment 1: LoRA Offload vs Sustainable Throughput';
set xlabel 'Working-set size';
set ylabel 'Max sustainable arrival rate';
set key outside;
plot '{prefix}/fig4.tsv' using ($1 eq 'pure_cloud_gpu_resident' ? $2 : 1/0):($1 eq 'pure_cloud_gpu_resident' ? $3 : 1/0) with linespoints title 'pure_cloud_gpu_resident', \
     '{prefix}/fig4.tsv' using ($1 eq 'pure_cloud_vllm_omni_cpu_cache' ? $2 : 1/0):($1 eq 'pure_cloud_vllm_omni_cpu_cache' ? $3 : 1/0) with linespoints title 'pure_cloud_vllm_omni_cpu_cache', \
     '{prefix}/fig4.tsv' using ($1 eq 'cloud_edge_ideal' ? $2 : 1/0):($1 eq 'cloud_edge_ideal' ? $3 : 1/0) with linespoints title 'cloud_edge_ideal';
set term pdfcairo size 10,6.5;
set output '{prefix}/offload_vs_throughput.pdf';
replot;
"""
    )


if __name__ == "__main__":
    main()
