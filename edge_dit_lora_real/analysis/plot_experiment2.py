#!/usr/bin/env python3
"""Plot Experiment 2 stacked bars and summary tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiment_common import FIGURES_ROOT, PROCESSED_ROOT, TABLES_ROOT, ensure_layout, write_json


COLORS = {
    "lookup_ms": "#9e9e9e",
    "disk_to_cpu_ms": "#78909c",
    "deserialize_ms": "#546e7a",
    "activation_ms": "#455a64",
    "text_encoder_ms": "#8d6e63",
    "base_dit_compute_ms": "#1f77b4",
    "lora_compute_ms": "#ff7f0e",
    "scheduler_ms": "#2ca02c",
    "vae_decode_ms": "#d62728",
    "other_ms": "#bcbd22",
}


def _svg_bar_chart(mode_rows: dict[str, dict[str, float]], figure_path) -> None:
    stack_order = [
        "lookup_ms",
        "disk_to_cpu_ms",
        "deserialize_ms",
        "activation_ms",
        "text_encoder_ms",
        "base_dit_compute_ms",
        "lora_compute_ms",
        "scheduler_ms",
        "vae_decode_ms",
        "other_ms",
    ]
    modes = ["no_lora", "warm_lora", "cold_lora"]
    width = 940
    height = 520
    chart_left = 90
    chart_bottom = 430
    chart_height = 330
    bar_width = 160
    gap = 70
    max_total = max(mode_rows[mode]["total_jct_ms"] for mode in modes) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="40" y="40" font-size="22" font-family="sans-serif">Experiment 2: Z-Image-Turbo LoRA Cost Breakdown</text>',
        f'<line x1="{chart_left}" y1="{chart_bottom}" x2="{width-40}" y2="{chart_bottom}" stroke="#222"/>',
        f'<line x1="{chart_left}" y1="80" x2="{chart_left}" y2="{chart_bottom}" stroke="#222"/>',
    ]
    for idx, mode in enumerate(modes):
        x = chart_left + 40 + idx * (bar_width + gap)
        y_cursor = chart_bottom
        for key in stack_order:
            value = mode_rows[mode][key]
            rect_h = 0 if max_total == 0 else value / max_total * chart_height
            y_cursor -= rect_h
            parts.append(
                f'<rect x="{x}" y="{y_cursor:.2f}" width="{bar_width}" height="{rect_h:.2f}" fill="{COLORS[key]}" />'
            )
        parts.append(f'<text x="{x+30}" y="{chart_bottom+30}" font-size="16" font-family="sans-serif">{mode}</text>')
        parts.append(
            f'<text x="{x+20}" y="{y_cursor-8:.2f}" font-size="14" font-family="sans-serif">{mode_rows[mode]["total_jct_ms"]:.1f} ms</text>'
        )
    legend_x = width - 260
    legend_y = 90
    for i, key in enumerate(stack_order):
        y = legend_y + i * 24
        parts.append(f'<rect x="{legend_x}" y="{y}" width="16" height="16" fill="{COLORS[key]}" />')
        parts.append(f'<text x="{legend_x+24}" y="{y+13}" font-size="13" font-family="sans-serif">{key}</text>')
    parts.append("</svg>")
    figure_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ensure_layout()
    payload = json.loads((PROCESSED_ROOT / "experiment2_summary.json").read_text(encoding="utf-8"))
    figure_path = FIGURES_ROOT / "experiment2_stacked_bar.svg"
    table_path = TABLES_ROOT / "experiment2_summary_table.json"

    mode_rows = {}
    for mode, mode_payload in payload["modes"].items():
        rows = mode_payload["rows"]
        mode_rows[mode] = {
            "lookup_ms": sum(row["lookup_ms"] for row in rows) / len(rows),
            "disk_to_cpu_ms": sum(row["disk_to_cpu_ms"] for row in rows) / len(rows),
            "deserialize_ms": sum(row["deserialize_ms"] for row in rows) / len(rows),
            "activation_ms": sum(row["activation_ms"] for row in rows) / len(rows),
            "text_encoder_ms": sum(row["text_encoder_ms"] for row in rows) / len(rows),
            "base_dit_compute_ms": sum(row["base_dit_compute_ms"] for row in rows) / len(rows),
            "lora_compute_ms": sum(row["lora_compute_ms"] for row in rows) / len(rows),
            "scheduler_ms": sum(row["scheduler_ms"] for row in rows) / len(rows),
            "vae_decode_ms": sum(row["vae_decode_ms"] for row in rows) / len(rows),
            "other_ms": sum(row["other_ms"] for row in rows) / len(rows),
            "total_jct_ms": sum(row["total_jct_ms"] for row in rows) / len(rows),
        }

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    _svg_bar_chart(mode_rows, figure_path)

    write_json(table_path, {"mode_rows": mode_rows, "summary": payload["summary"]})
    print(json.dumps({"figure_path": str(figure_path), "table_path": str(table_path)}, indent=2))


if __name__ == "__main__":
    main()
