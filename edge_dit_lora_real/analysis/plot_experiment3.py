#!/usr/bin/env python3
"""Plot Experiment 3 communication results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiment_common import FIGURES_ROOT, PROCESSED_ROOT, TABLES_ROOT, ensure_layout, write_json


def _svg_bars(labels: list[str], left_values: list[float], right_values: list[float], figure_path, title: str, ylabel: str) -> None:
    width = 920
    height = 520
    chart_left = 90
    chart_bottom = 420
    chart_height = 300
    max_value = max(left_values + right_values) or 1.0
    bar_width = 90
    group_gap = 70
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="40" y="40" font-size="22" font-family="sans-serif">{title}</text>',
        f'<text x="40" y="70" font-size="14" font-family="sans-serif">{ylabel}</text>',
        f'<line x1="{chart_left}" y1="{chart_bottom}" x2="{width-40}" y2="{chart_bottom}" stroke="#222"/>',
        f'<line x1="{chart_left}" y1="90" x2="{chart_left}" y2="{chart_bottom}" stroke="#222"/>',
    ]
    for idx, label in enumerate(labels):
        x = chart_left + 40 + idx * (2 * bar_width + group_gap)
        h1 = left_values[idx] / max_value * chart_height
        h2 = right_values[idx] / max_value * chart_height
        parts.append(f'<rect x="{x}" y="{chart_bottom-h1:.2f}" width="{bar_width}" height="{h1:.2f}" fill="#4c78a8"/>')
        parts.append(f'<rect x="{x+bar_width+8}" y="{chart_bottom-h2:.2f}" width="{bar_width}" height="{h2:.2f}" fill="#f58518"/>')
        parts.append(f'<text x="{x}" y="{chart_bottom+28}" font-size="14" font-family="sans-serif">{label}</text>')
    parts.append('<rect x="680" y="100" width="16" height="16" fill="#4c78a8"/>')
    parts.append('<text x="704" y="113" font-size="13" font-family="sans-serif">Naive</text>')
    parts.append('<rect x="680" y="126" width="16" height="16" fill="#f58518"/>')
    parts.append('<text x="704" y="139" font-size="13" font-family="sans-serif">Deduplicated</text>')
    parts.append("</svg>")
    figure_path.write_text("\n".join(parts), encoding="utf-8")


def _svg_lines(labels: list[str], left_values: list[float], right_values: list[float], figure_path, title: str, ylabel: str) -> None:
    width = 1200
    height = 520
    chart_left = 90
    chart_bottom = 390
    chart_top = 90
    chart_width = 1020
    max_value = max(left_values + right_values) or 1.0

    def points(values: list[float]) -> str:
        coords = []
        for idx, value in enumerate(values):
            x = chart_left + idx * (chart_width / max(len(values) - 1, 1))
            y = chart_bottom - (value / max_value) * (chart_bottom - chart_top)
            coords.append(f"{x:.1f},{y:.1f}")
        return " ".join(coords)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="40" y="40" font-size="22" font-family="sans-serif">{title}</text>',
        f'<text x="40" y="70" font-size="14" font-family="sans-serif">{ylabel}</text>',
        f'<line x1="{chart_left}" y1="{chart_bottom}" x2="{width-40}" y2="{chart_bottom}" stroke="#222"/>',
        f'<line x1="{chart_left}" y1="{chart_top}" x2="{chart_left}" y2="{chart_bottom}" stroke="#222"/>',
        f'<polyline fill="none" stroke="#4c78a8" stroke-width="3" points="{points(left_values)}"/>',
        f'<polyline fill="none" stroke="#f58518" stroke-width="3" points="{points(right_values)}"/>',
    ]
    for idx, label in enumerate(labels):
        x = chart_left + idx * (chart_width / max(len(labels) - 1, 1))
        parts.append(f'<text x="{x-18:.1f}" y="{chart_bottom+34}" font-size="12" transform="rotate(35 {x-18:.1f},{chart_bottom+34})" font-family="sans-serif">{label}</text>')
    parts.append('<rect x="970" y="100" width="16" height="16" fill="#4c78a8"/>')
    parts.append('<text x="994" y="113" font-size="13" font-family="sans-serif">Naive</text>')
    parts.append('<rect x="970" y="126" width="16" height="16" fill="#f58518"/>')
    parts.append('<text x="994" y="139" font-size="13" font-family="sans-serif">Deduplicated</text>')
    parts.append("</svg>")
    figure_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ensure_layout()
    payload = json.loads((PROCESSED_ROOT / "experiment3_summary.json").read_text(encoding="utf-8"))
    figure_a = FIGURES_ROOT / "experiment3_total_bytes.svg"
    figure_b = FIGURES_ROOT / "experiment3_network_scenarios.svg"
    table_path = TABLES_ROOT / "experiment3_summary_table.json"

    labels = [f"{row['height']}x{row['width']}" for row in payload["resolutions"]]
    naive_gb = [row["naive"]["total_bytes"] / (1024 ** 3) for row in payload["resolutions"]]
    dedup_gb = [row["deduplicated"]["total_bytes"] / (1024 ** 3) for row in payload["resolutions"]]

    _svg_bars(
        labels,
        naive_gb,
        dedup_gb,
        figure_a,
        "Experiment 3: Activation Communication Volume",
        "Communication volume (GiB/request)",
    )

    target_resolution = payload["resolutions"][-1]
    scenarios = target_resolution["scenarios"]
    scenario_labels = [f"{int(row['bandwidth_gbps'])}G/{row['rtt_ms']}ms" for row in scenarios]
    naive_total = [row["naive_total_jct_ms"] for row in scenarios]
    dedup_total = [row["dedup_total_jct_ms"] for row in scenarios]

    _svg_lines(
        scenario_labels,
        naive_total,
        dedup_total,
        figure_b,
        f"Experiment 3: Network Scenario Sweep ({target_resolution['height']}x{target_resolution['width']})",
        "Estimated remote LoRA overhead (ms)",
    )

    write_json(table_path, payload)
    print(json.dumps({"figure_paths": [str(figure_a), str(figure_b)], "table_path": str(table_path)}, indent=2))


if __name__ == "__main__":
    main()
