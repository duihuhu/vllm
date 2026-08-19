#!/usr/bin/env python3
"""Build SVG HBM/throughput/latency plots for the four-state matrix."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
STATE_LABELS = {
    "base": "Base-only",
    "warm": "All-Cloud LoRA Warm",
    "cold": "All-Cloud LoRA Cold",
    "edge_remote": "Cloud-Edge Remote LoRA",
}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def read_status(prefix: str) -> list[dict[str, str]]:
    path = ROOT / "results" / "raw" / f"{prefix}_command_status.tsv"
    if not path.is_file():
        raise SystemExit(f"missing status file: {path}")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_result(path_text: str) -> dict[str, Any] | None:
    if not path_text:
        return None
    path = ROOT / path_text
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def peak_hbm_gib(result: dict[str, Any]) -> float | None:
    value = result.get("peak_cuda_max_allocated_bytes")
    if value is None:
        snapshot = result.get("after_measured_hbm") or {}
        value = snapshot.get("cuda_max_allocated_bytes")
    return None if value is None else float(value) / GIB


def row_metric(row: dict[str, str]) -> dict[str, Any]:
    result = load_result(row.get("result_path", ""))
    out: dict[str, Any] = {
        "state": row.get("state"),
        "resolution": row.get("resolution"),
        "batch": int(row.get("batch") or 0),
        "status": row.get("status"),
        "success": False,
        "peak_hbm_gib": None,
        "throughput_images_per_s": None,
        "latency_s": None,
        "rpc_count": None,
        "rpc_roundtrip_total_s": None,
    }
    if not result or not result.get("all_measured_success"):
        return out
    out["success"] = True
    out["peak_hbm_gib"] = peak_hbm_gib(result)
    out["throughput_images_per_s"] = result.get("throughput_images_per_s")
    mean_ms = result.get("mean_elapsed_ms")
    out["latency_s"] = None if mean_ms is None else float(mean_ms) / 1000.0
    rpc = result.get("edge_remote_rpc_summary") or {}
    out["rpc_count"] = rpc.get("rpc_count")
    total = rpc.get("rpc_provider_roundtrip_total_ms")
    out["rpc_roundtrip_total_s"] = None if total is None else float(total) / 1000.0
    return out


def _scale(value: float, min_value: float, max_value: float, start: float, end: float) -> float:
    if max_value <= min_value:
        return (start + end) / 2
    return start + (value - min_value) * (end - start) / (max_value - min_value)


def plot_one(rows: list[dict[str, Any]], state: str, metric: str, ylabel: str, output: Path) -> None:
    width, height = 980, 620
    left, right, top, bottom = 82, 30, 58, 92
    plot_w, plot_h = width - left - right, height - top - bottom
    state_rows = [row for row in rows if row["state"] == state and row["success"] and row.get(metric) is not None]
    title = f"{STATE_LABELS.get(state, state)} — {ylabel}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20" font-family="Arial" font-weight="bold">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
    ]
    if not state_rows:
        parts.append(f'<text x="{width/2}" y="{height/2}" text-anchor="middle" font-size="18" font-family="Arial">NOT MEASURED</text>')
        parts.append('</svg>')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n".join(parts), encoding="utf-8")
        return
    xs_all = [row["batch"] for row in state_rows]
    ys_all = [float(row[metric]) for row in state_rows]
    x_min, x_max = min(xs_all), max(xs_all)
    y_min, y_max = min(ys_all), max(ys_all)
    if y_min > 0:
        y_min = 0.0
    y_pad = (y_max - y_min) * 0.08 if y_max > y_min else max(1.0, y_max * 0.1)
    y_max += y_pad
    for idx in range(6):
        frac = idx / 5
        y = top + frac * plot_h
        value = y_max - frac * (y_max - y_min)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="12" font-family="Arial">{value:.3g}</text>')
    x_ticks = sorted(set(xs_all))
    for batch in x_ticks:
        x = _scale(batch, x_min, x_max, left, left + plot_w)
        parts.append(f'<line x1="{x:.1f}" y1="{top+plot_h}" x2="{x:.1f}" y2="{top+plot_h+5}" stroke="#333"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-size="12" font-family="Arial">{batch}</text>')
    parts.append(f'<text x="{left+plot_w/2}" y="{height-28}" text-anchor="middle" font-size="15" font-family="Arial">batch_size</text>')
    parts.append(f'<text transform="translate(22,{top+plot_h/2}) rotate(-90)" text-anchor="middle" font-size="15" font-family="Arial">{html.escape(ylabel)}</text>')
    resolutions = sorted({row["resolution"] for row in state_rows}, key=lambda x: (int(x.split("x")[1]), int(x.split("x")[0])))
    for ridx, resolution in enumerate(resolutions):
        color = COLORS[ridx % len(COLORS)]
        points = sorted([row for row in state_rows if row["resolution"] == resolution], key=lambda row: row["batch"])
        coords = []
        for row in points:
            x = _scale(row["batch"], x_min, x_max, left, left + plot_w)
            y = _scale(float(row[metric]), y_min, y_max, top + plot_h, top)
            coords.append((x, y))
        if len(coords) >= 2:
            parts.append('<polyline fill="none" stroke="{}" stroke-width="2.5" points="{}"/>'.format(color, " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)))
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        lx = left + 16 + (ridx % 2) * 210
        ly = top + plot_h + 48 + (ridx // 2) * 20
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+32}" y="{ly+4}" font-size="13" font-family="Arial">{html.escape(resolution)}</text>')
    failed = [row for row in rows if row["state"] == state and not row["success"]]
    for row in failed:
        if row.get("status") in {"cuda_oom", "skipped_after_oom"} and row.get("batch"):
            x = _scale(int(row["batch"]), x_min, x_max, left, left + plot_w)
            parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#C00000" stroke-dasharray="4 4" opacity="0.35"/>')
    parts.append('</svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")


def write_csv(rows: list[dict[str, Any]], output: Path) -> None:
    fields = ["state", "resolution", "batch", "status", "success", "peak_hbm_gib", "throughput_images_per_s", "latency_s", "rpc_count", "rpc_roundtrip_total_s"]
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (str(r["state"]), str(r["resolution"]), int(r["batch"]))):
            writer.writerow({key: row.get(key) for key in fields})


def write_md(rows: list[dict[str, Any]], output: Path, figure_dir: Path, prefix: str) -> None:
    lines = [
        f"# Resolution/Batch Four-State Matrix — {prefix}",
        "",
        "All numeric rows below are parsed from real `result.json` artifacts. Missing rows are not interpolated.",
        "",
        "| State | Resolution | B | Status | Peak HBM (GiB) | Throughput (image/s) | Latency (s) | Edge RPCs | Edge RPC roundtrip (s) |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    def fmt(value: Any, digits: int = 3) -> str:
        if value is None or value == "":
            return "NOT MEASURED"
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, (int, float)):
            return f"{value:.{digits}f}"
        return str(value)
    for row in sorted(rows, key=lambda r: (str(r["state"]), str(r["resolution"]), int(r["batch"]))):
        lines.append(
            "| {state} | {resolution} | {batch} | {status} | {hbm} | {thr} | {lat} | {rpc} | {rpc_s} |".format(
                state=STATE_LABELS.get(str(row["state"]), str(row["state"])),
                resolution=row["resolution"], batch=row["batch"], status=row["status"],
                hbm=fmt(row.get("peak_hbm_gib")), thr=fmt(row.get("throughput_images_per_s"), 5), lat=fmt(row.get("latency_s"), 3),
                rpc=fmt(row.get("rpc_count"), 0), rpc_s=fmt(row.get("rpc_roundtrip_total_s"), 3),
            )
        )
    lines += ["", "## Figures", ""]
    for state in STATE_LABELS:
        for stem in ("hbm", "throughput", "latency"):
            path = figure_dir / f"{prefix}_{state}_{stem}.svg"
            lines.append(f"- `{path.relative_to(ROOT)}`")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--states", default="base,warm,cold,edge_remote")
    parser.add_argument("--output-stem", required=True)
    args = parser.parse_args()
    rows = [row_metric(row) for row in read_status(args.prefix)]
    out_dir = ROOT / "results" / "summary"
    fig_dir = out_dir / "figures"
    states = [state.strip() for state in args.states.split(",") if state.strip()]
    for state in states:
        plot_one(rows, state, "peak_hbm_gib", "Peak HBM (GiB)", fig_dir / f"{args.output_stem}_{state}_hbm.svg")
        plot_one(rows, state, "throughput_images_per_s", "Throughput (image/s)", fig_dir / f"{args.output_stem}_{state}_throughput.svg")
        plot_one(rows, state, "latency_s", "Burst latency (s)", fig_dir / f"{args.output_stem}_{state}_latency.svg")
    write_csv(rows, out_dir / f"{args.output_stem}.csv")
    write_md(rows, out_dir / f"{args.output_stem}.md", fig_dir, args.output_stem)
    print(out_dir / f"{args.output_stem}.md")


if __name__ == "__main__":
    main()
