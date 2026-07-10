#!/usr/bin/env python3
"""Fit a lightweight cost model from overlay and localhost replay data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


POLICIES = ["fixed_int8", "fixed_int4", "ours_dynamic"]
BITS_PER_BYTE = 8.0
KB = 1024.0


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rows_by_key(rows: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    return {(int(row["batch"]), str(row["policy"])): row for row in rows}


def local_rows(localhost: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in localhost["rows"]:
        summary = row["summary"]
        rows.append({
            "batch": int(row["batch"]),
            "policy": str(row["policy"]),
            "mean_roundtrip_ms": float(summary["mean_roundtrip_ms"]),
            "p95_roundtrip_ms": float(summary["p95_roundtrip_ms"]),
            "mean_compute_ms": float(summary["mean_compute_ms"]),
            "mean_activation_bytes": float(summary["mean_activation_bytes"]),
            "mean_delta_bytes": float(summary["mean_delta_bytes"]),
            "wire_dtype_counts": summary["wire_dtype_counts"],
        })
    return rows


def overlay_rows(batch_sweep: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in batch_sweep["rows"]:
        rows.append({
            "batch": int(row["batch"]),
            "policy": str(row["policy"]),
            "mean_roundtrip_ms": float(row["mean_roundtrip_ms"]),
            "p95_roundtrip_ms": float(row["p95_roundtrip_ms"]),
            "mean_compute_ms": float(row["mean_compute_ms"]),
            "mean_activation_bytes": float(row["mean_activation_bytes"]),
            "mean_delta_bytes": float(row["mean_delta_bytes"]),
            "wire_dtype_counts": row["wire_dtype_counts"],
        })
    return rows


def fit_line(points: list[tuple[float, float]]) -> dict[str, float]:
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    x_bar = mean(xs)
    y_bar = mean(ys)
    denom = sum((x - x_bar) ** 2 for x in xs)
    slope = (
        sum((x - x_bar) * (y - y_bar) for x, y in points) / denom
        if denom
        else 0.0
    )
    intercept = y_bar - slope * x_bar
    pred = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return {
        "intercept_ms": intercept,
        "slope_ms_per_byte": slope,
        "slope_ms_per_kb": slope * 1024.0,
        "r2": r2,
    }


def model_rows(overlay: list[dict[str, Any]],
               localhost: list[dict[str, Any]]) -> list[dict[str, Any]]:
    local = rows_by_key(localhost)
    rows = []
    for row in overlay:
        key = (row["batch"], row["policy"])
        local_row = local[key]
        network_gap = row["mean_roundtrip_ms"] - local_row["mean_roundtrip_ms"]
        rows.append({
            "batch": row["batch"],
            "policy": row["policy"],
            "activation_bytes": row["mean_activation_bytes"],
            "delta_bytes": row["mean_delta_bytes"],
            "total_payload_bytes": (
                row["mean_activation_bytes"] + row["mean_delta_bytes"]
            ),
            "overlay_mean_rtt_ms": row["mean_roundtrip_ms"],
            "localhost_mean_rtt_ms": local_row["mean_roundtrip_ms"],
            "local_compute_ms": local_row["mean_compute_ms"],
            "network_plus_transfer_ms": network_gap,
            "wire_dtype_counts": row["wire_dtype_counts"],
        })
    return rows


def policy_choice_curve(
    *,
    rows: list[dict[str, Any]],
    local: dict[tuple[int, str], dict[str, Any]],
    network_profiles: list[dict[str, float | str]],
) -> list[dict[str, Any]]:
    out = []
    for batch in sorted({int(row["batch"]) for row in rows}):
        for profile in network_profiles:
            base_rtt_ms = float(profile["base_rtt_ms"])
            slope = float(profile["transfer_slope_ms_per_byte"])
            candidates = []
            for policy in POLICIES:
                row = next(r for r in rows if r["batch"] == batch
                           and r["policy"] == policy)
                local_row = local[(batch, policy)]
                predicted = (
                    base_rtt_ms
                    + slope * row["total_payload_bytes"]
                    + local_row["mean_roundtrip_ms"]
                )
                candidates.append({
                    "policy": policy,
                    "predicted_ms": predicted,
                    "payload_bytes": row["total_payload_bytes"],
                    "local_ms": local_row["mean_roundtrip_ms"],
                })
            best = min(candidates, key=lambda item: item["predicted_ms"])
            out.append({
                "batch": batch,
                "network_profile": str(profile["name"]),
                "base_rtt_ms": base_rtt_ms,
                "transfer_slope_ms_per_kb": slope * KB,
                "best_policy": best["policy"],
                "best_predicted_ms": best["predicted_ms"],
                "candidates": candidates,
            })
    return out


def slope_from_mbps(mbps: float) -> float:
    return BITS_PER_BYTE * 1000.0 / (mbps * 1_000_000.0)


def network_profiles(overlay_slope_ms_per_byte: float) -> list[dict[str, float | str]]:
    return [
        {
            "name": "localhost_no_transfer",
            "base_rtt_ms": 0.0,
            "transfer_slope_ms_per_byte": 0.0,
        },
        {
            "name": "lan_10gbe_0p1ms",
            "base_rtt_ms": 0.1,
            "transfer_slope_ms_per_byte": slope_from_mbps(10_000.0),
        },
        {
            "name": "lan_1gbe_0p5ms",
            "base_rtt_ms": 0.5,
            "transfer_slope_ms_per_byte": slope_from_mbps(1_000.0),
        },
        {
            "name": "edge_wifi_200mbps_5ms",
            "base_rtt_ms": 5.0,
            "transfer_slope_ms_per_byte": slope_from_mbps(200.0),
        },
        {
            "name": "overlay_fit_57ms",
            "base_rtt_ms": 57.0,
            "transfer_slope_ms_per_byte": overlay_slope_ms_per_byte,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sweep", required=True, type=Path)
    parser.add_argument("--localhost-suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    overlay = overlay_rows(load_json(args.batch_sweep))
    localhost = local_rows(load_json(args.localhost_suite))
    rows = model_rows(overlay, localhost)

    transfer_points = [
        (row["total_payload_bytes"], row["network_plus_transfer_ms"])
        for row in rows
    ]
    transfer_fit = fit_line(transfer_points)
    local = rows_by_key(localhost)
    profiles = network_profiles(transfer_fit["slope_ms_per_byte"])
    choice_curve = policy_choice_curve(
        rows=rows,
        local=local,
        network_profiles=profiles,
    )

    result = {
        "benchmark": "remote_lora_cost_model",
        "date": "2026-06-26",
        "sources": {
            "batch_sweep": str(args.batch_sweep),
            "localhost_suite": str(args.localhost_suite),
        },
        "model": {
            "latency_formula": (
                "remote_ms = base_rtt_ms + transfer_slope * "
                "(activation_bytes + delta_bytes) + local_worker_ms"
            ),
            "transfer_fit": transfer_fit,
            "network_profiles": profiles,
            "note": (
                "This is a lightweight explanatory fit over 9 replay points. "
                "It should guide scheduler design, not replace full network "
                "profiling."
            ),
        },
        "rows": rows,
        "policy_choice_curve": choice_curve,
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "transfer_ms_per_kb": transfer_fit["slope_ms_per_kb"],
        "intercept_ms": transfer_fit["intercept_ms"],
        "r2": transfer_fit["r2"],
    }, sort_keys=True))
    for item in choice_curve:
        print(json.dumps({
            "batch": item["batch"],
            "network_profile": item["network_profile"],
            "best_policy": item["best_policy"],
            "best_predicted_ms": item["best_predicted_ms"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()
