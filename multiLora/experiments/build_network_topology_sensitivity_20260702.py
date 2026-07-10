#!/usr/bin/env python3
"""Project measured serving results under different user/network topologies."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

OUT_JSON = EXP / "network_topology_sensitivity_20260702.json"
OUT_MD = EXP / "network_topology_sensitivity_20260702.md"

TTFT_SLO_MS = 200.0
TPOT_SLO_MS = 120.0

RUNS = {
    48: {
        "all_cloud_hot": EXP / (
            "openai_8016_bounded_v6_pressure_a10_all_cloud_hot_"
            "r48_t32_20260702.json"
        ),
        "all_cloud_cache_limited": EXP / (
            "openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_"
            "r48_t32_20260702.json"
        ),
        "ours_edge_owned": EXP / (
            "openai_8016_bounded_v6_pressure_a10_ours_edge_owned_"
            "r48_t32_20260702.json"
        ),
    },
    64: {
        "all_cloud_hot": EXP / (
            "openai_8016_bounded_v6_pressure_a10_all_cloud_hot_"
            "r64_t32_20260702.json"
        ),
        "all_cloud_cache_limited": EXP / (
            "openai_8016_bounded_v6_pressure_a10_all_cloud_cache_limited_"
            "r64_t32_20260702.json"
        ),
        "ours_edge_owned": EXP / (
            "openai_8016_bounded_v6_pressure_a10_ours_edge_owned_"
            "r64_t32_20260702.json"
        ),
    },
}

PROFILES = [
    {
        "name": "same_region_good",
        "user_cloud_rtt_ms": 10.0,
        "user_edge_rtt_ms": 2.0,
        "edge_cloud_rtt_ms": 10.0,
        "notes": "User, edge gateway, and cloud are all close.",
    },
    {
        "name": "current_overlay_like",
        "user_cloud_rtt_ms": 60.0,
        "user_edge_rtt_ms": 2.0,
        "edge_cloud_rtt_ms": 57.44,
        "notes": "Close to the measured 5090->Jetson overlay RTT.",
    },
    {
        "name": "mobile_user_edge_gateway",
        "user_cloud_rtt_ms": 80.0,
        "user_edge_rtt_ms": 5.0,
        "edge_cloud_rtt_ms": 30.0,
        "notes": "User is closer to edge; edge has better cloud backhaul.",
    },
    {
        "name": "cloud_near_user_edge_far",
        "user_cloud_rtt_ms": 10.0,
        "user_edge_rtt_ms": 5.0,
        "edge_cloud_rtt_ms": 80.0,
        "notes": "Cloud is close to user, but edge-cloud link is poor.",
    },
    {
        "name": "remote_cloud_local_edge",
        "user_cloud_rtt_ms": 120.0,
        "user_edge_rtt_ms": 2.0,
        "edge_cloud_rtt_ms": 30.0,
        "notes": "Remote cloud from user, local edge gateway with good backhaul.",
    },
]

GRID_USER_CLOUD = [10.0, 30.0, 60.0, 100.0]
GRID_USER_EDGE = [1.0, 5.0, 20.0]
GRID_EDGE_CLOUD = [10.0, 30.0, 60.0, 100.0]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def projected_summary(
    data: dict[str, Any],
    *,
    added_front_rtt_ms: float,
) -> dict[str, Any]:
    rows = [row for row in data["rows"] if row.get("success")]
    projected_ttft = [
        float(row["total_ttft_ms"]) + added_front_rtt_ms
        for row in rows
    ]
    projected_e2e = [
        float(row["total_e2e_ms"]) + added_front_rtt_ms
        for row in rows
    ]
    tpot = [float(row.get("effective_tpot_ms", row["tpot_ms"])) for row in rows]
    first_arrival = min(float(row["scheduled_arrival_s"]) for row in rows)
    last_finish = max(
        float(row["scheduled_arrival_s"])
        + (float(row["total_e2e_ms"]) + added_front_rtt_ms) / 1000.0
        for row in rows
    )
    duration_s = max(last_finish - first_arrival, 1e-9)
    slo_hits = [
        idx for idx, ttft in enumerate(projected_ttft)
        if ttft <= TTFT_SLO_MS and tpot[idx] <= TPOT_SLO_MS
    ]
    throughput = len(rows) / duration_s
    slo = len(slo_hits) / max(len(rows), 1)
    return {
        "completed": len(rows),
        "requests": int(data["summary"]["requests"]),
        "added_front_rtt_ms": added_front_rtt_ms,
        "mean_ttft_ms": mean(projected_ttft) if projected_ttft else 0.0,
        "p95_ttft_ms": percentile(projected_ttft, 95),
        "mean_tpot_ms": mean(tpot) if tpot else 0.0,
        "p95_tpot_ms": percentile(tpot, 95),
        "mean_e2e_ms": mean(projected_e2e) if projected_e2e else 0.0,
        "p95_e2e_ms": percentile(projected_e2e, 95),
        "throughput_req_s": throughput,
        "slo_attainment": slo,
        "slo_goodput_req_s": throughput * slo,
        "cloud_memory_gib": float(
            data["summary"]["estimated_cloud_total_memory_gib"]),
        "edge_adapter_memory_gib": float(
            data["summary"]["estimated_edge_adapter_memory_gib"]),
        "privacy_exposure": float(data["summary"]["privacy_exposure"]),
    }


def profile_rows_for_rate(
    rate: int,
    loaded: dict[str, dict[str, Any]],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    user_cloud = float(profile["user_cloud_rtt_ms"])
    user_edge = float(profile["user_edge_rtt_ms"])
    edge_cloud = float(profile["edge_cloud_rtt_ms"])
    edge_front = user_edge + edge_cloud
    rows = []
    specs = [
        ("all_cloud_hot_direct", "all_cloud_hot", user_cloud),
        ("all_cloud_cache_limited_direct", "all_cloud_cache_limited", user_cloud),
        ("ours_cloud_fronted", "ours_edge_owned", user_cloud),
        ("ours_edge_fronted", "ours_edge_owned", edge_front),
    ]
    for projected_mode, source_mode, added_rtt in specs:
        summary = projected_summary(
            loaded[source_mode],
            added_front_rtt_ms=added_rtt,
        )
        rows.append({
            "rate": rate,
            "profile": profile["name"],
            "projected_mode": projected_mode,
            "source_mode": source_mode,
            "front_rtt_model": (
                "user_cloud_rtt"
                if projected_mode != "ours_edge_fronted"
                else "user_edge_rtt + edge_cloud_rtt"
            ),
            **summary,
        })
    return rows


def compare(rows: list[dict[str, Any]], left: str,
            right: str) -> dict[str, Any]:
    lhs = next(row for row in rows if row["projected_mode"] == left)
    rhs = next(row for row in rows if row["projected_mode"] == right)
    return {
        "left": left,
        "right": right,
        "delta_p95_ttft_ms": lhs["p95_ttft_ms"] - rhs["p95_ttft_ms"],
        "delta_p95_e2e_ms": lhs["p95_e2e_ms"] - rhs["p95_e2e_ms"],
        "delta_throughput_req_s": (
            lhs["throughput_req_s"] - rhs["throughput_req_s"]),
        "delta_slo_goodput_req_s": (
            lhs["slo_goodput_req_s"] - rhs["slo_goodput_req_s"]),
    }


def build_grid_summary(loaded_by_rate: dict[int, dict[str, dict[str, Any]]]
                       ) -> list[dict[str, Any]]:
    summary_rows = []
    for rate, loaded in loaded_by_rate.items():
        total = 0
        edge_front_beats_hot_ttft = 0
        edge_front_beats_hot_e2e = 0
        edge_front_beats_cache_ttft = 0
        edge_front_beats_cache_e2e = 0
        edge_front_beats_cache_goodput = 0
        cloud_front_beats_hot_ttft = 0
        for user_cloud in GRID_USER_CLOUD:
            for user_edge in GRID_USER_EDGE:
                for edge_cloud in GRID_EDGE_CLOUD:
                    profile = {
                        "name": "grid",
                        "user_cloud_rtt_ms": user_cloud,
                        "user_edge_rtt_ms": user_edge,
                        "edge_cloud_rtt_ms": edge_cloud,
                    }
                    rows = profile_rows_for_rate(rate, loaded, profile)
                    by_mode = {
                        row["projected_mode"]: row
                        for row in rows
                    }
                    edge = by_mode["ours_edge_fronted"]
                    cloud = by_mode["ours_cloud_fronted"]
                    hot = by_mode["all_cloud_hot_direct"]
                    cache = by_mode["all_cloud_cache_limited_direct"]
                    total += 1
                    edge_front_beats_hot_ttft += int(
                        edge["p95_ttft_ms"] < hot["p95_ttft_ms"])
                    edge_front_beats_hot_e2e += int(
                        edge["p95_e2e_ms"] < hot["p95_e2e_ms"])
                    edge_front_beats_cache_ttft += int(
                        edge["p95_ttft_ms"] < cache["p95_ttft_ms"])
                    edge_front_beats_cache_e2e += int(
                        edge["p95_e2e_ms"] < cache["p95_e2e_ms"])
                    edge_front_beats_cache_goodput += int(
                        edge["slo_goodput_req_s"]
                        > cache["slo_goodput_req_s"])
                    cloud_front_beats_hot_ttft += int(
                        cloud["p95_ttft_ms"] < hot["p95_ttft_ms"])
        summary_rows.append({
            "rate": rate,
            "grid_points": total,
            "edge_front_p95_ttft_wins_vs_hot": edge_front_beats_hot_ttft,
            "edge_front_p95_e2e_wins_vs_hot": edge_front_beats_hot_e2e,
            "edge_front_p95_ttft_wins_vs_cache_limited": (
                edge_front_beats_cache_ttft),
            "edge_front_p95_e2e_wins_vs_cache_limited": (
                edge_front_beats_cache_e2e),
            "edge_front_slo_goodput_wins_vs_cache_limited": (
                edge_front_beats_cache_goodput),
            "cloud_front_p95_ttft_wins_vs_hot": cloud_front_beats_hot_ttft,
        })
    return summary_rows


def mode_label(mode: str) -> str:
    return {
        "all_cloud_hot_direct": "all-cloud hot direct",
        "all_cloud_cache_limited_direct": "cache-limited cloud direct",
        "ours_cloud_fronted": "ours cloud-fronted",
        "ours_edge_fronted": "ours edge-fronted",
    }[mode]


def main() -> None:
    loaded_by_rate = {
        rate: {mode: load(path) for mode, path in paths.items()}
        for rate, paths in RUNS.items()
    }
    profile_rows = []
    comparisons = []
    for rate, loaded in loaded_by_rate.items():
        for profile in PROFILES:
            rows = profile_rows_for_rate(rate, loaded, profile)
            profile_rows.extend(rows)
            comparisons.append({
                "rate": rate,
                "profile": profile["name"],
                "ours_edge_fronted_vs_hot": compare(
                    rows, "ours_edge_fronted", "all_cloud_hot_direct"),
                "ours_edge_fronted_vs_cache_limited": compare(
                    rows,
                    "ours_edge_fronted",
                    "all_cloud_cache_limited_direct",
                ),
                "ours_cloud_fronted_vs_hot": compare(
                    rows, "ours_cloud_fronted", "all_cloud_hot_direct"),
                "ours_cloud_fronted_vs_cache_limited": compare(
                    rows,
                    "ours_cloud_fronted",
                    "all_cloud_cache_limited_direct",
                ),
            })

    result = {
        "date": "2026-07-02",
        "experiment": "network_topology_sensitivity",
        "boundary": (
            "Projection over measured localhost OpenAI serving runs. It adds "
            "front-door RTT for user/cloud or user/edge/cloud topology. It does "
            "not re-measure WAN links and does not rescale provider residual "
            "RPC cost; this is most appropriate for warmed/bounded cache paths "
            "where provider RPC is mostly off the foreground critical path."
        ),
        "source_runs": {
            str(rate): {mode: rel(path) for mode, path in paths.items()}
            for rate, paths in RUNS.items()
        },
        "slo": {
            "ttft_ms": TTFT_SLO_MS,
            "tpot_ms": TPOT_SLO_MS,
        },
        "profiles": PROFILES,
        "profile_rows": profile_rows,
        "comparisons": comparisons,
        "grid": {
            "user_cloud_rtt_ms": GRID_USER_CLOUD,
            "user_edge_rtt_ms": GRID_USER_EDGE,
            "edge_cloud_rtt_ms": GRID_EDGE_CLOUD,
            "summary": build_grid_summary(loaded_by_rate),
        },
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Network Topology Sensitivity（2026-07-02）",
        "",
        "## Scope",
        "",
        (
            "这份实验不是新的 WAN 在线测量，而是在 `r48/r64, max_tokens=32` "
            "真实 serving 结果上，额外加入不同入口网络 RTT，回答：用户到 Jetson "
            "和用户到 cloud 延迟不同时，端到端 TTFT/e2e 如何变化。"
        ),
        "",
        "两种 ours 入口模型：",
        "",
        "- `ours cloud-fronted`：用户仍然直接请求 cloud API；网络入口 RTT 与 all-cloud 相同。",
        "- `ours edge-fronted`：用户先请求本地/边缘 Jetson gateway，再由 Jetson 请求 cloud base；入口 RTT 近似为 `user->Jetson RTT + Jetson->cloud RTT`。",
        "",
        "边界：当前 projection 不重新缩放 provider residual RPC RTT；它最适合解释 bounded/warmed cache path，因为前台 provider RPC 已基本被 cache/reuse/bounded guard 移出 critical path。",
        "",
        "## Profiles",
        "",
        "| profile | user-cloud RTT | user-edge RTT | edge-cloud RTT | note |",
        "|---|---:|---:|---:|---|",
    ]
    for profile in PROFILES:
        lines.append(
            f"| {profile['name']} | "
            f"{f2(profile['user_cloud_rtt_ms'])} ms | "
            f"{f2(profile['user_edge_rtt_ms'])} ms | "
            f"{f2(profile['edge_cloud_rtt_ms'])} ms | "
            f"{profile['notes']} |"
        )
    lines.extend([
        "",
        "## Projected Results",
        "",
        "| rate | profile | mode | p95 TTFT | p95 e2e | throughput | SLO | SLO-goodput |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    selected = [
        "current_overlay_like",
        "mobile_user_edge_gateway",
        "cloud_near_user_edge_far",
        "remote_cloud_local_edge",
    ]
    for row in profile_rows:
        if row["profile"] not in selected:
            continue
        lines.append(
            f"| {row['rate']} | {row['profile']} | "
            f"{mode_label(row['projected_mode'])} | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['slo_goodput_req_s'])} req/s |"
        )

    lines.extend([
        "",
        "## Grid Summary",
        "",
        (
            "Grid 扫描 `user-cloud RTT=[10,30,60,100] ms`、"
            "`user-edge RTT=[1,5,20] ms`、`edge-cloud RTT=[10,30,60,100] ms`，"
            "共 48 个拓扑点。"
        ),
        "",
        "| rate | edge-front TTFT wins vs hot | edge-front e2e wins vs hot | edge-front TTFT wins vs cache | edge-front e2e wins vs cache | edge-front SLO-goodput wins vs cache | cloud-front TTFT wins vs hot |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["grid"]["summary"]:
        total = row["grid_points"]
        lines.append(
            f"| {row['rate']} | "
            f"{row['edge_front_p95_ttft_wins_vs_hot']}/{total} | "
            f"{row['edge_front_p95_e2e_wins_vs_hot']}/{total} | "
            f"{row['edge_front_p95_ttft_wins_vs_cache_limited']}/{total} | "
            f"{row['edge_front_p95_e2e_wins_vs_cache_limited']}/{total} | "
            f"{row['edge_front_slo_goodput_wins_vs_cache_limited']}/{total} | "
            f"{row['cloud_front_p95_ttft_wins_vs_hot']}/{total} |"
        )

    lines.extend([
        "",
        "## Reading",
        "",
        (
            "- `ours cloud-fronted` 与 all-cloud 使用同一个 user-cloud RTT，所以网络拓扑不会让它额外获得入口延迟优势；它的优势仍主要来自 edge-owned adapter、cloud memory 和 cache-limited baseline。"
        ),
        (
            "- `ours edge-fronted` 只有在 `user->Jetson + Jetson->cloud` 小于直接 `user->cloud`，或者 cloud cache-limited tail 很大时，才会在端到端 TTFT/e2e 上进一步放大优势。"
        ),
        (
            "- 如果 cloud 很靠近用户而 Jetson-cloud 链路很差，edge-fronted 反而会增加入口延迟；这种拓扑下不应 claim latency 优势，只能保留 privacy/deployment/cost claim。"
        ),
        (
            "- r64/t32 grid 中，edge-fronted 对 hot-cache 的 p95 TTFT 只在部分拓扑获胜，但对 cache-limited cloud 的 TTFT/e2e/SLO-goodput 几乎全面获胜。这说明最终论文表述应把 hot-cache 作为上界，把 cache-limited/multi-adapter working-set 作为主要胜出场景。"
        ),
        "",
        "## Boundary",
        "",
        result["boundary"],
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "profile_rows": len(profile_rows),
        "grid_points_per_rate": (
            len(GRID_USER_CLOUD) * len(GRID_USER_EDGE)
            * len(GRID_EDGE_CLOUD)
        ),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
