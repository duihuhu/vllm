#!/usr/bin/env python3
"""Compose measured motivation data into workload-level policy comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def quality_map(repo: Path) -> dict[str, dict[str, float]]:
    quality_50 = repo / "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json"
    if quality_50.exists():
        rows = load_json(quality_50)["precision"]
        source = "qwen2p5_3b_gsm8k_50"
    else:
        rows = load_json(repo / "precision_policy_quality_summary_20260626.json")[
            "qwen2p5_3b_gsm8k"
        ]
        source = "qwen2p5_3b_gsm8k_10"
    full = next(row for row in rows if row["policy"] == "fp16")
    full_acc = float(full["target_hit_rate"])
    out = {}
    for row in rows:
        acc = float(row["target_hit_rate"])
        out[str(row["policy"])] = {
            "quality_source": source,
            "precision_mix": row.get("precision_mix", {}),
            "task_accuracy": acc,
            "quality_retention": acc / full_acc if full_acc else 0.0,
        }
    return out


def bytes_factor_from_mix(mix: dict[str, int]) -> float:
    total = sum(mix.values())
    if total == 0:
        return 0.0
    weighted = (
        mix.get("fp16", 0) * 1.0
        + mix.get("int8", 0) * 0.5
        + mix.get("int4", 0) * 0.25
    )
    return weighted / total


def find_workload_row(
    rows: list[dict[str, Any]],
    *,
    arrival_rate: float,
    cache_slots: int,
    policy: str,
) -> dict[str, Any]:
    return next(
        row for row in rows
        if float(row["arrival_rate"]) == float(arrival_rate)
        and int(row["cache_slots"]) == int(cache_slots)
        and row["policy"] == policy
    )


def dominated(row: dict[str, Any], rows: list[dict[str, Any]]) -> bool:
    for other in rows:
        if other is row:
            continue
        no_worse = (
            other["slo_ttft_attainment"] >= row["slo_ttft_attainment"]
            and other["quality_retention"] >= row["quality_retention"]
            and other["privacy_exposure"] <= row["privacy_exposure"]
            and other["network_bytes_factor"] <= row["network_bytes_factor"]
            and other["mean_ttft_ms"] <= row["mean_ttft_ms"]
        )
        strictly_better = (
            other["slo_ttft_attainment"] > row["slo_ttft_attainment"]
            or other["quality_retention"] > row["quality_retention"]
            or other["privacy_exposure"] < row["privacy_exposure"]
            or other["network_bytes_factor"] < row["network_bytes_factor"]
            or other["mean_ttft_ms"] < row["mean_ttft_ms"]
        )
        if no_worse and strictly_better:
            return True
    return False


def build_policy_rows(repo: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    q = quality_map(repo)
    batch1 = load_json(repo / args.batch1_json)["rows"]
    batch4 = load_json(repo / args.batch4_json)["rows"]

    def workload(
        source_rows: list[dict[str, Any]],
        arrival_rate: float,
        cache_slots: int,
        cache_policy: str,
    ) -> dict[str, Any]:
        return find_workload_row(
            source_rows,
            arrival_rate=arrival_rate,
            cache_slots=cache_slots,
            policy=cache_policy,
        )

    rows = []

    def add(
        *,
        policy: str,
        baseline_type: str,
        workload_row: dict[str, Any] | None,
        precision_policy: str,
        privacy_exposure: float,
        network_bytes_factor: float,
        notes: str,
    ) -> None:
        qrow = q[precision_policy]
        if workload_row is None:
            mean_ttft = args.cloud_ttft_ms
            p95_ttft = args.cloud_ttft_ms
            p95_queue = 0.0
            cache_hit = 1.0
            worker_util = 0.0
            slo = 1.0 if mean_ttft <= args.ttft_slo_ms else 0.0
        else:
            mean_ttft = float(workload_row["mean_ttft_ms"])
            p95_ttft = float(workload_row["p95_ttft_ms"])
            p95_queue = float(workload_row["p95_queue_ms"])
            cache_hit = float(workload_row["hit_rate"])
            worker_util = float(workload_row["edge_worker_utilization"])
            slo = float(workload_row["slo_ttft_attainment"])
        rows.append({
            "policy": policy,
            "baseline_type": baseline_type,
            "arrival_rate": args.arrival_rate,
            "cache_slots": (
                int(workload_row["cache_slots"]) if workload_row is not None else None
            ),
            "cache_policy": (
                str(workload_row["policy"]) if workload_row is not None else "cloud"
            ),
            "precision_policy": precision_policy,
            "mean_ttft_ms": mean_ttft,
            "p95_ttft_ms": p95_ttft,
            "p95_queue_ms": p95_queue,
            "slo_ttft_attainment": slo,
            "task_accuracy": qrow["task_accuracy"],
            "quality_retention": qrow["quality_retention"],
            "quality_source": qrow["quality_source"],
            "precision_mix": qrow["precision_mix"],
            "privacy_exposure": privacy_exposure,
            "network_bytes_factor": network_bytes_factor,
            "cache_hit_rate": cache_hit,
            "edge_worker_utilization": worker_util,
            "notes": notes,
        })

    add(
        policy="no_lora",
        baseline_type="quality_lower_bound",
        workload_row=None,
        precision_policy="none",
        privacy_exposure=0.0,
        network_bytes_factor=0.0,
        notes="No adapter; uses 3B GSM8K base accuracy.",
    )
    add(
        policy="all_cloud_full_lora",
        baseline_type="privacy_upper_risk_bound",
        workload_row=None,
        precision_policy="fp16",
        privacy_exposure=1.0,
        network_bytes_factor=0.0,
        notes="Full LoRA visible to cloud; optimistic cloud latency proxy.",
    )
    add(
        policy="edge_no_cache_int8_batch1",
        baseline_type="cache_unaware",
        workload_row=workload(batch1, args.arrival_rate, args.cache_slots, "no_cache"),
        precision_policy="int8",
        privacy_exposure=0.0,
        network_bytes_factor=0.5,
        notes="Edge-owned LoRA, INT8 transport, no cache, no batching.",
    )
    add(
        policy="edge_lru_int8_batch1",
        baseline_type="cache_only",
        workload_row=workload(batch1, args.arrival_rate, args.cache_slots, "lru"),
        precision_policy="int8",
        privacy_exposure=0.0,
        network_bytes_factor=0.5,
        notes="LRU cache only; no batching.",
    )
    add(
        policy="edge_hot_prefetch_int8_batch1",
        baseline_type="cache_only",
        workload_row=workload(
            batch1, args.arrival_rate, args.cache_slots, "static_hot_prefetch"),
        precision_policy="int8",
        privacy_exposure=0.0,
        network_bytes_factor=0.5,
        notes="Hot prefetch cache only; no batching.",
    )
    add(
        policy="edge_hot_prefetch_int8_batch4",
        baseline_type="cache_batching",
        workload_row=workload(
            batch4, args.arrival_rate, args.cache_slots, "static_hot_prefetch"),
        precision_policy="int8",
        privacy_exposure=0.0,
        network_bytes_factor=0.5,
        notes="Hot prefetch plus effective multi-LoRA batch size 4.",
    )
    add(
        policy="edge_hot_prefetch_int4_batch4",
        baseline_type="aggressive_precision",
        workload_row=workload(
            batch4, args.arrival_rate, args.cache_slots, "static_hot_prefetch"),
        precision_policy="int4",
        privacy_exposure=0.0,
        network_bytes_factor=0.25,
        notes="Aggressive INT4 compression; quality-risk baseline.",
    )
    add(
        policy="ours_cache_batch_precision",
        baseline_type="unified_scheduler_proxy",
        workload_row=workload(
            batch4, args.arrival_rate, args.cache_slots, "static_hot_prefetch"),
        precision_policy=(
            "sensitivity_balanced"
            if "sensitivity_balanced" in q else "random_mixed"
        ),
        privacy_exposure=0.0,
        network_bytes_factor=bytes_factor_from_mix(
            q.get("sensitivity_balanced", q["random_mixed"])["precision_mix"]
        ),
        notes=(
            "Proxy for cache-aware + batching-aware + sensitivity-balanced "
            "mixed precision scheduler."
        ),
    )

    for row in rows:
        row["pareto_score"] = (
            row["slo_ttft_attainment"]
            * row["quality_retention"]
            * (1.0 - row["privacy_exposure"])
            / max(row["network_bytes_factor"], 0.125)
        )
    for row in rows:
        row["dominated"] = dominated(row, rows)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    private_rows = [
        row for row in rows
        if row["privacy_exposure"] == 0.0
    ]
    private_lora_rows = [
        row for row in private_rows
        if row["policy"] != "no_lora"
    ]
    best_slo = max(private_rows, key=lambda row: row["slo_ttft_attainment"])
    best_lora_slo = max(
        private_lora_rows,
        key=lambda row: (
            row["slo_ttft_attainment"],
            row["quality_retention"],
            -row["network_bytes_factor"],
        ),
    )
    best_quality_private = max(
        private_lora_rows,
        key=lambda row: (
            row["quality_retention"],
            row["slo_ttft_attainment"],
            -row["network_bytes_factor"],
        ),
    )
    private_lora_frontier = [
        row for row in private_lora_rows
        if not row["dominated"]
    ]
    best_pareto_score = max(
        private_lora_frontier,
        key=lambda row: row["pareto_score"],
    )
    frontier = [
        row["policy"] for row in rows
        if not row["dominated"]
    ]
    return {
        "best_any_private_slo_policy": best_slo["policy"],
        "best_any_private_slo": best_slo["slo_ttft_attainment"],
        "best_private_lora_slo_policy": best_lora_slo["policy"],
        "best_private_lora_slo": best_lora_slo["slo_ttft_attainment"],
        "best_private_lora_quality_policy": best_quality_private["policy"],
        "best_private_lora_quality_retention": (
            best_quality_private["quality_retention"]
        ),
        "best_private_lora_pareto_score_policy": best_pareto_score["policy"],
        "best_private_lora_pareto_score": best_pareto_score["pareto_score"],
        "non_dominated_policies": frontier,
        "mean_private_slo": mean(
            row["slo_ttft_attainment"] for row in private_rows
        ),
        "mean_private_lora_slo": mean(
            row["slo_ttft_attainment"] for row in private_lora_rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="multiLora/experiments")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--batch1-json",
        default="workload_cache_scheduler_sweep_512mb_batch1_20260626.json",
    )
    parser.add_argument(
        "--batch4-json",
        default="workload_cache_scheduler_sweep_512mb_batch4_20260626.json",
    )
    parser.add_argument("--arrival-rate", type=float, default=8.0)
    parser.add_argument("--cache-slots", type=int, default=128)
    parser.add_argument("--ttft-slo-ms", type=float, default=120.0)
    parser.add_argument("--cloud-ttft-ms", type=float, default=25.0)
    args = parser.parse_args()

    repo = Path(args.repo)
    rows = build_policy_rows(repo, args)
    result = {
        "benchmark": "unified_policy_pareto_sim",
        "scenario": {
            "arrival_rate": args.arrival_rate,
            "cache_slots": args.cache_slots,
            "adapter_mb": 512,
            "ttft_slo_ms": args.ttft_slo_ms,
            "quality_source": (
                "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json"
                if (repo / "qwen2p5_3b_gsm8k_50_quality_summary_20260626.json").exists()
                else "precision_policy_quality_summary_20260626.json"
            ),
            "workload_source": [
                args.batch1_json,
                args.batch4_json,
            ],
        },
        "rows": rows,
        "summary": summarize(rows),
        "caveat": (
            "This is a workload-level proxy composed from measured components, "
            "not a final end-to-end serving measurement."
        ),
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": args.output,
        "rows": len(rows),
        "frontier": result["summary"]["non_dominated_policies"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
