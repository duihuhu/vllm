#!/usr/bin/env python3
"""Analyze which edge LoRA residual calls can be safely coalesced."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEPENDENCY_ORDER = [
    "attention_input",
    "attention_output",
    "mlp_input",
    "mlp_output",
]


DEPENDENCY_REASONS = {
    "attention_input": (
        "qkv residual must be applied before q/k/v split, q/k norm, rope, "
        "and attention."),
    "attention_output": (
        "o_proj residual must be applied before the attention block returns "
        "to the decoder layer residual path."),
    "mlp_input": (
        "gate_up residual must be applied before SiLU-and-multiply activation."),
    "mlp_output": (
        "down_proj residual must be applied before the MLP output returns."),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            rows.append(row)
    return rows


def request_ids(row: dict[str, Any]) -> tuple[str, ...]:
    raw_ids = row.get("request_scope_stage_batch_plan_request_ids")
    if isinstance(raw_ids, list):
        return tuple(str(item) for item in raw_ids)
    return ()


def dependency_stage(row: dict[str, Any]) -> str:
    for key in (
        "request_scope_stage_batch_plan_dependency_stage",
        "edge_lora_provider_group_dependency_stage",
    ):
        value = row.get(key)
        if isinstance(value, str):
            return value
    group_id = row.get("edge_lora_provider_group_id")
    if isinstance(group_id, str) and "__" in group_id:
        return group_id.rsplit("__", 1)[-1]
    return "unknown"


def layer_names(row: dict[str, Any]) -> list[str]:
    raw_layers = row.get("request_scope_stage_batch_plan_layer_names")
    if isinstance(raw_layers, list):
        return [str(item) for item in raw_layers]
    layer_name = row.get("layer_name")
    if isinstance(layer_name, str):
        return [layer_name]
    return []


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    provider_rows = [
        row for row in rows
        if isinstance(row.get("provider_roundtrip_ms"), int | float)
    ]
    by_request: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for row in provider_rows:
        by_request.setdefault(request_ids(row), []).append(row)
        by_stage.setdefault(dependency_stage(row), []).append(row)

    request_rows = []
    for ids, req_rows in by_request.items():
        stages = [dependency_stage(row) for row in req_rows]
        request_rows.append({
            "request_ids": list(ids),
            "rows": len(req_rows),
            "stages": stages,
            "unique_stage_count": len(set(stages)),
            "same_request_cross_stage_coalescing_safe": False,
            "reason": (
                "Qwen attention/MLP consumes each residual at a different "
                "dependency point; qkv/o/gate_up/down cannot be delayed and "
                "returned together without changing model semantics."),
        })

    stage_rows = []
    for stage in DEPENDENCY_ORDER + sorted(
            set(by_stage) - set(DEPENDENCY_ORDER)):
        rows_for_stage = by_stage.get(stage, [])
        if not rows_for_stage:
            continue
        requests = sorted({request_ids(row) for row in rows_for_stage})
        stage_rows.append({
            "dependency_stage": stage,
            "rows": len(rows_for_stage),
            "unique_request_count": len(requests),
            "layers": sorted({
                layer for row in rows_for_stage for layer in layer_names(row)
            }),
            "cross_request_same_stage_batching_safe": True,
            "reason": (
                "Batching transport/compute across requests is safe if each "
                "residual is returned to its own request item and no activation "
                "residual is cached or reused across requests."),
            "dependency_reason": DEPENDENCY_REASONS.get(stage, "unknown"),
        })

    return {
        "provider_rows": len(provider_rows),
        "request_count": len(by_request),
        "stage_count": len(by_stage),
        "same_request_cross_stage_coalescing": {
            "safe": False,
            "reason": (
                "Within one Qwen layer, the four LoRA residuals are consumed "
                "at four separate dependency boundaries. A single response for "
                "all four would either arrive too late for qkv/gate_up or would "
                "require predicting later activations."),
        },
        "cross_request_same_stage_batching": {
            "safe": True,
            "reason": (
                "Requests can share one provider operation only as a batch. "
                "The activation and residual tensors remain per request; no "
                "cross-request residual cache is allowed."),
        },
        "scheduler_implication": (
            "The next viable optimization is admission/scheduler batching of "
            "same-stage items across concurrent requests, plus overlap with "
            "cloud work. Single-request qkv/o/gate_up/down one-frame "
            "coalescing is not semantics-safe under exact request-scope quality."),
        "requests": request_rows,
        "stages": stage_rows,
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Request-scope Coalescing Feasibility",
        "",
        f"- provider rows: {result['provider_rows']}",
        f"- request count: {result['request_count']}",
        f"- dependency stage count: {result['stage_count']}",
        "- same-request cross-stage coalescing safe: "
        f"{str(result['same_request_cross_stage_coalescing']['safe']).lower()}",
        "- cross-request same-stage batching safe: "
        f"{str(result['cross_request_same_stage_batching']['safe']).lower()}",
        "",
        "## Main Conclusion",
        "",
        result["scheduler_implication"],
        "",
        "## Dependency Stages",
        "",
        "| stage | rows | unique requests | safe batching | why stage exists |",
        "|---|---:|---:|---|---|",
    ]
    for stage in result["stages"]:
        lines.append(
            f"| {stage['dependency_stage']} | {stage['rows']} | "
            f"{stage['unique_request_count']} | "
            f"{str(stage['cross_request_same_stage_batching_safe']).lower()} | "
            f"{stage['dependency_reason']} |")
    lines.extend([
        "",
        "## Request Rows",
        "",
        "| request | rows | unique stages | same-request cross-stage coalescing |",
        "|---|---:|---:|---|",
    ])
    for item in result["requests"]:
        request = ",".join(item["request_ids"]) or "unknown"
        lines.append(
            f"| {request} | {item['rows']} | {item['unique_stage_count']} | "
            f"{str(item['same_request_cross_stage_coalescing_safe']).lower()} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()

    result = summarize(load_jsonl(args.trace))
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.output_md is not None:
        write_markdown(result, args.output_md)
    print(json.dumps({
        "same_request_cross_stage_safe":
        result["same_request_cross_stage_coalescing"]["safe"],
        "cross_request_same_stage_safe":
        result["cross_request_same_stage_batching"]["safe"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
