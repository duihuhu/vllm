#!/usr/bin/env python3
"""Evaluate target hits for TPOT every-N runs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prompts(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        target = row.get("target_text", row.get("target"))
        if target is None:
            raise ValueError(f"missing target/target_text in {path}: {row}")
        rows.append({
            "prompt": str(row["prompt"]),
            "target": str(target),
            "match": str(row.get("match", "number")),
        })
    if not rows:
        raise ValueError(f"no prompts loaded from {path}")
    return rows


def final_number(text: str) -> str:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not numbers:
        return ""
    value = numbers[-1]
    if value.endswith(".0"):
        return value[:-2]
    return value


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def predict_and_score(generated: str, prompt: dict[str, str]) -> tuple[str, bool]:
    target = prompt["target"]
    match = prompt.get("match", "number")
    if match == "exact_text":
        prediction = normalize_text(generated)
        return prediction, prediction == normalize_text(target)
    if match == "contains_text":
        prediction = normalize_text(generated)
        return prediction, normalize_text(target) in prediction
    prediction = final_number(generated)
    return prediction, prediction == target


def evaluate_file(path: Path, prompts: list[dict[str, str]]) -> dict[str, Any]:
    data = load_json(path)
    rows = data.get("rows") or data.get("sample_rows") or []
    if not rows:
        raise ValueError(f"{path} has no rows; rerun with --include-rows")
    checks = []
    for row in rows:
        request_id = int(row["request_id"])
        prompt = prompts[request_id % len(prompts)]
        target = prompt["target"]
        generated = str(row.get("generated_text", ""))
        pred, correct = predict_and_score(generated, prompt)
        checks.append({
            "request_id": request_id,
            "target": target,
            "prediction": pred,
            "match": prompt.get("match", "number"),
            "correct": correct,
            "generated_text": generated,
        })
    summary = data["summary"]
    correct = sum(1 for row in checks if row["correct"])
    every_n = int(data["scenario"].get("edge_tpot_remote_every_n_tokens", 1))
    return {
        "input": str(path),
        "label": data.get("label", path.stem),
        "mode": data.get("mode"),
        "edge_tpot_remote_every_n_tokens": every_n,
        "requests": len(checks),
        "correct": correct,
        "accuracy": correct / len(checks),
        "p95_tpot_ms": summary["p95_tpot_ms"],
        "p95_ttft_ms": summary["p95_ttft_ms"],
        "p95_e2e_ms": summary["p95_e2e_ms"],
        "throughput_req_s": summary["throughput_req_s"],
        "slo_attainment": summary["slo_attainment"],
        "checks": checks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--outputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = load_prompts(Path(args.prompts))
    runs = [evaluate_file(Path(path), prompts) for path in args.outputs]
    baseline = runs[0]["accuracy"] if runs else 0.0
    result = {
        "prompts": args.prompts,
        "runs": runs,
        "summary": {
            "runs": len(runs),
            "mean_accuracy": mean(run["accuracy"] for run in runs)
            if runs else 0.0,
            "baseline_accuracy": baseline,
            "min_accuracy_delta_vs_first": min(
                (run["accuracy"] - baseline for run in runs),
                default=0.0,
            ),
            "best_p95_tpot_ms": min(
                (run["p95_tpot_ms"] for run in runs),
                default=0.0,
            ),
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
