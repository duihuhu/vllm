"""Shared utilities for calibrated Z-Image LoRA capacity analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "results" / "processed" / "theoretical_capacity"
PLOTS_ROOT = OUTPUT_ROOT / "plots"
LEGACY_RESULT_ROOT = ROOT / "result" / "processed"
CONFIG_PATH = SCRIPT_ROOT / "config.yaml"
GIB = 1024**3
MIB = 1024**2


def load_config() -> dict[str, Any]:
    import yaml

    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def ensure_layout() -> None:
    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in materialized for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def value(
    numeric: float | int | None,
    unit: str,
    source: str,
    formula: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "value": numeric,
        "unit": unit,
        "source": source,
        "formula": formula,
        "inputs": inputs,
    }


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("cannot calculate percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def safe_floor(numerator: float, denominator: float) -> int:
    if denominator <= 0:
        raise ValueError("capacity denominator must be positive")
    return max(0, math.floor(max(0.0, numerator) / denominator))


def gib(bytes_value: float) -> float:
    return bytes_value / GIB


def mib(bytes_value: float) -> float:
    return bytes_value / MIB


def load_inventory() -> list[dict[str, Any]]:
    path = OUTPUT_ROOT / "lora_inventory.json"
    return read_json(path)["lora_entries"]


def load_memory() -> dict[str, Any]:
    path = OUTPUT_ROOT / "memory_measurements.json"
    return read_json(path)


def load_calibration() -> dict[str, Any]:
    path = OUTPUT_ROOT / "calibration.json"
    return read_json(path)


def zipf_index(count: int, alpha: float, rng: random.Random) -> int:
    weights = [1.0 / (index + 1) ** alpha for index in range(count)]
    threshold = rng.random() * sum(weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= threshold:
            return index
    return count - 1


def simulate_lru(
    catalog_size: int,
    cache_slots: int,
    sizes: list[int],
    load_seconds: list[float],
    duration_s: float,
    arrival_rate: float,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    cache: OrderedDict[int, None] = OrderedDict()
    arrivals = []
    current_time = 0.0
    hit_count = 0
    miss_count = 0
    evictions = 0
    churn_bytes = 0
    cold_load_wait_s = []
    cold_load_bytes = 0
    while current_time < duration_s:
        current_time += rng.expovariate(arrival_rate)
        if current_time >= duration_s:
            break
        adapter_id = zipf_index(catalog_size, alpha, rng)
        size = sizes[adapter_id % len(sizes)]
        load_s = load_seconds[adapter_id % len(load_seconds)]
        hit = adapter_id in cache
        arrivals.append({"arrival_s": current_time, "adapter_id": adapter_id, "hit": hit})
        if hit:
            hit_count += 1
            cache.move_to_end(adapter_id)
            continue
        miss_count += 1
        cold_load_wait_s.append(load_s)
        cold_load_bytes += size
        if cache_slots:
            if len(cache) >= cache_slots:
                cache.popitem(last=False)
                evictions += 1
                churn_bytes += size
            cache[adapter_id] = None
    total = hit_count + miss_count
    return {
        "catalog_size": catalog_size,
        "cache_slots": cache_slots,
        "request_count": total,
        "cache_hit_rate": hit_count / total if total else 0.0,
        "cache_miss_count": miss_count,
        "cold_load_bytes": cold_load_bytes,
        "eviction_count": evictions,
        "cache_churn_bytes": churn_bytes,
        "cold_load_wait_s_total": sum(cold_load_wait_s),
        "p95_cold_load_wait_s": percentile(cold_load_wait_s, 95)
        if cold_load_wait_s
        else 0.0,
        "requests_affected_by_cold_load": miss_count,
        "trace": arrivals,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
