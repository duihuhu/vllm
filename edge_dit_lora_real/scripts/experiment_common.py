#!/usr/bin/env python3
"""Common helpers for Edge DiT LoRA experiments."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
ADAPTER_ROOT = ROOT / "adapters" / "catalog"
DERIVED_ADAPTER_ROOT = ROOT / "adapters" / "derived"


def _resolve_results_root() -> Path:
    candidates = [
        ROOT / "results",
        ROOT / "result",
        ROOT / "result.bak",
    ]
    for candidate in candidates:
        if (candidate / "raw").exists() or (candidate / "processed").exists():
            return candidate
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return ROOT / "results"


RESULTS_ROOT = _resolve_results_root()
CONFIGS_ROOT = ROOT / "configs"
RAW_ROOT = RESULTS_ROOT / "raw"
PROCESSED_ROOT = RESULTS_ROOT / "processed"
TABLES_ROOT = RESULTS_ROOT / "tables"
FIGURES_ROOT = RESULTS_ROOT / "figures"


def ensure_layout() -> None:
    for path in (
        ROOT / "scripts",
        ROOT / "analysis",
        ROOT / "docs",
        CONFIGS_ROOT,
        ROOT / "logs" / "commands",
        ROOT / "logs" / "errors",
        RAW_ROOT,
        PROCESSED_ROOT,
        TABLES_ROOT,
        FIGURES_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False, default=json_default),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=json_default))
            f.write("\n")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def first_existing_path(candidates: Iterable[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"none of the candidate paths exist: {rendered}")
