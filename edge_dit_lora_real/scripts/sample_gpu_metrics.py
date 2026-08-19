#!/usr/bin/env python3
"""Sample NVIDIA GPU activity, power, and SM clock to JSONL."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


FIELDS = (
    "utilization.gpu,power.draw,clocks.sm,temperature.gpu,memory.used"
)


def parse_value(value: str) -> float | None:
    value = value.strip()
    if not value or value in {"N/A", "[N/A]"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def sample(device: int) -> dict[str, float | int | None]:
    command = [
        "nvidia-smi",
        f"--id={device}",
        f"--query-gpu={FIELDS}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    values = completed.stdout.strip().splitlines()[0].split(",")
    gpu_util, power_w, sm_clock_mhz, temperature_c, memory_used_mib = (
        parse_value(value) for value in values
    )
    return {
        "gpu_utilization_pct": gpu_util,
        "power_w": power_w,
        "sm_clock_mhz": sm_clock_mhz,
        "temperature_c": temperature_c,
        "memory_used_mib": memory_used_mib,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval-ms", type=float, default=100.0)
    args = parser.parse_args()
    if args.interval_ms <= 0:
        raise ValueError("interval must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    interval_s = args.interval_ms / 1_000.0
    with args.output.open("a", encoding="utf-8") as handle:
        while True:
            start_ns = time.monotonic_ns()
            row = {
                "monotonic_ns": start_ns,
                "wall_time_utc": datetime.now(timezone.utc).isoformat(),
                "device": args.device,
            }
            try:
                row.update(sample(args.device))
            except (OSError, subprocess.CalledProcessError, IndexError) as exc:
                row["sample_error"] = f"{type(exc).__name__}: {exc}"
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")
            handle.flush()
            elapsed_s = (time.monotonic_ns() - start_ns) / 1_000_000_000
            time.sleep(max(0.0, interval_s - elapsed_s))


if __name__ == "__main__":
    main()
