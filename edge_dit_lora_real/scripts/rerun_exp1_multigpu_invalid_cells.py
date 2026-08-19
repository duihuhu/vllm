#!/usr/bin/env python3
"""Rerun only invalid cells from one Exp1 multi-GPU matrix manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from experiment_common import RAW_ROOT, write_json


def _argument_value(command: list[str], option: str) -> str:
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"missing {option} in matrix command") from exc


def _replace_argument(command: list[str], option: str, value: str) -> list[str]:
    updated = list(command)
    updated[updated.index(option) + 1] = value
    return updated


def _result_path(command: list[str]) -> Path:
    run_id = _argument_value(command, "--run-id")
    client_concurrency = _argument_value(command, "--client-concurrency")
    batch_size = _argument_value(command, "--configured-max-batch-size")
    return (
        RAW_ROOT
        / "c_peak"
        / run_id
        / "all_cloud"
        / f"client_{client_concurrency}_batch_{batch_size}"
        / "result.json"
    )


def _valid_result(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return payload.get("all_measured_success") is True


def _snapshot(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"path": str(path), "exists": True, "parse_error": True}
    return {
        "path": str(path),
        "exists": True,
        "all_measured_success": payload.get("all_measured_success"),
        "instrumentation_errors": payload.get("instrumentation_errors"),
        "mixed_lora_validation_error": payload.get("mixed_lora_validation_error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.max_attempts < 1:
        raise ValueError("max attempts must be positive")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for cell in manifest["cells"]:
        result_path = Path(cell["result_path"]) if cell.get("result_path") else None
        if result_path is not None and _valid_result(result_path):
            continue
        attempts = list(cell.get("retry_attempts") or [])
        for attempt_index in range(len(attempts) + 1, args.max_attempts + 1):
            retry_run_id = f"{cell['run_id']}_retry{attempt_index}"
            command = _replace_argument(cell["command"], "--run-id", retry_run_id)
            retry_path = _result_path(command)
            attempt: dict[str, Any] = {
                "attempt_index": attempt_index,
                "run_id": retry_run_id,
                "command": command,
            }
            if args.execute:
                completed = subprocess.run(command, check=False)
                attempt["return_code"] = completed.returncode
            else:
                attempt["return_code"] = None
            attempt["result"] = _snapshot(retry_path)
            attempts.append(attempt)
            cell["retry_attempts"] = attempts
            if retry_path.is_file():
                cell["result_path"] = str(retry_path)
            if _valid_result(retry_path):
                cell["return_code"] = attempt["return_code"]
                break
            write_json(args.manifest, manifest)
        write_json(args.manifest, manifest)
    print(args.manifest)


if __name__ == "__main__":
    main()
