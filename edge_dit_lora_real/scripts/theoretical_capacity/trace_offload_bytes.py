#!/usr/bin/env python3
"""Export the existing real forward-hook LoRA communication trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import LEGACY_RESULT_ROOT, OUTPUT_ROOT, write_json


def _experiment3_summary() -> tuple[dict, str]:
    candidates = [
        OUTPUT_ROOT.parent / "experiment3_summary.json",
        LEGACY_RESULT_ROOT / "experiment3_summary.json",
    ]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8")), (
                "measured" if path.parent.name == "processed" and path != candidates[-1]
                else "existing_summary"
            )
    raise FileNotFoundError("experiment3_summary.json was not found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()
    source, source_label = _experiment3_summary()
    selected = next(
        row
        for row in source["resolutions"]
        if row["height"] == args.resolution and row["width"] == args.resolution
    )
    payload = {
        "resolution": args.resolution,
        "actual_nfe": selected["request_breakdown_raw"]["stage_counts"][
            "transformer_calls"
        ],
        "hook_row_count": len(selected["rows"]),
        "naive_module_rpc": selected["naive"],
        "fused_block_rpc": selected["deduplicated"],
        "bytes_per_step": selected["bytes_per_step"],
        "bytes_per_block": selected["bytes_per_block"],
        "bytes_per_module": selected["bytes_per_module"],
        "sample_rows": selected["rows"][:24],
        "source": source_label,
        "note": "Bytes are BF16 activation plus residual, never LoRA files.",
    }
    write_json(OUTPUT_ROOT / "offload_trace.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
