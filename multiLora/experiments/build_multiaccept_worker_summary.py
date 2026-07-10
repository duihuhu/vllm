"""Build summary for the multi-connection CUDA worker smoke."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

PROTOCOL = EXP / "remote_lora_multi_connection_smoke_jetson_20260629.json"
VLLM_SECOND = EXP / (
    "vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_"
    "codec_multi_request_smoke_qwen3_0p6b_meow_multiaccept_second_20260629.json"
)
VLLM_TRACE_SECOND = EXP / (
    "vllm_forward_scheduler_hook_layer0_full_modules_mixed_wire_torch_cuda_"
    "codec_multi_request_smoke_qwen3_0p6b_meow_multiaccept_second_20260629."
    "provider_trace.jsonl"
)
LOGS = {
    "qkv_proj": EXP / "jetson_9210_multiaccept_qkv_20260629.log",
    "o_proj": EXP / "jetson_9211_multiaccept_o_proj_20260629.log",
    "gate_up_proj": EXP / "jetson_9212_multiaccept_gate_up_20260629.log",
    "down_proj": EXP / "jetson_9213_multiaccept_down_proj_20260629.log",
}
OUT_JSON = EXP / "remote_lora_cuda_worker_multiaccept_summary_20260629.json"
OUT_MD = EXP / "remote_lora_cuda_worker_multiaccept_summary_20260629.md"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_log(path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "path": str(path.relative_to(ROOT)),
        "events": rows,
        "accepted": sum(1 for row in rows if row.get("event") == "accepted"),
        "closed": sum(1 for row in rows if row.get("event") == "closed"),
        "server_closed": any(row.get("event") == "server_closed" for row in rows),
        "real_weights": any(row.get("real_weights") is True for row in rows),
    }


def main() -> None:
    protocol = load_json(PROTOCOL)
    vllm_second = load_json(VLLM_SECOND)
    trace_rows = [
        json.loads(line)
        for line in VLLM_TRACE_SECOND.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    log_summary = {name: parse_log(path) for name, path in LOGS.items()}
    result = {
        "date": "2026-06-29",
        "experiment": "remote_lora_cuda_worker_multiaccept",
        "code_change": (
            "remote_lora_block_persistent_cuda_server.cu adds "
            "--max-connections; default remains 1, and 0 means serve "
            "connections indefinitely."
        ),
        "compiled_binary": (
            "/mnt/ssd/vllm/multiLora/experiments/"
            "remote_lora_block_persistent_cuda_server_multiaccept"
        ),
        "protocol_smoke": {
            "source": str(PROTOCOL.relative_to(ROOT)),
            "connections": protocol["connections"],
            "requests_per_connection": protocol["requests_per_connection"],
            "total_requests": protocol["total_requests"],
            "summary": protocol["summary"],
        },
        "real_weight_vllm_second_run": {
            "source": str(VLLM_SECOND.relative_to(ROOT)),
            "trace_source": str(VLLM_TRACE_SECOND.relative_to(ROOT)),
            "status": vllm_second["status"],
            "provider_meta_count": vllm_second["provider_meta_count"],
            "provider_trace_rows": len(trace_rows),
            "calls_by_layer": vllm_second["calls_by_layer"],
            "wire_dtypes_seen_by_layer": vllm_second[
                "wire_dtypes_seen_by_layer"],
            "unique_backends": vllm_second["unique_backends"],
            "validation_errors": vllm_second["validation_errors"],
        },
        "jetson_worker_logs": log_summary,
        "claim_boundary": (
            "This proves the CUDA worker no longer needs to be restarted after "
            "each client connection and that real-weight vLLM residual smoke "
            "can pass on a second connection. It is a necessary step toward "
            "request-rate serving, but not yet the full 10/50/100-adapter "
            "hybrid serving benchmark."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# CUDA Worker Multi-Connection Summary",
        "",
        "本次改动解决之前 Jetson CUDA worker 每个连接结束后退出的问题。"
        "新增 `--max-connections` 参数，默认仍为 1；设置为 0 可持续接受连接。",
        "",
        "## Protocol Smoke",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| connections | {protocol['connections']} |",
        f"| requests per connection | {protocol['requests_per_connection']} |",
        f"| total requests | {protocol['total_requests']} |",
        f"| mean RTT | {protocol['summary']['mean_roundtrip_ms']:.2f} ms |",
        f"| p95 RTT | {protocol['summary']['p95_roundtrip_ms']:.2f} ms |",
        f"| mean compute | {protocol['summary']['mean_compute_ms']:.2f} ms |",
        "",
        "## Real-Weight vLLM Second Connection",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| status | {vllm_second['status']} |",
        f"| provider trace rows | {len(trace_rows)} |",
        f"| expected provider calls | "
        f"{vllm_second['expected_provider_meta_count']} |",
        f"| validation errors | {len(vllm_second['validation_errors'])} |",
        "",
        "## Worker Logs",
        "",
        "| module | accepted | closed | server closed | real weights |",
        "|---|---:|---:|---:|---:|",
    ]
    for module, row in log_summary.items():
        lines.append(
            f"| {module} | {row['accepted']} | {row['closed']} | "
            f"{str(row['server_closed']).lower()} | "
            f"{str(row['real_weights']).lower()} |"
        )
    lines.extend([
        "",
        "## Claim Boundary",
        "",
        result["claim_boundary"],
    ])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_json": str(OUT_JSON.relative_to(ROOT)),
        "output_md": str(OUT_MD.relative_to(ROOT)),
        "protocol_connections": protocol["connections"],
        "vllm_second_status": vllm_second["status"],
        "worker_log_accepted": {
            module: row["accepted"] for module, row in log_summary.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
