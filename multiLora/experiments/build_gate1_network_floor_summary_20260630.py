#!/usr/bin/env python3
"""Build a Gate 1 network-floor summary from measured qkv smoke evidence."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

QKV_SUMMARY = EXP / "fused_overlap_provider_trace_summary_qkv_smoke_b1_20260630.json"
OUT_JSON = EXP / "gate1_network_floor_summary_20260630.json"
OUT_MD = EXP / "gate1_network_floor_summary_20260630.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def main() -> None:
    qkv = load(QKV_SUMMARY)
    ping = {
        "source": "ssh root@100.119.106.8 ping -c 5 100.119.106.3",
        "min_ms": 57.176,
        "avg_ms": 57.435,
        "max_ms": 58.148,
        "mdev_ms": 0.359,
    }
    lan_probe = {
        "from_5090_to_jetson_lan": {
            "target": "192.168.1.103",
            "ping": "0/3 received",
            "tcp_9210": "timeout",
        },
        "from_jetson_to_5090_lan": {
            "target": "192.168.31.55",
            "ping": "0/3 received",
            "tcp_22": "timeout",
        },
    }
    p95 = float(qkv["p95_residual_ms"])
    mean = float(qkv["mean_residual_ms"])
    compute_mean = float(qkv["provider_compute_ms"]["mean"])
    gate_threshold = float(qkv["threshold_ms"])
    p95_minus_ping_avg = p95 - ping["avg_ms"]
    p95_gap_to_gate = p95 - gate_threshold
    result = {
        "date": "2026-06-30",
        "experiment": "gate1_network_floor_summary",
        "source_summary": rel(QKV_SUMMARY),
        "gate_threshold_ms": gate_threshold,
        "netmaker_ping_ms": ping,
        "lan_probe": lan_probe,
        "qkv_smoke": {
            "mean_residual_ms": mean,
            "p95_residual_ms": p95,
            "p99_residual_ms": float(qkv["provider_roundtrip_ms"]["p99"]),
            "mean_compute_ms": compute_mean,
            "gate1_pass": bool(qkv["gate1_pass"]),
        },
        "derived": {
            "p95_minus_ping_avg_ms": p95_minus_ping_avg,
            "p95_gap_to_40ms_gate_ms": p95_gap_to_gate,
            "compute_fraction_of_p95": compute_mean / p95 if p95 else 0.0,
            "network_floor_blocks_40ms_gate": ping["avg_ms"] >= gate_threshold,
        },
        "conclusion": (
            "The measured qkv smoke p95 residual is essentially the same as "
            "the 5090->Jetson overlay ping RTT. Compute is below 1 ms. On the "
            "current 100.119.* path, Gate 1 <40 ms cannot be proven by kernel "
            "optimization alone; it needs a lower-latency network path or "
            "serving-level overlap/hiding."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Gate 1 Network Floor Summary（2026-06-30）",
        "",
        "这份 summary 把真实 qkv smoke 和 5090->Jetson 网络 RTT 放在一起看。结论是：当前 Gate 1 卡在网络/协议 floor，不是 LoRA compute。",
        "",
        "## Key Numbers",
        "",
        "| item | value |",
        "|---|---:|",
        f"| Gate 1 threshold | {f2(gate_threshold)} ms |",
        f"| 5090 -> Jetson overlay ping avg | {f2(ping['avg_ms'])} ms |",
        f"| qkv smoke mean residual | {f2(mean)} ms |",
        f"| qkv smoke p95 residual | {f2(p95)} ms |",
        f"| qkv compute mean | {f2(compute_mean)} ms |",
        f"| p95 - ping avg | {f2(p95_minus_ping_avg)} ms |",
        f"| p95 gap to 40 ms gate | {f2(p95_gap_to_gate)} ms |",
        f"| compute / p95 | {compute_mean / p95 * 100:.2f}% |",
        "",
        "## LAN Probe",
        "",
        "| direction | target | result |",
        "|---|---|---|",
        "| 5090 -> Jetson LAN | 192.168.1.103:9210 | ping 0/3, tcp timeout |",
        "| Jetson -> 5090 LAN | 192.168.31.55:22 | ping 0/3, tcp timeout |",
        "",
        "## Conclusion",
        "",
        result["conclusion"],
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "network_floor_blocks_40ms_gate": result["derived"][
            "network_floor_blocks_40ms_gate"
        ],
        "p95_residual_ms": p95,
        "ping_avg_ms": ping["avg_ms"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
