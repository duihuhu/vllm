#!/usr/bin/env python3
"""Summarize admission/KV budget vs TPOT for base-only 8019 runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"

OUT_JSON = EXP / "admission_tpot_ablation_20260703.json"
OUT_MD = EXP / "admission_tpot_ablation_20260703.md"

RUNS = [
    {
        "profile": "low-kv/default-admission",
        "rate": 64,
        "path": EXP / "openai_8019_admission_low_base_r64_t128_20260703.json",
        "log": EXP / "openai_8019_admission_low_base_server_20260703.log",
    },
    {
        "profile": "low-kv/default-admission",
        "rate": 96,
        "path": EXP / "openai_8019_admission_low_base_r96_t128_20260703.json",
        "log": EXP / "openai_8019_admission_low_base_server_20260703.log",
    },
    {
        "profile": "high-kv/mid-admission",
        "rate": 64,
        "path": EXP / "openai_8019_admission_mid_base_r64_t128_20260703.json",
        "log": EXP / "openai_8019_admission_mid_base_server_20260703.log",
    },
    {
        "profile": "high-kv/mid-admission",
        "rate": 96,
        "path": EXP / "openai_8019_admission_mid_base_r96_t128_20260703.json",
        "log": EXP / "openai_8019_admission_mid_base_server_20260703.log",
    },
    {
        "profile": "high-kv/high-admission",
        "rate": 64,
        "path": EXP / "openai_8019_admission_high_base_r64_t128_20260703.json",
        "log": EXP / "openai_8019_admission_high_base_server_20260703.log",
    },
    {
        "profile": "high-kv/high-admission",
        "rate": 96,
        "path": EXP / "openai_8019_admission_high_base_r96_t128_20260703.json",
        "log": EXP / "openai_8019_admission_high_base_server_20260703.log",
    },
]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def f2(value: float) -> str:
    return f"{float(value):.2f}"


def profile_args(profile: str) -> dict[str, str]:
    if profile.startswith("low"):
        return {
            "gpu_util": "0.35",
            "max_seqs": "default",
            "max_batched": "default",
        }
    if "mid-admission" in profile:
        return {
            "gpu_util": "0.70",
            "max_seqs": "128",
            "max_batched": "4096",
        }
    return {
        "gpu_util": "0.70",
        "max_seqs": "256",
        "max_batched": "8192",
    }


def parse_kv_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    mem = re.search(r"Available KV cache memory: ([0-9.]+) GiB", text)
    tokens = re.search(r"GPU KV cache size: ([0-9,]+) tokens", text)
    conc = re.search(
        r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x",
        text,
    )
    args = re.search(r"non-default args: (\{.*\})", text)
    return {
        "source": rel(path),
        "available_kv_cache_memory_gib": float(mem.group(1)) if mem else 0.0,
        "gpu_kv_cache_tokens": (
            int(tokens.group(1).replace(",", "")) if tokens else 0
        ),
        "concurrency_request_tokens": (
            int(conc.group(1).replace(",", "")) if conc else 0
        ),
        "maximum_concurrency_x": float(conc.group(2)) if conc else 0.0,
        "args_text": args.group(1) if args else "",
    }


def summarize(spec: dict[str, Any]) -> dict[str, Any]:
    data = load(spec["path"])
    summary = data["summary"]
    generated_tokens_per_s = (
        float(summary["throughput_req_s"])
        * float(summary["mean_generated_token_count"])
    )
    return {
        "profile": spec["profile"],
        "rate": spec["rate"],
        "source": rel(spec["path"]),
        "completed": int(summary["completed"]),
        "requests": int(summary["requests"]),
        "throughput_req_s": float(summary["throughput_req_s"]),
        "generated_tokens_per_s": generated_tokens_per_s,
        "slo_attainment": float(summary["slo_attainment"]),
        "slo_goodput_req_s": (
            float(summary["throughput_req_s"])
            * float(summary["slo_attainment"])
        ),
        "mean_ttft_ms": float(summary["mean_ttft_ms"]),
        "p95_ttft_ms": float(summary["p95_ttft_ms"]),
        "mean_tpot_ms": float(summary["mean_tpot_ms"]),
        "p95_tpot_ms": float(summary["p95_tpot_ms"]),
        "p95_e2e_ms": float(summary["p95_e2e_ms"]),
        "mean_generated_token_count": float(
            summary["mean_generated_token_count"]),
        "kv_profile": parse_kv_log(spec["log"]),
    }


def main() -> None:
    rows = [summarize(spec) for spec in RUNS]
    by_rate_profile = {
        (row["rate"], row["profile"]): row
        for row in rows
    }
    deltas = []
    for rate in [64, 96]:
        low = by_rate_profile[(rate, "low-kv/default-admission")]
        for profile in [
            "high-kv/mid-admission",
            "high-kv/high-admission",
        ]:
            candidate = by_rate_profile[(rate, profile)]
            deltas.append({
                "rate": rate,
                "comparison": f"{profile} minus low-kv/default-admission",
                "kv_token_delta": (
                    candidate["kv_profile"]["gpu_kv_cache_tokens"]
                    - low["kv_profile"]["gpu_kv_cache_tokens"]
                ),
                "throughput_delta_req_s": (
                    candidate["throughput_req_s"] - low["throughput_req_s"]
                ),
                "tokens_per_s_delta": (
                    candidate["generated_tokens_per_s"]
                    - low["generated_tokens_per_s"]
                ),
                "slo_goodput_delta_req_s": (
                    candidate["slo_goodput_req_s"] - low["slo_goodput_req_s"]
                ),
                "p95_tpot_delta_ms": (
                    candidate["p95_tpot_ms"] - low["p95_tpot_ms"]
                ),
                "p95_ttft_delta_ms": (
                    candidate["p95_ttft_ms"] - low["p95_ttft_ms"]
                ),
                "p95_e2e_delta_ms": (
                    candidate["p95_e2e_ms"] - low["p95_e2e_ms"]
                ),
            })

    result = {
        "date": "2026-07-03",
        "experiment": "admission_tpot_ablation",
        "scope": (
            "Base-only Qwen3-0.6B on the same GPU0/port 8019. "
            "max_model_len is fixed at 512; low profile uses "
            "gpu_memory_utilization=0.35/default admission, mid profile uses "
            "gpu_memory_utilization=0.70/max_num_seqs=128/"
            "max_num_batched_tokens=4096, and high profile uses "
            "gpu_memory_utilization=0.70/max_num_seqs=256/"
            "max_num_batched_tokens=8192."
        ),
        "rows": rows,
        "deltas": deltas,
        "interpretation": (
            "Increasing KV memory helps moderate-load r64 throughput, but at "
            "r96 both mid/high admission profiles worsen p95 TPOT and reduce "
            "SLO-goodput. This supports the hypothesis that high pressure is "
            "not purely KV/admission-limited; decode/scheduler TPOT becomes "
            "the bottleneck once too many sequences are admitted."
        ),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    lines = [
        "# Admission / TPOT Ablation（2026-07-03）",
        "",
        "## Goal",
        "",
        (
            "验证“更多云侧显存/KV/admission 是否一定转成更高 req/s”。"
            "这组实验避免 LoRA load/unload，全部走 base-only Qwen3-0.6B，"
            "并在同一 GPU0、同一 8019 端口上分别启动 low/mid/high 三个 profile。"
        ),
        "",
        "## Profiles",
        "",
        "| profile | gpu util | max model len | max seqs | max batched tokens | KV memory | KV tokens | max concurrency log |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    seen_profiles: set[str] = set()
    for row in rows:
        if row["profile"] in seen_profiles:
            continue
        seen_profiles.add(row["profile"])
        kv = row["kv_profile"]
        args = profile_args(row["profile"])
        lines.append(
            f"| {row['profile']} | {args['gpu_util']} | 512 | "
            f"{args['max_seqs']} | {args['max_batched']} | "
            f"{f2(kv['available_kv_cache_memory_gib'])} GiB | "
            f"{kv['gpu_kv_cache_tokens']:,} | "
            f"{f2(kv['maximum_concurrency_x'])}x @ "
            f"{kv['concurrency_request_tokens']} tokens |"
        )

    lines.extend([
        "",
        "## Results",
        "",
        "| rate | profile | completed | p95 TTFT | p95 TPOT | p95 e2e | throughput | gen tokens/s | SLO | SLO-goodput |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['rate']} | {row['profile']} | "
            f"{row['completed']}/{row['requests']} | "
            f"{f2(row['p95_ttft_ms'])} ms | "
            f"{f2(row['p95_tpot_ms'])} ms | "
            f"{f2(row['p95_e2e_ms'])} ms | "
            f"{f2(row['throughput_req_s'])} req/s | "
            f"{f2(row['generated_tokens_per_s'])} tok/s | "
            f"{f2(row['slo_attainment'])} | "
            f"{f2(row['slo_goodput_req_s'])} req/s |"
        )

    lines.extend([
        "",
        "## Delta: candidate profile minus low profile",
        "",
        "| rate | comparison | extra KV tokens | throughput delta | gen tokens/s delta | SLO-goodput delta | p95 TTFT delta | p95 TPOT delta | p95 e2e delta |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in deltas:
        lines.append(
            f"| {row['rate']} | {row['comparison']} | "
            f"{row['kv_token_delta']:,} | "
            f"{f2(row['throughput_delta_req_s'])} req/s | "
            f"{f2(row['tokens_per_s_delta'])} tok/s | "
            f"{f2(row['slo_goodput_delta_req_s'])} req/s | "
            f"{f2(row['p95_ttft_delta_ms'])} ms | "
            f"{f2(row['p95_tpot_delta_ms'])} ms | "
            f"{f2(row['p95_e2e_delta_ms'])} ms |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        (
            "KV tokens 从 87,712 增到 190,240，理论上 admission headroom 增加。"
            "在 r64 下确实有收益：throughput 从 46.61 增到 50.42/51.45 req/s，"
            "说明中等压力下多出来的 KV/admission 可以转成更多完成请求。"
        ),
        "",
        (
            "但在 r96 下，mid/high profile 的 p95 TPOT 从 15.16 增到 "
            "19.69/19.96 ms，SLO-goodput 从 34.54 降到 28.77/30.60 req/s。"
            "也就是说，更高 admission 让更多请求进入 decode 后，decode/scheduler "
            "TPOT 成为瓶颈，额外 KV 没有继续转成 SLO 内吞吐。"
        ),
        "",
        (
            "因此，用户提出的直觉“显存更多、并发更高，理论上 req/s 应更高”只在 "
            "KV/admission-limited 区间成立。当前 r64 可以受益，r96 已经越过 "
            "sweet spot，进入 decode/TPOT-limited 区间。"
        ),
        "",
        "## Next",
        "",
        (
            "下一步应固定同一个 decode/admission profile 复跑 LoRA hot-cache、"
            "cache-limited 和 ours，避免把不同 vLLM 启动参数造成的 TPOT 差异"
            "误认为部署方式本身的差异。随后再继续扫更长 prompt / 更长 output / "
            "更多 active LoRA，找出 ours 的云侧显存收益何时转成 SLO-goodput。"
        ),
        "",
        "## Artifacts",
        "",
    ])
    artifacts = []
    for row in rows:
        artifacts.append(row["source"])
        artifacts.append(row["kv_profile"]["source"])
    artifacts.append(rel(OUT_JSON))
    for artifact in sorted(set(artifacts)):
        lines.append(f"- `{artifact}`")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "output_json": rel(OUT_JSON),
        "output_md": rel(OUT_MD),
        "rates": [64, 96],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
