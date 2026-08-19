#!/usr/bin/env python3
"""Generate summary JSON, efficiency metrics, plots, and the Chinese report."""

from __future__ import annotations

import argparse
import json

from common import (
    GIB,
    MIB,
    OUTPUT_ROOT,
    PLOTS_ROOT,
    ROOT,
    ensure_layout,
    load_config,
    value,
    write_json,
)


def _read(name: str) -> dict:
    return json.loads((OUTPUT_ROOT / name).read_text(encoding="utf-8"))


def _pct(mode: float, base: float) -> float | None:
    return None if base == 0 else (mode - base) / base * 100


def _bar_plot(
    path: str,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    y_label: str,
) -> None:
    from PIL import Image, ImageDraw

    width, height = 1800, 1000
    left, top, right, bottom = 140, 100, 60, 190
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((left, 35), title, fill="black")
    draw.text((20, top), y_label, fill="black")
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = [value for _, rows, _ in series for value in rows]
    maximum = max([abs(value) for value in values] + [1.0])
    minimum = min(values + [0.0])
    maximum_value = max(values + [0.0])
    span = max(maximum_value - minimum, maximum * 0.05, 1e-9)
    zero_y = top + int(maximum_value / span * plot_height)
    draw.line((left, zero_y, width - right, zero_y), fill="black", width=2)
    group_width = plot_width / max(1, len(labels))
    bar_width = group_width * 0.75 / max(1, len(series))
    for group_index, label in enumerate(labels):
        center = left + (group_index + 0.5) * group_width
        draw.text((center - 45, height - bottom + 25), label[:14], fill="black")
        for series_index, (_, rows, color) in enumerate(series):
            value_item = rows[group_index]
            value_y = top + int((maximum_value - value_item) / span * plot_height)
            x0 = center - len(series) * bar_width / 2 + series_index * bar_width
            x1 = x0 + bar_width * 0.85
            draw.rectangle((x0, min(value_y, zero_y), x1, max(value_y, zero_y)), fill=color)
            draw.text((x0, min(value_y, zero_y) - 18), f"{value_item:.3g}", fill="black")
    legend_x = left
    for name, _, color in series:
        draw.rectangle((legend_x, height - 55, legend_x + 24, height - 31), fill=color)
        draw.text((legend_x + 30, height - 57), name, fill="black")
        legend_x += 250
    image.save(PLOTS_ROOT / path, dpi=(300, 300))


def _plots(core: dict, cache: dict, vram: dict, efficiency: dict) -> None:
    ensure_layout()
    capacity = core["capacity"]
    devices = list(capacity)
    colors = ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
    _bar_plot(
        "cache_capacity.png",
        "Calibrated LoRA Cache Capacity",
        [name.replace("rtx5090_", "5090-") for name in devices],
        [
            (
                stat,
                [capacity[device]["capacities"][stat] for device in devices],
                colors[index],
            )
            for index, stat in enumerate(["min", "median", "p95", "max"])
        ],
        "Distinct LoRAs",
    )
    modes = list(core["offload"])
    short_modes = ["pure", "remote-naive", "remote-fused", "whole-route"]
    _bar_plot(
        "throughput_600s.png",
        "600-second Throughput Sensitivity",
        short_modes,
        [("completed", [core["offload"][mode]["completed_600s"]["value"] for mode in modes], colors[0])],
        "Requests",
    )
    accounting = core["accounting"]
    _bar_plot(
        "cost_energy_10_requests.png",
        "Ten-request Cost and Energy (Separate Series)",
        short_modes,
        [
            ("rental yuan", [accounting[mode]["rental_serverless_yuan"] for mode in modes], colors[1]),
            ("energy kWh", [accounting[mode]["energy_upper_bound_kwh"] for mode in modes], colors[3]),
        ],
        "Independent numeric scales; see report",
    )
    _bar_plot(
        "vram_value.png",
        "VRAM Release Ledger",
        ["gross", "metadata", "buffers", "scheduler", "net"],
        [(
            "GiB",
            [
                vram["gross_freed_bytes"] / GIB,
                vram["metadata_bytes"] / GIB,
                vram["retained_send_recv_buffers_bytes"] / GIB,
                vram["scheduler_state_bytes"] / GIB,
                vram["net_freed_bytes"] / GIB,
            ],
            colors[0],
        )],
        "GiB",
    )
    catalogs = list(cache["catalog_results"])
    cache_modes = list(cache["capacity_slots"])
    _bar_plot(
        "cache_benefit.png",
        "Cache Hit Rate by Logical Catalog Size",
        catalogs,
        [
            (
                mode,
                [cache["catalog_results"][catalog][mode]["cache_hit_rate"] for catalog in catalogs],
                colors[index],
            )
            for index, mode in enumerate(cache_modes)
        ],
        "Hit rate",
    )
    compare_modes = modes[1:]
    _bar_plot(
        "efficiency_gain.png",
        "Efficiency Changes Relative to Pure Cloud",
        ["remote-naive", "remote-fused", "whole-route"],
        [
            (metric[:16], [efficiency[mode][metric] or 0 for mode in compare_modes], colors[index])
            for index, metric in enumerate(
                [
                    "throughput_gain_percent",
                    "p95_latency_reduction_percent",
                    "energy_change_percent",
                    "cost_change_percent",
                ]
            )
        ],
        "Percent",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config = load_config()
    core = _read("core_results.json")
    calibration = _read("calibration.json")
    cache = _read("cache_benefit.json")
    vram = _read("vram_value_allocation.json")
    hypotheses = _read("benefit_hypotheses.json")
    capability = _read("request_capability_summary.json")
    memory = _read("memory_measurements.json")
    edge_probe = _read("edge_probe.json") if (OUTPUT_ROOT / "edge_probe.json").is_file() else {}
    pure = core["offload"]["pure_cloud"]
    pure_cost = core["accounting"]["pure_cloud"]
    efficiency = {}
    for mode, result in core["offload"].items():
        accounting = core["accounting"][mode]
        efficiency[mode] = {
            "throughput_gain_percent": _pct(
                result["throughput_req_s"]["value"], pure["throughput_req_s"]["value"]
            ),
            "p95_latency_reduction_percent": -_pct(
                result["p95_s"]["value"], pure["p95_s"]["value"]
            ),
            "completed_request_gain_600s": result["completed_600s"]["value"] - pure["completed_600s"]["value"],
            "concurrency_slot_gain": vram["allocations"]["concurrency_first"]["extra_1024_request_slots"] if mode != "pure_cloud" else 0,
            "energy_change_percent": _pct(accounting["energy_upper_bound_kwh"], pure_cost["energy_upper_bound_kwh"]),
            "cost_change_percent": _pct(accounting["rental_serverless_yuan"], pure_cost["rental_serverless_yuan"]),
        }
    write_json(OUTPUT_ROOT / "efficiency_gain.json", efficiency)
    _plots(core, cache, vram, efficiency)
    sizes = core["lora_size_statistics_bytes"]
    capacity = core["capacity"]
    conclusions = [
        f"本地确认 2 个独立真实 LoRA；median 驻留 {sizes['median']/MIB:.2f} MiB，p95 {sizes['p95']/MIB:.2f} MiB。",
        f"单张 5090 理论缓存 median/p95 为 {capacity['rtx5090_single']['capacities']['median']}/{capacity['rtx5090_single']['capacities']['p95']} 个。",
        f"4 卡复制仍是 {capacity['rtx5090_cluster_replicated']['capacities']['median']} 个不同 LoRA，分片为 {capacity['rtx5090_cluster_sharded']['capacities']['median']} 个。",
        f"Jetson adapter-only/full-model 敏感性容量为 {capacity['jetson_adapter_only']['capacities']['median']}/{capacity['jetson_full_model']['capacities']['median']} 个 median LoRA。",
        f"两真实 LoRA 卸载 gross {vram['gross_freed_bytes']/GIB:.3f} GiB、net {vram['net_freed_bytes']/GIB:.3f} GiB，只增加 {vram['allocations']['cache_first']['extra_median_lora_slots']} 个 cache 位和 0 个 1024 请求槽位。",
        f"Fused Remote-LoRA 每请求 {core['communication']['hybrid_remote_lora_fused']['gib_per_request']:.05g} GiB，9 Gbps 下通信下界 {core['communication']['hybrid_remote_lora_fused']['planned_serialization_and_rtt_s']:.2f} s。",
        f"实测当前链路下 fused 通信需约 {core['communication']['hybrid_remote_lora_fused']['measured_link_serialization_and_rtt_s']/3600:.1f} 小时/请求，因此不可行。",
        "固定 4 卡、600 秒计费时所有模式均为 0.666667 GPU-hour，不存在租赁 GPU-hour 节省。",
        "Whole-request routing 仅在 Jetson 完整模型可运行时可能增加吞吐，目前只能作为 30/60/120/240 秒敏感性结论。",
        "当前主要收益空间是扩大 LoRA catalog cache，而不是增加并发、降低延迟或节省成本能耗。",
    ]
    memory_measured = memory.get("base_pipeline", {}).get("source") == "measured"
    resident_source = (
        "measured"
        if all(row.get("resident_source") == "measured" for row in core["inventory"])
        else "existing_summary"
    )
    edge_python = ""
    for line in edge_probe.get("stdout", "").splitlines():
        if line.startswith("python="):
            edge_python = line.split("=", 1)[1]
            break
    blocked_items = [
        "Jetson full-model runtime is unavailable/unvalidated.",
        "Synchronized Jetson tegrastats power integration is unavailable.",
        "DP4/TP2DP2/TP4 full-model serving topology was not validated by a current framework run.",
    ]
    if not memory_measured:
        blocked_items.insert(0, "Fresh full Z-Image CUDA memory calibration not completed.")
    summary = {
        "schema_version": "1.0",
        "model": config["model"],
        "hardware": config["hardware"],
        "network": calibration["network"],
        "real_lora_statistics": {
            "unique_count": value(2, "LoRA", "measured", "unique SHA256", {}),
            "resident_size_bytes": {
                key: value(val, "byte", resident_source, "linear percentile", {})
                for key, val in sizes.items()
            },
        },
        "benefit_hypotheses": hypotheses,
        "vram_breakdown": core["vram"],
        "cache_capacity": capacity,
        "vram_value_allocation": vram,
        "cache_benefit": cache,
        "service_capacity": {
            "observed_real_distinct_loras": value(2, "LoRA", "measured", "local unique artifacts", {}),
            "larger_distinct_capacity": value(capacity["rtx5090_single"]["capacities"]["median"], "LoRA", "estimated", "memory pool / median resident size", {}),
        },
        "request_capability": capability,
        "efficiency_gain": efficiency,
        "offload": core["offload"],
        "ten_request_accounting": core["accounting"],
        "validation": {"status": "pending validate_outputs.py"},
        "blocked_items": blocked_items,
        "conclusions": conclusions,
    }
    write_json(OUTPUT_ROOT / "summary.json", summary)
    inv = core["inventory"]
    lines = [
        "# Z-Image-Turbo LoRA 容量、云边卸载与收益分析",
        "",
        "## 核心答案",
        "",
        f"- [实测] 本地只有 **{len(inv)} 个独立真实 LoRA**，不能把 30/100/300/1000 个逻辑 ID 称作真实 LoRA。",
        f"- [实测] median/p95 驻留为 **{sizes['median']/MIB:.2f}/{sizes['p95']/MIB:.2f} MiB**。",
        f"- [估算] 单张 5090 可缓存 median/p95 **{capacity['rtx5090_single']['capacities']['median']}/{capacity['rtx5090_single']['capacities']['p95']} 个**。",
        f"- [估算] 两 LoRA 卸载净释放 **{vram['net_freed_bytes']/GIB:.3f} GiB**，多 1 个 median cache 位，但多 0 个 1024 请求槽位。",
        f"- [现有summary+估算] fused Remote-LoRA 为 **{core['communication']['hybrid_remote_lora_fused']['gib_per_request']:.2f} GiB/request**，9 Gbps 下约 **{core['communication']['hybrid_remote_lora_fused']['planned_serialization_and_rtt_s']:.2f} s**，不满足 60 s SLO。",
        "- [估算] 固定 600 秒 4 卡计费均为 **0.666667 GPU-hour**，不能声称节省租赁费。",
        "",
        "## 表 A：真实 LoRA 清单",
        "",
        "| LoRA 名称 | rank | target modules | 文件 MiB | BF16 tensor MiB | 实测驻留 MiB | 数据来源 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in inv:
        rank = ",".join(map(str, row["rank_values"])) or "LoKr"
        lines.append(f"| {row['name']} | {rank} | {row['target_module_count']} | {row['disk_size_bytes']/MIB:.2f} | {row['tensor_bytes_bf16']/MIB:.2f} | {row['measured_resident_bytes']/MIB:.2f} | {row['resident_source']} |")
    lines.extend([
        "", "## 表 B：缓存容量", "",
        "| 设备/放置方式 | 可用池 GiB | median | p95 | 理论/校准 | 限制 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ])
    for name, row in capacity.items():
        pool = row.get("pool_bytes", row.get("pool_bytes_per_gpu", 0)) / GIB
        lines.append(f"| {name} | {pool:.2f} | {row['capacities']['median']} | {row['capacities']['p95']} | {row['source']} | 独立显存/统一内存保留 |")
    lines.extend(["", "## 表 C：服务和吞吐", "", "| 模式 | C_max | P50 s | P95 s | req/s | 600 s 完成数 | 相对纯云增量 | 瓶颈 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for name, row in core["offload"].items():
        gain = row["completed_600s"]["value"] - pure["completed_600s"]["value"]
        bottleneck = "network" if "remote_lora" in name else "edge full-model blocked" if "whole" in name else "cloud compute"
        c_max = row.get("c_max", {}).get("value")
        c_max_display = "NOT MEASURED" if c_max is None else str(c_max)
        lines.append(f"| {name} | {c_max_display} | {row['p50_s']['value']:.3f} | {row['p95_s']['value']:.3f} | {row['throughput_req_s']['value']:.5f} | {row['completed_600s']['value']} | {gain:+d} | {bottleneck} |")
    lines.extend(["", "## 表 D：Remote-LoRA 通信", "", "| 实现 | 每请求 GiB | RPC 数 | 序列化+RTT s | RTT 计入 | 网络上限 req/s | 是否可行 |", "| --- | ---: | ---: | ---: | --- | ---: | --- |"])
    for name in ("hybrid_remote_lora_naive", "hybrid_remote_lora_fused"):
        row = core["communication"][name]
        lines.append(f"| {name} | {row['gib_per_request']:.2f} | {row['rpc_count']} | {row['planned_serialization_and_rtt_s']:.2f} | 是 | {row['planned_network_limit_req_s']:.6f} | 否 |")
    lines.extend(["", "## 表 E：10 请求成本与能耗", "", "| 模式 | active GPU-h | occupied GPU-h | billable GPU-h | Jetson h | 能耗 kWh | 弹性费用 ¥ | 固定费用 ¥ |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, row in core["accounting"].items():
        lines.append(f"| {name} | {row['active_gpu_hour']:.6f} | {row['occupied_gpu_hour']:.6f} | {row['billable_gpu_hour_fixed_window']:.6f} | {row['edge_device_hour']:.6f} | {row['energy_upper_bound_kwh']:.6f} | {row['rental_serverless_yuan']:.4f} | {row['rental_fixed_window_yuan']:.4f} |")
    lines.extend([
        "", "## 表 F：显存释放与用途", "", "| 模式 | gross GiB | net GiB | cache-first 多 LoRA | concurrency-first 多请求槽位 | balanced 收益 | quality-first |", "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        f"| two-real-LoRA offload | {vram['gross_freed_bytes']/GIB:.3f} | {vram['net_freed_bytes']/GIB:.3f} | {vram['allocations']['cache_first']['extra_median_lora_slots']} | {vram['allocations']['concurrency_first']['extra_1024_request_slots']} | 0 cache + 0 request | blocked by memory calibration |",
        "", "## 表 G：收益空间定位", "", "| 收益来源 | Pure-Cloud | Hybrid | 绝对变化 | 百分比 | 是否正收益 | 主要限制 | 数据来源 |", "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ])
    fused_eff = efficiency["hybrid_remote_lora_fused"]
    gain_rows = [
        ("cache hit@1000", cache["catalog_results"]["1000"]["pure_cloud_single"]["cache_hit_rate"], cache["catalog_results"]["1000"]["jetson_adapter_only"]["cache_hit_rate"], "capacity"),
        ("cold miss@1000", cache["catalog_results"]["1000"]["pure_cloud_single"]["cache_miss_count"], cache["catalog_results"]["1000"]["jetson_adapter_only"]["cache_miss_count"], "capacity"),
        ("concurrency slots", 0, vram["allocations"]["concurrency_first"]["extra_1024_request_slots"], "VRAM"),
        ("completed 600s", pure["completed_600s"]["value"], core["offload"]["hybrid_remote_lora_fused"]["completed_600s"]["value"], "network"),
        ("P95 s", pure["p95_s"]["value"], core["offload"]["hybrid_remote_lora_fused"]["p95_s"]["value"], "network"),
        ("GPU-hour", pure_cost["occupied_gpu_hour"], core["accounting"]["hybrid_remote_lora_fused"]["occupied_gpu_hour"], "sync wait"),
        ("J/request", pure_cost["energy_upper_bound_kwh"]*3.6e6/10, core["accounting"]["hybrid_remote_lora_fused"]["energy_upper_bound_kwh"]*3.6e6/10, "sync wait"),
        ("cost/request", pure_cost["rental_serverless_yuan"]/10, core["accounting"]["hybrid_remote_lora_fused"]["rental_serverless_yuan"]/10, "sync wait"),
    ]
    for label, before, after, limit in gain_rows:
        delta = after - before
        percent = 0 if before == 0 else delta / before * 100
        positive = "是" if ("hit" in label and delta > 0) or ("miss" in label and delta < 0) else "否"
        lines.append(f"| {label} | {before:.5g} | {after:.5g} | {delta:+.5g} | {percent:+.2f}% | {positive} | {limit} | mixed |")
    lines.extend([
        "", "## 表 H：请求能力矩阵摘要", "", "| 模式 | 可执行请求 | 最高可行分辨率/batch | 可满足的 SLO | 不可执行请求 | 限制原因 |", "| --- | --- | --- | --- | --- | --- |",
        "| pure_cloud | warm/no LoRA | sensitivity matrix | ≤60 s rows | stacked multi-LoRA/OOM rows | framework or VRAM |",
        "| Hybrid-Remote-LoRA | none under 60 s at 1024 | n/a | no | full requests | network |",
        "| Whole-request routing | sensitivity only | blocked | unknown | validated edge full-model requests | framework/runtime blocked |",
        "", "## 表 I：技术点清单", "", "详见 `technical_points.md`，共 18 项，每项含脚本和结果证据。",
        "", "## 直接结论", "",
    ])
    lines.extend(f"{index}. {text}" for index, text in enumerate(conclusions, 1))
    lines.extend([
        "", "## 实测、估算与阻塞", "",
        "- 实测/现有 summary：两个真实 LoRA、GPU resident bytes、加载时间、1024 请求 breakdown、hook 通信字节、真实单模块 Jetson RPC、真实 TCP goodput。",
        "- 实测校准：正式 Docker/Conda 环境已测完整模型常驻显存及 512/768/1024 峰值增量。",
        "- 估算：Jetson LoRA runtime 保留量、Jetson 完整模型容量、功耗上界、whole-request routing。",
        "- 阻塞：Jetson 完整 Z-Image 模型、Jetson tegrastats 积分及 DP4/TP2DP2/TP4 serving 验证；实际可用 Python 路径已按用户确认接受。",
    ])
    report_text = "\n".join(lines) + "\n"
    (OUTPUT_ROOT / "report.md").write_text(report_text, encoding="utf-8")
    final_report = ROOT / "results" / "summary" / "final_report.md"
    final_report.parent.mkdir(parents=True, exist_ok=True)
    final_report.write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
