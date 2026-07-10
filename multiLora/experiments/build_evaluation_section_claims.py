#!/usr/bin/env python3
"""Build the paper-facing evaluation draft for the final objective."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "multiLora" / "experiments"
PROOF = EXP / "weak_scenario_main_proof_table_20260629.json"
AUDIT = EXP / "objective_evidence_audit_20260629.json"
PROVIDER_GAP = EXP / "provider_gap_weak_scenario_proof_20260629.json"
HOTCOLD_PROVIDER_GAP = EXP / "hotcold_provider_gap_proof_20260629.json"
METRIC_MATRIX = EXP / "all_cloud_weakness_metric_matrix_20260629.json"
OVERLAP = EXP / "serving_overlap_sensitivity_20260629.json"
OUT = EXP / "evaluation_section_weak_scenario_claims_20260629.md"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f2(value: float) -> str:
    return f"{value:.2f}"


def f3(value: float) -> str:
    return f"{value:.3f}"


def evidence_tag(row: dict[str, Any]) -> str:
    evidence = row["evidence_type"]
    if "placeholder" in evidence:
        return "serving-placeholder"
    if "cost-anchored" in evidence:
        return "cost-anchored"
    return evidence


def row_name(row: dict[str, Any]) -> str:
    return row["scenario"].replace("Hot-cold A100 R10 ", "A100 hot/cold ")


def markdown_main_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 场景 | 证据类型 | cloud hot p95 | cloud limited p95 | ours p95 | vs limited | SLO hot/limited/ours | cloud adapters hot/limited/ours | privacy cloud/ours |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row_name(row)} | {evidence_tag(row)} | "
            f"{f2(row['all_cloud_hot_p95_ttft_ms'])} | "
            f"{f2(row['all_cloud_limited_p95_ttft_ms'])} | "
            f"{f2(row['ours_p95_ttft_ms'])} | "
            f"{f2(row['ours_vs_limited_delta_ms'])} | "
            f"{f3(row['slo_hot'])}/{f3(row['slo_limited'])}/{f3(row['slo_ours'])} | "
            f"{row['cloud_loras_hot']}/{row['cloud_loras_limited']}/{row['cloud_loras_ours']} | "
            f"{row['privacy_hot']:.1f}/{row['privacy_ours']:.1f} |"
        )
    return lines


def latex_main_table(rows: list[dict[str, Any]]) -> str:
    body = []
    for row in rows:
        body.append(
            " & ".join([
                row_name(row),
                evidence_tag(row),
                f2(row["all_cloud_hot_p95_ttft_ms"]),
                f2(row["all_cloud_limited_p95_ttft_ms"]),
                f2(row["ours_p95_ttft_ms"]),
                f2(row["ours_vs_limited_delta_ms"]),
                (
                    f"{f3(row['slo_hot'])}/"
                    f"{f3(row['slo_limited'])}/"
                    f"{f3(row['slo_ours'])}"
                ),
                (
                    f"{row['privacy_hot']:.1f}/"
                    f"{row['privacy_ours']:.1f}"
                ),
            ]) + r" \\"
        )
    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cloud-weakness scenarios. Lower p95 TTFT is better. "
        r"Evidence tags separate measured serving placeholders from "
        r"cost-anchored edge-cache results.}",
        r"\label{tab:cloud-weakness-main}",
        r"\begin{tabular}{llrrrrll}",
        r"\toprule",
        (
            r"Scenario & Evidence & Cloud hot & Cloud limited & Ours & "
            r"$\Delta$ limited & SLO H/L/O & Privacy C/O \\"
        ),
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])


def trace_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| trace case | p95 wins | SLO wins | mean p95 delta | worst p95 delta | privacy delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | "
            f"{row['p95_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{row['slo_wins_vs_cache_limited']}/{row['scenarios']} | "
            f"{f2(row['mean_p95_delta_vs_cache_limited_ms'])} | "
            f"{f2(row['worst_p95_delta_vs_cache_limited_ms'])} | "
            f"{row['privacy_delta']:.1f} |"
        )
    return lines


def provider_gap_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| provider-gap case | p95 wins | SLO wins | mean p95 delta | delta vs hot cloud | privacy delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | "
            f"{row['p95_wins_vs_cache_limited_cloud']}/{row['scenarios']} | "
            f"{row['slo_wins_vs_cache_limited_cloud']}/{row['scenarios']} | "
            f"{f2(row['mean_p95_delta_vs_cache_limited_cloud_ms'])} | "
            f"{f2(row['mean_p95_delta_vs_hot_cloud_ms'])} | "
            f"{row['privacy_exposure_delta']:.1f} |"
        )
    return lines


def main() -> None:
    proof = load(PROOF)
    audit = load(AUDIT)
    provider_gap = load(PROVIDER_GAP)
    hotcold_provider_gap = load(HOTCOLD_PROVIDER_GAP)
    metric_matrix = load(METRIC_MATRIX)
    overlap = load(OVERLAP)
    main_rows = proof["main_rows"]
    trace_rows = proof["trace_suite_rows"]
    provider_gap_rows = provider_gap["rows"]
    provider_gap_anchor = provider_gap["provider_gap_anchor"]
    hotcold_pg_rows = hotcold_provider_gap["provider_gap_rows"]
    hotcold_pg_comparisons = hotcold_provider_gap["comparisons"]
    hotcold = [row for row in main_rows if row["scenario"].startswith("Hot-cold")]
    prefetch = hotcold[0]
    limited = hotcold[1]
    req_status = {row["requirement"]: row for row in audit["requirements"]}

    lines = [
        "# Evaluation Draft: Cloud-Weakness Goal",
        "",
        "## 最终目标",
        "",
        (
            "最终目标不是简单把 LoRA 从 cloud 搬到 Jetson，也不是只证明 edge 比 "
            "Jetson all-edge 更快；真正目标是通过 partial placement、mixed-precision "
            "wire、edge adapter cache/prefetch、multi-request batching 和 scheduler，"
            "让 edge-owned adapter 的系统在性能上逼近 all-cloud hot-cache，并在 "
            "cloud cache-limited、large-catalog、hot/cold switching 等 all-cloud "
            "弱点场景中达到或超过 all-cloud，同时保留 adapter 不出边缘侧的隐私和"
            "部署优势。"
        ),
        "",
        (
            "换句话说，论文主 claim 应该是：partial/mixed/cache/batch scheduler "
            "把 edge-owned adapter 的额外通信与调度开销压到接近 cloud hot-cache；"
            "当 cloud 无法无限常驻所有 LoRA、需要频繁加载/切换 adapter 时，our 可以"
            "比 cache-limited cloud 获得更好的 p95/p99、SLO、云端显存占用和 "
            "adapter 隐私。"
        ),
        "",
        "## Baseline 口径",
        "",
        "| baseline | 含义 | 论文中怎么使用 |",
        "|---|---|---|",
        (
            "| all-cloud hot-cache | 所有 adapter 已经在 cloud GPU 侧常驻 | "
            "理想 raw-latency 上界；our 的目标是逼近它，但不把它当作必须全面超过的现实系统 |"
        ),
        (
            "| all-cloud cache-limited | cloud 只能缓存部分 adapter，miss 时触发 load/unload | "
            "真实多租户/多 adapter 弱点 baseline；our 的目标是在 p95/p99、SLO、cloud memory "
            "和 privacy 上超过它 |"
        ),
        (
            "| our edge-owned adapter | base 在 cloud，adapter/cache/policy 在 edge，"
            "通过 scheduler 决定 partial/mixed/batch/cache | "
            "最终系统目标；当前结果分为 placeholder、cost-anchored simulation 和 trace proxy 三层证据 |"
        ),
        "",
        "## 当前最强结论",
        "",
        (
            f"在 A100 hot/cold workload 中，all-cloud hot-cache 的 p95 TTFT 为 "
            f"{f2(prefetch['all_cloud_hot_p95_ttft_ms'])} ms，cache-limited cloud 为 "
            f"{f2(prefetch['all_cloud_limited_p95_ttft_ms'])} ms。cost-anchored "
            f"edge prefetch 的 p95 TTFT 为 {f2(prefetch['ours_p95_ttft_ms'])} ms，"
            f"edge cache-limited 为 {f2(limited['ours_p95_ttft_ms'])} ms，分别比 "
            f"cache-limited cloud 低 {abs(prefetch['ours_vs_limited_delta_ms']):.2f} ms "
            f"和 {abs(limited['ours_vs_limited_delta_ms']):.2f} ms。SLO 从 cloud 的 "
            f"{f3(prefetch['slo_hot'])}/{f3(prefetch['slo_limited'])} 提升到 ours 的 "
            f"{f3(prefetch['slo_ours'])}，cloud adapter privacy exposure 从 "
            f"{prefetch['privacy_hot']:.1f} 降到 {prefetch['privacy_ours']:.1f}。"
        ),
        "",
        (
            "这支持的核心 claim 是：在 all-cloud 的 cache/catalog/hot-cold 弱点场景下，"
            "partial/mixed/cache/batch scheduler 可以把 adapter load tail 从 cloud path "
            "移走，并把 edge-owned adapter 的通信开销控制在可接受范围内，使 "
            "p95/SLO/cloud memory/privacy 形成优势。"
        ),
        "",
        "## 主表",
        "",
        *markdown_main_table(main_rows),
        "",
        "## Trace-level generalization",
        "",
        (
            "Trace suite 覆盖 10/50/100 adapters 与 2/4/8/16 req/s。optimized target "
            "在 cloud load=100 ms、500 ms 和 measured-load 三种设定下，对 cache-limited "
            "cloud 的 p95 wins 都是 12/12。它说明目标 scheduler 形状在更大矩阵上成立，"
            "但仍是 trace-level proxy，不是 production vLLM request-rate 证明。"
        ),
        "",
        *trace_table(trace_rows),
        "",
        "## Provider-gap anchored target",
        "",
        (
            "为了避免 optimized target 过于乐观，新增 provider-gap anchored target："
            "先用真实 edge request-rate bridge 定位 gap，再用 grouped/fused provider "
            "投影替换当前串行 RPC。真实 trace 中 edge-local p95 gap 为 "
            f"{f2(provider_gap_anchor['edge_vs_local_p95_ttft_delta_ms'])} ms，"
            "p95 对应最慢 batch provider RTT 为 "
            f"{f2(provider_gap_anchor['max_formal_batch_provider_roundtrip_ms'])} ms，"
            "Jetson compute 只有 "
            f"{f2(provider_gap_anchor['max_formal_batch_provider_compute_ms'])} ms。"
        ),
        "",
        *provider_gap_table(provider_gap_rows),
        "",
        (
            "这个更保守的 target 显示：cloud miss=100 ms 时 ours 还不能赢；"
            "cloud miss=500 ms 时 mean/p95 两档 provider-gap grouped target 都取得 "
            "12/12 p95 wins，但 SLO 仍为 0/12。结论是 grouped/fused provider 能支撑 "
            "all-cloud 弱点场景下的 p95 优势，但最终 SLO 还需要 serving-level "
            "overlap、batching、prefetch 和更深的 fused resident worker。"
        ),
        "",
        "## Overlap sensitivity",
        "",
        (
            "`serving_overlap_sensitivity_20260629.md/json` 进一步回答 TPOT/SLO 短板："
            "如果 serving-level batching/overlap 能隐藏一部分 remote provider cost，"
            "需要多少 overlap 才能从 p95 优势推进到 SLO 优势。"
        ),
        "",
        "| case | required overlap for 12/12 p95 wins | required overlap for 12/12 SLO wins | p95 delta at 90% overlap | p95 TPOT at 90% overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in overlap["cases"]:
        label = case["label"]
        threshold = overlap["thresholds"][label]
        row90 = next(row for row in case["rows"]
                     if abs(row["overlap_fraction"] - 0.9) < 1e-9)
        lines.append(
            f"| {label} | "
            f"{threshold['p95_wins_12_of_12']:.0%} | "
            f"{threshold['slo_wins_12_of_12']:.0%} | "
            f"{f2(row90['mean_p95_delta_vs_hot_ms'])} ms vs hot / "
            f"{f2(row90['mean_p95_delta_vs_cache_limited_ms'])} ms vs limited | "
            f"{f2(row90['mean_p95_tpot_ms'])} ms |"
        )
    lines.extend([
        "",
        (
            "这说明 p95 win 本身不需要 overlap，但 SLO 需要隐藏约 50%-75% remote "
            "provider latency；90% overlap 时，provider-gap target 已接近 hot-cache "
            "cloud，只剩约 21-35 ms p95 TTFT gap。"
        ),
        "",
        "## Hot/cold provider-gap check",
        "",
        (
            "同样的 provider-gap anchor 也接入了真实 A100 hot/cold 100-adapter run。"
            "在这个 run 中，all-cloud hot-cache p95 TTFT 为 749.92 ms，cache-limited "
            "cloud 为 480.75 ms。把原 71.45 ms residual 换成更保守的 "
            "214.35/347.69 ms residual 后，ours 四个 prefetch/cache-limited rows "
            "仍然都低于 cache-limited cloud p95。"
        ),
        "",
        "| hot/cold provider-gap row | residual | p95 TTFT | delta vs cache-limited | delta vs hot | privacy |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row, comp in zip(hotcold_pg_rows, hotcold_pg_comparisons):
        lines.append(
            f"| {row['mode_key']} | "
            f"{f2(row['mean_edge_residual_ttft_ms'])} | "
            f"{f2(row['p95_ttft_ms'])} | "
            f"{f2(comp['delta_vs_cache_limited_p95_ttft_ms'])} | "
            f"{f2(comp['delta_vs_cloud_hot_p95_ttft_ms'])} | "
            f"{row['privacy_exposure']:.1f} |"
        )
    lines.extend([
        "",
        (
            "这说明在 hot/cold 切换这个 all-cloud 弱点场景中，provider-gap anchored "
            "ours 仍能保住 p95 优势和 adapter privacy；但由于 p95 TTFT 已高于 "
            "200 ms，SLO 仍不能 claim。"
        ),
        "",
        "## Metric coverage",
        "",
        (
            "`all_cloud_weakness_metric_matrix_20260629.md/json` 把目标指标统一到一张表："
            "TTFT、TPOT、throughput、SLO、p95/p99、cloud memory、adapter load path "
            "和 privacy boundary。provider-gap anchored rows 的结论是：p95/p99 TTFT "
            "和 privacy 有优势，但 TPOT/SLO 仍是短板。"
        ),
        "",
        "| scope | p95 TTFT delta | p99 TTFT delta | p95 TPOT | throughput | SLO | memory saved | load events | privacy delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| zipf mean anchor | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['mean_delta_p95_vs_limited_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['mean_delta_p99_vs_limited_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['ours']['mean_p95_tpot_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['ours']['mean_throughput_req_s'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['ours']['mean_slo'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_mean']['cloud_memory_saved_gib'])} GiB | "
            f"{metric_matrix['zipf_provider_gap_mean']['ours']['adapter_load_events']} | "
            f"{metric_matrix['zipf_provider_gap_mean']['privacy_delta']:.1f} |"
        ),
        (
            f"| zipf p95 anchor | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['mean_delta_p95_vs_limited_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['mean_delta_p99_vs_limited_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['ours']['mean_p95_tpot_ms'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['ours']['mean_throughput_req_s'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['ours']['mean_slo'])} | "
            f"{f2(metric_matrix['zipf_provider_gap_p95']['cloud_memory_saved_gib'])} GiB | "
            f"{metric_matrix['zipf_provider_gap_p95']['ours']['adapter_load_events']} | "
            f"{metric_matrix['zipf_provider_gap_p95']['privacy_delta']:.1f} |"
        ),
        (
            f"| hot/cold prefetch mean | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_mean']['delta_p95_vs_limited_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_mean']['delta_p99_vs_limited_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_mean']['mean_p95_tpot_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_mean']['mean_throughput_req_s'])} | "
            "n/a | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_mean']['cloud_memory_saved_gib'])} GiB | "
            f"{metric_matrix['hotcold_provider_gap']['ours_mean']['adapter_load_events']} | "
            f"{metric_matrix['hotcold_provider_gap']['ours_mean']['privacy_delta']:.1f} |"
        ),
        (
            f"| hot/cold edge-limited p95 | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_p95']['delta_p95_vs_limited_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_p95']['delta_p99_vs_limited_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_p95']['mean_p95_tpot_ms'])} | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_p95']['mean_throughput_req_s'])} | "
            "n/a | "
            f"{f2(metric_matrix['hotcold_provider_gap']['ours_p95']['cloud_memory_saved_gib'])} GiB | "
            f"{metric_matrix['hotcold_provider_gap']['ours_p95']['adapter_load_events']} | "
            f"{metric_matrix['hotcold_provider_gap']['ours_p95']['privacy_delta']:.1f} |"
        ),
        "",
        "## 可以写进论文的 wording",
        "",
        (
            "Under cloud-weakness scenarios with a large LoRA catalog and hot/cold "
            "adapter shifts, edge-owned adapter caching with a cost-anchored grouped "
            "residual model reduces p95 TTFT by 337-363 ms over cache-limited "
            "all-cloud while reducing cloud-side adapter exposure from 1.0 to 0.0. "
            "Across a 10/50/100-adapter trace-level sweep, the optimized scheduler "
            "target wins p95 latency in 12/12 scenarios under a conservative 100 ms "
            "cloud adapter-load penalty. A provider-gap-anchored grouped target is "
            "more conservative: it wins p95 in 12/12 scenarios when cloud adapter "
            "miss cost is 500 ms, but not when the miss cost is only 100 ms. "
            "On the measured A100 hot/cold run, provider-gap anchored rows remain "
            "61-220 ms faster in p95 TTFT than cache-limited all-cloud while "
            "keeping cloud adapter exposure at 0.0."
        ),
        "",
        "中文表述：最终目标是通过 partial/mixed/cache/batch scheduler 逼近 all-cloud hot-cache，并在多 adapter、cloud cache 受限和 hot/cold 切换场景中超过 cache-limited all-cloud；当前 cost-anchored 证据显示它已经能在 p95/SLO/privacy 上超过 cache-limited cloud，同时保持 adapter 不进入云侧。",
        "",
        "## 不能这样 claim",
        "",
        "- 不能说 production real-residual request-rate serving 已经完成。",
        "- 不能把 Zipf 10/50/100 的 ours placeholder 行写成最终 hybrid compute 结果。",
        "- 不能把 trace-level proxy 写成真实 vLLM online serving 结果。",
        "- 不能说 INT4/INT8 某一种精度全局最优；precision 需要由 scheduler 按 layer/module/quality/cost 动态选择。",
        "",
        "## 下一步实验",
        "",
        "| 优先级 | 实验 | 目的 |",
        "|---|---|---|",
        (
            "| P0 | serving-level cache/batch scheduler proof | 用真实或 cost-anchored grouped residual "
            "替换 placeholder，直接对比 cloud hot-cache、cloud cache-limited、our 三种部署 |"
        ),
        (
            "| P1 | fused/co-scheduled resident worker | 减少 per-module RPC/encode/decode/payload tail，"
            "验证 production real-residual request-rate path |"
        ),
        (
            "| P2 | distinct adapter catalog | 把逻辑 alias catalog 换成真实 distinct adapters，"
            "同时复核 quality 与 latency |"
        ),
        (
            "| P3 | policy ablation: partial/mixed/cache/batch | 分别关闭 partial、mixed、edge cache、batch scheduler，"
            "证明每个组件对 p95/SLO/memory/privacy 的贡献 |"
        ),
        "",
        "## LaTeX 主表草稿",
        "",
        "```latex",
        latex_main_table(main_rows),
        "```",
        "",
        "## Evidence coverage",
        "",
        f"- 10/50/100 adapters: {req_status['多 adapter 数量 10/50/100']['status']}",
        f"- Zipf/hot-cold: {req_status['adapter 请求分布 Zipf / hot-cold']['status']}",
        f"- request-rate sweep: {req_status['并发请求 request-rate sweep']['status']}",
        f"- cloud cache limit: {req_status['cloud LoRA cache 限制']['status']}",
        f"- edge cache/prefetch: {req_status['our edge cache/prefetch']['status']}",
        f"- approach/exceed all-cloud: {req_status['our 接近或超过 all-cloud']['status']}",
    ])
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
