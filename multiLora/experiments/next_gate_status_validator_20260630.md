# Next Gate Status Validator（2026-06-30）

这份 validator 检查 gates 1-4 是否已经有足够证据推进。它会优先读取真实产物；如果产物缺失，就明确标成 blocked 或 waiting。

## Overall

| item | value |
|---|---:|
| overall status | not_ready_for_gate_4 |
| can run gate 4 | false |
| can completion audit | false |
| first non-pass gate | 1 |

## Gates

| gate | status | threshold | observed | reason |
|---:|---|---|---|---|
| 1 | blocked | p95 residual < 40 ms | n/a ms | missing measured fused/overlap trace or p95 residual >= 40 ms |
| 2 | waiting | effective p95 residual <= 20 ms | n/a ms | waiting for Gate 1 |
| 3 | waiting | token-path p95 residual <= 10 ms | n/a ms; p95 TPOT=n/a ms; p95 e2e=n/a ms | waiting for Gate 2 |
| 4 | waiting | matrix valid=true and final validator overall_complete=true | matrix_valid=False; final_complete=False | waiting for Gates 1-3 |

## Evidence

- Gate 1: `missing`
- Gate 2: `missing`
- Gate 3: `missing`
- Gate 4: `missing`

## Gate 4 Command

```bash
.venv/bin/python multiLora/experiments/run_real_serving_cloud_weakness_suite.py --base-url http://localhost:8016 --base-model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca --adapter-manifest multiLora/experiments/real_serving_lora_manifest_qwen3_0p6b_animals.json --prompts multiLora/experiments/gsm8k_math_prompts.jsonl --date 20260630_fused_overlap_measured --adapter-counts 10 50 100 --workloads zipf hot_cold --request-rates 2 4 8 16 --cloud-cache-slot-list 2 8 --edge-cache-slot-list 2 8 --requests 80 --max-tokens 16 --base-cloud-memory-gib 6.45 --alias-adapters --simulate-edge-cache --edge-prefetch-all --edge-cost-trace-jsonl multiLora/experiments/<fused_overlap_provider_trace>.jsonl --edge-cost-trace-percentile p95 --edge-cost-scale 1.0
```
