# Stage-batch RTT Floor Analysis

- provider rows: 32
- measured TCP floor: 58.00 ms
- dominant bottleneck: external_roundtrip_floor
- next optimization: reduce_external_roundtrip_count_with_request_scope_coalescing

## Summary

| metric | mean | p50 | p95 | max | sum |
|---|---:|---:|---:|---:|---:|
| provider_roundtrip_ms | 84.97 | 59.06 | 171.77 | 650.16 | 2718.97 |
| provider_wait_ms | 88.90 | 58.74 | 198.10 | 649.98 | 2844.66 |
| provider_hidden_fraction | 0.04 | 0.03 | 0.07 | 0.36 | 1.37 |
| local_worker_roundtrip_sum_ms | 0.53 | 0.49 | 0.80 | 1.01 | 17.04 |
| request_payload_kib | 7.85 | 2.11 | 18.12 | 103.09 | 251.10 |
| response_payload_kib | 11.45 | 6.09 | 51.38 | 104.08 | 366.52 |

## Per Request

| request | rows | unique stages | sum RTT | TCP floor sum | best one-frame saving |
|---|---:|---:|---:|---:|---:|
| cmpl-e2e_prebase_submit_stagebatch_bp_9220_req1-0-0-81f7aaba | 32 | 4 | 2718.97 | 1856.00 | 1798.00 |

## First Rows

| layer | stage | req KiB | resp KiB | RTT | worker local | hidden |
|---|---|---:|---:|---:|---:|---:|
| qkv_proj | attention_input | 18.1 | 70.1 | 235.51 | 1.01 | 0.112 |
| o_proj | attention_output | 18.1 | 10.6 | 60.19 | 0.65 | 0.362 |
| gate_up_proj | mlp_input | 18.1 | 104.1 | 119.62 | 0.98 | 0.025 |
| down_proj | mlp_output | 103.1 | 36.1 | 650.16 | 0.65 | 0.004 |
| qkv_proj | attention_input | 2.1 | 6.1 | 59.26 | 0.53 | 0.015 |
| o_proj | attention_output | 2.1 | 2.6 | 59.11 | 0.52 | 0.028 |
| gate_up_proj | mlp_input | 2.1 | 8.1 | 59.05 | 0.54 | 0.036 |
| down_proj | mlp_output | 7.1 | 4.1 | 59.51 | 0.49 | 0.029 |
| qkv_proj | attention_input | 2.1 | 6.1 | 59.21 | 0.49 | 0.031 |
| o_proj | attention_output | 2.1 | 2.6 | 58.98 | 0.50 | 0.035 |
| gate_up_proj | mlp_input | 2.1 | 8.1 | 58.91 | 0.49 | 0.032 |
| down_proj | mlp_output | 7.1 | 4.1 | 59.14 | 0.45 | 0.028 |
