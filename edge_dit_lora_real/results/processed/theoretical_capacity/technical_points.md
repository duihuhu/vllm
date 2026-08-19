# 技术点清单

| 技术点 | 解决的问题 | 实现位置 | 结果证据 |
| --- | --- | --- | --- |
| safetensors metadata and tensors | Identify unique real adapters | inventory_real_loras.py | lora_inventory.csv |
| rank, targets, parameters, BF16 size | Quantify each adapter | inventory_real_loras.py | lora_inventory.json |
| CUDA allocator accounting | Separate allocated/reserved/free | measure_memory.py | memory_measurements.json |
| base/runtime/activation VRAM ledger | Find the adapter pool | calculate_capacity.py | vram_breakdown.json |
| adapter manager and cache policy | State framework cache limits | simulate_cache_workload.py | cache_benefit.json |
| LRU, Zipf, Poisson simulation | Locate cache benefit boundary | simulate_cache_workload.py | cache_workload_trace.jsonl |
| 4-GPU replicated/sharded placement | Avoid pooling independent VRAM | calculate_capacity.py | lora_cache_capacity.json |
| admission and OOM boundary | Estimate request slots | build_request_capability_matrix.py | request_capability_matrix.csv |
| latency and 60-second SLO | Separate memory from service capacity | build_request_capability_matrix.py | request_capability_summary.json |
| BF16 activation/residual tracing | Measure per-request wire bytes | trace_offload_bytes.py | offload_trace.json |
| forward hooks and actual NFE | Verify nine transformer forwards | trace_offload_bytes.py | offload_trace.actual_nfe |
| module RPC and block fusion | Compare naive and fused transport | calculate_capacity.py | offload_communication.json |
| 9 Gbps, RTT, serialization | Compute network lower bounds | calculate_capacity.py | offload_communication.json |
| whole-request routing | Evaluate low-byte cloud-edge routing | calculate_capacity.py | throughput_600s.json |
| resolution and batch sensitivity | List executable request classes | build_request_capability_matrix.py | request_capability_matrix.csv |
| NVML and tegrastats integration | Calibrate power | calibrate_latency_power.py | calibration.power |
| Jetson real adapter residency | Measure edge unified-memory footprint | calibrate_edge_lora.py | edge_lora_measurements.json |
| Jetson real LoRA A/B GEMM | Calibrate edge residual compute | calibrate_edge_lora.py | edge_lora_measurements.gemm_median_ms |
| GPU-hour, PUE, cost, energy | Account for ten requests | calculate_capacity.py | cost_energy_10_requests.json |
| schema, units, repeatability | Prevent invalid conclusions | validate_outputs.py | summary.validation |

> 功耗同步采样与 Jetson 完整模型运行仍为 blocked；对应结论只使用上界或敏感性分析。
