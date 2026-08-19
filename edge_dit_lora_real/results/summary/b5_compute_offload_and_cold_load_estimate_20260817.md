# Corrected B=5 Compute-Offload and Cold-Load Estimates

All results in this document are **[Estimated from Measured inputs]**. They replace neither a real Cloud-Edge B=5 execution nor a measured B=5 Cold-LoRA run.

## Scope

- B=5, five concurrent requests, five distinct LoRA adapter groups.
- Current uncoalesced Cloud hook: `5440` remote calls (`1088` modules/steps per adapter group × `5` groups).
- Measured Warm All-Cloud B=5 burst: `16,977.089 ms`, `0.294515 image/s`.
- Historical Base-only B=5 control: `12,489.087 ms`.
- Observed B=5 Warm All-Cloud minus Base-only control: `4,488.002 ms`.

## LoRA Path Allocation

The fine-grained B=1 CUDA Event trace is used only for the structural share of the observed B=5 LoRA increment. It is not treated as a direct B=5 timing measurement because detailed instrumentation perturbs Warm execution.

| B=1 fine trace component | CUDA time (ms) | Role after A/B offload |
| --- | ---: | --- |
| LoRA A+B GEMM | 257.697 | removed from Cloud; added on Edge |
| Routing / mask / gather / residual / writeback | 1,266.630 | remains on Cloud |
| Other `lora_total` remainder | 399.343 | conservatively remains on Cloud |
| `lora_total` | 1,923.671 | allocation denominator |

| Calibrated B=5 Warm-minus-Base increment | Time (ms) |
| --- | ---: |
| Cloud A+B credit that can be removed | 601.218 |
| Retained Cloud path, including unknown remainder | 3,886.784 |

## Event 1 — Compute-Offload with Retained Cloud LoRA Path

Formula:

```text
T = T_all_cloud_warm
    − calibrated Cloud(A+B)
    + remote_calls × Edge(A+B)
    + remote_calls × T_comm
```

Cloud routing prepare, slot unique, row mask, input/output gather, residual add, indexed writeback, and the currently unattributed `lora_total` remainder are retained. The Edge A+B assumption is `2.002 ms/RPC`.

| T_comm / RPC (ms) | Edge A+B total (ms) | Comm total (ms) | Estimated B=5 burst (ms) | Estimated throughput (image/s) | vs Warm All-Cloud |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.200 | 10,890.880 | 1,088.000 | 28,354.751 | 0.176337 | -40.13% |
| 2.000 | 10,890.880 | 10,880.000 | 38,146.751 | 0.131073 | -55.50% |

Result: with the current uncoalesced `5440`-RPC design, the estimated Edge A+B work plus even 0.200 ms per RPC exceeds the calibrated Cloud A+B credit. This estimate therefore predicts lower, not higher, B=5 throughput than the measured Warm All-Cloud path.

## Event 2 — All-Cloud Cold-LoRA Loading

Formula:

```text
T = T_all_cloud_warm + cold_load_count × measured GPU slot swap-in
```

The measured single-request CPU-cached/GPU-cold swap-in mean is `665.177 ms` per LoRA. This scenario assumes all `5` distinct LoRAs must load serially into GPU slots before their residual work can run.

| Warm B=5 burst (ms) | Added cold loads (ms) | Estimated cold B=5 burst (ms) | Estimated throughput (image/s) | vs Warm All-Cloud |
| ---: | ---: | ---: | ---: | ---: |
| 16,977.089 | 3,325.885 | 20,302.974 | 0.246269 | -16.38% |

The original B=5 All-Cloud run has all 31 adapters GPU-resident and therefore has zero swap-in/out. The Cold-LoRA row is a separate five-load estimate, not a reinterpretation of that Warm result.

## Limits

- The B=5 base control is the historical memory_only Base-only execution. It is used only to calibrate the observed B=5 LoRA increment, not as a real offload result.
- The B=1 fine-grained CUDA Event trace perturbs Warm execution. Its operation shares allocate the measured B=5 LoRA increment; they are not direct B=5 operation measurements.
- The 2.002 ms Edge A+B value is a representative per-RPC GEMM assumption from the prior latency model, not a measured full 136-module B=5 Edge execution.
- The Cold-LoRA estimate assumes five serial CPU-to-GPU slot loads. Concurrent loading, resident slots, and cache state can change it.
