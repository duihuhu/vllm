# Z-Image-Turbo Multi-LoRA Cloud–Edge Serving Final Report

更新时间：2026-08-16。除非明确标记为 `[Estimated]`、`[Theoretical]` 或
`[Simulated]`，本文数字均为 `[Measured]`。

## Executive Conclusion

### 2026-08-16 Corrected Single-Request Base / Warm / Cold Supplement

The first single-request comparison is superseded. It used
`warmup-runs=0`, while the internal vLLM-Omni dummy warmup used a smaller
512x512 latent shape than the measured 1024x1024 request. Its fixed
Base→Warm→Cold order also allowed the later Cold process to benefit from
driver/kernel/cache state initialized by Warm. The old raw files remain for
audit, but they are not used for the corrected claim.

The corrected run adds one unmeasured 1024x1024 LoRA/base warmup before the
measured request and alternates Warm/Cold order across five repeats. It uses
the formal Docker `vllm-adapter` / Conda `vllm-env` environment, GPU2, TP=1,
DP=1, 1024x1024, eight denoise steps, one measured request per fresh engine.

`[Measured, single GPU, C=1, B=1]` The corrected results are:

| State | Mean wall (ms) | Mean CUDA denoise (ms) | Mean non-denoise (ms) | Peak HBM (GiB) | Swap-in/out |
|---|---:|---:|---:|---:|---:|
| Base-only | 2467.822 | 2124.163 | 343.658 | 21.586 | 0 / 0 |
| Warm-LoRA | 4147.825 | 3791.764 | 356.061 | 21.973 | 0 / 0 |
| GPU-Cold LoRA | 4792.529 | 3783.954 | 1008.576 | 21.973 | 1 / 1 |

Warm-minus-Base wall time is `1680.003 ms (68.08%)`. Synchronized CUDA denoise
increases by `1667.600 ms`, while non-denoise request time increases by only
`12.403 ms`. Therefore, for this corrected one-request control, the dominant
Warm-LoRA cost is real residual/routing computation inside the DiT forward.

Corrected Cold-minus-Warm wall time is `+644.705 ms (15.54%)` on mean latency;
the median difference is `+212.778 ms (5.18%)`, and all five paired repeats
have Cold slower than Warm. CUDA denoise differs by only `-7.810 ms`, while
the non-denoise request path increases by `+652.515 ms`. Direct swap-in
telemetry averages `665.177 ms`, agreeing within `12.663 ms`. This establishes
that GPU-Cold LoRA loading is included and causes a positive request-latency
penalty.

Initial `lora_cache_add` from disk/file into CPU cache remains outside the
request timer. The corrected GPU-Cold state is CPU-cached but GPU-nonresident;
it measures CPU→GPU slot loading inside the request. Full corrected data,
per-replicate paths and the figure are in
`results/summary/single_request_shape_warmup_20260816.md` and
`results/summary/single_request_shape_warmup_latency_20260816.png`.

### Latest Multi-GPU Causal Status — 2026-08-15

`[IMPLEMENTED / NOT MEASURED]` The new formal multi-GPU causal comparison is
implemented but has not started. It is the only design that can answer the two
requested questions under matched multi-LoRA and multi-GPU conditions:

1. **Exp4 capacity conversion:** `DP4` and true `TP2DP2` each compare matched
   All-Cloud versus Offload-Equivalent (`memory_only`) bursts. The batch-search
   workload has 32 simultaneous requests: 8 Base-only and 24 logical LoRA
   requests, 10 content-distinct active Cloud LoRAs, six Cloud GPU slots, and
   configurable `B=1..8`; its C-peak phase searches `C=1..32` while retaining
   the request mix proportionally. Every B/C candidate uses 2 warmups plus one
   real screening measurement; only the selected `(Bmax, Cpeak)` point uses
   2 warmups plus 5 formal measurements. It records per-GPU peak HBM, actual
   batch, active/waiting scheduler state, makespan, P50/P95 and aggregate
   throughput.
2. **Exp5 loading-latency conversion:** the same two topologies compare
   No-LoRA, Warm-LoRA, Cold-LoRA and Offload-Equivalent. Cold chooses adapters
   outside six preloaded GPU slots and rejects a trial without measured swap
   in/out telemetry. Every repeat starts a fresh engine, so a preceding cold
   trial cannot accidentally make a later one warm.

No valid result currently pairs All-Cloud and Offload-Equivalent with this
same workload and topology. The older measured DP4/TP2DP2 All-Cloud points are
valuable routing/topology evidence but use different resolution/concurrency and
lack the matched offload arm. They **cannot** establish either an HBM-to-
throughput gain or a load-avoidance-to-latency gain. TP4 remains
`[Measured: Unsupported]` because the model has 30 attention heads, not
divisible by four.

Formal execution is presently blocked rather than skipped: at the latest check
on 2026-08-15, an external SGLang service occupied GPU0/1/3 by approximately
3.7/30.9/31.3 GiB, and the current account lacked Docker-daemon access needed
to enter `vllm-adapter` / `vllm-env`. No external process was killed and no
synthetic result was generated. When the GPUs are genuinely idle and Docker
access is available, `scripts/run_multigpu_replay_when_gpus_free.sh` performs the
ordered replay: Exp1 DP4, Exp1 TP2DP2, Exp4, Exp5, then the Exp4/Exp5 summary.
Its required-data inventory and estimated 14--22 hour dedicated-GPU window are
recorded in `docs/multigpu_rerun_queue_20260815.md`.

### 2026-08-15 Revised Exp1–Exp6 Execution Status

The following status supersedes older statements in this report when they
describe the same metric. It distinguishes a real capacity/result boundary
from an implementation/control-plane failure.

- `[Measured] Exp1` is now a formal 30-request barrier-burst matrix on Docker
  `vllm-env` / GPU0: resident `N=0/2/8/16/24/31`, configured batch
  `B=1..6`, client concurrency `30`, fixed 1024x1024 / 8-step request, zero
  warmup. The merged manifest contains all `36` planned cells and all raw
  `result.json` files; `30` cells validate and `6` B=6 cells do not. N=0/2/8
  comes from the first run; N=16/24/31 was rerun with the verified 31-entry,
  tensor-content-distinct Derived catalog. At B=1, peak allocated HBM rises
  from `21.586 GiB` (N=0) to `21.973 GiB` (N=2) and `22.680 GiB` (N>=8), then
  plateaus because only six GPU LoRA slots are configured. N>=8 produces real
  slot replacement: B=1 has `24/24` swap-in/out events and B=5 has at least
  `10/10` events. The B=6 failures also occur for base-only N=0 and N=2 and
  report `RPC result router is closed`; there is no CUDA OOM telemetry, so the
  stable validated boundary is B=5 and B=6 is not called an OOM boundary.
- `[Measured] Exp2` with the same real mixed-LoRA workload completed B=`5`:
  actual batch `5`, peak active requests `5`, 16 distinct measured adapter
  artifacts, and `20/20` swap-in/swap-out events. Mean wall time was
  `38.616 s` per two-wave trial and peak allocated HBM was `22.55 GiB`.
  B=`6` completed all eight DiT steps with real batch six but then produced an
  `EngineCore`/output-path failure and no valid `result.json`; telemetry has
  no CUDA OOM event. Therefore the valid stable measured point is
  `B_max_all_cloud=5`; B=6 is an EngineCore boundary, not an OOM claim.
- `[Measured] Exp3` single-GPU concurrency proof with `C_client=8` and
  `configured_max_batch_size=5` reached `C_active=5`, `Q_waiting=3`, actual
  batches of `5` and `3`, and completed successfully with eight distinct LoRA
  artifacts plus `4/4` slot swap events. Mean wall time was `61.450 s` for the
  two-wave trial. This is the single-GPU scheduler point; the supported
  four-GPU throughput topologies are reported separately below.
- `[Measured] Exp3/Exp4` multi-replica control RPC was fixed at the protocol
  boundary: `StageDiffusionClient` had emitted message type `rpc`, while
  `StageDiffusionProc` only handled `collective_rpc`. After changing the
  message type and only using all-rank collective semantics for TP>1, both
  four-GPU topologies completed real mixed-LoRA requests. At 512x512, eight
  DiT steps and three measured repeats, the equal global-concurrency point
  produced DP4=`1.66761 image/s` (four replicas, actual batch 1 per replica)
  and TP2DP2=`0.810840 image/s` (two replicas, actual batch 2 per replica).
  The saturation point then reached the configured per-replica batch 4:
  DP4 with `C_client=16` measured `3.04872 image/s`, while TP2DP2 with
  `C_client=8` measured `1.21609 image/s`. Both saturation runs activated
  eight tensor-content-distinct Derived LoRAs, completed all replicas, mapped
  every requested adapter, and verified real GPU-slot swap-in/out telemetry.
  `TP4` remains `[Measured: Unsupported]` because Z-Image has 30 attention
  heads and the implementation supports TP sizes 1 and 2, not 4.
- `[Measured] Exp5` state proof at 1024x1024, eight DiT steps, batch/concurrency
  four: the warm run (preloaded IDs `1..4`) completed in `15.644 s` with zero
  swaps; the cold two-wave run (first IDs `5..8`, then `1..4`) completed in
  `34.996 s` with eight swap-in and eight swap-out events. These are one-repeat
  state-validation measurements, not the planned five-repeat latency matrix.
- `[Measured] Exp6` uses the confirmed internal path Cloud
  `10.195.42.78:2227` to Edge `10.204.109.116:80` through an SSH tunnel.
  The Cloud base-only run used GPU3, 1024x1024, batch 1 and eight DiT steps.
  Two measured requests had wall times `2491.904/2456.577 ms`; their
  kernel-only CUDA Event denoise sums were `2129.003/2133.950 ms`, with
  `266.435 ms` mean per measured denoise step. A real Cloud LoRA residual for
  `layers.0.attention.to_q`, shape `16x3840`, measured `0.073171 ms` by CUDA
  Event. After adding support for PEFT keys ending in
  `.lora_A.default.weight`/`.lora_B.default.weight`, the patched Jetson worker
  loaded `10` catalog adapters and returned Edge CUDA Event data. The stable
  single-RPC Edge GEMM Event was `0.419424 ms`; three sequential requests
  returned `0.331200/0.376096/0.276224 ms` (mean `0.327840 ms`). The new
  framed profile RPC measured `66.941 ms` for `123082 B` transmitted and
  `123223 B` received. This includes connection, SSH tunnel, framing,
  transfers, queueing and host/device copies, and must not be treated as pure
  GEMM or pure network RTT. Because the root-owned worker on `9263` could not
  be replaced by the SSH management account, the rerun used the same patched
  worker code on Edge `9264`, forwarded as Cloud `19264`; the result remains a
  real internal-IP Cloud–Edge measurement.

`Forced swap` in these runs means that a wave requests real adapters absent
from the four occupied GPU slots. The LoRA manager evicts an LRU slot and
copies the requested adapter into that slot; `lora_gpu_slot_swap_out` and
`lora_gpu_slot_swap_in` telemetry are mandatory evidence. It does not inject
synthetic delay or fabricate a measured latency.

- `[Measured]` The revised experiments use eight locally materialized,
  tensor-content-distinct Synthetic/Derived LoRA artifacts with manifest
  verification; they no longer resolve to one shared symlink artifact.
- `[Measured]` Exp1 N=`8/16/24/32` consistently exposes four physical GPU
  LoRA slots and verifies real LRU swap when the two waves move from IDs 1..4
  to IDs 5..8. N above four increases CPU/cache catalog cardinality, not
  simultaneous HBM slots.
- `[Measured]` The valid revised Exp2 stable point is B=5. The revised B=6
  run completed denoise telemetry but failed in EngineCore/output handling
  without a CUDA OOM record; older 2026-08-13 batch-gate runs below are kept
  as historical measurements under a different catalog/run implementation.
- `[Measured]` Supported four-GPU topologies now complete real requests:
  saturated DP4=`3.048719 image/s` and saturated TP2DP2=`1.216095 image/s`,
  both reaching actual batch 4 per replica with eight distinct artifacts and
  verified slot swaps. TP4 remains structurally unsupported.
- `[Measured]` Cloud base-only and Cloud LoRA CUDA Event intervals are now
  available. Jetson CUDA Event remains `[NOT MEASURED]` until the small worker
  script is manually synchronized and restarted.
- `[Implemented, locally verified]` A full eight-step request still expands to
  `1088 x K` LoRA RPCs for K distinct adapter groups. Combined with the
  measured framed-RPC cost and zero capacity benefit, the phase gate still
  rejects a full remote E2E run.

## Environment

- `[Measured]` Cloud container/environment：`vllm-adapter` /
  `vllm-env`，Python `/root/miniconda3/envs/vllm-env/bin/python`。
- `[Measured]` Cloud 可见 `4` 张 RTX 5090；模型路径
  `/data/models/Tongyi-MAI--Z-Image-Turbo`，存在状态 `True`。
- `[Measured]` Edge host `test-desktop`，项目 `/mnt/ssd/cyn/vllm/edge_dit_lora_real`，
  GPU `Orin`。
- `[Measured]` Cloud 入口为 `xuliangliang@10.195.42.78:2227`；Edge 声明入口
  为 `jetson@10.204.109.116:80`，但 `jetson` 账号不可验证。实际可用账号是
  `test`，正式数据路径为 Cloud Docker → host gateway → SSH tunnel → Edge
  localhost worker。
- 环境持续出现 vLLM `0.2.4.dev...` 与 vLLM-Omni `0.26.1.dev...` major/minor
  mismatch warning；结果保留，但这是复现风险。

## Experiment 1 — Formal 30-request HBM and latency matrix

口径：这是正式的 single-GPU 30-request barrier burst。`N` 是 logical resident
LoRA type count；N=0 为 base-only；`B` 是 configured maximum batch size；runtime
记录 actual batch、active/waiting queue、wave、每请求 completion、slot mapping 和
LoRA residual matmul proof。`max_gpu_loras=6` 是 B=6 可能同波调度六个不同
LoRA 的 serving 配置，并不表示 N 个 LoRA 同时占用 HBM。

| N | B=1 peak / makespan | B=2 | B=3 | B=4 | B=5 | B=6 |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | 21.586 GiB / 73.799 s | 21.598 / 74.622 s | 21.609 / 75.197 s | 21.597 / 77.411 s | 21.759 / 74.206 s | NOT VALIDATED |
| 2 | 21.973 GiB / 122.884 s | 21.986 / 107.477 s | 21.997 / 101.878 s | 21.985 / 102.860 s | 22.461 / 99.979 s | NOT VALIDATED |
| 8 | 22.680 GiB / 154.395 s | 22.692 / 121.768 s | 22.702 / 114.291 s | 22.693 / 115.924 s | 22.852 / 106.797 s | NOT VALIDATED |
| 16 | 22.680 GiB / 161.120 s | 22.692 / 136.326 s | 22.702 / 121.112 s | 22.693 / 120.946 s | 22.852 / 116.187 s | NOT VALIDATED |
| 24 | 22.680 GiB / 151.147 s | 22.692 / 127.960 s | 22.702 / 117.809 s | 22.693 / 115.160 s | 22.852 / 117.267 s | NOT VALIDATED |
| 31 | 22.680 GiB / 144.706 s | 22.692 / 126.126 s | 22.702 / 116.722 s | 22.693 / 120.277 s | 22.852 / 113.948 s | NOT VALIDATED |

`[Measured]` HBM curve: at B=1, adding two GPU-resident LoRAs costs
`0.387 GiB` versus base-only; filling the six configured slots costs
`1.094 GiB` versus base-only. N=8, 16, 24 and 31 share the same B=1..5 peak
curve because the excess logical catalog remains outside the six physical GPU
slots. At N>=8, B=1 has `24/24` real slot swap-in/out events; B=5 has
`10/10` at N=8 and `24/24` at N=16/24/31. N=2 has no swaps by design.

`[Measured]` batch curve: all validated B=1..5 cells complete all 30 requests.
The additional request memory from B=1 to B=5 is about `0.172 GiB` for N>=8,
not 1 GiB per request. Makespan does not improve uniformly with B: at N=31 it
falls from `144.706 s` (B=1) to `113.948 s` (B=5), while base-only remains
about `74–77 s`; swap/routing overhead is therefore visible in the real
all-cloud burst, not hidden by an estimated communication term.

`[Measured: invalid boundary]` every B=6 raw run records
`RuntimeError: RPC result router is closed`; none returns all 30 client
requests, and N=0/N=2 fail too. The raw peak snapshots and fallback timing are
retained, but they are not plotted or used as HBM/latency observations. This
is a worker/control-plane stability boundary with no CUDA OOM telemetry, not
an OOM claim and not evidence that LoRA swap itself caused the failure.

Formal artifacts:

- Combined manifest: `results/raw/exp1_formal/exp1_formal_burst_complete_20260815/matrix_manifest.json`.
- Full 36-row CSV/JSON: `results/summary/exp1_formal_burst_complete_20260815_summary.csv` and `results/summary/exp1_formal_burst_complete_20260815_summary.json`.
- Peak HBM figure: `results/summary/exp1_formal_burst_complete_20260815_peak_hbm.png`.
- All-cloud makespan figure: `results/summary/exp1_formal_burst_complete_20260815_all_cloud_latency.png`.
- Source N=0/2/8 manifest: `results/raw/exp1_formal/exp1_formal_burst_seq_20260814T1005Z/matrix_manifest.json`.
- Source N=16/24/31 repair manifest: `results/raw/exp1_formal/exp1_formal_repair_n16_n31_20260814T1110Z/matrix_manifest.json`.

The N=16/24/31 source catalog has 31 deterministic tensor-content-distinct
variants derived from one compatible LoRA. It is valid for residency, routing,
swap and scheduler stress, but not evidence about independently trained LoRA
diversity.

## Historical Exp1 — Resident-weight controls and slot-swap smoke

口径：`N` 是 resident GPU LoRA pool count，`K` 是同一 scheduler wave 中实际请求的 distinct active slots，`B=5` 是真实 DiT batch。`after resident pool` 来自 pool 完成后的 allocator allocated；`measured peak` 来自重置 peak stats 后的 measured interval，不包含模型初始化和 pool 预热历史高水位。

| Resident N | Active K | Pool after preload (GiB) | Measured peak (GiB) | Request interval increment (GiB) | Routing / matmul proof |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 19.384 | 22.726 | 3.342 | slot `[0]` applied |
| 8 | 5 | 20.637 | 23.189 | 2.553 | `[0,1,2,3,4]`, verified |
| 16 | 5 | 22.040 | 24.603 | 2.552 | `[0,1,2,3,4]`, verified |
| 24 | 5 | 23.553 | 26.096 | 2.553 | `[0,1,2,3,4]`, verified |
| 31 | 5 | 24.797 | 27.351 | 2.554 | `[0,1,2,3,4]`, verified |

`[Measured]` `N=31-N=1` 的 pool allocated 增量仍为 `5,812,174,848 B`，但 `N=31/K=5` 的 request interval 增量约为 `2.554 GiB`，并没有随 resident `N` 线性增加。原因是本实现的 LoRA slot backing pool 已在 manager 初始化/slot capacity 路径中预分配；请求期新增的主要是 batch activation/workspace。旧表中 `batch=1 peak - preload` 看起来与 `N` 增量相同，是 allocator 历史峰值和“只用一个 active adapter”共同造成的误导，不是多 LoRA forward 已按请求激活的证据。

旧 batch=1 表保留为 `[Measured: resident-weight-only control]`，不再作为 Multi-LoRA serving peak 结论。完整原始结果和 verified telemetry 见：

- `results/summary/corrected_multi_lora_hbm_20260813.json`
- `results/raw/batch_gate/hbm_boundary_n1_k1_20260813T072000Z/`
- `results/raw/batch_gate/hbm_boundary_n8_k5_20260813T072000Z/`
- `results/raw/batch_gate/hbm_boundary_n16_k5_20260813T072000Z/`
- `results/raw/batch_gate/hbm_boundary_n24_k5_20260813T072000Z/`
- `results/raw/batch_gate/hbm_boundary_n31_k5_20260813T072000Z/`

### 2026-08-14 content-distinct slot-swap smoke

这是 Exp1 新计划要求的真实补充，不替代完整 N-sweep：GPU3、1024×1024、1 step、
`N=32`、GPU slots=`4`、`K=4`、client concurrency=`4`、2 个 sequential scheduler
waves、0 warmup + 1 measured。两轮分别请求 adapters `[1,2,3,4]` 与 `[5,6,7,8]`；
实际 batch 为 `[1,4,4]`，8 个请求对应 `8` 个 tensor-content-distinct weight artifacts。

- `[Measured]` `all_measured_success=true`，mapping 与实际 residual matmul 都观察到
  slots `[0,1,2,3]`。
- `[Measured]` `lora_gpu_slot_swap_out=4`、`lora_gpu_slot_swap_in=4`；因此首次证明
  `N > GPU slots` 下的真实 GPU slot 交换。
- `[Measured]` 两个 wave 合计 `272` 条 `lora_batch_slot_applied` 事件；mean elapsed
  `9261.454 ms`、throughput `0.8638 images/s`。该吞吐是这个 bounded two-wave smoke，
  不是 Exp3 的 C_peak 或 Exp4 的 aggregate throughput。
- 原始结果：`results/raw/c_peak/exp1_swap_smoke_20260814T025251Z/all_cloud/client_4_batch_4/result.json`。

## Experiment 2 — HBM to B_max

> Historical note: the table immediately below is the 2026-08-13 strict
> batch-gate series. It is retained as measured history. The revised
> content-distinct Exp2 run on 2026-08-14 supersedes its B=6 interpretation:
> B=5 is valid; B=6 has EngineCore/output failure with no CUDA OOM telemetry.

条件：1024×1024、8 denoise steps、`1 warmup + 2 measured`，resident `N=31`，每个 batch wave 使用 `K=5`，并由 mapping + residual matmul telemetry 验证 actual batch 和 active slots。

| Mode | Resident GPU LoRA | Stable B_max | Batch 6 | Batch 8 |
| --- | ---: | ---: | --- | --- |
| All-Cloud mixed | 31 | 5 | CUDA OOM | NOT RUN |
| Offload-Equivalent memory-only | 0 | 5 | worker/engine death | NOT RUN |

- `[Measured]` All-Cloud mixed batch=5 peak：`29,368,103,936 B`，throughput `0.2945 images/s`；24 个 denoise scheduler wave 的 mixed mapping 均通过验证。
- `[Measured]` All-Cloud mixed batch=6 达到实际 batch=6 后失败；CUDA 报告申请 `484.00 MiB`，总容量 `31.36 GiB`、仅余约 `479.69 MiB`，随后 worker shutdown。
- `[Measured]` Offload batch=5 peak：`23,363,220,480 B`，throughput `0.4003 images/s`。
- `[Measured]` 旧 All-Cloud batch=8 明确申请 `640 MiB` 时 CUDA OOM；Offload batch=6 只有 worker/engine death，保留为框架/环境稳定性边界，不重标为 OOM。

### 2026-08-17 Correction — `memory_only` Is Not Compute Offload

`Offload-Equivalent memory-only` sends `lora_request=None`; it is a real
Base-only capacity control with no Cloud LoRA residency, no Cloud LoRA routing,
no A/B GEMM, no residual/writeback, no Edge A/B execution, and no `T_comm`.
Therefore its `0.4003 images/s` result must not be interpreted as the expected
throughput of Cloud-Edge A/B-GEMM offload.

`results/summary/b5_compute_offload_and_cold_load_estimate_20260817.md`
recalculates the two relevant `[Estimated from Measured inputs]` B=5 cases:

- Compute-Offload retains all Cloud routing/mask/gather/residual/writeback and
  moves only A+B to Edge. With the current uncoalesced `5440` RPC design, it
  estimates `0.176337 image/s` at `T_comm=0.200 ms/RPC` and
  `0.131073 image/s` at `T_comm=2.000 ms/RPC`, both below the measured Warm
  All-Cloud `0.294515 image/s`.
- All-Cloud Cold-LoRA assumes five serial CPU-to-GPU slot loads using the
  measured `665.177 ms/load` mean. It estimates a `20,302.974 ms` B=5 burst
  and `0.246269 image/s`, versus the measured Warm `16,977.089 ms` and
  `0.294515 image/s`.

These are not B=5 remote or B=5 Cold measured results. They use the measured
B=5 Warm/Base controls, the fine B=1 operation share, the prior representative
Edge A+B model, and the measured B=1 cold swap-in mean. The reproducible data
artifact is `results/summary/b5_compute_offload_and_cold_load_estimate_20260817.json`.

新的 Bmax 原始结果：

- `results/raw/batch_gate/bmax_mixed_n31_k5_b5_strict_20260813T061000Z/`
- `results/raw/batch_gate/bmax_mixed_n31_k5_b6_strict_20260813T061000Z/`

## Experiments 3–5 — Current Execution Status

Exp3 single-GPU scheduler evidence remains valid: `C_client=8`, configured
batch 5, peak active 5, waiting 3, actual batches 5 and 3, eight different
LoRA artifacts and verified slot swaps.

Exp4 is now fully measured for the supported four-GPU topologies at
512x512/eight steps. The low-load point keeps the same global concurrency 4;
the saturation point instead gives every replica four requests so the
scheduler reaches its configured local batch limit.

| Topology | Global concurrency | Replicas x TP | Max actual batch/replica | Throughput (image/s) | LoRA swap proof |
|---|---:|---:|---:|---:|---:|
| DP4 formal | 4 | 4 x 1 | 1 | 1.667610 | 4 in / 4 out |
| TP2DP2 formal | 4 | 2 x 2 | 2 | 0.810840 | 8 in / 8 out |
| DP4 saturated | 16 | 4 x 1 | 4 | 3.048719 | 4 in / 4 out |
| TP2DP2 saturated | 8 | 2 x 2 | 4 | 1.216095 | 8 in / 8 out |

All four rows completed every expected replica and verified distinct weight
artifacts, request-to-adapter mapping and real LoRA slot application. The
saturation comparison is the meaningful topology result: DP4 delivered about
`2.51x` the aggregate throughput of TP2DP2 for this workload, while TP2DP2
used about `15.88 GiB` peak allocated memory per visible TP rank versus about
`22.13 GiB` for each DP4 replica. This is a measured 512x512 point, not a
1024x1024 extrapolation.

TP4 is not a missing execution: it is an unsupported topology for this model
because 30 attention heads cannot be divided by four. Exp5 warm/cold state
proofs remain measured: warm IDs 1..4 completed in `15.644 s` with zero swaps;
the cold two-wave run completed in `34.996 s` with eight swap-ins and eight
swap-outs.

### Historical 1024x1024 Multi-GPU Batch Boundary

The archived 30-request, 1024x1024/eight-step Exp1 matrix also contains real
multi-LoRA four-GPU B=5 successes at `N=31` for both supported topologies:

| Topology | Largest successful local configured B | Observed batch proof | Observed global active | B=6 outcome |
| --- | ---: | --- | ---: | --- |
| DP4 | 5 | repeated actual batch 5; replicas `[0,1,2,3]` complete | 20 | `RPC result router is closed` |
| TP2DP2 | 5 | repeated actual batch 5; TP/DP result schema reports one logical engine | 6 reported | `RPC result router is closed` |

These rows are `[Measured]` largest successful configured batches, not proven
stable capacity boundaries: B=6 failed in the control plane without CUDA OOM
telemetry. `D=4` in DP4 is the fixed data-parallel topology rather than a
searched `D_max`; the largest observed DP4 active set is 20 requests at local
B=5. The TP2DP2 aggregate-active field is not directly comparable because its
result schema collapses the TP/DP engine into one reported logical replica.

### 2026-08-15 multi-GPU formal Exp1 extension

`[NOT MEASURED]` The requested 1024x1024 / 8-step, 30-request,
N=`0/2/8/16/24/31`, B=`1..6` matrix has not yet been executed for DP4 or
TP2DP2. At the time of the attempted run, externally owned `sglang` services
occupied GPU0/GPU1/GPU2 with approximately `13.8/1.7/13.8 GiB`; they were not
terminated by this experiment. The matrix runner and per-topology HBM,
makespan, and aggregate-throughput plotter are implemented, but no multi-GPU
curve is generated until the external workloads are released.

`[Measured: Unsupported]` The user-requested TP3DP1 smoke was attempted on
August 15, 2026 with three ranks and the same real 30-request workload. It
failed during model initialization because Z-Image's
`ffn_hidden_dim=10240` is not divisible by `TP=3`; the worker reports TP
candidates that divide that dimension, such as 1, 2, 4, 5, and 8. This is a
model-parallel shape constraint, not an OOM and not a synthetic result.
`TP3DP1` also uses only three of the four GPUs, so it would not be a fixed
four-GPU-budget comparison even if supported.

The existing measured DP4/TP2DP2 results remain useful topology points but do
not answer the formal matrix question: they use 512x512, different global
concurrency, and only All-Cloud placement. In particular, comparing DP4
`3.048719 image/s` at global C=16 to TP2DP2 `1.216095 image/s` at global C=8
does not establish a causal HBM-removal benefit. There is no matched multi-GPU
All-Cloud versus Offload-Equivalent matrix yet, so it cannot show that lower
LoRA HBM converts to aggregate-throughput gain or that avoiding LoRA loading
converts to multi-GPU latency gain.

## Experiment 6 — Internal-IP Real Latency

### Path and Validation

- Cloud advertised SSH endpoint：`xuliangliang@10.195.42.78:2227`。
- Edge advertised SSH endpoint：`jetson@10.204.109.116:80`；账号不可验证。
- Edge verified SSH endpoint：`test@10.204.109.116:80`。
- Cloud Docker endpoints：`172.17.0.1:19262` 和 `172.17.0.1:19263`。
- Edge workers：常规 `127.0.0.1:9262/9263`；本次修复后重跑使用
  `127.0.0.1:9264`，Cloud 转发端口为 `19264`。
- `10.204.109.116:80` 不是裸 worker 端口；测量包含 SSH 加密、
  端口转发、
  Python framing/codec 与 TCP 行为。
- `[Measured]` 历史 profile run 的 10/10 串行 RPC 成功；本次修复后重跑
  的 3/3 profile RPC 也成功，无 OOM、worker crash、request failure 或
  instrumentation error，且每条响应都包含 `edge_gemm_cuda_event_ms`。

### Network and Small-RPC Baselines

- `[Measured]` ICMP：20/20，0% loss，mean
  `1.868 ms`。
- `[Measured]` TCP connect：30 次，mean
  `3.007 ms`，P95
  `3.361 ms`。
- `[Measured]` 1 B/64 B/1 KiB framed RPC 共
  `90` 次，mean
  `6.727 ms`，P95
  `7.104 ms`。

### Runtime Signature and Bounded Smoke

### Historical Runtime Coverage

- `[Measured]` `results/raw` 中 `58` 份 `result.json` 的只读 telemetry 汇总：`47` 成功、
  `11` 失败；全部记录的 request resolution 都是 `1024x1024`。
- `[Measured]` 实际 DiT batch 与 scheduler active-request 都观察到
  `B=1/2/3/4/5/6/8`，事件计数为 `189/116/112/115/194/27/1`；共观察到 `15` 个
  DiT latent/noise signatures。它们不是 LoRA 线性层 activation benchmark matrix。
- `[Measured]` 历史 bounded remote telemetry 只有一个 activation signature
  `lora_activation_input|torch.bfloat16|4096x3840`（2 次）以及一个 remote module
  `transformer.noise_refiner.0.attention.to_out.0`。
- `[Measured]` 新 single-GPU catalog run 已产生 `11054` 条 local LoRA slot apply events，
  捕获 `6` 个实际 input activation signatures；其中 batch=4 的代表性 signature 为
  `lora_activation_input|torch.bfloat16|16384x3840`。旧 all-cloud telemetry 没有该字段，
  因此这些新 signatures 不能倒灌解释旧 HBM/Bmax。汇总见
  `results/summary/runtime_coverage_20260813.json`。

### New Deterministic Catalog Control

- `[Measured]` `single_gpu_distinct_lora_concurrent_20260813T130237Z` 在 Docker
  `vllm-env` 的 GPU3 上完成，`client_concurrency=4`、configured/actual batch=`4`、
  1 inference step，4/4 outputs 成功。
- `[Measured]` 4 个请求使用 4 个不同的 generated weight artifacts；mapping event 的
  adapter IDs 为 `[1,2,3,4]`、GPU slots 为 `[0,1,2,3]`，后续每个真实 LoRA layer
  apply event 的 `applied_slot_indices` 也为 `[0,1,2,3]`。这满足“不同内容多 LoRA
  在同一真实 forward 被实际激活”的单 GPU 证据。
- `[Measured]` 该 bounded concurrency control 的 mean elapsed 为 `4830.708 ms`，
  throughput 为 `0.8280 images/s`。它不是完整 C_peak 搜索，也不是多 GPU aggregate
  throughput。

### Four-GPU Topology Status

- `[Measured]` The multi-replica control RPC bug was a protocol mismatch, not
  an HBM boundary: the client sent `type=rpc`, while the process handled only
  `type=collective_rpc`. The corrected client also avoids all-rank result
  requirements for TP1 replicas and retains all-rank semantics for TP2.
- `[Measured]` DP4 saturation result:
  `results/raw/c_peak/dp4_saturated_retry_20260814T064253Z/all_cloud/client_16_batch_4/result.json`.
  It completed replicas `[0,1,2,3]`, reached actual batch 4, activated eight
  distinct artifacts, verified 4 swap-ins/4 swap-outs, and measured
  `3.048719 image/s`.
- `[Measured]` TP2DP2 saturation result:
  `results/raw/c_peak/tp2dp2_saturated_20260814T064824Z/all_cloud/client_8_batch_4/result.json`.
  It completed replicas `[0,1]`, reached actual batch 4 in each TP2 replica,
  activated eight distinct artifacts, verified 8 swap-ins/8 swap-outs, and
  measured `1.216095 image/s`.
- `[Measured: Unsupported]` TP4 remains unavailable because `n_heads=30` and
  `n_kv_heads=30` are not divisible by four; no synthetic TP4 number is used.

- `[Measured]` 请求：1024×1024、actual batch=1、1 inference step。
- `[Measured]` module：`transformer.noise_refiner.0.attention.to_out.0`。
- `[Measured]` tensor：`lora_activation_input|torch.bfloat16|4096x3840`，单向
  `31,457,280 B`，返回 residual 同 shape/bytes。
- `[Measured]` 远程调用次数：`1`；
  provider
  round trip `5974.061 ms`，完整 hook invocation
  `6403.696 ms`。
- 这是一个真实运行时模块、一个 denoise step 的有界 E2E smoke，不是完整
  transformer block 或完整 LoRA request。

### CUDA Event Compute Decomposition

- `[Measured]` Cloud base-only forward:
  `results/raw/c_peak/exp6_cloud_base_only_event_20260814T062738Z/`.
  Configuration was GPU3, 1024x1024, batch 1, eight steps, one warmup and two
  measured requests. Wall-time throughput was `0.404164 image/s`; measured
  request wall times were `2491.904/2456.577 ms`.
- `[Measured]` `dit_events.jsonl` contains one CUDA Event interval around each
  real `pipeline.denoise_step`. Excluding dummy and warmup requests, 16
  measured steps had mean/median `266.435/266.209 ms`, range
  `264.969..267.715 ms`; request-level sums were `2129.003/2133.950 ms`.
- `[Measured]` Cloud single-module LoRA residual CUDA Event mean was
  `0.073171 ms` for `16x3840 -> 16x3840`, rank 32, with samples
  `0.079968/0.071264/0.069120/0.068544/0.076960 ms`.
- `[Measured]` The patched Jetson worker returned both synchronized wall-time
  and CUDA Event intervals. The stable single profile RPC reported
  `edge_gemm_ms=0.548314 ms` and kernel-only
  `edge_gemm_cuda_event_ms=0.419424 ms`; the three measured request Event
  values were `0.331200/0.376096/0.276224 ms`, mean `0.327840 ms`.
  The first warmup Event was `916.319 ms`, so it is excluded from the stable
  GEMM statistic as one-time CUDA/context initialization.

### RPC Invocation Granularity

- `[Measured]` 真实 All-Cloud forward telemetry 中，每个 denoise wave 实际消费
  `136` 个运行时 LoRA 层，来自 `34` 个 transformer block；每个 block 是
  `to_qkv`、`to_out.0`、`w13`、`w2` 共 `4` 次 LoRA residual 调用。原始 checkpoint
  的 `238` 个逻辑 A/B module 会在 Cloud runtime 中融合为这 `136` 个实际线性层，
  因此不能直接把 `238` 当作 RPC 数。
- `[Measured]` 在
  `bmax_mixed_n31_k5_b5_strict_20260813T061000Z` 中，`136` 个运行时层各出现
  `24` 次 `lora_batch_slot_applied`，对应 `3` 次成功请求运行 × `8` denoise steps；
  这证明同一个 block 确实会跨 denoise step 重复执行，并且一个 block 在每个 step
  内又包含 `4` 次 LoRA 层调用。
- `[Measured implementation]` 每个 denoise step 只调用一次完整 transformer。CFG
  将 positive/negative 样本拼入同一次 transformer forward，因此增加 activation
  rows/payload，但不会把 `136` 个运行时 LoRA 层的调用次数再乘 `2`。
- `[Derived from Measured]` 若将全部 LoRA 层逐层远程化，单个 Edge adapter group
  在 `8` steps 中需要 `136 × 8 = 1088` 次 RPC。当前 v1 wire header 一次只携带
  一个 `adapter_id`，所以 fully batched mixed wave 的调用量还要乘 distinct Edge
  adapter group 数：`K=5` 时为 `136 × 8 × 5 = 5440` 次。若 5 个请求使用同一
  adapter，仍可为 `1088` 次，只是 payload rows 增大。
- `[Measured implementation]` 当前 provider 每次 residual RPC 都创建并关闭一个
  TCP connection；通过 SSH tunnel 时，完整 8-step 远程化会产生 `1088 × K`
  次 connect/send/recv/decode 序列，其中 `K` 是 distinct Edge adapter group 数。
  当前没有 persistent connection、block coalescing 或跨层批量协议。
- `[Implemented, locally verified]` Cloud hook 现在保存完整 batch request IDs，并按
  adapter/endpoint/precision/scale 对 flattened activation rows 分组发 RPC，再按原行
  位置回填 residual；`scripts/test_edge_mixed_batch_rpc_routing.py` 已覆盖 `K=2` 和
  CFG repeat 的行顺序。旧实现会把 mixed batch 整批交给首个 adapter，不能用于真实
  mixed remote 结论。
- `[Measured/Implemented]` Edge loader 已支持与 Cloud runtime 一致的融合
  module：`q/k/v → to_qkv`、`w1/w3 → w13`。本地 CPU worker 经真实 TCP framing
  验证 `to_qkv` 和 `w13` 返回值与逐分支矩阵计算逐元素一致；Jetson `to_q`
  profile 已通过真实 CUDA Event 测量，融合模块的 Jetson benchmark 仍待扩展。
- 完整 `136 modules × 8 steps` remote execution：`[NOT MEASURED]`。当前会话无法
  访问 Docker daemon，且新增 `--max-planned-remote-rpcs=64` 默认 fail-closed，避免
  在没有明确确认时误触发上千次大 tensor RPC。

### Scenario Comparison

| Case | Provenance | Assumed T_comm (ms) | Observed/derived total (ms) | Meaning |
| --- | --- | ---: | ---: | --- |
| Scenario A assumption | `[Estimated]` | 0.200 | 2.202 | fixed communication assumption |
| Scenario B assumption | `[Estimated]` | 2.000 | 4.002 | fixed communication assumption |
| Small-payload framed RPC | `[Measured]` | N/A | 6.727 | 1 B/64 B/1 KiB application RPC baseline |
| 16x3840 profile RPC rerun | `[Measured]` | N/A | 66.941 | 123082 B TX / 123223 B RX, patched Edge worker |
| 60 MiB round-trip tensor RPC | `[Measured]` | N/A | 5590.633 | payload-aware full RPC |

Profile RPC 使用 FP16 wire tensor；runtime smoke 捕获的是同 shape 的 BF16
activation。该差异已保留，未将两者伪装为完全相同精度。

按单 adapter group 的 `1088 RPC` 与真实 mixed `K=5` 的 `5440 RPC` 展开：

| Case | Provenance | Per-RPC basis | K=1, 1088 RPC | K=5, 5440 RPC |
| --- | --- | ---: | ---: | ---: |
| Scenario A | `[Estimated]` | `0.200 ms comm + 2.002 ms GEMM` | `2.396 s` | `11.979 s` |
| Scenario B | `[Estimated]` | `2.000 ms comm + 2.002 ms GEMM` | `4.354 s` | `21.771 s` |
| Small framed baseline | `[Derived from Measured]` | `6.727 ms` | `7.319 s` | `36.595 s` |
| Representative 4096×3840 tensor RPC | `[Derived from Measured]` | `5590.633 ms` | `101.377 min` | `506.884 min` |
| 16×3840 profile RPC rerun | `[Derived from Measured]` | `66.941 ms` | `72.831 s` | `364.157 s` |

最后一行分别对应约 `63.75 GiB` 和 `318.75 GiB` framed bytes，但**不能**当作完整
请求实测：136 个
运行时层的 tensor shape/out width 并不全部等于 `4096×3840`，而且连接复用、block
coalescing、Edge 并发和 batch rows 都会改变结果。完整明细见
`results/summary/remote_lora_rpc_granularity_20260813.json`。

### Full-Worker Framed Transport

| Payload | Success | Mean elapsed (ms) | P95 elapsed (ms) | Send goodput (Mbps) |
| ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 3/3 | 113.256 | 131.730 | 1019.563 |
| 4 MiB | 3/3 | 315.875 | 351.381 | 3314.701 |
| 16 MiB | 3/3 | 2222.541 | 2345.046 | 103.375 |
| 30 MiB | 3/3 | 4326.350 | 4341.542 | 74.648 |

所有 1/4/16/30 MiB 测量均为 Docker `vllm-env` 到真实 Edge worker，每个大小
1 warmup + 3 measured，12/12 measured runs 成功。

## Final Decision

- `[Measured]` Offload-equivalent 相对 All-Cloud 的稳定 batch gain：`0`；这不否定本轮已验证的 per-request mixed slot routing。
- `[Measured]` 内网基础 RTT 是毫秒级，不是 `5.589 s`。
- `[Measured]` 当前约 60 MiB 往返 activation 的完整 RPC：约
  `5.591 s/RPC`；这不是固定 `T_comm`。
- `[Estimated]` 计划假设：`0.200 ms/RPC` 或 `2.000 ms/RPC`。
- `[Measured/Derived]` 本地真实 forward 为 `136` 个 LoRA layer calls/denoise wave；
  映射到当前单-adapter RPC wire 后是 `136 × K` RPC/wave，默认 8 steps 为
  `1088 × K` RPC。单 adapter group 为 `1088`，真实 mixed `K=5` 为 `5440`；远端
  完整执行仍为
  `[NOT MEASURED]`，不能把代表性单模块的 `5.591 s` 直接乘积重标为实测 E2E。
- 即使只看一个远程模块，当前通信已占秒级；叠加零容量收益后
  没有 break-even
  空间。
- 因此当前结论为：**核心假设在测试配置下被否定；完整
  Cloud–Edge E2E 不执行。**

## Remaining Improvements

1. Obtain at least two independently trained, format-compatible standard LoRA
   checkpoints. The eight current adapters are deterministic, tensor-content-
   distinct Synthetic/Derived variants of one source checkpoint; they are
   valid for routing, residency, swapping and throughput stress, but not for
   claims about diversity across independently trained adapters.
2. Replace the temporary Edge `9264` worker with the normal root-managed
   `9263` service after the public startup path is synchronized, then repeat
   the same measurement on the production endpoint for port-stable comparison.
3. Extend the Jetson benchmark across all six captured activation signatures,
   additional resolutions and representative row counts; the current real
   remote profile is one module/signature.
4. Compare bare internal TCP against the current SSH tunnel after the Edge
   worker port is made reachable. Current framed RPC time includes SSH and
   per-request connection setup.
5. Align vLLM and vLLM-Omni major/minor versions, then diagnose the B=6
   `RPC result router is closed` worker/control-plane failure before rerunning
   only the six invalid formal Exp1 cells. Do not relabel this boundary as OOM
   unless a CUDA OOM event is captured.
6. Replace per-linear-layer new-connection RPC with persistent connections,
   block-level coalescing or adapter-aware batched RPC. The measured runtime
   has 34 blocks x 4 LoRA calls/block/step x 8 steps x K adapter groups, so
   invocation amplification dominates end-to-end offload.


7. Run the newly implemented matched Exp4 All-Cloud versus Offload-Equivalent
   matrix on idle GPUs in Docker `vllm-env`, then determine from measured Bmax,
   Cpeak and throughput whether Cloud LoRA HBM removal converts to capacity.
8. Run the newly implemented Exp5 fresh-engine No-LoRA/Warm/Cold/Offload
   matrix, then compare measured makespan/P50/P95 and swap telemetry before
   claiming that avoided Cloud loading converts to latency.
9. TP4 remains an explicit unsupported model boundary. Full Cloud-Edge E2E
   remains `[NOT MEASURED]`; Offload-Equivalent is not a replacement for real
   remote LoRA execution and must not be reported as one.

## Primary Artifacts

- Environment：`results/summary/environment.json`。
- Formal Exp1 merged matrix and figures：
  `results/raw/exp1_formal/exp1_formal_burst_complete_20260815/` and
  `results/summary/exp1_formal_burst_complete_20260815_*`。
- HBM/B_max 交接与原始路径：`docs/codex_experiment_handoff_20260812.md`。
- Runtime smoke：`results/raw/batch_gate/20260812T113313Z/offload_equivalent/client_1_batch_1/telemetry/lora_events.jsonl`。
- Serial profile RPC rerun：`results/raw/final_real/20260814T074627Z/measurements.json`。
- Internal-IP summary：`results/summary/internal_ip_measured_latency_20260812.json`。
- Network baseline：`results/internal_ip_recheck_20260813/network_baseline.json`。
- Small framed RPC：`results/measured_20260813/network/`
  `internal_ip_small_frame_docker_20260813T022904Z/`。
- Transport：`results/measured_20260812/network/`
  `internal_ssh_full_worker_docker_20260812T112805Z/`。
- Corrected mixed-LoRA HBM/Bmax summary：`results/summary/corrected_multi_lora_hbm_20260813.json`。
- Deterministic derived catalog self-check：`results/summary/deterministic_lora_catalog_cloud_20260813.json`。
- DP4 saturated multi-GPU result：`results/raw/c_peak/dp4_saturated_retry_20260814T064253Z/all_cloud/client_16_batch_4/result.json`。
- TP2DP2 saturated multi-GPU result：`results/raw/c_peak/tp2dp2_saturated_20260814T064824Z/all_cloud/client_8_batch_4/result.json`。
- Exp6 Cloud base CUDA Event result：`results/raw/c_peak/exp6_cloud_base_only_event_20260814T062738Z/`。
- Exp6 Cloud LoRA Event / Edge framed RPC result：`results/processed/final_real_measurements.json`。
- Deterministic derived catalog reproducibility check：`results/summary/deterministic_lora_catalog_repro_20260813.json`。
- Remote LoRA RPC granularity：`results/summary/remote_lora_rpc_granularity_20260813.json`。
- Historical runtime coverage summary：`results/summary/runtime_coverage_20260813.json`。
- New deterministic catalog measured control：
  `results/raw/c_peak/single_gpu_distinct_lora_concurrent_20260813T130237Z/all_cloud/client_4_batch_4/`。
- DP4 measured environment boundary：
  `results/raw/c_peak/dp4_distinct_lora_retry_20260813T125858Z/all_cloud/client_4_batch_1/result.json`。
- Z-Image TP compatibility validation：`results/summary/zimage_tp_compatibility_20260813.json`。

---

## Addendum — Base/LoRA CUDA Compute Breakdown (August 16, 2026)

[Measured] A new post-fix single-GPU Base-only/Warm-LoRA breakdown is available
at `results/summary/lora_compute_breakdown_20260816.md`.

- Base GEMM, LoRA A GEMM, LoRA B GEMM, residual add, row-mask/gather/writeback,
  every wrapped module, and every Z-Image transformer/refiner block are recorded
  through deferred CUDA Events. No per-operation `synchronize()` is used.
- The Base-only resident-adapter control was corrected to be fail-closed: a
  request without a LoRA now maps to `(None,)`, while non-mixed Warm-LoRA maps
  explicitly to GPU slot `(0,)`. The pre-fix profiling smoke is excluded.
- Base GEMM and LoRA A/B are **not parallel** in the current vLLM-Omni diffusion
  implementation: all are issued on the same stream; B depends on A and the
  residual writeback depends on B.
- In the high-granularity valid trace, A+B GEMMs are 257.697 ms (16.91%) of the
  1,524.328 ms atomic LoRA path. Routing/indexing/gather/writeback is 1,134.177
  ms (74.40%), and residual add is 132.454 ms (8.69%).
- Therefore the prior roughly 1.67 s non-profiled Warm-minus-Base denoise change
  is evidence of **current implementation overhead**, not an intrinsic rank-32
  LoRA GEMM FLOP requirement. Use the non-profiled serving result for latency;
  use the fine Event trace only for attribution because its many markers perturb
  whole-request timing.

## Base Model vs Warm-LoRA Resource Scaling (2026-08-16)

### Purpose and protocol

- `[Measured]` This is a new All-Cloud resource experiment that compares a clean Base-only engine with a Warm-LoRA engine while changing request input resolution and requested batch size.
- `[Measured]` Matrix: `512x512`, `768x768`, `1024x1024` crossed with `B=1`, `B=2`, and `B=4`; 18 fresh-engine cells total, one Base-clean and one Warm-LoRA cell per point.
- `[Measured]` Every cell used one warmup burst, one measured burst, 8 denoise steps, one GPU (`TP=1`, `DP=1`), and `client-concurrency=requested batch`.
- `[Measured]` Base-clean had `resident_lora_count=0` and every request used `lora_request=None`; Warm-LoRA preloaded one GPU-resident LoRA and every request used LoRA slot `0`.
- `[Measured]` All 18 cells completed successfully and the measured maximum actual batch equaled the requested batch (`1`, `2`, or `4`).

### Matched Base/Warm deltas

| Resolution | B | Warm peak HBM − Base (GiB) | Warm denoise CUDA − Base (ms) | CUDA-time ratio | Warm burst wall − Base (ms) | Wall-time ratio |
|---|---:|---:|---:|---:|---:|---:|
| 512x512 | 1 | 0.178 | 1395.306 | 3.081x | 1368.537 | 2.557x |
| 512x512 | 2 | 0.178 | 1518.555 | 2.409x | 1499.061 | 2.063x |
| 512x512 | 4 | 0.368 | 1565.384 | 1.803x | 1551.674 | 1.615x |
| 768x768 | 1 | 0.178 | 1563.044 | 2.265x | 1593.746 | 2.081x |
| 768x768 | 2 | 0.178 | 1764.919 | 1.746x | 1746.792 | 1.616x |
| 768x768 | 4 | 0.577 | 2146.479 | 1.461x | 2197.620 | 1.404x |
| 1024x1024 | 1 | 0.178 | 1659.675 | 1.772x | 1671.210 | 1.665x |
| 1024x1024 | 2 | 0.178 | 2146.927 | 1.497x | 2168.413 | 1.436x |
| 1024x1024 | 4 | 0.874 | 3287.534 | 1.376x | 3408.828 | 1.345x |

### Interpretation

- `[Measured]` A single warm resident LoRA added approximately `0.178 GiB` of baseline HBM at all `B=1/2` points. At `B=4`, the additional peak rose to `0.368 GiB` at `512x512`, `0.577 GiB` at `768x768`, and `0.874 GiB` at `1024x1024`, showing that LoRA-related request-time memory scales with both resolution and batch.
- `[Measured]` Warm-LoRA increased denoise CUDA execution time at every matched point. The added CUDA time ranged from `1.395 s` to `3.288 s` per measured burst, with the largest absolute penalty at `1024x1024, B=4`.
- `[Measured]` The relative CUDA penalty was largest at small batches (`3.081x` at `512x512, B=1`) and decreased as Base work was amortized over larger batches; this does not mean LoRA became free, because the absolute Warm-minus-Base CUDA time increased with resolution and batch.
- `[Measured]` Burst wall time followed the same direction as CUDA time, with a `1.345x`–`2.557x` Warm/Base ratio. This is local All-Cloud execution and contains no Edge RPC or communication delay.
- `[Measured limitation]` The experiment measures CUDA event wall time for denoise execution, not FLOP count, SM occupancy, power, or achieved TFLOP/s. Therefore it supports the statement that LoRA increases measured GPU execution time and HBM demand, but not a claim about exact arithmetic utilization without a hardware-counter experiment.
- `[Measured limitation]` This is a Base-clean versus Warm-LoRA comparison, so the HBM delta includes LoRA residency as intended. It is not a matched-residency control that isolates only the LoRA residual tensors.

### Artifacts

- Summary table: `results/summary/lora_vs_base_resource_matrix_20260816.md`
- Full per-cell CSV: `results/summary/lora_vs_base_resource_matrix_20260816.csv`
- Matched Base/Warm delta CSV: `results/summary/lora_vs_base_resource_deltas_20260816.csv`
- HBM figure: `results/summary/lora_vs_base_hbm_20260816.png`
- CUDA/wall-time figure: `results/summary/lora_vs_base_compute_20260816.png`
- Raw execution status: `results/raw/lora_vs_base_resource_20260816_command_status.tsv`
- Raw logs: `results/raw/lora_vs_base_resource_20260816_logs/`
- Raw per-cell results: `results/raw/c_peak/lora_vs_base_resource_20260816_<state>_<resolution>_b<batch>/all_cloud/client_<batch>_batch_<batch>/result.json`

## Base / Warm / Cold Resource Matrix Update (2026-08-17)

### Why the original table showed only Base/Warm

- `[Measured]` Cold-LoRA is collected under its own raw prefix because it uses
  a materially different real-swap protocol, rather than a one-slot warm
  request. The initial hardware summary accepted one raw prefix only, so it
  rendered Base/Warm and omitted the independently completed Cold matrix.
- `[Implemented and validated]` The summary now accepts a per-state raw-prefix
  override, produces a Cold-only view and a combined three-state view, and
  suppresses all timing/HBM/FLOP values from unsuccessful runs.

### Latest measured coverage

| State | Attempted cells | Successful cells | Protocol | Verified GPU swap |
|---|---:|---:|---|---:|
| Base-only | 15 | 14 | One measured 8-step burst; no LoRA | 0 / 0 |
| Warm-LoRA | 15 | 14 | One measured 8-step burst; one resident GPU LoRA | 0 / 0 |
| Cold-LoRA | 15 | 14 | Two measured waves; four CPU-resident adapters, two GPU slots | 50 / 50 total in/out |

- `[Measured]` Every successful Cold cell verifies `mixed_lora_gpu_slot_swap_verified=true`.
  The Cold path maps two nonresident adapters after prewarming adapters 1/2;
  it records two swaps for `B=1` and four swaps for every successful `B>=2`
  cell. This is a real GPU-slot swap experiment, not a synthetic delay.
- `[Measured limitation]` Cold has two measured waves to force swapping while
  Base/Warm have one. Its CUDA time/FLOPs therefore include two bursts and
  must **not** be read as a one-wave Warm→Cold latency delta.
- `[Measured capacity boundary]` `1024x1024, B=6` has no valid Base or Warm
  completion (no `result.json`), and Cold admitted six requests but the
  diffusion worker died before results returned. All three are reported as
  `NOT MEASURED` performance points; the Cold worker death is preserved as an
  engine/worker boundary, not labelled CUDA OOM because the log has no CUDA
  OOM diagnostic.

### Latest artifacts

- Combined three-state matrix: `results/summary/lora_vs_base_resource_three_state_hardware_20260817.md`.
- Combined HBM/power figure: `results/summary/lora_vs_base_resource_three_state_hardware_20260817_hbm_power.png`.
- Combined CUDA/derived-TFLOP/s figure: `results/summary/lora_vs_base_resource_three_state_hardware_20260817_cuda_tflops.png`.
- Cold-only matrix and figures: `results/summary/lora_vs_base_resource_cold_hardware_20260817.md`, `results/summary/lora_vs_base_resource_cold_hardware_20260817_hbm_power.png`, and `results/summary/lora_vs_base_resource_cold_hardware_20260817_cuda_tflops.png`.
- Base/Warm matrix and figures: `results/summary/lora_vs_base_resource_hardware_20260817.md`, `results/summary/lora_vs_base_resource_hardware_20260817_hbm_power.png`, and `results/summary/lora_vs_base_resource_hardware_20260817_cuda_tflops.png`.
- Raw status and per-cell data: `results/raw/lora_vs_base_resource_hw_20260817_command_status.tsv`, `results/raw/lora_vs_base_resource_cold_20260817_command_status.tsv`, and `results/raw/c_peak/lora_vs_base_resource_cold_20260817_cold_<resolution>_b<batch>/all_cloud/client_<batch>_batch_<batch>/result.json`.
