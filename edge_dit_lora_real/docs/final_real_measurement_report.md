# Final Real Measurement Report

## Environment evidence

- Cloud formal runtime: `vllm-adapter` Docker container, `vllm-env`, one
  `NVIDIA GeForce RTX 5090` selected through `CUDA_VISIBLE_DEVICES=0`.
- Edge formal runtime: `test@100.119.106.3`, `/mnt/ssd/cyn/vllm`, after
  sourcing `.venv-vllm-jetson/bin/activate`; the worker reports CUDA device
  `Orin`.
- Transport: real TCP requests to the dedicated edge profile worker on port
  `9263`. The worker loaded ten separate catalog identities backed by the real
  `zimage_distill_patch` standard-LoRA weights. The edge log records every
  real residual request and edge-side timings.

## Final data

The measured request is a real fp16 standard-LoRA residual RPC for
`context_refiner.0.attention.to_k` with shape `16 x 3840 -> 16 x 3840`.
It is deliberately a LoRA-component measurement. Older full-image transport
estimates and their lower-bound fallbacks are not used here.

1. **Concurrent LoRA access:** 10 distinct loaded LoRA identities were issued
   concurrently; all 10 succeeded and peak client in-flight access was 10.
   Mean latency was 20,999.24 ms and p95 was 29,772.51 ms.
2. **Cloud GPU resources:** the real adapter contains 317,521,920 tensor
   bytes. Loading it increased CUDA allocated memory by 317,521,920 bytes and
   reserved/free-HBM movement by 343,932,928 bytes. File-to-CPU took 14.50 ms;
   CPU-to-GPU took 146.74 ms; process RSS increased by 34,922,496 bytes.
3. **One request breakdown:** end-to-end was 2,164.90 ms. Cloud activation
   send took 308.78 ms, cloud waits for profile/delta took 833.09 ms and
   951.40 ms, respectively. On Jetson, decode/H2D was 0.67 ms, real LoRA A/B
   GEMM was 0.33 ms, and D2H encoding was 0.18 ms. Thus network transport,
   not edge LoRA arithmetic, dominates this path.
4. **Actual transport per request:** cloud-to-edge was 123,091 framed bytes
   (207-byte header plus 122,884-byte activation frame); edge-to-cloud was
   123,184 framed bytes (300-byte profile frame plus 122,884-byte residual
   frame), for 246,275 framed bytes total.
5. **Offload capacity:** offloading one real adapter releases 317,521,920
   cloud-HBM bytes. Ten real concurrent residual requests were validated. The
   observed input-plus-output tensor footprint is 368,640 bytes, producing a
   memory-only upper bound of 861 additional concurrent residual RPCs. This is
   not a claim about full Z-Image end-to-end request admission.
6. **Ten-request cloud GPU time and cost:** the measured local cloud LoRA GEMM
   average was 0.0902 ms. Avoiding only that LoRA GEMM over ten requests saves
   0.000000250552 cloud GPU-hours and $0.000000626381 at the explicit
   $2.50/GPU-hour assumption. The ten synchronous edge RPCs accumulated
   209,992.37 ms of client wall time, so these data do **not** support an
   end-to-end cost-saving claim on the current synchronous network path.

## Interpretation

The experiment achieves real cloud-edge communication and records real edge
GPU LoRA computation rather than synthetic packets. It also shows the critical
design outcome: memory offload is substantial, but with the observed transport
latency an asynchronous/batched provider and a full-image admission experiment
are required before claiming overall serving-cost savings.

## Artifacts

- Raw run: `result/raw/final_real/20260810T031717Z/measurements.json`
- Processed measurements: `result/processed/final_real_measurements.json`
- Six-data table: `result/tables/six_required_data_summary.json`
- Edge verification log: `edge_dit_lora_real/logs/edge_lora_profile_worker_9263.log`
