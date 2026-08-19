# Cloud–Edge Real Latency Verification — 2026-08-12

## Scope

This document records a **[Measured]** component-level Cloud–Edge LoRA
residual RPC. It is not a full Z-Image-Turbo image-generation request and does
not establish `B_max`, `C_peak`, DP4, TP2DP2, or TP4 serving throughput.

## Working Communication Path

- SSH control/data entry: `test@10.204.109.116:80`.
- Edge worker: `127.0.0.1:9263` on the Jetson.
- Cloud host tunnel: `0.0.0.0:19263`.
- Cloud Docker client endpoint: `172.17.0.1:19263`.

Direct `10.204.109.116:9263` was refused. The working path therefore uses an
SSH tunnel through the required internal address and port 80. This means the
following latency includes SSH encryption/framing and is not bare-TCP latency.

## Measured Result

Source: `results/raw/final_real/20260812T063032Z/measurements.json` and
`results/summary/experiment6_real_rpc_20260812.json`.

- 10/10 RPCs completed; no OOM, worker crash, request failure, or
  instrumentation failure.
- LoRA: `zimage_distill_patch`, standard A/B residual.
- Module: `context_refiner.0.attention.to_k`.
- Shape: rows `2`, in/out features `3840`, FP16 wire tensors.
- Mean framed round-trip payload: **31,233 bytes [Measured]**.
- End-to-end RPC latency: **10.692 ms mean**, **12.972 ms P95**,
  **7.948–13.513 ms min–max [Measured]**.
- Edge A/B GEMM: **0.186 ms mean [Measured]**.
- Edge decode + GEMM + encode: **0.433 ms mean [Measured]**.

## Fixed Communication Sensitivity

The experiment plan requires two fixed [Estimated] communication assumptions.
Using the measured Edge GEMM time plus one assumed complete remote-call delay:

- `0.200 ms/RPC`: **0.386 ms [Estimated]**.
- `2.000 ms/RPC`: **2.186 ms [Estimated]**.

These sensitivity values and the SSH-tunnel measurement answer different
questions. The former are plan-prescribed what-if values; the latter is the
currently available deployed-path component measurement.

## Edge Startup Commands

On the Edge device, paste:

```bash
cd /mnt/ssd/cyn/vllm/edge_dit_lora_real
pkill -f '[e]dge_lora_profile_worker.py' || true
./start_edge_lora_profile_worker.sh
```

On the Cloud host, in a separate terminal, paste and enter the password only
at the prompt:

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
./scripts/start_cloud_edge_lora_tunnel.sh
```

Then run the measured component benchmark from the formal Cloud environment:

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh &&
  conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/run_final_real_measurements.py \
    --edge-host 172.17.0.1 --edge-port 19263 \
    --rows 2 --request-count 10 --local-repeat 10 --timeout-s 120
'
```

## Remaining Boundary

Actual Z-Image/vLLM-Omni forward hooks have not yet emitted runtime tensor
signatures, and the full scheduler instrumentation is absent. Consequently,
full-request Edge latency and net serving benefit are **NOT MEASURED**.
