# Final Real Measurement Design

## Scope and validity

The final result is intentionally separated from the older `experiment1` to
`experiment4` outputs. Those outputs include trace simulation, artifact
fusion, or a lower-bound transport fallback. They are not used as final
answers for the six requested data items.

The new formal request is one standard-LoRA residual RPC for the real
`zimage_distill_patch` weights. The cloud client and the Jetson worker exchange
actual fp16 activation and residual payloads over TCP. The worker executes the
real A/B GEMMs on its CUDA device and returns profiling metadata plus the real
residual tensor.

## Measurements

1. **Concurrent access:** ten real requests use ten separately loaded catalog
   identities that all point to the real standard-LoRA payload. The result
   records client overlap, unique adapter IDs, successes, and latency.
2. **Cloud GPU resources:** the cloud process loads the real safetensors file,
   transfers every tensor to the selected RTX 5090, and records CPU RSS,
   CUDA allocated/reserved/free deltas, file-to-CPU time, and CPU-to-GPU time.
3. **Request breakdown:** cloud encoding, TCP sends/receives, cloud decoding,
   edge decode/H2D, edge A/B GEMM, edge encode/D2H, and end-to-end elapsed time
   are captured per request.
4. **Transport:** exact framed bytes are stored separately for request header,
   activation, profile metadata, and residual.
5. **Offload capacity:** reports the measured cloud HBM released by one real
   adapter, the validated ten-way RPC admission, and a clearly labelled
   memory-only upper bound using the observed RPC tensor footprint. It does not
   claim full Z-Image request admission without a separate end-to-end run.
6. **Ten-request cost:** reports only avoided cloud LoRA-GEMM GPU time and its
   price under an explicit hourly-price assumption. Synchronous network wall
   time is recorded separately so it cannot be misreported as a saving.

## Execution order

1. Copy `scripts/edge_lora_profile_worker.py` to the Jetson experiment tree.
2. Create ten catalog aliases of the real standard-LoRA directory and launch
   the profile worker on port `9263`.
3. Run `scripts/run_final_real_measurements.py` inside `vllm-adapter` with
   `vllm-env` and a single selected cloud GPU.
4. Run `analysis/summarize_final_real_measurements.py` in the same environment.

The final outputs are `result/processed/final_real_measurements.json` and
`result/tables/six_required_data_summary.json`.
