# Base Model vs Warm-LoRA Hardware Resource Matrix

[Measured] All-Cloud single-GPU fresh-engine runs. Hardware samples are collected by host `nvidia-smi` every 100 ms and cropped to the measured burst window.
[Derived from measured shapes] Transformer core FLOPs use actual batch/image/caption/unified token shapes and count QKV/out/FFN GEMMs, QK/AV attention GEMMs, and AdaLN modulation GEMMs. LoRA FLOPs sum actual A GEMM, B GEMM, and residual-add shapes. They exclude normalization, activation, softmax, RoPE, VAE, and text encoder.
[Measured limitation] `utilization.gpu` is NVIDIA driver GPU-active utilization, not CUDA kernel SM occupancy. Power is board power draw; energy is trapezoidal integration of 100 ms samples.

## Per-cell results

| State | Resolution | B | Actual B | Peak HBM GiB | CUDA ms | Core TFLOP | LoRA TFLOP | Derived TFLOP/s | GPU active avg/max % | Power avg/max W | Energy J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 512x512 | 1 | 1 | 19.802 | 640.850 | 100.041 | 0.000 | 156.107 | 77.250/92.000 | 416.216/436.940 | 293.598 |
| warm | 512x512 | 1 | 1 | 19.980 | 2275.746 | 100.041 | 1.273 | 44.519 | 32.600/39.000 | 220.639/224.050 | 530.076 |

## Matched Warm minus Base

| Resolution | B | Actual batch matched | HBM delta GiB | CUDA delta ms | Warm LoRA TFLOP | Power delta W | Energy delta J | Base/Warm derived TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512x512 | 1 | yes | 0.178 | 1634.896 | 1.273 | -195.577 | 236.478 | 156.107/44.519 |
