# Cold-LoRA GPU-Slot-Swap Hardware Resource Matrix

[Measured] All-Cloud single-GPU fresh-engine runs. Hardware samples are collected by host `nvidia-smi` every 100 ms and cropped to the measured burst window.
[Derived from measured shapes] Transformer core FLOPs use actual batch/image/caption/unified token shapes and count QKV/out/FFN GEMMs, QK/AV attention GEMMs, and AdaLN modulation GEMMs. LoRA FLOPs sum actual A GEMM, B GEMM, and residual-add shapes. They exclude normalization, activation, softmax, RoPE, VAE, and text encoder.
[Measured limitation] `utilization.gpu` is NVIDIA driver GPU-active utilization, not CUDA kernel SM occupancy. Power is board power draw; energy is trapezoidal integration of 100 ms samples.
[Measured protocol] Cold uses four CPU-resident adapters and two GPU slots across two measured waves. Every successful cell verifies real GPU-slot swap-in/out; it is not comparable one-for-one with the single-wave Base/Warm timing rows.

## Per-cell results

| State | Resolution | B | Success | Actual B | Peak HBM GiB | CUDA ms | Core TFLOP | LoRA TFLOP | Derived TFLOP/s | GPU active avg/max % | Power avg/max W | Energy J | Swap in/out | Cache-add ms | Error |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| cold | 512x512 | 1 | yes | 1 | 20.190 | 5578.484 | 200.082 | 2.546 | 36.323 | 21.410/38.000 | 162.361/227.630 | 1263.762 | 2/2 | 23025.038 |  |
| cold | 512x512 | 2 | yes | 2 | 20.196 | 9486.948 | 400.165 | 5.092 | 42.717 | 21.280/57.000 | 164.535/271.380 | 2344.451 | 4/4 | 20613.650 |  |
| cold | 512x512 | 4 | yes | 4 | 20.217 | 9862.419 | 800.330 | 10.184 | 82.182 | 42.992/85.000 | 287.739/392.480 | 3674.184 | 4/4 | 11453.106 |  |
| cold | 512x512 | 5 | yes | 5 | 20.398 | 11016.832 | 1000.412 | 12.730 | 91.963 | 46.125/93.000 | 300.951/433.360 | 4584.878 | 4/4 | 8982.063 |  |
| cold | 512x512 | 6 | yes | 6 | 20.535 | 11782.050 | 1200.494 | 15.277 | 103.188 | 50.813/100.000 | 326.126/465.240 | 5480.072 | 4/4 | 7589.588 |  |
| cold | 768x768 | 1 | yes | 1 | 20.933 | 6082.536 | 466.115 | 5.632 | 77.558 | 45.603/80.000 | 265.845/358.510 | 1973.280 | 2/2 | 10816.911 |  |
| cold | 768x768 | 2 | yes | 2 | 20.940 | 10503.853 | 932.231 | 11.265 | 89.824 | 48.840/85.000 | 303.399/416.180 | 3997.404 | 4/4 | 10307.425 |  |
| cold | 768x768 | 4 | yes | 4 | 20.966 | 15362.117 | 1864.461 | 22.529 | 122.834 | 63.005/100.000 | 397.624/525.940 | 7944.851 | 4/4 | 9504.847 |  |
| cold | 768x768 | 5 | yes | 5 | 21.362 | 18523.625 | 2330.577 | 28.161 | 127.337 | 71.423/100.000 | 447.610/557.280 | 9969.365 | 4/4 | 8674.320 |  |
| cold | 768x768 | 6 | yes | 6 | 21.652 | 21554.900 | 2796.692 | 33.794 | 131.315 | 71.721/100.000 | 458.277/576.740 | 12036.557 | 4/4 | 11981.246 |  |
| cold | 1024x1024 | 1 | yes | 1 | 21.973 | 8359.465 | 881.855 | 9.953 | 106.682 | 56.020/83.000 | 340.249/447.610 | 3450.365 | 2/2 | 13419.556 |  |
| cold | 1024x1024 | 2 | yes | 2 | 21.985 | 14631.253 | 1763.710 | 19.906 | 121.904 | 64.892/100.000 | 406.900/519.790 | 7185.619 | 4/4 | 8701.178 |  |
| cold | 1024x1024 | 4 | yes | 4 | 22.012 | 25863.405 | 3527.419 | 39.812 | 137.926 | 76.553/100.000 | 485.524/577.560 | 14681.075 | 4/4 | 9418.385 |  |
| cold | 1024x1024 | 5 | yes | 5 | 22.708 | 31716.214 | 4409.274 | 49.764 | 140.592 | 82.148/100.000 | 510.641/580.210 | 18340.403 | 4/4 | 10477.007 |  |
| cold | 1024x1024 | 6 | no | 6 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED/NOT MEASURED | NOT MEASURED/NOT MEASURED | NOT MEASURED | 2/2 | 11358.760 | measurement_failed |
