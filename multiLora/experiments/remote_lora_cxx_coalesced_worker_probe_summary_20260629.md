# C++ Coalesced Worker Probe Summary

This probe adds `dtype_id=6` to the CUDA worker: one external request contains qkv/o/gate_up/down segments with different shapes. The worker executes them in one process and returns one grouped response.

| rows | direct mean wall | C++ coalesced mean wall | speedup | direct p95 wall | C++ p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 486.02 ms | 556.72 ms | 0.873x | 692.74 ms | 718.95 ms |
| 23 | 4086.02 ms | 4223.28 ms | 0.967x | 4584.71 ms | 4760.44 ms |

## Buffer Pool Variant

| rows | direct mean wall | buffer-pool mean wall | speedup | direct p95 wall | buffer-pool p95 wall |
|---:|---:|---:|---:|---:|---:|
| 3 | 473.03 ms | 575.19 ms | 0.822x | 672.52 ms | 771.53 ms |
| 23 | 4094.68 ms | 4167.50 ms | 0.983x | 4469.51 ms | 4510.70 ms |

## Projection Context

| metric | value |
|---|---:|
| roundtrip count reduction target | 4.0x |
| current edge repeated mean | 6276.36 ms |
| projected b8 grouped mean | 727.76 ms |

## Conclusion

The C++ dtype_id=6 coalesced worker validates that one external request can carry multiple qkv/o/gate_up/down segments and execute them inside a single CUDA worker process. It still does not improve mean wall time over direct remote sequential calls. A follow-up buffer-pool variant keeps separate Buffers objects per segment, but it also does not win. This means external frame coalescing alone is not enough for these multi-shape module calls: the system still pays per-module compute/encode and returns the full per-module delta payloads. The next worker design should either fuse/co-schedule module execution with resident real weights and module-specific state, or shift the performance proof to serving-level adapter cache/batch scheduling where the existing b8 grouped anchor is a more appropriate cost model.
