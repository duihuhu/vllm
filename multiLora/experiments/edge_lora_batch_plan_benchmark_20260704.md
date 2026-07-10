# Edge LoRA Batch Plan Controlled Benchmark

This controlled benchmark uses a fake remote provider to compare per-item submit with batch-plan concat/split semantics.

| mode | remote calls | remote rows | mean elapsed ms | p95 elapsed ms |
|---|---:|---|---:|---:|
| per_item | 4 | [2, 2, 2, 2] | 0.6212 | 1.5808 |
| batch_plan_direct | 1 | [8] | 0.3025 | 0.3025 |
| accumulator | 1 | [8] | 0.3184 | 0.3184 |

Conclusion:

- `batch_plan_direct` and `accumulator` should use one remote call for all ready items.
- `per_item` should use one remote call per item.
- This is a contract benchmark, not a Jetson performance measurement.
