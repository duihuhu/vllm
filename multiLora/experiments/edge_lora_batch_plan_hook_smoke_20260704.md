# Edge LoRA Batch-Plan Hook Smoke

This hook-level smoke uses real hook functions with a dummy batch-plan-only provider.

| field | value |
|---|---:|
| future type | EdgeLoRABatchFuture |
| plan count | 1 |
| plan size | 1 |
| cross request | True |
| unique request ids | ['req_a', 'req_b'] |
| submit events | 1 |
| result events | 1 |

Conclusion:

- Batch-plan-only hook submit/finish works without same-request grouped submit.
- A single ready item with multiple request ids is marked cross-request.
- This is a hook contract smoke, not a real vLLM serving latency measurement.