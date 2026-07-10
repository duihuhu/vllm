# Edge LoRA Stage Coordinator Controlled Benchmark

| mode | remote calls | remote rows | batch item count | cross request | pending |
|---|---:|---|---:|---|---:|
| layer_local_deferred | 2 | [1, 1] | 1 | False | 0 |
| request_scope_coordinator | 1 | [2] | 2 | True | 0 |

Cross-stage boundary:

- input completed: [0]
- output completed after input flush: False
- output completed after output flush: [1]
- remote calls: 2

Conclusion:

- Layer-local deferred finish still submits each item separately.
- Request-scope coordinator batches same-stage ready work into one batch-plan remote call.
- Later dependency stages remain pending until their own stage flush.
