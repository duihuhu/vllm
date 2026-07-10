# Request-scope Coalescing Feasibility

- provider rows: 32
- request count: 1
- dependency stage count: 4
- same-request cross-stage coalescing safe: false
- cross-request same-stage batching safe: true

## Main Conclusion

The next viable optimization is admission/scheduler batching of same-stage items across concurrent requests, plus overlap with cloud work. Single-request qkv/o/gate_up/down one-frame coalescing is not semantics-safe under exact request-scope quality.

## Dependency Stages

| stage | rows | unique requests | safe batching | why stage exists |
|---|---:|---:|---|---|
| attention_input | 8 | 1 | true | qkv residual must be applied before q/k/v split, q/k norm, rope, and attention. |
| attention_output | 8 | 1 | true | o_proj residual must be applied before the attention block returns to the decoder layer residual path. |
| mlp_input | 8 | 1 | true | gate_up residual must be applied before SiLU-and-multiply activation. |
| mlp_output | 8 | 1 | true | down_proj residual must be applied before the MLP output returns. |

## Request Rows

| request | rows | unique stages | same-request cross-stage coalescing |
|---|---:|---:|---|
| cmpl-e2e_prebase_submit_stagebatch_bp_9220_req1-0-0-81f7aaba | 32 | 4 | false |
