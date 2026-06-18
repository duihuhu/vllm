# Experiment Summary Template

Use this template when adding or updating an experiment section in
`CURRENT_EXPERIMENT_RECORD.md`. Keep each experiment self-contained: a reader
should understand what was tested, why it was tested, how it was run, what the
data says, and what the data does not prove.

## <Experiment ID>: <Short Name>

### 1. Goal

State the hypothesis or question this experiment tests.

- Primary question:
- Expected signal if the hypothesis is true:
- Negative-control role, if any:
- Relationship to the paper/topic claim:

Example:

> Test whether HBM eviction from GPU to DRAM is sensitive to GPU/buffer/CPU
> NUMA placement under a rank-like concurrency model.

### 2. Scenario

Describe the system path being modeled.

```text
<Source layer/device> -> <intermediate buffer/staging> -> <destination>
```

Include only the components that matter for interpretation:

| Component | Placement / role |
|---|---|
| SSD | |
| CPU | |
| DRAM buffer | |
| GPU | |
| CUDA stream / worker | |
| IO path | |

Clarify what this scenario represents and what it does not represent.

- Represents:
- Does not represent:

### 3. Test Configuration

List the exact experimental matrix. Avoid prose-only descriptions for anything
that affects interpretation.

| Dimension | Values |
|---|---|
| Mode | |
| Block size | |
| Number of blocks | |
| CPU NUMA node | |
| Buffer NUMA node | |
| GPU NUMA node / GPU IDs | |
| SSD / test directory | |
| Memory mode | pageable / pinned / other |
| Concurrency | |
| Process model | single process / multi process / multi GPU |
| CUDA stream model | |
| IO model | preadv / pwritev / fio / none |

Resource binding details:

| Resource | Binding / selection policy |
|---|---|
| CPU affinity | |
| Memory allocation | |
| GPU selection | |
| File / device selection | |
| Per-worker offset / file naming | |

### 4. How The Test Was Run

Record the exact command and output directory.

```bash
<command>
```

Artifacts:

| Artifact | Purpose |
|---|---|
| `<results_dir>/<file>.csv` | Main result table |
| `<results_dir>/failures.csv` | Failed configs, if present |
| `<log_file>` | Runtime log, if present |

Run integrity checks:

- Expected rows:
- Actual rows:
- Missing rows:
- Failures:
- Smoke-only or paper evidence:
- Temporary files cleaned:

### 5. Metrics

Define each metric before using it in the conclusion.

| Metric | Meaning | Caveats |
|---|---|---|
| `p50_us` | | |
| `p90_us` | | |
| `p99_us` | | |
| `p999_us` | | |
| `gpu_stall_total_us` | | |
| `ssd_write_total_us` | | |
| `throughput_mbps` | | |

State the primary metric for the experiment:

- Primary metric:
- Secondary metrics:
- Metrics not used for claims:

### 6. Results

Summarize the result in tables. Prefer best/worst ratios grouped by the
dimension that supports the claim.

| Case | Best | Worst | Ratio | Best config | Worst config |
|---|---:|---:|---:|---|---|
| | | | | | |

Important raw observations:

- Observation 1:
- Observation 2:
- Observation 3:

### 7. Analysis

Explain why the observed result happened. Keep mechanism claims separate from
observed facts.

Observed facts:

- Fact 1:
- Fact 2:

Mechanism interpretation:

- Likely mechanism:
- Alternative explanations:
- Evidence that rules out weaker explanations:
- Evidence still missing:

Topology interpretation:

- Is this simply "remote is worse"?
- Is local always best?
- Which placement combination matters most?
- Does the result point to CPU, buffer, GPU, SSD, PCIe/root complex, or CUDA
  staging effects?

### 8. Conclusion

Write one clear supported conclusion.

Supported:

> <One or two sentences that the data directly supports.>

Not supported:

> <Claims that would overreach the data.>

Impact on the topic:

- Strong support / partial support / negative control / inconclusive:
- Why:

### 9. Data Sufficiency

Judge whether the data is enough for the intended claim.

| Check | Status | Notes |
|---|---|---|
| Complete matrix | yes / no | |
| Repeated runs | yes / no | |
| Failure-free run | yes / no | |
| Includes negative control | yes / no | |
| Matches real serving model | yes / partial / no | |
| Covers relevant topology directions | yes / partial / no | |
| Metric directly supports claim | yes / partial / no | |
| Confounders documented | yes / no | |

Final sufficiency judgment:

- Enough for motivation:
- Enough for mechanism attribution:
- Enough for final paper claim:
- Required follow-up:

### 10. Claim Boundary

End each experiment with explicit boundaries.

Can say:

- 

Cannot say:

- 

Need to avoid:

- Treating negative controls as positive evidence.
- Treating smoke tests as paper evidence.
- Treating wall-clock P99 as pure GPU copy time without caveats.
- Claiming remote placement is always worse.
- Claiming local placement is always optimal.

