\# Z-Image-Turbo Multi-LoRA Cloud–Edge Serving
\# Codex Execution Prompt (English, implementation-first)

\## 0. Execution Contract

This Markdown file is the **\*\*final experiment execution plan\*\***.

Do **\*\*not\*\*** redesign the experiment from scratch.

Your job is to:

1\. inspect the real local environment;
2\. inspect the installed \`vLLM\` / \`vLLM-Omni\` implementation;
3\. implement the required instrumentation and benchmark code;
4\. run smoke tests;
5\. run the experiments in the required order;
6\. validate every result;
7\. fix implementation bugs automatically;
8\. rerun failed experiments when the failure is fixable;
9\. preserve real unsupported cases and real OOM boundaries;
10\. generate processed results, figures, and a final report.

Work in:

\`\`\`text
/home/hucc/cyn/vllm/edge\_dit\_lora\_real
\`\`\`

Do not delete existing files.

If a backup directory exists, such as:

\`\`\`text
/home/hucc/cyn/vllm/edge\_dit\_lora\_real.bak
\`\`\`

treat it as read-only historical reference.

Do not write new experiment results into the backup directory.

If the local implementation makes part of this plan impossible:

1\. identify the exact limitation;
2\. classify it as:
   - implementation limitation,
   - environment limitation,
   - unsupported model/framework combination,
   - experimental boundary;
3\. make only the smallest necessary change;
4\. record the change in the final report;
5\. never modify the experiment just to obtain a more favorable result.

\---

\# 1. Core Research Question

The main question is:

\> On a fixed \`4 × RTX 5090\` cloud machine running \`Tongyi-MAI/Z-Image-Turbo\` with \`vLLM-Omni\`, does moving Multi-LoRA GPU residency and LoRA computation away from the cloud GPU actually convert freed HBM into:
\>
\> 1. a larger maximum stable actual batch size;
\> 2. more peak active GPU request slots;
\> 3. higher aggregate image throughput;
\>
\> and, after adding measured Jetson LoRA compute latency plus two estimated communication-latency scenarios — \`0.200 ms\` and \`2.000 ms\` per remote LoRA RPC — does the Cloud–Edge design still provide a net serving benefit?

The required causal chain is:

\`\`\`text
LoRA Residency
    ↓
Cloud HBM Pressure
    ↓
LoRA Offload
    ↓
Free Cloud HBM
    ↓
Maximum Stable Actual Batch
    ↓
Peak Active Request Slots
    ↓
4-GPU Aggregate Throughput
    ↓
Jetson LoRA Compute
\+
Cloud–Edge Communication
    ↓
Net Benefit
    ↓
Break-even Boundary
\`\`\`

Every experiment must support or falsify one link in this chain.

\---

\# 2. Do Not Assume the Hypothesis Is True

The implementation must allow all three outcomes.

\## Case A

\`\`\`text
LoRA HBM ↓
→ B\_max ↑
→ C\_peak ↑
→ Throughput ↑
\`\`\`

This supports the core hypothesis.

\## Case B

\`\`\`text
LoRA HBM ↓
→ B\_max / C\_peak ↑
→ Throughput ≈ unchanged
\`\`\`

Possible bottlenecks include:

\- compute saturation;
\- scheduler limitations;
\- memory bandwidth;
\- VAE bottleneck;
\- TP communication;
\- runtime overhead;
\- batching incompatibility.

\## Case C

\`\`\`text
LoRA HBM ↓
→ B\_max ≈ unchanged
\`\`\`

Then the assumption that freed adapter HBM directly converts into request slots is false under the tested configuration.

Investigate:

\- activation non-linearity;
\- temporary workspace;
\- allocator reserved memory;
\- fragmentation;
\- scheduler limits;
\- request compatibility;
\- collective buffers;
\- runtime buffers.

Do not hide negative results.

\---

\# 3. Expected Hardware and Software

\## Cloud

Expected:

\`\`\`text
GPU:        4 × NVIDIA RTX 5090
VRAM:       32 GB per GPU
CPU:        Intel Xeon Gold 6330
Framework:  vLLM + vLLM-Omni
Model:      Tongyi-MAI/Z-Image-Turbo
Model type: DiT / Single-Stream DiT
Precision:  BF16
LoRA pool:  2 real LoRAs + up to 30 parameter-matched synthetic LoRAs
\`\`\`

\## Edge

Expected:

\`\`\`text
Device:     Jetson AGX Orin
Transport:  TCP
\`\`\`

These are expectations only.

The real runtime environment is the source of truth.

Never print, log, or persist passwords, tokens, SSH secrets, or credentials.

\---

\# 4. Data Provenance Labels

Every reported number must be tagged as one of:

\`\`\`text
[Measured]
[Estimated]
[Theoretical]
[Simulated]
\`\`\`

Examples:

\`\`\`text
0.200 ms / 2.000 ms communication latency per remote LoRA RPC → [Estimated]
Jetson LoRA compute latency        → [Measured]
new HBM measurements               → [Measured]
analytical slot upper bound        → [Theoretical]
traffic-shaped network experiment  → [Measured] or [Simulated], depending on method
\`\`\`

Never copy an old estimate into a new result and label it as measured.

\---

\# 5. Phase 0 — Environment Validation

Run and save:

\`\`\`bash
nvidia-smi
nvidia-smi topo -m
nvcc --version
\`\`\`

In Python, record:

\`\`\`python
torch.\_\_version\_\_
torch.version.cuda
torch.cuda.device\_count()
torch.cuda.get\_device\_name(i)
torch.cuda.get\_device\_capability(i)
torch.cuda.mem\_get\_info(i)
\`\`\`

Also record:

\`\`\`text
Python version
driver version
CUDA toolkit version
PyTorch version
vLLM version
vLLM git commit
vLLM-Omni version
vLLM-Omni git commit
\`\`\`

Confirm:

\- all four RTX 5090 GPUs are visible;
\- whether they are in one host;
\- per-GPU available HBM;
\- PCIe / inter-GPU topology;
\- whether NVLink exists.

Do not assume NVLink exists.

Save:

\`\`\`text
results/summary/environment.json
results/summary/environment.md
\`\`\`

\---

\# 6. Model Structure Validation

Inspect the real model config, module tree, and vLLM-Omni diffusion pipeline.

Record at least:

\`\`\`text
Transformer block count
hidden size
attention type
attention head count
Q/K/V structure
MLP structure
normalization
timestep embedding
text encoder
text conditioning
latent representation
VAE
LoRA target modules
requested diffusion steps
actual DiT forward count
\`\`\`

This is a DiT experiment.

Do not mechanically apply Decoder-only LLM concepts.

If no autoregressive KV cache exists, explicitly report:

\`\`\`text
KV Cache: N/A
Reason: no Decoder-only autoregressive token-generation KV cache.
\`\`\`

Use the actual pipeline:

\`\`\`text
Request
  ↓
Tokenizer / Text Encoder
  ↓
Latent Initialization
  ↓
DiT Forward × N
  ↓
VAE Decode
  ↓
Image Output
\`\`\`

\---

\# 7. Context and Request Input Configuration

\## 7.1 Text Context

Default:

\`\`\`yaml
max\_sequence\_length: 512
target\_prompt\_tokens: 128
\`\`\`

Tag these as:

\`\`\`text
[Experimental Default]
\`\`\`

Use the actual Z-Image tokenizer.

For the default workload, select or generate prompts satisfying approximately:

\`\`\`text
120 <= token\_count <= 136
\`\`\`

Support configurable prompt-token targets.

Sensitivity candidates:

\`\`\`text
64
128
256
512
\`\`\`

Do not hard-code 128.

\## 7.2 Request Image Resolution

Default request resolution:

\`\`\`text
1024 × 1024
\`\`\`

This is only the default request image size.

It is **\*\*not\*\*** the feature tensor shape.

The implementation must support configurable request sizes.

Default profiles:

\`\`\`yaml
request\_shape\_profiles:
  small\_512:
    width: 512
    height: 512

  medium\_768:
    width: 768
    height: 768

  default\_1024:
    width: 1024
    height: 1024
\`\`\`

Support arbitrary model-valid \`width\` / \`height\` through config or CLI.

Do not hard-code \`1024×1024\`.

\---

\# 8. Variable Runtime Feature Tensor Shapes — Mandatory

This is a hard requirement.

The Cloud–Edge LoRA feature tensor size is **\*\*not a fixed experiment parameter\*\***.

The experiment configures the upstream conditions that produce the tensor.

The actual tensor shape must be measured at runtime.

A LoRA input may be conceptually represented as:

\`\`\`text
[B\_actual, S\_runtime, D\_module]
\`\`\`

but the real shape must come from runtime hooks.

Potential determinants include:

\`\`\`text
request width / height
prompt token count
actual batch size
LoRA target module
model block
dtype
TP size
TP rank
rank-local sharding behavior
\`\`\`

For every real LoRA invocation, record:

\`\`\`text
request\_id
width
height
prompt\_token\_count
parallel\_strategy
tp\_size
tp\_rank
diffusion\_step
block\_id
module\_name
actual\_batch\_size
input\_tensor\_shape
input\_tensor\_dtype
input\_tensor\_numel
input\_tensor\_bytes
residual\_tensor\_shape
residual\_tensor\_numel
residual\_tensor\_bytes
\`\`\`

Compute:

\`\`\`text
input\_tensor\_bytes
\=
input\_tensor\_numel × element\_size(dtype)

residual\_tensor\_bytes
\=
residual\_tensor\_numel × element\_size(dtype)
\`\`\`

Never write:

\`\`\`text
feature\_tensor\_shape = 1024×1024
\`\`\`

because \`1024×1024\` is a request image resolution, not an internal activation shape.

Define a runtime tensor signature:

\`\`\`text
tensor\_signature =
(
  width,
  height,
  prompt\_token\_bucket,
  actual\_batch\_size,
  module\_name,
  tp\_size,
  tp\_rank,
  input\_tensor\_shape,
  dtype
)
\`\`\`

The same run may contain multiple tensor signatures.

The Jetson benchmark and communication model must support multiple tensor sizes.

If measurements show that a variable does not change the tensor shape, report:

\`\`\`text
[Measured: shape invariant]
\`\`\`

Do not assume invariance in advance.

\---

\# 9. Diffusion Step Validation

The target experiment uses:

\`\`\`text
actual\_dit\_forward\_count = 8
\`\`\`

But first instrument and verify:

\`\`\`text
requested\_num\_inference\_steps
actual\_dit\_forward\_count
\`\`\`

If, for example:

\`\`\`text
num\_inference\_steps = 9
\`\`\`

produces:

\`\`\`text
actual\_dit\_forward\_count = 8
\`\`\`

record both.

The controlled variable is the actual DiT forward count.

\---

\# 10. Request Schema

Each text-to-image request must contain at least:

\`\`\`json
{
  "request\_id": "...",
  "prompt": "...",
  "prompt\_token\_count": 128,
  "width": 1024,
  "height": 1024,
  "request\_shape\_profile": "default\_1024",
  "num\_inference\_steps": 9,
  "guidance\_scale": "...",
  "seed": 0,
  "adapter\_type": "base",
  "adapter\_id": null
}
\`\`\`

Allowed adapter types:

\`\`\`text
base
real\_lora
synthetic\_lora
\`\`\`

For base-only requests:

\`\`\`text
adapter\_id = null
\`\`\`

For LoRA requests:

\`\`\`text
adapter\_id != null
\`\`\`

The implementation must allow each request to carry its own:

\`\`\`text
width
height
prompt
prompt\_token\_count
adapter
seed
\`\`\`

A single mixed workload may contain requests such as:

\`\`\`text
Request A: 512×512
Request B: 768×768
Request C: 1024×1024
\`\`\`

Never silently resize requests just to force them into one batch.

\---

\# 11. Default Workload Size and Base/LoRA Ratio

Default:

\`\`\`text
total\_requests      = 32
base\_only\_requests  = 8
lora\_requests       = 24
\`\`\`

Equivalent default ratio:

\`\`\`text
Base-only = 25%
LoRA      = 75%
\`\`\`

This is an experimental default, not a production traffic claim.

The implementation must support configuration of:

\`\`\`text
total\_requests
base\_only\_requests
lora\_requests
\`\`\`

Validate:

\`\`\`text
total\_requests
\=
base\_only\_requests
\+
lora\_requests
\`\`\`

Examples that must be possible without editing Python source:

\`\`\`text
16 requests:  4 Base + 12 LoRA
32 requests:  8 Base + 24 LoRA
32 requests: 16 Base + 16 LoRA
64 requests: 16 Base + 48 LoRA
\`\`\`

\---

\# 12. Default LoRA Request Composition

Default 24 LoRA requests:

\`\`\`text
8 real-LoRA requests
16 synthetic-LoRA requests
\`\`\`

Default real LoRAs:

\`\`\`text
2 real adapters
4 requests per adapter
\`\`\`

Default synthetic LoRAs:

\`\`\`text
8 synthetic adapters
2 requests per adapter
\`\`\`

Therefore:

\`\`\`text
active\_lora\_working\_set = 10 distinct LoRAs
                        = 2 real + 8 synthetic
\`\`\`

These are configurable.

Do not confuse:

\`\`\`text
active LoRA working set
\`\`\`

with:

\`\`\`text
resident LoRA pool size
\`\`\`

Example:

\`\`\`text
31 LoRAs may be resident,
while the current request trace touches only 10 distinct LoRAs.
\`\`\`

\---

\# 13. Adapter Popularity

Default:

\`\`\`text
uniform
\`\`\`

Support:

\`\`\`text
uniform
zipf
custom
\`\`\`

Example:

\`\`\`yaml
adapter\_distribution:
  type: zipf
  alpha: 1.2
\`\`\`

Use uniform for the main memory-capacity causal experiment unless there is a clear reason not to.

Use Zipf/custom distributions as sensitivity experiments.

\---

\# 14. Workload Modes

\## 14.1 Workload A — Capacity Isolation (P0)

Group requests by adapter as much as possible:

\`\`\`text
Base
Base
...
Real-LoRA-A
Real-LoRA-A
...
Real-LoRA-B
...
Synthetic-A
...
\`\`\`

Purpose:

minimize interference from:

\`\`\`text
adapter incompatibility
head-of-line blocking
cache locality effects
\`\`\`

This workload is used to test:

\`\`\`text
Memory
→ Batch Capacity
→ Concurrency
→ Throughput
\`\`\`

\## 14.2 Workload B — Mixed Multi-LoRA (P1)

Use a fixed random seed and shuffle the requests.

Example:

\`\`\`text
Base
LoRA-A
Synthetic-C
Base
LoRA-B
Synthetic-A
...
\`\`\`

Purpose:

measure the impact of:

\`\`\`text
adapter diversity
FIFO
batch compatibility
cache locality
cache misses
\`\`\`

Do not mix Workload A and Workload B results.

\## 14.3 Workload C — Mixed Tensor Shape / Mixed Resolution (P1)

The implementation must support a mixed-shape request trace.

Default example:

\`\`\`yaml
request\_shape\_distribution:
  type: custom
  profiles:
    small\_512:   0.25
    medium\_768:  0.25
    default\_1024: 0.50
\`\`\`

This is only a default.

Allow user-defined ratios and arbitrary valid request sizes.

Use this workload to answer:

\`\`\`text
different request shapes
→ different runtime feature tensor shapes / bytes
→ batching compatibility changes
→ activation HBM changes
→ communication payload changes
→ Jetson compute changes
→ throughput / P95 changes
\`\`\`

Record when vLLM-Omni splits requests into different waves because of shape incompatibility.

Never silently normalize all request resolutions.

\---

\# 15. Request Arrival

Default:

\`\`\`text
arrival\_pattern = burst
\`\`\`

Submit requests as quickly as possible at benchmark start using an asynchronous HTTP client.

The framework should also be structured to support:

\`\`\`text
fixed concurrency
Poisson
trace-driven
\`\`\`

but the main experiment uses burst arrival.

\---

\# 16. vLLM-Omni Request and Scheduler Management

Reuse vLLM-Omni whenever possible.

Do not implement a new scheduler first.

Inspect the local source and determine the real behavior of:

\`\`\`text
DiffusionScheduler
RequestScheduler
StepScheduler
supports\_request\_batch
supports\_step\_execution
max\_num\_seqs
step\_execution
request\_batch\_max\_wait\_ms
active queue
waiting queue
\`\`\`

Answer with real code/runtime evidence:

1\. Does the current Z-Image pipeline support request batching?
2\. Does it support step batching?
3\. What does \`max\_num\_seqs\` actually control?
4\. Does setting \`max\_num\_seqs = N\` allow the real tensor batch dimension to reach \`N\`?
5\. Can different LoRA IDs share one batch?
6\. Can Base and LoRA requests share one batch?
7\. Does request resolution affect batching compatibility?
8\. Does guidance configuration affect batching compatibility?
9\. Where is a scheduler wave formed?
10\. Where can the real tensor batch dimension be instrumented?

If true multi-request batching is not supported:

\`\`\`text
actual\_batch\_size = 1
\`\`\`

must be recorded honestly.

Do not treat client concurrency or queue depth as batch size.

\---

\# 17. Queue Policy

Default:

\`\`\`text
FIFO / FCFS
\`\`\`

Reuse the current vLLM-Omni policy.

Do not introduce a complex custom scheduler in the core experiment.

Record:

\`\`\`text
t\_arrival
t\_queue\_enter
t\_schedule\_start
t\_schedule\_end
t\_gpu\_start
t\_gpu\_finish
t\_finish
\`\`\`

Derive:

\`\`\`text
queue\_latency
scheduler\_latency
execution\_latency
total\_latency
\`\`\`

Requests waiting in the queue do not count as GPU active slots.

\---

\# 18. Four Serving Quantities Must Be Distinct

Define:

\`\`\`text
C\_client
\=
number of unfinished requests issued by the client

Q\_waiting
\=
number of requests in scheduler waiting queue

C\_active
\=
number of admitted/running requests in the GPU execution pipeline

B\_actual
\=
real tensor batch size for a DiT forward / scheduler wave
\`\`\`

Never equate:

\`\`\`text
C\_client = B\_actual
Q\_waiting = GPU slots
\`\`\`

\---

\# 19. Batch Definitions

Keep three different concepts:

\`\`\`text
configured\_max\_batch\_size
actual\_batch\_size
B\_max
\`\`\`

\## configured\_max\_batch\_size

The scheduler-side configured limit.

If the real parameter is \`max\_num\_seqs\`, use it only after verifying this in the local source.

Default candidates:

\`\`\`text
1, 2, 3, 4, 5, 6, 8
\`\`\`

All candidates must be configurable.

\## actual\_batch\_size

Measure from:

\`\`\`text
scheduler state
runner
or
real DiT forward tensor.shape[0]
\`\`\`

Example:

\`\`\`text
configured\_max\_batch\_size = 8
actual\_batch\_size         = 5
\`\`\`

Store both.

\## B\_max

Definition:

\`\`\`text
Maximum Stable Actual Batch Size
\`\`\`

A candidate is stable only if:

\`\`\`text
no CUDA OOM
no request failure
no worker restart
no server crash
actual\_batch\_size reaches the target
\`\`\`

Default per candidate:

\`\`\`text
2 warmup runs
5 measured runs
\`\`\`

Require:

\`\`\`text
5 / 5 successful measured runs
\`\`\`

before declaring the candidate stable.

Final outputs:

\`\`\`text
B\_max\_all\_cloud
B\_max\_offload\_equivalent
\`\`\`

Do not assume values such as \`3\` or \`5\` in advance.

\---

\# 20. Batch Search Strategy

Default:

\`\`\`yaml
batch\_search:
  mode: adaptive
  candidates: [1, 2, 3, 4, 5, 6, 8]
  warmup\_runs: 2
  measured\_runs: 5
  stop\_on\_oom: true
  require\_all\_success: true
\`\`\`

If \`8\` is stable, continue adaptively:

\`\`\`text
10
12
...
\`\`\`

Do not mechanically scan every value to 32.

Support fixed mode for targeted reruns.

\---

\# 21. Client Concurrency Search

Default candidates:

\`\`\`text
1, 2, 4, 8, 12, 16, 24, 32
\`\`\`

All values must be configurable.

Use adaptive stopping.

Stop increasing concurrency if any of the following occurs:

1\. throughput is already saturated;
2\. OOM occurs;
3\. P95 latency deteriorates sharply while throughput no longer increases.

Final output:

\`\`\`text
C\_peak\_all\_cloud
C\_peak\_offload\_equivalent
\`\`\`

\---

\# 22. C\_peak Definition

Define:

\`\`\`text
C\_peak
\=
maximum number of simultaneously active/executing GPU requests
under stable operation
\`\`\`

Stable means:

\`\`\`text
no OOM
no request failure
no worker crash
\`\`\`

Waiting requests are excluded.

Measure \`C\_active\` from the real scheduler state.

\---

\# 23. GPU Memory Management

Reuse:

\`\`\`text
vLLM-Omni
PyTorch CUDA allocator
\`\`\`

Do not implement a new GPU allocator.

Default:

\`\`\`text
gpu\_memory\_utilization = 0.90
\`\`\`

This value must be configurable.

Record:

\`\`\`python
torch.cuda.memory\_allocated()
torch.cuda.memory\_reserved()
torch.cuda.max\_memory\_allocated()
torch.cuda.max\_memory\_reserved()
torch.cuda.mem\_get\_info()
\`\`\`

Also record NVML GPU memory usage.

Do not rely only on \`nvidia-smi\`.

\---

\# 24. GPU HBM Ledger

Per GPU, track as much of the following as practical:

\`\`\`text
M\_GPU =
    M\_base\_shard
  + M\_text\_encoder
  + M\_VAE
  + M\_LoRA\_GPU\_cache
  + M\_activation
  + M\_attention\_workspace
  + M\_runtime
  + M\_collective\_buffer
  + M\_CUDA\_context
  + M\_allocator\_reserved
  + M\_fragmentation
  + M\_temporary
\`\`\`

Sample at least:

\`\`\`text
server idle
base loaded
LoRA cache warm
before request
during DiT peak
during VAE
after request
\`\`\`

Disable diffusion cache optimizations in the core experiment when possible:

\`\`\`text
TeaCache
Cache-DiT
other diffusion cache accelerators
\`\`\`

If they cannot be disabled, record that explicitly.

\---

\# 25. LoRA Inventory

For every real and synthetic adapter, record:

\`\`\`text
adapter\_id
real / synthetic
rank
alpha
target\_modules
A shape
B shape
dtype
parameter\_count
file\_size
GPU residency bytes
\`\`\`

Do not assume a fixed LoRA size.

Synthetic LoRAs should match real LoRA structure as closely as possible:

\`\`\`text
rank
target modules
dtype
tensor shape
parameter count
\`\`\`

A plain memory reservation tensor may be used only as a control experiment, not as the primary Multi-LoRA result.

\---

\# 26. All-Cloud LoRA Cache

Reuse the existing vLLM-Omni LoRA manager when possible.

Inspect and record:

\`\`\`text
GPU LoRA cache
CPU LoRA cache
LRU behavior
load
eviction
H2D
\`\`\`

Per event, record:

\`\`\`text
adapter\_id
cache\_hit
cache\_miss
resident\_before
resident\_after
load\_start
load\_end
H2D\_start
H2D\_end
eviction
adapter\_bytes
\`\`\`

For capacity experiments, prewarm the target LoRA residency before the measured window so cold loading does not contaminate pure memory-capacity measurements.

\---

\# 27. Resident LoRA Pool

Default candidates:

\`\`\`text
0, 8, 16, 24, 31
\`\`\`

These are configurable.

If the real system cannot keep 31 adapters resident:

\`\`\`text
N\_resident\_max = actual measured maximum
\`\`\`

Do not fake a 31-adapter measured result.

\---

\# 28. Placement Modes

Use three logical modes.

\## A. No-LoRA Control

Cloud GPU:

\`\`\`text
Base model only
0 resident LoRA
\`\`\`

Purpose:

approximate upper-bound HBM and request capacity.

\## B. All-Cloud

Cloud GPU performs:

\`\`\`text
Base model
\+
LoRA residency
\+
LoRA compute
\`\`\`

This is the main baseline.

\## C. Offload-Equivalent

Cloud GPU keeps:

\`\`\`text
Base
Text Encoder
DiT Base
VAE
request activation/workspace
\`\`\`

Cloud GPU does **\*\*not\*\*** keep the LoRA GPU adapter pool.

LoRA is logically edge-resident.

This mode isolates:

\`\`\`text
LoRA memory disaggregation
→ Cloud HBM benefit
\`\`\`

It is not yet a full Cloud–Edge E2E system.

Edge latency must still be modeled separately.

\---

\# 29. Edge Communication Model

Evaluate two fixed communication-latency scenarios:

\`\`\`text
Scenario A — Low-latency / optimistic:
T\_comm\_per\_remote\_call = 0.200 ms

Scenario B — Higher-latency / conservative:
T\_comm\_per\_remote\_call = 2.000 ms
\`\`\`

Tag both scenarios as:

\`\`\`text
[Estimated]
\`\`\`

Both scenarios are mandatory for every experiment or model that includes Edge communication.

Do not average the two values and do not select only the more favorable one.

Define exactly what one remote call means.

If one remote call already covers:

\`\`\`text
Cloud feature → Edge
Edge residual → Cloud response
\`\`\`

then both \`0.200 ms\` and \`2.000 ms\` represent the complete request-response communication latency for their respective scenarios.

Do not multiply either value by two again unless the real implementation uses two separate RPCs.

Important:

\`0.200 ms\` and \`2.000 ms\` are two fixed communication-latency assumptions used for sensitivity analysis.

They do not mean payload size is fixed.

For every remote LoRA call, record:

\`\`\`text
input\_tensor\_bytes
residual\_tensor\_bytes
rpc\_payload\_bytes
\`\`\`

Later network modeling must be able to use:

\`\`\`text
T\_comm =
T\_serialization
\+
RTT
\+
payload\_bytes / effective\_bandwidth
\+
T\_deserialization
\+
T\_sync
\`\`\`

\---

\# 30. Jetson LoRA Compute — Must Be Measured

Do not reuse an old theoretical latency.

First capture real LoRA invocation tensors from cloud execution.

For each relevant tensor signature, capture:

\`\`\`text
request width / height
prompt\_token\_count
actual\_batch\_size
parallel strategy
tp\_rank
module\_name
input\_tensor\_shape
input\_tensor\_bytes
residual\_tensor\_shape
residual\_tensor\_bytes
dtype
LoRA rank
\`\`\`

Deduplicate by \`tensor\_signature\`.

Run the corresponding LoRA compute on Jetson using the same shape, dtype, and rank.

Default:

\`\`\`text
2 warmup runs
\>= 5 measured runs
\`\`\`

For each tensor signature, save:

\`\`\`text
tensor\_signature
input\_tensor\_shape
input\_tensor\_bytes
residual\_tensor\_shape
residual\_tensor\_bytes
sample\_count
mean
median
P95
min
max
edge\_gpu\_utilization
edge\_peak\_memory
\`\`\`

Do not use one fixed Jetson latency for all tensor sizes unless measurements show the difference is negligible.

Minimum required coverage:

\`\`\`text
P0:
all tensor signatures observed in the default 1024×1024 main experiment

P1:
tensor signatures produced by 512×512, 768×768, 1024×1024
or other configured request shapes
\`\`\`

If different request sizes produce the same tensor shape, record:

\`\`\`text
[Measured: shape invariant]
\`\`\`

\---

\# 31. Edge Added Latency

Do not assume one fixed tensor size.

For request \`r\`, evaluate the edge-added latency separately under both communication scenarios:

\`\`\`text
T\_edge\_added\_serial(r; T\_comm)
\=
Σ\_i [
  T\_comm(i)
  +
  T\_edge\_compute(tensor\_signature\_i)
]
\`\`\`

Run the calculation twice:

\`\`\`text
Scenario A:
T\_comm(i) = 0.200 ms

Scenario B:
T\_comm(i) = 2.000 ms
\`\`\`

Report both results separately.

Do not average the two scenarios.

Tag the no-overlap results as:

\`\`\`text
[Estimated-No-Overlap @ 0.200 ms/RPC]
[Estimated-No-Overlap @ 2.000 ms/RPC]
\`\`\`

If communication or compute overlap is implemented, also calculate and report:

\`\`\`text
[Estimated-With-Overlap @ 0.200 ms/RPC]
[Estimated-With-Overlap @ 2.000 ms/RPC]
\`\`\`

If every remote call for a request has the same tensor signature, only then may the model be simplified to:

\`\`\`text
N\_remote\_calls\_per\_request
×
(
  T\_comm
  +
  T\_edge\_compute\_per\_call
)

where:

T\_comm ∈ {0.200 ms, 2.000 ms}
\`\`\`

\---

\# 32. 4-GPU Parallel Strategies

Keep total GPU count fixed at four.

Run:

\`\`\`text
A. DP = 4
B. TP = 2 × DP = 2
C. TP = 4
\`\`\`

\---

\# 33. Strategy A — DP4

Topology:

\`\`\`text
GPU0 → Replica 0
GPU1 → Replica 1
GPU2 → Replica 2
GPU3 → Replica 3
\`\`\`

Equivalent:

\`\`\`text
4 replicas × 1 GPU
\`\`\`

Each replica has its own runtime.

For All-Cloud, each replica also has its own LoRA cache.

Router:

prefer:

\`\`\`text
least-active-request
\`\`\`

Fallback if necessary:

\`\`\`text
round-robin
\`\`\`

Purpose:

throughput-first baseline.

Measure:

\`\`\`text
B\_max\_per\_replica
C\_peak\_per\_replica
C\_cluster\_peak
aggregate images/s
\`\`\`

\---

\# 34. Strategy B — TP2 × DP2

Topology:

\`\`\`text
Replica 0: GPU0 + GPU1, TP=2
Replica 1: GPU2 + GPU3, TP=2
\`\`\`

Equivalent:

\`\`\`text
2 replicas × 2 GPUs
\`\`\`

Per GPU, record:

\`\`\`text
base shard memory
duplicated non-TP components
LoRA memory
NCCL buffer
activation
collective temporary memory
\`\`\`

This configuration measures the trade-off between:

\`\`\`text
model sharding
vs
replica count
vs
TP communication
vs
LoRA offload
\`\`\`

Output:

\`\`\`text
per-replica latency
per-GPU B\_max
cluster active slots
aggregate throughput
\`\`\`

\---

\# 35. Strategy C — TP4

Topology:

\`\`\`text
GPU0 + GPU1 + GPU2 + GPU3
\=
1 TP4 replica
\`\`\`

TP4 must not directly enter the full benchmark.

First run a compatibility smoke test.

Inspect:

\`\`\`text
current vLLM-Omni commit
Z-Image attention heads
hidden dimension
Q/K/V shard rules
MLP shard rules
LoRA TP implementation
\`\`\`

Smoke Test A:

\`\`\`text
1 Base request
default request profile
\~128 prompt tokens
8 actual DiT forwards
\`\`\`

Smoke Test B:

\`\`\`text
1 LoRA request
same controlled input
\`\`\`

If both succeed, run the full TP4 benchmark.

If unsupported, record:

\`\`\`text
TP4 = N/A
failure\_stage
exception
root\_cause
[Measured: Unsupported]
\`\`\`

Do not change:

\`\`\`text
attention head count
model architecture
checkpoint
model identity
\`\`\`

just to make TP4 run.

\---

\# 36. Why Compare These Three Strategies

The three strategies represent:

\`\`\`text
DP4      = 4 replicas × 1 GPU
TP2DP2   = 2 replicas × 2 GPUs
TP4      = 1 replica  × 4 GPUs
\`\`\`

The system question is:

\> With a fixed 4-GPU budget, how does using GPUs for serving replication versus model parallelism change the HBM → batch → concurrency benefit of LoRA offload?

\---

\# 37. Core Metrics

Report all of the following.

\## B\_max\_all\_cloud

Maximum stable actual batch size when LoRA is resident and computed on the cloud GPU.

\## B\_max\_offload\_equivalent

Maximum stable actual batch size when LoRA no longer occupies the cloud GPU adapter pool.

\## C\_peak\_all\_cloud

Maximum number of simultaneously active/executing GPU requests in All-Cloud mode.

\## C\_peak\_offload\_equivalent

Maximum number of simultaneously active/executing GPU requests after removing the cloud LoRA GPU pool.

\## Throughput\_all\_cloud

Stable All-Cloud throughput in:

\`\`\`text
images/s
or
requests/s
\`\`\`

\## Throughput\_offload\_equivalent

Stable Offload-Equivalent cloud-side throughput.

\## Peak\_HBM\_all\_cloud

Per-GPU peak HBM during the target All-Cloud workload.

\## Peak\_HBM\_offload\_equivalent

Per-GPU peak HBM during the same target workload without the cloud LoRA GPU pool.

\---

\# 38. Experiment 1 — Model / LoRA / HBM Characterization

Priority:

\`\`\`text
P0
\`\`\`

Research question:

\> How much cloud HBM does Multi-LoRA actually consume?

Start on one GPU.

Default controlled input:

\`\`\`text
BF16
\~128 prompt tokens
default request profile = 1024×1024
\`\`\`

Resident LoRA candidates:

\`\`\`text
0
8
16
24
31
\`\`\`

Measure:

\`\`\`text
idle base VRAM
LoRA pool VRAM
runtime VRAM
request peak VRAM
allocator reserved memory
\`\`\`

Obtain:

\`\`\`text
M\_LoRA\_measured
per-LoRA residency bytes
\`\`\`

Figure:

\`\`\`text
X: Resident LoRA Count
Y: GPU HBM
Series: Idle / Request Running / Peak
\`\`\`

\---

\# 39. Experiment 2 — HBM → Maximum Stable Actual Batch

Priority:

\`\`\`text
P0
\`\`\`

Research question:

\> Does freeing LoRA HBM actually increase the maximum stable actual batch size?

Start on one GPU.

Compare:

\`\`\`text
All-Cloud
vs
Offload-Equivalent
\`\`\`

Default batch candidates:

\`\`\`text
1
2
3
4
5
6
8
\`\`\`

Per candidate:

\`\`\`text
2 warmup
5 measured
\`\`\`

Default controlled request profile:

\`\`\`text
\~128 prompt tokens
1024×1024
8 actual DiT forwards
BF16
same prompts
same seeds
\`\`\`

Measure:

\`\`\`text
configured batch
actual batch
peak HBM
latency
throughput
success/failure
OOM
\`\`\`

Output:

\`\`\`text
B\_max\_all\_cloud
B\_max\_offload\_equivalent
\`\`\`

Also measure:

\`\`\`text
PeakMemory(B)
\`\`\`

and derive:

\`\`\`text
ΔM\_request(B)
\=
PeakMemory(B+1)
\-
PeakMemory(B)
\`\`\`

Compare:

\`\`\`text
ΔB\_theoretical
≈ floor(ΔM\_LoRA / ΔM\_request)

vs

ΔB\_measured
\=
B\_max\_offload\_equivalent
\-
B\_max\_all\_cloud
\`\`\`

Explain the difference.

\---

\# 40. Experiment 3 — Peak Concurrent GPU Slots

Priority:

\`\`\`text
P0
\`\`\`

Research question:

\> If batch capacity increases, does the system actually admit more active GPU requests?

Start on one GPU.

Compare:

\`\`\`text
All-Cloud
vs
Offload-Equivalent
\`\`\`

Default client concurrency:

\`\`\`text
1
2
4
8
12
16
24
32
\`\`\`

Measure:

\`\`\`text
C\_client
Q\_waiting
C\_active
B\_actual
Peak HBM
P50
P95
throughput
OOM
\`\`\`

Output:

\`\`\`text
C\_peak\_all\_cloud
C\_peak\_offload\_equivalent
\`\`\`

\---

\# 41. Experiment 4 — 4-GPU Parallel Strategy × LoRA Placement

Priority:

\`\`\`text
P0
\`\`\`

Research question:

\> With exactly 4 RTX 5090 GPUs, how much batch, concurrency, and throughput gain does LoRA HBM removal produce under DP4, TP2DP2, and TP4?

Matrix:

\| Parallel | All-Cloud | Offload-Equivalent |
\|---|---:|---:|
\| DP4 | run | run |
\| TP2DP2 | run | run |
\| TP4 | smoke test → benchmark if supported | smoke test → benchmark if supported |

Default workload:

\`\`\`text
total requests = 32
base-only       = 8
LoRA            = 24
real-LoRA       = 8 requests
synthetic-LoRA  = 16 requests
active LoRA working set = 10
prompt ≈ 128 tokens
default request profile = 1024×1024
actual DiT forwards = 8
dtype = BF16
arrival = burst
\`\`\`

All values must remain configurable.

Execution per topology:

1\. clean server restart;
2\. load base model;
3\. record HBM baseline;
4\. All-Cloud: prewarm target LoRA residency;
5\. Offload: cloud LoRA GPU residency = 0;
6\. 2 warmup requests;
7\. run Capacity-Isolation workload;
8\. search batch candidates;
9\. search client concurrency;
10\. run 5 measured repeats per selected point;
11\. record B\_max / C\_peak / throughput / P50 / P95 / Peak HBM;
12\. run Mixed Multi-LoRA workload;
13\. run Mixed Tensor-Shape workload as P1;
14\. compare all results separately.

Required table:

\| Parallel | Placement | Replicas | GPU/Replica | B\_max | C\_peak | Throughput img/s | P95 | Peak HBM/GPU |
\|---|---|---:|---:|---:|---:|---:|---:|---:|
\| DP4 | All-Cloud | 4 | 1 | | | | | |
\| DP4 | Offload | 4 | 1 | | | | | |
\| TP2DP2 | All-Cloud | 2 | 2 | | | | | |
\| TP2DP2 | Offload | 2 | 2 | | | | | |
\| TP4 | All-Cloud | 1 | 4 | | | | | |
\| TP4 | Offload | 1 | 4 | | | | | |

If TP4 is unsupported, keep the row and write:

\`\`\`text
N/A — current Z-Image/vLLM-Omni TP4 unsupported
\`\`\`

\---

\# 42. Experiment 5 — Warm / Cold LoRA Loading

Priority:

\`\`\`text
P1
\`\`\`

Research question:

\> Does avoiding cloud-side cold LoRA loading create a real latency benefit?

Compare:

\`\`\`text
No-LoRA
Warm-LoRA
Cold-LoRA
Offload-Equivalent
\`\`\`

Cold means the adapter is not GPU-resident when the request starts.

Warm means the adapter is already GPU-resident.

Default:

\`\`\`text
2 warmup
5 measured
\`\`\`

Break down:

\`\`\`text
disk read
deserialize
CPU lookup
H2D
adapter registration
scheduler
LoRA compute
total E2E latency
\`\`\`

Pay special attention to:

\`\`\`text
Cold-All-Cloud
vs
Offload
\`\`\`

\---

\# 43. Experiment 6 — Jetson Compute + 0.200 ms / 2.000 ms Communication

Priority:

\`\`\`text
P0 / P1
\`\`\`

Research question:

\> After adding measured Jetson LoRA compute and estimated remote communication, does the cloud-side capacity gain still produce a net system benefit?

Steps:

1\. collect real cloud tensor signatures;
2\. benchmark every relevant signature on Jetson;
3\. obtain \`T\_edge\_compute(tensor\_signature)\`;
4\. obtain real \`N\_remote\_calls\_per\_request\`;
5\. evaluate both communication scenarios:
   \`\`\`text
   Scenario A: T\_comm = 0.200 ms per remote call
   Scenario B: T\_comm = 2.000 ms per remote call
   \`\`\`
6\. calculate per-request edge-added latency separately for both scenarios;
7\. compare:
   \`\`\`text
   All-Cloud Measured
   Offload Cloud-Side Measured
   Cloud-Edge Estimated @ 0.200 ms/RPC
   Cloud-Edge Estimated @ 2.000 ms/RPC
   \`\`\`

Report separately for both communication scenarios:

\`\`\`text
Latency Penalty @ 0.200 ms/RPC
Latency Penalty @ 2.000 ms/RPC
Slot Gain
Throughput Gain
Cloud-Edge Estimated E2E @ 0.200 ms/RPC
Cloud-Edge Estimated E2E @ 2.000 ms/RPC
\`\`\`

The same measured cloud-side and Jetson compute data must be reused for both scenarios.
Only the communication-latency assumption changes.

\---

## 43A. 2026-08-14 Revision — Swap, Multi-GPU, and Timing Requirements

This revision supersedes conflicting default candidate details in Experiments
1–6 without changing their research questions.

1. Exp1 uses tensor-content-distinct generated LoRAs. For each `N`, configure
   `N_gpu_slots < N`, submit at least two scheduler waves, and concurrently
   activate `K >= 2` LoRAs per wave. Require measured swap-in/out telemetry.
   Start at `N=32`; increase `N` only when no swap is observed.
2. Exp2 keeps its single-GPU baseline. Its final capacity/throughput comparison
   is Exp4's four-GPU matrix, with concurrent mixed-LoRA requests and measured
   HBM, actual batch, active/waiting requests, and throughput per replica.
3. Exp3 runs both the single-GPU scheduler baseline and available four-GPU
   topologies. A topology timeout is recorded separately from an OOM boundary.
4. Four-GPU topologies are `DP4=4xTP1`, `TP2DP2=2xTP2`, and `TP4=1xTP4`.
   `DP4xTP2` and `DP2xTP4` require eight GPUs and must not be mislabeled.
5. Exp5 measures No-LoRA, warm resident-slot, cold slot swap-in, and
   offload-equivalent; state comes from cache/GPU-slot telemetry.
6. Exp6 separately reports Edge CUDA-event LoRA residual GEMM, Cloud CUDA-event
   LoRA residual GEMM, Cloud base-model forward, and RTT/serialization/transfer.
   Full framed RPC wall-clock is neither GEMM nor RTT; validate payload goodput
   before comparing with a 150 Mbps theoretical bound.

## 43B. Exp1 Formal Matrix — 30-Request Burst × Batch Sweep

This section clarifies the required Exp1 workload and supersedes the earlier
four-request swap smoke as the primary Exp1 result. The earlier swap smoke is
retained as a routing/swap implementation proof, not as the final Exp1 curve.

For each resident-LoRA working-set point:

```text
Resident N = 0, 2, 8, 16, 24, 31
Batch size = 1, 2, 3, 4, 5, 6
Client concurrency = 30
Arrival = burst/barrier: all 30 requests submitted without intentional pacing
Request resolution, prompt, seed, and DiT steps = fixed across all 36 cells
```

The formal batch sweep configures `max_gpu_loras=6`: a batch-6 cell can contain
six distinct LoRA IDs and must not be rejected merely because the measurement
configuration preallocated fewer GPU slots. `N>6` remains CPU-resident/pinned
catalog capacity and must use real runtime replacement when selected. Use zero
request warmups and one measured barrier burst per cell so that the recorded
slot state is not changed by a pre-measurement request.

Interpretation of `N`:

- `N=0` is the base-only control with no LoRA request.
- `N>0` is the number of content-distinct LoRA adapter types in the resident
  catalog/working set. The 30 requests are assigned across those types using a
  deterministic mapping recorded in the result.
- With exactly 30 simultaneous requests, the maximum distinct LoRA IDs active
  in the initial burst is 30. `N=31` therefore means a 31-adapter resident
  working set; one adapter may be unused in the first 30-request burst unless
  later waves are configured to cover it. Do not describe this as 31 active
  adapters without telemetry.

For every cell, record:

```text
requested batch size
actual batch size per DiT wave
client concurrency = 30
active requests per scheduler wave
waiting requests per scheduler wave
scheduler wave count and wave boundaries
request arrival, start, and completion timestamps
last-completion makespan for all 30 requests
P50/P95/P99 request latency
throughput = completed requests / makespan
resident pool HBM before requests
peak allocated and reserved HBM
peak HBM per GPU/replica
active distinct LoRA IDs per wave
applied GPU slot indices
lora_gpu_slot_swap_in/out count and timestamps
request failures, worker crashes, OOM, and instrumentation errors
```

The primary Exp1 figures are exactly two six-curve plots:

1. **Peak HBM curve**: x-axis `batch size 1..6`, y-axis measured peak HBM;
   one curve each for `N=0,2,8,16,24,31`.
2. **All-Cloud latency curve**: x-axis `batch size 1..6`, y-axis the measured
   30-request burst makespan or explicitly selected request-latency statistic;
   one curve each for `N=0,2,8,16,24,31`.

The report must separately explain whether a point is limited by actual batch,
waiting-queue waves, LoRA swap-in/out, HBM capacity, or request failure. It
must not replace missing cells with interpolation or theoretical values. Any
simulated communication delay belongs to Exp2/Exp6 and must not be added to
this All-Cloud Exp1 latency curve.

If batch-6 or another cell triggers a normal scheduler capacity rejection,
worker crash, CUDA OOM, or instrumentation failure, retain the raw failure
record and show an explicit missing point in the relevant curve. Do not
reconfigure that cell to a smaller batch and label it as batch-6.

\# 44. Optional Experiment 7 — Real Cloud–Edge E2E

Priority:

\`\`\`text
P1
\`\`\`

Only implement this if earlier phases show:

\`\`\`text
LoRA HBM removal
→ B\_max ↑
→ C\_peak ↑
→ Throughput ↑
\`\`\`

and the estimated edge penalty does not obviously eliminate the benefit.

Real path:

\`\`\`text
Cloud Base
  ↓
Intermediate Feature
  ↓
Serialization
  ↓
TCP
  ↓
Jetson LoRA
  ↓
Residual
  ↓
TCP
  ↓
Cloud Merge
\`\`\`

Measure:

\`\`\`text
payload bytes
RPC count
serialization
network
edge compute
deserialization
synchronization
E2E latency
\`\`\`

Do not assume:

\`\`\`text
one RPC per request
one RPC per step
one RPC per block
\`\`\`

Inspect the actual implementation.

\---

\# 45. Latency Breakdown

At minimum:

\`\`\`text
T\_total =
T\_queue
\+
T\_schedule
\+
T\_text
\+
Σ\_DiT\_step(
    T\_attention
  + T\_MLP
  + T\_LoRA
  + T\_other
  + T\_comm
  + T\_sync
)
\+
T\_VAE
\+
T\_output
\`\`\`

Cloud-only:

\`\`\`text
T\_comm = 0
\`\`\`

Use CUDA Events and correct synchronization for GPU timing.

Do not treat unsynchronized Python wall-clock timing as kernel latency.

\---

\# 46. Scheduler Instrumentation

For every scheduler wave, save:

\`\`\`text
timestamp
gpu\_id
replica\_id
wave\_id
request\_ids
adapter\_ids
diffusion\_step
configured\_max\_batch\_size
actual\_batch\_size
tensor\_batch\_dim
active\_requests
waiting\_requests
allocated\_mb
reserved\_mb
\`\`\`

\---

\# 47. Request Instrumentation

For every request:

\`\`\`text
request\_id
adapter\_type
adapter\_id
width
height
request\_shape\_profile
prompt\_token\_count
arrival\_ts
queue\_enter\_ts
schedule\_start\_ts
schedule\_end\_ts
gpu\_start\_ts
gpu\_finish\_ts
finish\_ts
\`\`\`

Derive:

\`\`\`text
queue\_ms
schedule\_ms
execution\_ms
total\_ms
\`\`\`

\---

\# 48. LoRA / Tensor Instrumentation

For every LoRA invocation, save:

\`\`\`text
adapter\_id
real\_or\_synthetic
cache\_hit
cache\_miss
resident\_before
resident\_after
load\_ms
H2D\_ms
eviction\_ms
module\_name
block\_id
diffusion\_step
tp\_size
tp\_rank
actual\_batch\_size
input\_tensor\_shape
input\_tensor\_dtype
input\_tensor\_numel
input\_tensor\_bytes
residual\_tensor\_shape
residual\_tensor\_numel
residual\_tensor\_bytes
tensor\_signature
\`\`\`

\---

\# 49. Memory Instrumentation

Per GPU:

\`\`\`text
allocated\_mb
reserved\_mb
peak\_allocated\_mb
peak\_reserved\_mb
free\_mb
nvml\_used\_mb
\`\`\`

\---

\# 50. Request-Level JSONL Schema

At minimum:

\`\`\`json
{
  "run\_id": "...",
  "request\_id": "...",

  "parallel\_strategy": "DP4",
  "dp\_size": 4,
  "tp\_size": 1,

  "gpu\_id": 0,
  "replica\_id": 0,

  "placement": "all\_cloud",

  "adapter\_type": "base",
  "adapter\_id": null,

  "prompt\_tokens": 128,
  "width": 1024,
  "height": 1024,
  "request\_shape\_profile": "default\_1024",

  "actual\_dit\_forwards": 8,

  "configured\_max\_batch\_size": 8,
  "actual\_batch\_size": 5,

  "client\_concurrency": 16,
  "active\_requests": 5,
  "waiting\_requests": 11,

  "queue\_ms": 0,
  "schedule\_ms": 0,
  "text\_ms": 0,
  "dit\_ms": 0,
  "lora\_ms": 0,
  "vae\_ms": 0,
  "comm\_ms": 0,
  "total\_ms": 0,

  "feature\_tensor\_shapes\_seen": [],
  "feature\_tensor\_bytes\_total": 0,
  "rpc\_payload\_bytes\_total": 0,

  "allocated\_mb": 0,
  "reserved\_mb": 0,
  "peak\_allocated\_mb": 0,
  "peak\_reserved\_mb": 0,
  "nvml\_used\_mb": 0,

  "success": true,
  "oom": false
}
\`\`\`

\---

\# 51. Run-Level Summary

For every run, output:

\`\`\`text
total\_requests
base\_requests
lora\_requests
real\_lora\_requests
synthetic\_lora\_requests
distinct\_loras
resident\_lora\_count
parallel\_strategy
placement
configured\_batch
peak\_actual\_batch
client\_concurrency
peak\_active\_requests
peak\_waiting\_requests
throughput\_img\_s
P50
P95
P99
Peak HBM / GPU
OOM count
failed request count
number of tensor signatures
feature bytes total
RPC payload bytes total
\`\`\`

\---

\# 52. Default Config File

Create:

\`\`\`text
configs/main\_experiment.yaml
\`\`\`

Default:

\`\`\`yaml
model:
  name: "Tongyi-MAI/Z-Image-Turbo"
  dtype: "bfloat16"

input:
  max\_sequence\_length: 512
  target\_prompt\_tokens: 128
  target\_actual\_dit\_forwards: 8

  default\_request\_shape\_profile: "default\_1024"

  request\_shape\_profiles:
    small\_512:
      width: 512
      height: 512

    medium\_768:
      width: 768
      height: 768

    default\_1024:
      width: 1024
      height: 1024

  mixed\_shape\_workload:
    enabled: false
    distribution:
      small\_512: 0.25
      medium\_768: 0.25
      default\_1024: 0.50

  feature\_tensor:
    size\_source: "runtime\_measured"
    allow\_multiple\_shapes: true
    group\_by\_tensor\_signature: true

workload:
  total\_requests: 32
  base\_only\_requests: 8
  lora\_requests: 24

  real\_lora:
    num\_adapters: 2
    num\_requests: 8

  synthetic\_lora:
    num\_adapters: 8
    num\_requests: 16

  adapter\_distribution:
    type: "uniform"

  arrival\_pattern: "burst"

  request\_orders:
    - "capacity\_isolation"
    - "mixed"

batch:
  search\_mode: "adaptive"
  candidate\_sizes: [1, 2, 3, 4, 5, 6, 8]
  warmup\_runs: 2
  measured\_runs: 5
  stop\_on\_oom: true
  require\_all\_success: true

concurrency:
  candidates: [1, 2, 4, 8, 12, 16, 24, 32]
  adaptive\_stop: true

lora\_cache:
  resident\_count\_candidates: [0, 8, 16, 24, 31]

memory:
  gpu\_memory\_utilization: 0.90

edge:
  communication\_latency\_us\_candidates: [200, 2000]
  communication\_latency\_source: "estimated"
  require\_all\_communication\_latency\_candidates: true
  compute\_latency\_source: "measured\_jetson"
  feature\_tensor\_size\_source: "runtime\_measured"
  per\_tensor\_signature\_benchmark: true
  warmup\_runs: 2
  measured\_runs: 5

parallel:
  strategies:
    - name: "DP4"
      dp: 4
      tp: 1

    - name: "TP2\_DP2"
      dp: 2
      tp: 2

    - name: "TP4"
      dp: 1
      tp: 4
      compatibility\_smoke\_test: true
\`\`\`

\---

\# 53. CLI Overrides

The experiment must not require Python source edits to change workload parameters.

Support CLI overrides for at least:

\`\`\`text
\--total-requests
\--base-requests
\--lora-requests
\--batch-sizes
\--concurrency
\--resident-lora-counts
\--prompt-tokens
\--width
\--height
\--request-shape-profile
\--parallel-strategy
\--edge-comm-us
\`\`\`

Examples:

\`\`\`bash
python run\_experiment.py \\
  --config configs/main\_experiment.yaml \\
  --total-requests 32 \\
  --base-requests 8 \\
  --lora-requests 24
\`\`\`

\`\`\`bash
python run\_experiment.py \\
  --config configs/main\_experiment.yaml \\
  --batch-sizes 1,2,4,8 \\
  --concurrency 1,4,8,16
\`\`\`

\`\`\`bash
python run\_experiment.py \\
  --config configs/main\_experiment.yaml \\
  --request-shape-profile small\_512
\`\`\`

\`\`\`bash
python run\_experiment.py \\
  --config configs/main\_experiment.yaml \\
  --width 896 \\
  --height 1152
\`\`\`

The request trace format must also allow per-request width/height so one run can contain multiple runtime tensor shapes.

Config precedence:

\`\`\`text
CLI override
\>
YAML config
\>
built-in default
\`\`\`

\---

\# 54. Save the Resolved Config

Every run must save the real effective configuration to:

\`\`\`text
results/raw/\<run\_id>/config.yaml
\`\`\`

Do not save only the default config.

\---

\# 55. Result Directory

Use:

\`\`\`text
results/
├── raw/
│   └── \<run\_id>/
│       ├── config.yaml
│       ├── requests.jsonl
│       ├── scheduler.jsonl
│       ├── memory.jsonl
│       ├── lora\_events.jsonl
│       ├── tensor\_events.jsonl
│       └── stdout.log
│
├── processed/
│
├── summary/
│   ├── environment.json
│   ├── experiment1\_summary.json
│   ├── experiment2\_summary.json
│   ├── experiment3\_summary.json
│   ├── experiment4\_summary.json
│   ├── experiment5\_summary.json
│   ├── experiment6\_summary.json
│   └── final\_report.md
│
└── figures/
\`\`\`

Never overwrite previous run directories.

\---

\# 56. Required Figures

\## Figure 1 — Resident LoRA Count vs HBM

\`\`\`text
X: Resident LoRA Count
Y: GPU HBM
Series: Idle / Request Running / Peak
\`\`\`

\## Figure 2 — LoRA HBM vs B\_max

\`\`\`text
X: Resident LoRA HBM
Y: Maximum Stable Actual Batch Size
\`\`\`

\## Figure 3 — Parallel Strategy vs Peak Active Slots

\`\`\`text
X: DP4 / TP2DP2 / TP4
Y: Peak Concurrent Active GPU Slots
Bars: All-Cloud / Offload
\`\`\`

\## Figure 4 — Throughput vs Client Concurrency

\`\`\`text
X: Client Concurrency
Y: Aggregate Throughput (images/s)
Groups: DP4 / TP2DP2 / TP4
Curves: All-Cloud / Offload
\`\`\`

\## Figure 5 — P95 Latency vs Client Concurrency

\`\`\`text
X: Client Concurrency
Y: P95 E2E Latency
\`\`\`

\## Figure 6 — Parallel Strategy vs Per-GPU Peak HBM

\`\`\`text
X: Parallel Strategy
Y: Peak HBM / GPU
Compare: All-Cloud / Offload
\`\`\`

\## Figure 7 — Measured and Estimated Latency

\`\`\`text
X: Parallel Strategy
Y: Latency
Bars:
\- All-Cloud Measured
\- Offload Cloud-Side Measured
\- Cloud-Edge Estimated
\`\`\`

\## Figure 8 — Resolution / Tensor Size Sensitivity

At minimum include a plot connecting:

\`\`\`text
request resolution / tensor signature
→ feature tensor bytes
→ Jetson LoRA compute latency
→ estimated Cloud-Edge added latency
\`\`\`

Do not collapse all tensor sizes into one point.

\## Figure 9 — Optional Bandwidth Break-even

If implemented:

\`\`\`text
X: Effective Bandwidth
Y: Cloud-Edge Throughput / All-Cloud Throughput
Reference line: 1.0
\`\`\`

\---

\# 57. Base-Only Requests Must Be Analyzed Separately

Report separately:

\`\`\`text
Base-only P50/P95
LoRA P50/P95
Base-only throughput
LoRA throughput
Aggregate throughput
\`\`\`

Answer:

\> Does cloud LoRA residency reduce capacity even for requests that do not use LoRA?

\---

\# 58. Sensitivity Analysis

Do not run a large Cartesian product.

P1 candidates:

\`\`\`text
Base / LoRA ratio
LoRA working set
resident LoRA count
client concurrency
request resolution
tensor size
bandwidth
\`\`\`

P2 candidates:

\`\`\`text
prompt length
additional image resolutions
\`\`\`

Suggested Base/LoRA ratios:

\`\`\`text
8 / 24   default
16 / 16
0 / 32
24 / 8
\`\`\`

For resolution:

\`\`\`text
512×512
768×768
1024×1024
\`\`\`

plus user-configured sizes when needed.

\---

\# 59. Failure Handling

\## OOM

If OOM is the expected batch/concurrency capacity boundary:

\`\`\`text
record it as a valid boundary result
\`\`\`

Do not treat it as an implementation bug.

If OOM is caused by an implementation error, fix and rerun.

\## TP4 Unsupported

Record:

\`\`\`text
N/A
\`\`\`

with the real reason.

Do not retry indefinitely.

\## Implementation Failure

For the same implementation failure:

\`\`\`text
maximum automatic fix/retry attempts = 3
\`\`\`

After three unsuccessful fixes:

1\. save logs;
2\. save exception;
3\. save root-cause analysis;
4\. continue with experiments that do not depend on the failed component.

\---

\# 60. Self-Validation After Every Experiment

After every experiment, verify:

1\. the experiment really executed;
2\. outputs are real, not placeholders;
3\. JSON/JSONL exists;
4\. schema fields are populated;
5\. resolved config is saved;
6\. actual batch is measured, not inferred;
7\. active and waiting requests are distinct;
8\. GPU memory is measured;
9\. warm/cold cache state is correct;
10\. the parallel topology is real;
11\. tensor shapes are runtime-measured;
12\. multiple tensor signatures are preserved when present;
13\. observed trends are not caused by an instrumentation bug.

If a result is unexpected:

\`\`\`text
first inspect implementation correctness,
then consider falsifying the hypothesis.
\`\`\`

\---

\# 61. Execution Order

Use this order.

\## Phase 0

Environment validation.

\## Phase 1

Validate:

\`\`\`text
Z-Image batching
vLLM-Omni scheduler
actual batch instrumentation
LoRA instrumentation
tensor-shape instrumentation
DP support
TP2 support
TP4 compatibility
\`\`\`

\## Phase 2

Run Experiment 1:

\`\`\`text
HBM characterization
\`\`\`

If LoRA residency frees negligible HBM, record this immediately and reassess the hypothesis.

\## Phase 3

Run Experiment 2:

\`\`\`text
B\_max
\`\`\`

If Offload does not improve \`B\_max\`, pause complex Cloud–Edge work and investigate why free HBM does not become batch capacity.

\## Phase 4

Run Experiment 3:

\`\`\`text
C\_peak
\`\`\`

\## Phase 5

Run Experiment 4:

\`\`\`text
DP4
TP2DP2
TP4 if supported
\`\`\`

Verify whether additional slots become real aggregate throughput.

\## Phase 6

Run Experiment 5:

\`\`\`text
Warm / Cold LoRA loading
\`\`\`

\## Phase 7

Collect real tensor signatures and benchmark Jetson LoRA compute.

\## Phase 8

Add and evaluate both communication scenarios:

\`\`\`text
0.200 ms communication per remote call
2.000 ms communication per remote call
\`\`\`

and estimate Cloud–Edge net latency separately for both scenarios.

\## Phase 9

Run variable-resolution / variable-tensor sensitivity.

At minimum:

\`\`\`text
512×512
768×768
1024×1024
\`\`\`

or equivalent user-configured request profiles.

\## Phase 10

Only if earlier results justify it, implement real Cloud–Edge RPC E2E.

\---

\# 62. Final Questions the Report Must Answer

1\. How much cloud HBM does Multi-LoRA residency actually consume?
2\. How much does \`B\_max\` change after removing the cloud LoRA GPU pool?
3\. How much does \`C\_peak\` change?
4\. Do extra batch/slots become real throughput?
5\. What is the gain under DP4?
6\. What is the gain under TP2DP2?
7\. Is TP4 actually supported by the current Z-Image/vLLM-Omni implementation?
8\. Do Base-only requests benefit from LoRA offload?
9\. How expensive is cold LoRA loading?
10\. What real runtime feature tensor shapes occur?
11\. Which request/configuration variables actually change tensor shape?
12\. How many bytes are transferred per real tensor signature?
13\. What is Jetson LoRA compute latency for each important tensor signature?
14\. What is the estimated latency penalty under both 0.200 ms/RPC and 2.000 ms/RPC communication scenarios?
15\. Does the serving-capacity benefit exceed Edge compute + communication penalty?
16\. How does the result change across different request resolutions / tensor sizes?
17\. Under what LoRA working set, Base/LoRA ratio, batch, concurrency, parallel strategy, tensor size, and network condition is Cloud–Edge worthwhile?

\---

\# 63. Final Report

Generate:

\`\`\`text
results/summary/final\_report.md
\`\`\`

Include:

1\. Research Question
2\. Environment
3\. Model Structure
4\. vLLM-Omni Scheduler Behavior
5\. vLLM-Omni Memory Behavior
6\. Workload Definition
7\. Request Shape / Tensor Shape Behavior
8\. Experiment 1 Results
9\. Experiment 2 Results
10\. Experiment 3 Results
11\. Experiment 4 Results
12\. Experiment 5 Results
13\. Experiment 6 Results
14\. DP4 Results
15\. TP2DP2 Results
16\. TP4 Compatibility / Results
17\. Jetson Results by Tensor Signature
18\. Edge Latency Estimate
19\. Theoretical vs Measured Analysis
20\. Figures
21\. Bottleneck Analysis
22\. Hypothesis Supported / Falsified
23\. Break-even Boundary
24\. Implementation Limitations
25\. Next Most Valuable Work

If a required value was not measured, write:

\`\`\`text
NOT MEASURED
\`\`\`

and explain exactly why.

Never fabricate missing results.

\---

\# 64. Required Core Result Block

The final report must explicitly contain:

\`\`\`text
DP4

B\_max\_all\_cloud = ?
B\_max\_offload\_equivalent = ?

C\_peak\_all\_cloud = ?
C\_peak\_offload\_equivalent = ?

Throughput\_all\_cloud = ?
Throughput\_offload\_equivalent = ?

Peak\_HBM\_all\_cloud = ?
Peak\_HBM\_offload\_equivalent = ?
\`\`\`

Repeat the same block for:

\`\`\`text
TP2DP2
\`\`\`

For TP4:

\- if supported, report the same metrics;
\- if unsupported, report \`N/A\` and the measured reason.

Also report:

\`\`\`text
Jetson LoRA compute latency by tensor signature
RPC payload bytes by tensor signature
estimated communication contribution @ 0.200 ms/RPC
estimated communication contribution @ 2.000 ms/RPC
estimated Cloud-Edge E2E penalty
\`\`\`

\---

\# 65. Hard Prohibitions

Do not:

1\. treat client concurrency as batch size;
2\. treat waiting queue length as active GPU slots;
3\. use configured max batch as actual batch;
4\. rely only on \`nvidia-smi\` for memory;
5\. assume freed HBM automatically creates request slots;
6\. assume TP4 is supported;
7\. assume Edge latency is zero;
8\. replace Jetson measurement with theoretical FLOPs;
9\. use one synthetic memory tensor as the only Multi-LoRA experiment;
10\. hard-code \`8 Base + 24 LoRA\`;
11\. hard-code batch candidates;
12\. hard-code concurrency candidates;
13\. hard-code \`1024×1024\` as the only legal request resolution;
14\. hard-code a feature tensor shape;
15\. hard-code feature tensor bytes;
16\. use one Jetson latency for all tensor shapes without measurement;
17\. silently resize requests to make batching easier;
18\. report only end-to-end latency without breakdown;
19\. implement a complex scheduler before validating the core hypothesis;
20\. build a full production distributed system before P0 experiments;
21\. show only favorable operating points;
22\. label estimates as measurements;
23\. redesign the experiment unless the real implementation forces a minimal change.

\---

\# 66. Final Execution Instruction

Start executing this plan now.

Do not generate another experiment plan.

First inspect the repository and runtime.

Then implement the minimum required instrumentation and benchmark code.

Then run experiments in the required phase order.

After every experiment:

\`\`\`text
run
→ validate
→ diagnose
→ fix if needed
→ rerun if needed
→ save raw data
→ save summary
\`\`\`

Preserve real negative results, unsupported configurations, OOM boundaries, and shape incompatibilities.

The experiment is complete only when the final report can explain:

\`\`\`text
LoRA Residency
→ HBM Pressure
→ Free HBM
→ Actual Batch
→ Active Slots
→ 4-GPU Throughput
→ Variable Tensor Sizes
→ Jetson Compute
→ Communication Penalty
→ Net Benefit
→ Break-even Boundary
\`\`\`
