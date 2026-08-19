# 任务：Z-Image-Turbo 真实 LoRA 容量、云边卸载吞吐与成本能耗理论分析

## 0. 任务身份与工作方式

你是负责该项目的资深 ML Systems 实验工程师。请在以下工作目录内独立完成代码实现、数据校验、理论计算、最小化校准测试和结果分析：

```text
/home/hucc/cyn/vllm/edge_dit_lora_real
```

不要只给出公式、方案或伪代码；必须真正检查项目、实现脚本、执行能够在当前环境执行的检查与校准、保存结构化结果，并生成最终中文报告。若发现已有脚本或 summary 可复用，应优先复用，但不得篡改实验 1–5 的原始结果。新增内容统一放在：

```text
scripts/theoretical_capacity/
results/processed/theoretical_capacity/
```

禁止删除或覆盖任何已有结果。禁止访问或修改备份目录：

```text
/home/hucc/cyn/vllm/edge_dit_lora_real.bak
```

禁止为了完成本任务下载新的模型或 LoRA；只能使用本地已安装的 `Tongyi-MAI/Z-Image-Turbo` 和本地已有的真实 LoRA。若某项无法实测，仍须完成理论计算，并在结果中明确标为 `estimated` 或 `blocked`，不得伪造测量值。

---

## 1. 需要回答的六个核心问题

### 问题一：单张 GPU/设备能缓存多少个不同的真实 LoRA？

分别回答：

1. 单张 RTX 5090 在常驻一份完整 Z-Image-Turbo 后，最多还能缓存多少个不同真实 LoRA；
2. 4 张 RTX 5090 采用数据并行、每张卡一份完整模型时：
   - LoRA 全复制：整个集群能缓存多少个不同 LoRA；
   - LoRA 分片放置：整个集群能缓存多少个不同 LoRA；
3. Jetson AGX Orin 64GB 作为只运行 LoRA residual 的边侧 worker 时，最多能缓存多少个不同真实 LoRA；
4. Jetson AGX Orin 64GB 同时常驻完整 Z-Image-Turbo 时，最多还能缓存多少个不同真实 LoRA。

必须区分：

- `disk_size_bytes`：`.safetensors` 文件大小；
- `tensor_bytes_bf16`：将 LoRA tensor 以 BF16 驻留时的理论字节数；
- `measured_resident_bytes`：实际加载后设备已用内存增量；
- `cacheable_distinct_loras`：仅由内存决定的可缓存 LoRA 数；
- `active_distinct_loras`：同一时刻正在被不同请求使用的 LoRA 数；
- `serviceable_distinct_loras`：满足 P95 延迟 SLO 且无 OOM 时可同时服务的不同 LoRA 数。

不得把“4 张 32GB GPU”当成一块统一的 128GB 显存。每张 RTX 5090 都是独立的 32GB 地址空间；只有 LoRA 分片放置时，集群的不同 LoRA 总数才能将每卡容量相加。

### 问题二：卸载后能多并发多少完整 Z-Image 请求？

“卸载”容易产生歧义，因此必须同时分析以下两种明确模式：

1. `Hybrid-Remote-LoRA`：4 张 RTX 5090 常驻完整基础模型并执行 base DiT；Jetson 只保存并计算 LoRA residual。云侧将 LoRA 所需 activation 发送到 Jetson，Jetson 返回 residual。必须计算逐层通信量、RPC 次数和 10 Gbps 网络时间。
2. `Hybrid-Whole-Request-Routing`：4 张 RTX 5090 与 1 台 Jetson 都常驻完整 Z-Image-Turbo；部分完整请求直接路由到 Jetson。此模式只传输文本请求和最终图片，不传逐层 activation。

基线为 `Pure-Cloud`：4 张 RTX 5090，数据并行，每张卡常驻一份完整 Z-Image-Turbo 和所需 LoRA，不使用 Jetson。

对每种模式同时输出：

- 最大安全并发请求槽位 `C_max`；
- 600 秒内完成请求数 `N_600s`；
- 相比 `Pure-Cloud` 多完成或少完成的请求数 `delta_N_600s`；
- 稳态吞吐 `throughput_req_s`；
- P50/P95 端到端延迟；
- 网络是否为瓶颈；
- Jetson 是否为串行瓶颈；
- 云侧 GPU 是否因等待边侧结果而被占用。

不得预设卸载一定提升吞吐；`delta_N_600s` 可以为负数。

### 问题三：10 个完整请求能节省多少成本、GPU-hour 和能耗？

比较 `Pure-Cloud`、`Hybrid-Remote-LoRA` 和 `Hybrid-Whole-Request-Routing` 完成同一组 10 个请求时的：

- 云侧 active GPU-hour；
- 云侧 occupied GPU-hour；
- 云侧 billable GPU-hour；
- Jetson device-hour；
- 设备侧能耗 kWh；
- 计入云侧 PUE 后的能耗 kWh；
- 计算资源费用；
- 电费；
- 相对纯云侧的绝对节省值和百分比。

GPU 租赁价通常已经包含电力，不允许把“GPU 租赁费节省”和“电费节省”直接相加后宣称为总节省。报告中应分别给出“按租赁计费”和“按自有硬件电力计费”两种口径。

### 问题四：理论值与实际可行值相差多少？

对所有关键结果给出：

- 纯理论上界；
- 使用本机内存和最小化延迟测试校准后的估算值；
- 如已有实验 summary，则给出与现有实测值的误差；
- 误差来源，包括 CUDA allocator、runtime workspace、activation 峰值、LoRA 管理器元数据、网络协议、RPC 调度、排队、Jetson 共享内存和功耗波动。

### 问题五：收益空间具体在哪里，释放的显存有什么作用？

不能停留在“卸载 LoRA 后显存变多”这一层，必须建立完整因果链并量化每一环：

```text
LoRA 占用显存
→ 卸载后净释放显存
→ 可转换为更多 LoRA cache / 更多 in-flight request / 更高分辨率 / 更大 batch / CUDA workspace
→ cache miss、冷加载、OOM、排队和吞吐发生变化
→ 600 秒完成请求数、P95 延迟、GPU-hour、成本和能耗发生变化
```

分别量化以下收益空间：

1. `cache-capacity benefit`：多缓存多少 LoRA，cache hit rate 提升多少，减少多少次冷加载和多少加载等待时间；
2. `concurrency benefit`：释放显存后，每张 5090 能增加多少个完整请求槽位，4 卡集群能增加多少；
3. `request-capability benefit`：能否从 512/768 提升到 1024/1536 分辨率，能否增加 batch，能否支持更多不同 LoRA 同时 active；
4. `throughput benefit`：600 秒多完成多少请求，req/s 提升多少；
5. `latency benefit`：P50/P95 延迟、排队时间、LoRA cold-load 时间分别降低或增加多少；
6. `cost-energy benefit`：10 个请求的 active/occupied/billable GPU-hour、费用、kWh 和 J/request 分别变化多少。

同时明确哪些情况下没有收益或出现负收益：释放显存不足以形成一个额外请求槽位、Jetson 计算成为瓶颈、逐层通信时间超过被节省的云侧时间、云 GPU 等待边侧返回、固定 600 秒租用导致 billable GPU-hour 不变、或者 Jetson 增量能耗大于云侧节能。

### 问题六：释放显存后到底能执行什么样的请求，需要哪些技术点？

必须输出请求能力矩阵，逐项判断以下请求在每种部署模式下是 `supported`、`memory-limited`、`compute-limited`、`network-limited`、`SLO-failed` 还是 `framework-unsupported`：

- No-LoRA 请求；
- Warm single-LoRA 请求；
- Cold single-LoRA 请求；
- 多个并发请求使用不同 single LoRA；
- 单请求叠加多个 LoRA；仅当当前框架原生支持时测试，不得临时实现后冒充现有能力；
- 512×512、768×768、1024×1024 和 1536×1536、9-step、batch=1 请求；
- 1024×1024、9-step、batch∈{1,2,4} 请求；
- 交互型请求（P95≤10 s）、普通在线请求（P95≤30 s）和离线批处理请求（P95≤60 s）。

最后列出本任务会用到的全部技术点，并对每个技术点说明“解决什么问题、在哪个脚本实现、用哪个输出字段证明已实现”，不能只列名词。

---

## 2. 固定实验口径和输入参数

除非硬件检测证明当前设备不同，否则使用以下固定口径。检测值与预设值冲突时，保留预设值作为 `planned_value`，使用检测值作为 `actual_value` 完成计算，并在报告中说明冲突。

| 项目 | 固定值 |
| --- | ---: |
| 基础模型 | `Tongyi-MAI/Z-Image-Turbo` |
| 模型参数规模 | 6B |
| 权重/LoRA 计算数据类型 | BF16，2 bytes/parameter |
| 图片分辨率 | 1024×1024 |
| 请求能力补充扫描分辨率 | 512×512、768×768、1024×1024、1536×1536 |
| 推理步数 | `num_inference_steps=9`；同时记录实际 DiT forward/NFE 次数 |
| guidance scale | 0.0 |
| 每个请求生成图片数 | 1 |
| 随机种子 | 42–51，共 10 个种子 |
| 云侧硬件 | 4×NVIDIA GeForce RTX 5090 |
| 单张 5090 显存 | 32 GiB |
| 云侧并行方式 | 数据并行，4 个独立模型副本；不使用 TP |
| 边侧硬件 | 1×Jetson AGX Orin 64GB |
| Jetson 内存 | 64 GiB 统一内存 |
| Jetson 功耗模式 | 60 W / MAXN；记录实际 `nvpmodel` 模式 |
| 网络标称带宽 | 10 Gbps |
| 网络有效带宽 | 9.0 Gbps，即标称值的 90% |
| 单程网络时延 | 0.5 ms |
| RTT | 1.0 ms |
| 统计窗口 | 600 s，不含预热 |
| 预热时间 | 60 s |
| 服务 SLO | P95 端到端延迟 ≤60 s，成功率 100%，OOM 数为 0 |
| 5090 TGP 理论上界 | 575 W/卡 |
| Jetson 功耗理论上界 | 60 W/台 |
| 云侧 PUE | 1.20 |
| RTX 5090 计费假设 | ¥8.00/GPU-hour |
| Jetson 折算费用 | ¥0.50/device-hour |
| 电价 | ¥0.80/kWh |
| 默认安全余量 | 设备总内存的 10% |
| Jetson 系统保留内存 | 8 GiB，覆盖 OS、page cache 和非模型进程 |
| 理论标准 LoRA 大小 | 160 MiB/个，仅用于先验示例；正式结果必须使用真实 LoRA tensor 大小 |
| 完整请求输入大小 | 4 KiB/请求 |
| 最终 PNG 大小 | 3 MiB/请求；同时记录实际文件大小 |
| cache workload catalog | 30 个逻辑 LoRA ID；不复制权重文件 |
| cache workload 到达过程 | Poisson，`arrival_rate=0.5 req/s`，持续 600 s，seed=42 |
| LoRA 热度分布 | Zipf，`alpha=1.1` |
| cache 策略 | LRU；若项目实现不是 LRU，同时报告真实策略 |

`num_inference_steps=9` 是本项目的统一实验配置；由于不同实现可能把 scheduler step 与实际 NFE 记法不同，必须通过 hook/计数器记录真实 DiT forward 次数，不得静默改成 8。

---

## 3. 真实 LoRA 数据要求

递归扫描项目中的本地 `.safetensors` 文件，结合 `adapter_config.json`、文件名、目录名和 safetensors tensor keys 识别真实 LoRA。至少应找到并优先使用以下两个本地已下载 LoRA：

```text
SkyAsl/Pixel-artist-Z
SkyAsl/Tattoo-artist-Z
```

规则：

1. 只能将来源明确、可被 Z-Image-Turbo 加载、tensor key 确认属于 LoRA A/B 或等价结构的文件计入“真实 LoRA”；
2. 不得将基础模型 shard、VAE、text encoder、optimizer state 或合成占位文件误判为 LoRA；
3. 对每个真实 LoRA 输出名称、绝对路径、SHA256、文件大小、tensor 数量、参数量、dtype、rank、target modules、BF16 理论驻留字节数和实际驻留增量；
4. 核心容量结果同时按真实 LoRA 的 `min`、`median`、`mean`、`p95`、`max` 大小计算；
5. 如果只找到 2 个真实 LoRA，`p95` 使用 NumPy 线性插值定义，并记录样本数为 2；不得用复制文件的方式伪造更多“真实 LoRA”；
6. 如果指定 LoRA 不存在，继续扫描其他本地真实 Z-Image LoRA；如果最终少于 2 个，完成能完成的理论分析，同时将真实 LoRA 样本不足列为阻塞项，禁止联网下载补齐。

160 MiB 只作为无实测数据时的 sanity-check 基准，不得替代真实 LoRA 的正式统计。

如果本地只有 2 个真实 LoRA，那么任何并发测试最多只能证明“2 个 active distinct LoRA”。例如 16 个请求在两个 LoRA 间交替，只能报告 `concurrent_requests=16, active_distinct_loras=2`，不得报告为“同时服务 16 个不同真实 LoRA”。大于本地真实 LoRA 数的 distinct LoRA 服务容量只能标记为由真实 LoRA 大小分布外推的 `estimated` 理论值。

---

## 4. 理论容量计算方法

所有内存单位内部统一使用 bytes，展示时同时给出 MiB/GiB；换算使用 `1 GiB = 1024^3 bytes`。

### 4.1 LoRA 驻留大小

对第 `i` 个 LoRA：

```text
tensor_bytes_bf16_i = sum(numel(tensor) × 2 bytes)
```

如果 tensor 在 GPU 上使用的实际 dtype 不是 BF16，额外输出 `tensor_bytes_actual_dtype`。实际驻留增量采用以下方法测量：

1. `torch.cuda.empty_cache()`；
2. 同步设备；
3. 记录加载前 `torch.cuda.memory_allocated/reserved` 和 `mem_get_info`；
4. 加载 LoRA；
5. 再次同步并记录；
6. 连续做 3 次独立进程测量，取中位数；
7. 不允许在同一进程内反复加载后用 allocator 保留值冒充独立增量。

### 4.2 单张 5090 的可缓存 LoRA 数

```text
M_safe_5090 = 32 GiB × (1 - 0.10)
M_pool_5090 = M_safe_5090 - M_base_runtime_5090 - M_idle_activation_reserve
N_cache_5090(size) = floor(M_pool_5090 / size)
```

其中：

- `M_base_runtime_5090` 必须由完整 Z-Image-Turbo 加载后的稳态测量得到；
- `M_idle_activation_reserve` 固定为一次 1024×1024、9-step、batch=1 请求的峰值增量，必须由最小化校准测试得到；
- 如果现有 summary 已包含等价数据，优先读取并验证单位；缺失时运行 1 次预热 + 3 次计时/显存校准请求；
- `M_pool_5090≤0` 时容量为 0，不允许出现负容量。

4 卡集群：

```text
N_cluster_replicated = N_cache_5090
N_cluster_sharded = 4 × N_cache_5090
```

### 4.3 Jetson 的可缓存 LoRA 数

Jetson 是统一内存，不能把 64 GiB 全部视为可用 GPU 显存。

只运行 LoRA residual：

```text
M_safe_edge_adapter_only = 64 GiB - 8 GiB - 6.4 GiB - M_edge_lora_runtime
N_edge_adapter_only(size) = floor(max(0, M_safe_edge_adapter_only) / size)
```

常驻完整模型：

```text
M_safe_edge_full_model = 64 GiB - 8 GiB - 6.4 GiB
                         - M_base_runtime_edge - M_idle_activation_reserve_edge
N_edge_full_model(size) = floor(max(0, M_safe_edge_full_model) / size)
```

其中 `M_edge_lora_runtime`、`M_base_runtime_edge` 和 `M_idle_activation_reserve_edge` 优先从现有 edge summary 或远端最小校准测试获得。若无法连接 Jetson，输出仅使用上述固定保留量和真实 LoRA 大小计算的区间，并将未知 runtime 以敏感性扫描方式处理：

```text
M_edge_lora_runtime ∈ {1, 2, 4} GiB
M_base_runtime_edge + M_idle_activation_reserve_edge ∈ {16, 20, 24, 28} GiB
```

不得把无法测量的值写成实测值。

### 4.4 同时服务的不同 LoRA 数

先计算内存上限：

```text
C_memory = floor(
  (M_safe - M_base_runtime) /
  (M_request_peak_increment + M_lora_resident)
)
```

再计算满足服务条件的上限：

```text
C_service = max C，使得：
  P95_latency(C) ≤ 60 s
  success_rate(C) = 100%
  OOM(C) = 0
```

并发候选集合固定为：

```text
RTX 5090 单卡：C ∈ {1, 2, 4, 8, 16}
Jetson：C ∈ {1, 2, 4, 8}
4×5090 集群：C ∈ {4, 8, 16, 32, 64}
```

本任务以理论分析和最小校准为主；若完整并发扫描已经存在则读取其结果，否则只运行到首次 OOM 或首次 P95 超过 60 s 为止，并停止更高并发，避免无意义压测。

### 4.5 必须通过的手算 sanity check

这些数值只用于验证公式和单位，不是最终实验结论：

1. 若一张 5090 的 `M_base_runtime_5090 + M_idle_activation_reserve = 18 GiB`，则 10% 安全余量后 LoRA pool 为 `32×0.9-18=10.8 GiB`；按 160 MiB/LoRA，单卡应为 `floor(10.8×1024/160)=69` 个；4 卡全复制仍为 69 个不同 LoRA，4 卡分片为 276 个；
2. 若 Jetson adapter-only runtime 为 2 GiB，则 pool 为 `64-8-6.4-2=47.6 GiB`；按 160 MiB/LoRA，应为 304 个；
3. 若 Jetson full-model 的 base runtime 与单请求 activation reserve 合计为 20 GiB，则 pool 为 `64-8-6.4-20=29.6 GiB`；按 160 MiB/LoRA，应为 189 个；
4. 4 KiB 输入加 3 MiB 输出，在 9 Gbps 有效带宽和 1 ms RTT 下，完整请求 I/O 时间应约为 3.80 ms；
5. 4 张 GPU 固定占用 600 秒应为 `4×600/3600=0.666667 GPU-hour`。

将这 5 项写入单元测试。任何一项不通过，都说明公式或单位实现有错误，必须修正后再生成正式结果。

---

## 5. 10 Gbps 通信与卸载模型

### 5.1 通用网络公式

有效带宽固定为 9.0 Gbps：

```text
t_serialization_s(bytes) = bytes × 8 / 9e9
t_network_s = t_serialization_s + rpc_count × 0.001
```

这里每个同步 request-response RPC 计 1 个 RTT，即 1 ms。不得把 10 Gbps 错写成 10 GB/s；9 Gbps 等于 1.125 GB/s（十进制）。

### 5.2 Hybrid-Remote-LoRA

必须通过 forward hook 或 `torch.fx`/模型结构追踪，得到一个请求中每个被卸载 LoRA target module 的：

- 输入 tensor shape；
- 返回 residual shape；
- 每步调用次数；
- 实际 NFE；
- BF16 字节数。

至少计算两种通信实现：

1. `naive_module_rpc`：每个 LoRA target module 单独发送输入并返回 residual；
2. `fused_block_rpc`：同一 transformer block 内可共用的输入合并发送，每个 block 每个 NFE 最多 1 个同步 RPC；无法共用的中间结果必须单独计算并说明。

```text
B_req = sum_over_all_rpc(
  input_numel × 2 + output_numel × 2
)
t_comm_req = B_req × 8 / 9e9 + rpc_count × 0.001
X_network = 9e9 / (8 × B_req)
```

不得仅用 LoRA 文件大小计算逐请求网络通信量；此模式传的是 activation/residual，不是每个请求重新传 LoRA 权重。

稳态吞吐上界：

```text
X_cloud_stage = 4 / t_cloud_base_compute
X_edge_stage = 1 / t_edge_lora_compute
X_hybrid_remote_lora = min(X_cloud_stage, X_edge_stage, X_network)
N_600s = floor(600 × X_hybrid_remote_lora)
```

端到端延迟下界：

```text
L_hybrid_remote_lora = t_cloud_base_compute
                       + t_edge_lora_compute
                       + t_comm_req
```

如云侧在等待 Jetson 时不能释放请求上下文和 activation，必须把等待期间计入 `occupied GPU-hour` 和并发内存占用。

### 5.3 Hybrid-Whole-Request-Routing

输入按 4 KiB、输出按 3 MiB 计算，同时用实际生成 PNG 文件大小覆盖估算：

```text
B_whole_request = request_bytes + png_bytes
t_io = B_whole_request × 8 / 9e9 + 0.001
X_cloud = 4 / t_cloud_full_request
X_edge = 1 / (t_edge_full_request + t_io)
X_hybrid_whole_request = X_cloud + X_edge
N_600s = floor(600 × X_hybrid_whole_request)
```

请求按 weighted least-loaded 调度，权重由 `1/median_service_time` 归一化得到，不允许简单地把 10 个请求平均分成 5/5。对仅 10 个请求的场景，枚举 Jetson 分配数 `k∈{0,1,...,10}`，计算 makespan，选择 makespan 最小的 `k`。

### 5.4 Pure-Cloud 基线

```text
X_pure_cloud = 4 / t_cloud_full_request
N_pure_cloud_600s = floor(600 × X_pure_cloud)
delta_N_mode = N_mode_600s - N_pure_cloud_600s
```

延迟参数优先读取 `results/processed/` 的现有 summary。若缺失：

- RTX 5090：每张卡 1 次预热 + 3 次正式请求，取四张卡中位数；
- Jetson：1 次预热 + 3 次正式请求，取中位数；
- 如果 Jetson 无法访问，使用已有 edge summary；两者都没有时，只输出由 `t_edge_full_request∈{30,60,120,240}s` 和 `t_edge_lora_compute∈{1,2,4,8,16}s` 得到的敏感性区间。

---

## 6. 10 请求成本、GPU-hour 与能耗公式

固定 10 个请求，LoRA 选择交替使用两个真实 LoRA，每个 LoRA 5 个请求；seed 使用 42–51。所有模式必须完成完全相同的请求集合。

### 6.1 时间口径

分别报告：

```text
active_gpu_hour = GPU 实际执行 CUDA kernel 的累计秒数 / 3600
occupied_gpu_hour = 请求占用模型上下文、activation 或等待边侧返回的累计秒数 / 3600
billable_gpu_hour_serverless = occupied_gpu_hour
billable_gpu_hour_fixed_window = 4 × 600 / 3600 = 0.666667 GPU-hour
edge_device_hour = Jetson 被占用的累计秒数 / 3600
```

固定租用 4 张 GPU 跑满 600 秒时，各模式的云侧 billable GPU-hour 都是 0.666667，不能声称通过卸载节省租赁费。只有按秒弹性计费口径下，才根据 occupied GPU-hour 计算租赁费差异。

### 6.2 费用

```text
cloud_compute_cost = cloud_billable_gpu_hour × ¥8.00
edge_compute_cost = edge_device_hour × ¥0.50
electricity_cost = energy_kwh × ¥0.80
```

输出两套费用：

1. `rental_accounting`：云侧租赁费 + Jetson 折算费用，不另加电费；
2. `owned_hardware_energy_accounting`：只计算设备电费，不计算租赁费或设备折旧。

### 6.3 能耗

理论上界：

```text
E_cloud_upper_kwh = sum(5090_occupied_hours × 0.575 kW) × 1.20
E_edge_upper_kwh = edge_device_hour × 0.060 kW
E_total_upper_kwh = E_cloud_upper_kwh + E_edge_upper_kwh
```

实测校准：

- RTX 5090 使用 NVML/`nvidia-smi --query-gpu=power.draw`，采样周期 200 ms；
- Jetson 使用 `tegrastats`，采样周期 500 ms；
- 用梯形积分计算 joule，再换算 kWh；
- 空闲功耗与负载增量功耗都要报告；
- 云侧实测设备能耗另乘 PUE=1.20 得到设施侧能耗；
- 无法采样时只输出 575 W/卡和 60 W/台的上界，字段标记为 `estimated_upper_bound`。

每种云边模式相对纯云侧计算：

```text
absolute_saving = pure_cloud - mode
saving_percent = absolute_saving / pure_cloud × 100%
```

若结果为负，使用“增加”而不是“节省”。

---

## 7. 显存收益、执行效率与请求能力分析

### 7.0 执行前先写清收益假设

在运行正式计算前先生成 `benefit_hypotheses.json`，每条假设包含 `hypothesis`、`mechanism`、`required_condition`、`metric`、`decision_threshold`。至少检验：

1. LoRA 卸载只有在 `M_lora_net_freed ≥ M_request_peak_increment` 时，才可能给单卡增加至少 1 个请求槽位；
2. 只有当 workload 的 working set 大于 Pure-Cloud LoRA cache 容量时，扩大 cache 才会带来持续 hit-rate 收益；
3. 只有当净释放显存跨过某个分辨率或 batch 的峰值显存门槛时，才会新增请求类型；
4. Remote-LoRA 只有在 `t_edge_lora_compute + t_comm_req` 小于其减少的云侧计算/排队/冷加载时间时，才可能降低端到端延迟；
5. Whole-request routing 只有在 Jetson 600 秒内至少完成 1 个未拖慢云侧调度的请求时，才会增加总完成数；
6. 固定租用 4 张 5090、600 秒时，云侧 billable GPU-hour 不会因为卸载下降；
7. 只有当混合模式的 `J/request` 和总 kWh 均低于 Pure-Cloud，才能称为能耗收益。

完成后为每条假设增加 `supported|refuted|inconclusive`、证据字段和一句解释。不得删除被数据否定的假设。

### 7.1 显存必须做完整分账

对每种设备和部署模式输出显存/统一内存堆叠分账，不能只报告总已用显存：

```text
M_total
= M_base_weights
 + M_runtime_static
 + M_lora_cache
 + M_request_activations
 + M_cuda_workspace
 + M_communication_buffers
 + M_allocator_fragmentation
 + M_safety_reserve
 + M_free
```

要求通过加载前后差值、峰值跟踪和必要的 forward hook 尽量拆出每一项。无法直接拆分的项可以合并为 `runtime_workspace_unattributed`，但必须说明，不能把它错误归到 LoRA。

LoRA 卸载释放的净显存：

```text
M_lora_gross_freed = sum(cloud 上被卸载 LoRA 的 measured_resident_bytes)
M_lora_net_freed = M_lora_gross_freed
                   - M_remote_lora_metadata
                   - M_send_recv_buffers_retained_on_cloud
                   - M_extra_scheduler_state
```

必须同时报告 gross 和 net。后续所有“多执行多少请求”的计算只允许使用 `M_lora_net_freed`。

特别说明：Z-Image-Turbo 是 diffusion/DiT 推理，本任务释放的显存不能笼统写成用于 LLM KV cache。除非代码证明确实存在等价缓存，否则其主要用途是 LoRA cache、DiT activation、并发请求状态、CUDA kernel workspace、通信 buffer 和安全余量。

### 7.2 释放显存的四种用途

对每张 5090 分别计算以下四种互斥资源分配方案：

1. `cache_first`：100% 净释放显存用于额外 LoRA cache；
2. `concurrency_first`：100% 用于额外 in-flight request；
3. `balanced_50_50`：50% 用于 LoRA cache，50% 用于并发请求；
4. `quality_first`：不增加并发，优先支持更高分辨率或更大 batch。

```text
N_extra_lora_cache = floor(M_budget_cache / median_lora_resident_bytes)
C_extra_request = floor(M_budget_request / M_request_peak_increment)
```

`quality_first` 必须根据 512、768、1024、1536 四个分辨率以及 batch∈{1,2,4} 的实际/外推 activation 峰值，输出净释放显存使哪些原本 OOM 的配置变为可运行。外推时至少用 512、768、1024 三个点拟合；1536 如执行风险高，可只预测并标为 `estimated`。不得假设 activation 显存严格与像素数线性关系，必须展示拟合方法和残差。

还要判断净释放显存是否足以在同一张 5090 上再放一份完整模型副本。由于 4 张 GPU 显存不可池化，必须逐卡判断；若达不到完整副本阈值，应明确写“不能转化为额外模型副本”。

### 7.3 LoRA cache 收益模拟

为了回答“多缓存 LoRA 到底有什么收益”，生成一个只包含逻辑 ID 和到达时间的可重复 workload，不创建或复制权重文件：

```text
catalog_size = 30 logical LoRA IDs
duration = 600 s
arrival_process = Poisson(0.5 req/s)
popularity = Zipf(alpha=1.1)
seed = 42
replacement = LRU
```

30 个逻辑 ID 的大小从本地真实 LoRA 的 `measured_resident_bytes` 经验分布中有放回抽样；如果只有两个真实 LoRA，就只在这两个真实大小之间抽样，并将其标记为 `size-trace simulation`，不得称为 30 个真实 LoRA。

分别模拟：

- Pure-Cloud 单卡 LoRA cache；
- 4 卡全复制；
- 4 卡分片 + adapter-aware routing；
- Hybrid-Remote-LoRA 的 Jetson cache。

输出：

```text
cache_hit_rate
cache_miss_count
cold_load_bytes
eviction_count
cache_churn_bytes
cold_load_wait_s_total
p95_cold_load_wait_s
requests_affected_by_cold_load
```

冷加载时间优先使用真实 LoRA 从本地存储到目标设备的 3 次独立加载中位数；缺失时使用 `size/effective_copy_bandwidth` 估算并标记来源。若 30 个逻辑 LoRA 在所有模式中都能完全缓存，应明确说明此 workload 下 cache-capacity 收益只存在于初始 warm-up，而不是伪造 hit-rate 改善；再增加 `catalog_size∈{30,100,300,1000}` 的纯模拟敏感性分析定位容量收益从何时开始出现。

### 7.4 执行效率提升的统一指标

所有效率比较使用相同请求、相同 seed、相同时间窗口和相同成功条件。必须输出：

```text
throughput_gain_percent = (X_mode - X_pure_cloud) / X_pure_cloud × 100%
p95_latency_reduction_percent = (L_pure_cloud - L_mode) / L_pure_cloud × 100%
queue_time_reduction_percent = (Q_pure_cloud - Q_mode) / Q_pure_cloud × 100%
cold_start_reduction_percent = (Miss_pure_cloud - Miss_mode) / Miss_pure_cloud × 100%
concurrency_slot_gain = C_mode - C_pure_cloud
completed_request_gain_600s = N_mode_600s - N_pure_cloud_600s
energy_per_request_j = total_energy_j / successful_requests
cost_per_request_yuan = total_cost_yuan / successful_requests
```

分母为 0 时字段写 `null` 并给出原因，禁止输出 Infinity。吞吐提升、延迟降低、并发增加、能耗降低和成本降低必须分别报告，不能用一个“总体提升百分比”混在一起。

用以下判定解释收益空间：

- `memory-positive`：净释放显存至少形成 1 个额外请求槽位或至少增加 1 个真实大小的 LoRA cache 位；
- `throughput-positive`：`completed_request_gain_600s>0`；
- `latency-positive`：P95 延迟降低且仍满足相同成功率；
- `cost-positive`：同一计费口径下 10 请求总费用降低；
- `energy-positive`：10 请求总 kWh 与 J/request 均降低；
- `overall-beneficial`：至少 memory-positive，且吞吐/延迟二者至少一项为正，同时成本和能耗都不恶化超过 5%。

### 7.5 请求能力矩阵

生成 `request_capability_matrix.csv`，每行固定为一个“模式×分辨率×batch×LoRA 状态×SLO 等级”组合，最低字段为：

```text
deployment_mode
request_type
resolution
batch_size
lora_state
number_of_distinct_loras
memory_required_gib
memory_available_gib
predicted_or_measured_latency_s
slo_class
status
limiting_resource
evidence_source
notes
```

SLO 等级固定为：

```text
interactive: P95 ≤ 10 s
standard_online: P95 ≤ 30 s
offline_batch: P95 ≤ 60 s
unserviceable: P95 > 60 s、OOM 或失败
```

最终必须用自然语言回答：每种模式最适合执行什么请求、不适合执行什么请求、限制来自显存、计算、网络、排队还是框架能力。

### 7.6 必须列出的技术点

生成独立的 `technical_points.md`。至少覆盖下列技术点，并使用四列：`技术点 | 解决的问题 | 实现位置 | 结果证据`。

1. safetensors 元数据与 tensor 解析；
2. LoRA rank、target modules、参数量和 BF16 resident size 计算；
3. CUDA caching allocator、allocated/reserved/free 和碎片分析；
4. Z-Image-Turbo base/runtime/activation/workspace 显存分账；
5. vLLM-Omni/当前 serving 框架的 LoRA adapter manager 与缓存策略；
6. LRU、Zipf 热度、Poisson arrival 和 cache hit/miss 模拟；
7. 4×RTX 5090 数据并行、LoRA 复制/分片放置和 adapter-aware routing；
8. admission control、并发槽位和 OOM 边界；
9. 排队模型、Little's Law、P50/P95 和 60 秒统计窗口；
10. BF16 activation/residual 大小追踪；
11. forward hook/torch.fx 与真实 NFE 计数；
12. Remote-LoRA residual 计算、module RPC 与 block-level fusion；
13. 10 Gbps 带宽、RTT、序列化、通信/计算重叠和双缓冲；
14. whole-request routing、weighted least-loaded 和异构服务时间；
15. 512/768/1024/1536 分辨率与 batch 显存/延迟建模；
16. NVML、`nvidia-smi`、`tegrastats` 功耗采样与梯形积分；
17. GPU-hour、device-hour、PUE、租赁费、电费和 J/request；
18. JSON schema、单位测试、结果来源标记和可重复运行。

若代码库实际还使用 prefetch、pinned memory、CUDA stream、异步拷贝、通信压缩或其他关键技术，应追加到清单，不得遗漏。

---

## 8. 必须实现的脚本

在 `scripts/theoretical_capacity/` 下至少实现：

```text
inventory_real_loras.py
measure_memory.py
trace_offload_bytes.py
calibrate_latency_power.py
calculate_capacity.py
analyze_vram_value.py
simulate_cache_workload.py
build_request_capability_matrix.py
generate_technical_points.py
validate_outputs.py
run_all.sh
```

要求：

1. Python 脚本均支持 `--help`；
2. 所有关键路径和固定参数集中放入 `config.yaml`，命令行参数可覆盖；
3. `run_all.sh` 使用 `set -euo pipefail`，单个不可用设备的校准失败不得导致全部理论分析丢失；应记录错误并继续生成其余结果；
4. 不要使用 shell 拼接伪造 JSON；由 Python 原生写入 JSON/CSV；
5. JSON 中同时保存数值、单位、来源 `measured|existing_summary|assumed|estimated|blocked`；
6. 所有公式至少写一个单元测试；重点验证 GiB/GB、Gbps/GB/s、秒/小时、W/kW 转换；
7. 对最终 JSON 运行 schema/字段完整性检查，并检查 NaN、Infinity、负容量、负耗时和百分比除零；
8. 如果项目已使用 pytest，则加入现有测试体系；否则在该目录增加最小 `test_calculations.py`。

---

## 9. 输出文件和字段

结果统一写入：

```text
results/processed/theoretical_capacity/
```

必须生成：

```text
assumptions.json
benefit_hypotheses.json
lora_inventory.csv
memory_measurements.json
vram_breakdown.json
lora_cache_capacity.json
vram_value_allocation.json
cache_workload_trace.jsonl
cache_benefit.json
offload_communication.json
throughput_600s.json
efficiency_gain.json
request_capability_matrix.csv
cost_energy_10_requests.json
technical_points.md
summary.json
report.md
plots/cache_capacity.png
plots/vram_value.png
plots/cache_benefit.png
plots/throughput_600s.png
plots/efficiency_gain.png
plots/cost_energy_10_requests.png
```

### 9.1 `summary.json` 最低字段

```json
{
  "schema_version": "1.0",
  "model": {},
  "hardware": {},
  "network": {},
  "real_lora_statistics": {},
  "benefit_hypotheses": {},
  "vram_breakdown": {},
  "cache_capacity": {
    "rtx5090_single": {},
    "rtx5090_cluster_replicated": {},
    "rtx5090_cluster_sharded": {},
    "jetson_adapter_only": {},
    "jetson_full_model": {}
  },
  "vram_value_allocation": {},
  "cache_benefit": {},
  "service_capacity": {},
  "request_capability": {},
  "efficiency_gain": {},
  "offload": {
    "pure_cloud": {},
    "hybrid_remote_lora_naive": {},
    "hybrid_remote_lora_fused": {},
    "hybrid_whole_request_routing": {}
  },
  "ten_request_accounting": {},
  "validation": {},
  "blocked_items": [],
  "conclusions": []
}
```

每个最终数值对象必须包含：

```json
{
  "value": 0,
  "unit": "...",
  "source": "measured|existing_summary|assumed|estimated|blocked",
  "formula": "...",
  "inputs": {}
}
```

### 9.2 图表要求

1. `cache_capacity.png`：按真实 LoRA 的 min/median/p95/max 大小，比较单张 5090、4 卡复制、4 卡分片、Jetson adapter-only、Jetson full-model；
2. `throughput_600s.png`：比较各模式 600 秒完成请求数，并在柱顶标出相对纯云侧增量；
3. `cost_energy_10_requests.png`：费用与能耗不能共用同一 y 轴；使用两个子图；
4. `vram_value.png`：显示卸载前后显存分账，以及 cache-first/concurrency-first/balanced/quality-first 四种用途能换来什么；
5. `cache_benefit.png`：显示 catalog 30/100/300/1000 时各放置方式的 hit rate、miss 和 cold-load wait；
6. `efficiency_gain.png`：分面展示吞吐、P95、并发槽位、J/request 和 cost/request 的变化百分比，不同量纲不得堆叠在同一柱上；
7. 估算值使用斜线纹理或空心柱，实测/现有 summary 值使用实心柱；
8. 所有图保存 300 DPI，标题和坐标轴使用英文以避免中文字体缺失，报告正文用中文解释。

---

## 10. 最终报告必须包含的表格

`report.md` 至少包含以下表格：

报告开头必须先放“核心答案”摘要，不得让读者翻到附录才能找到结论。摘要固定回答：本地发现多少个真实 LoRA、每个/median/p95 占多少 MiB、各设备能缓存多少个、卸载净释放多少 GiB、额外请求槽位和 600 秒请求增量、可执行请求类型、吞吐/P95 变化、10 请求 GPU-hour/成本/能耗变化、收益是否成立。所有数字旁边标注 `[实测]`、`[现有summary]` 或 `[估算]`。

### 表 A：真实 LoRA 清单

```text
LoRA 名称 | rank | target modules | 文件 MiB | BF16 tensor MiB | 实测驻留 MiB | 数据来源
```

### 表 B：缓存容量

```text
设备/放置方式 | 可用池 GiB | 按 median LoRA 可缓存数 | 按 p95 LoRA 可缓存数 | 理论/校准 | 限制
```

### 表 C：服务和吞吐

```text
模式 | C_max | P50 s | P95 s | req/s | 600 s 完成数 | 相对纯云增量 | 瓶颈
```

### 表 D：Remote-LoRA 通信

```text
实现 | 每请求 GiB | RPC 数 | 序列化时间 s | RTT 累计 s | 网络上限 req/s | 是否可行
```

### 表 E：10 请求成本与能耗

```text
模式 | active GPU-h | occupied GPU-h | billable GPU-h | Jetson h | 能耗 kWh | 租赁口径费用 ¥ | 电费 ¥ | 相对纯云变化
```

### 表 F：显存释放与用途

```text
模式 | gross 释放 GiB | net 释放 GiB | cache-first 多 LoRA 数 | concurrency-first 多请求槽位 | balanced 收益 | quality-first 新增能力
```

### 表 G：收益空间定位

```text
收益来源 | Pure-Cloud | Hybrid | 绝对变化 | 百分比 | 是否正收益 | 主要限制 | 数据来源
```

至少包含 cache hit、cold miss、并发槽位、600 秒完成数、P95、GPU-hour、J/request、cost/request 八行。

### 表 H：请求能力矩阵摘要

```text
模式 | 可执行请求 | 最高可行分辨率/batch | 可满足的 SLO | 不可执行请求 | 限制原因
```

### 表 I：技术点清单

```text
技术点 | 解决的问题 | 实现脚本/模块 | 结果字段或图表证据
```

最后用 8–12 条简洁结论直接回答：

1. 一张 5090 能缓存多少个真实 LoRA；
2. 4 张 5090 在复制/分片时分别能缓存多少个；
3. Jetson adapter-only/full-model 分别能缓存多少个；
4. 内存上限与满足 60 秒 P95 SLO 的服务上限分别是多少；
5. Remote-LoRA 在 10 Gbps 下是否被通信或 Jetson 计算限制；
6. Whole-request routing 在 600 秒内多完成多少请求；
7. 10 请求节省或增加多少 GPU-hour、费用和能耗；
8. LoRA 卸载 gross/net 分别释放多少显存；
9. 释放显存用于 cache、并发、分辨率/batch 时分别能换来什么；
10. cache miss、冷加载、吞吐和 P95 分别改善或恶化多少；
11. 各部署模式能执行什么类型的请求；
12. 哪些结论是实测，哪些只是估算。

---

## 11. 自检、纠错与停止条件

完成前必须逐项自检：

1. 运行新增单元测试和 `validate_outputs.py`；
2. 检查 4 张 5090 是按独立显存计算；
3. 检查缓存容量始终为非负整数且使用 `floor`；
4. 检查 10 Gbps、9 Gbps、GB/s 和 GiB/s 没有混淆；
5. 检查 `active`、`occupied`、`billable` GPU-hour 没有混用；
6. 检查固定 600 秒计费下 4 卡云侧恰为 0.666667 GPU-hour；
7. 检查 Remote-LoRA 计算的是 activation/residual 通信，而不是 LoRA 文件传输；
8. 检查 Whole-request routing 使用实际或假设 PNG 大小；
9. 检查所有估算值都带 `source`，不存在把假设写成实测的情况；
10. 检查 `delta_N_600s`、费用节省和能耗节省允许为负；
11. 检查 gross/net 显存释放没有混用，通信 buffer 和 scheduler state 已从 gross 中扣除；
12. 检查两个真实 LoRA 映射出的 30 个逻辑 ID 没有被称为 30 个真实 LoRA；
13. 检查吞吐、延迟、cache、并发、成本和能耗没有被合并成模糊的“总体提升”；
14. 检查请求能力矩阵的每个 `supported` 都有内存、延迟和框架三方面证据；
15. 检查技术点清单每项都有实现位置和结果证据；
16. 检查所有收益假设都有 `supported|refuted|inconclusive` 结论，被否定的假设没有被删除；
17. 打开全部结果图确认标签完整、数值未被裁切；
18. 确认所有结果均已落盘，脚本可重复运行且不会覆盖实验 1–5。

如果测试失败或公式校验失败，先定位原因并修正，再重新运行对应部分；不得带着已知错误提交。GPU OOM 时降低校准并发并保留 OOM 作为容量边界证据，不要反复执行必然 OOM 的配置。Jetson/SSH 不可用、权限不足或缺少本地 LoRA 时，不得尝试绕过权限或联网下载；记录阻塞项并继续完成其余理论与敏感性分析。

---

## 12. 最终回复格式

最终回复不要只说“已完成”。必须给出：

1. 一张 10 行以内的核心结果表；
2. 8–12 条直接结论；
3. 实测项、估算项、阻塞项清单；
4. 新增/修改文件列表；
5. 测试命令及通过情况；
6. `report.md`、`summary.json`、`technical_points.md`、`request_capability_matrix.csv` 和全部结果图的绝对路径。

在所有计算、代码、结果文件、自检和报告完成后再结束任务。
