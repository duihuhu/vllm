# Edge-Owned LoRA Serving 研究 Topic 总结

## 1. Topic 定位

这个 topic 可以概括为：

> 面向边缘私有 LoRA adapter 的云边解耦式 LoRA serving。

它的核心不是“让 Jetson 跑完整大模型”，也不是“再做一个普通
Multi-LoRA serving 系统”，而是研究一种新的系统设定：

- 云端负责共享 base model 推理；
- 边缘设备持有私有 LoRA adapters；
- 系统根据隐私、质量、延迟和吞吐约束，动态决定 LoRA residual path
  应该如何执行。

一句话来说，这个 topic 研究的是：当 LoRA adapter 的 ownership 在边缘
侧，而最强的 base model 推理能力在云端时，如何进行个性化或领域适配
LoRA serving。

## 2. 目标场景

典型场景包括：

- 个人助手：长期交互形成用户个性化 LoRA。
- 企业、医院、工厂、实验室：LoRA 包含私有领域知识或敏感数据。
- 机器人、摄像头、车载设备：边缘设备根据本地环境持续适配。
- Federated / on-device fine-tuning：LoRA 在本地训练或更新。
- 多租户边缘网关：一个边缘节点保存多个用户或设备的 LoRA adapters。

这些场景有几个共同特点：

- base model 很大，更适合放在云端执行；
- LoRA adapter 相对较小，适合靠近用户或设备保存；
- adapter 可能编码用户偏好、私有知识、本地环境信息或安全策略，因此不
  应默认永久上传到云端；
- Jetson 这类边缘设备具备较大 GPU memory 和 SSD storage，适合作为私有
  LoRA repository 和 cache；
- 在线 serving 仍然需要满足 TTFT、TPOT、p95 latency、throughput 和 SLO
  要求。

## 3. 系统目标

### 3.1 隐私与所有权

保持 LoRA adapters 由边缘侧拥有，避免默认假设完整 adapter 可以上传到云
端并长期缓存。

### 3.2 延迟与 SLO

在存在云边 RTT、带宽限制、jitter、Jetson load 和 cache miss 的情况下，
仍尽量控制 TTFT、TPOT、p95 latency 和 throughput。

### 3.3 质量

尽量保留 full LoRA 带来的个性化、领域适配或任务精度收益，而不是退化为
no-LoRA generation。

### 3.4 可扩展性

支持大量 adapters、多用户、多请求、频繁 adapter 切换，并利用 Jetson 侧
SSD/CPU/GPU cache hierarchy、prefetch 和 batching 提高 serving 能力。

## 4. 建议 Contributions

### Contribution 1：提出 Edge-Owned LoRA Serving 新设定

现有 Multi-LoRA serving 系统通常假设 adapters 由云端或数据中心内部管
理。这个 topic 引入一种新的设定：base model 在云端 serving，而 LoRA
adapters 由边缘设备拥有。

可以这样表述：

> We identify a new cloud-edge Multi-LoRA serving setting where LoRA adapters
> are owned by edge devices while the base model is served in the cloud.

中文含义：

> 我们提出一种新的云边 Multi-LoRA serving 场景：LoRA adapters 由边缘设
> 备拥有，而 base model 由云端服务。

### Contribution 2：证明 Naive Full Remote LoRA 不可行

如果直接把 InfiniLoRA 式的 LoRA Server 搬到 Jetson，会在 decode critical
path 上产生细粒度的 per-token、per-layer 往返通信。即使每次 activation
tensor 不大，累积 RTT 也会主导 TPOT。

可以这样表述：

> We show that directly offloading all LoRA layers to an edge LoRA server is
> impractical due to fine-grained round trips on the decode critical path.

中文含义：

> 我们证明，将所有 LoRA 层直接远程 offload 到边缘 LoRA server 在云边场
> 景下不可行，因为 decode 阶段的细粒度往返会显著拖慢关键路径。

### Contribution 3：设计 Ownership-Aware / Network-Aware Placement

系统不是把整个 adapter 整体放在云端或边缘，而是在 layer 或 block
granularity 上决定 placement：

- Cloud-cache layer：低隐私、高频、高贡献层；
- Edge-private layer：高隐私、高贡献层；
- Compressed-edge layer：边缘执行，但 activation 或 delta 需要压缩；
- Approximate layer：使用 sketch、prefix、hint 或低秩近似；
- Dropped layer：在 SLO 紧张或贡献较低时跳过。

可以这样表述：

> We design a layer/block-wise LoRA placement policy that jointly considers
> privacy constraints, layer sensitivity, network condition, edge cache state,
> and serving SLOs.

中文含义：

> 我们设计一种 layer/block 粒度的 LoRA placement 策略，同时考虑隐私约
> 束、层敏感度、网络状态、边缘 cache 状态和 serving SLO。

### Contribution 4：提出 Selective Remote LoRA Residual Execution

边缘侧不运行完整 base model，只计算被选中的 LoRA residual：

```text
cloud hidden state -> edge computes LoRA delta -> cloud adds residual
```

这一点基于 LoRA 的低秩残差形式：

```text
delta = xAB
```

也就是说，系统远程执行的不是完整模型计算，而是 selected LoRA residual
path。

### Contribution 5：设计 Sensitivity-Aware Activation / Delta Compression

远程 LoRA 执行需要发送 activation 并返回 delta。由于压缩 activation `x`
会改变 `xAB` 的结果，因此 compression policy 应依赖 layer sensitivity、
network state、rank 和质量损失。

候选压缩格式包括：

- FP16：用于高敏感层；
- INT8：作为默认压缩模式；
- INT4 或 sparse top-k：用于低敏感层；
- Low-rank projection：用于更激进的压缩。

可以这样表述：

> We introduce sensitivity-aware activation exchange to reduce communication
> overhead while preserving personalization quality.

中文含义：

> 我们提出 sensitivity-aware 的 activation exchange 机制，在降低通信开
> 销的同时尽量保持个性化质量。

### Contribution 6：构建 Jetson-Side Multi-LoRA Repository / Cache

Jetson 不应该只被描述成一张远程 LoRA 加速卡。它更重要的角色是
edge-owned adapter repository 和 cache：

- SSD 保存完整 private adapter repository；
- CPU memory 保存 warm adapters 或 compressed buffers；
- GPU memory 保存 hot adapters 或 hot layers；
- runtime 支持 layer-wise prefetch、batching 和 cache replacement。

### Contribution 7：系统化评估 Privacy-Quality-Latency Tradeoff

最终 evaluation 不应该只报告速度，而应该同时比较 privacy、quality、
latency 和 throughput。

建议 baseline 包括：

- no-LoRA；
- all-cloud LoRA；
- full upload per request；
- all-edge remote LoRA；
- naive full remote LoRA；
- selective edge-owned LoRA placement。

## 5. 核心 Challenges

### Challenge 1：Decode Critical Path 上的细粒度 RTT

LoRA residual 需要插入 transformer layer 的执行路径。如果每个 token、每
一层都触发一次远程 Jetson 调用，系统会产生大量同步往返。

即使 hidden size 为 4096 时，单个 FP16 activation 只有约 8 KB，如果 32
层都远程执行，每 token 的 TPOT 仍可能被 RTT 主导。

### Challenge 2：Full Remote LoRA 太慢，但简单 Drop LoRA 会损失质量

不同 LoRA layer 或 block 对个性化和任务质量的贡献可能并不均匀。系统必
须在有限通信预算下识别哪些层最值得保留。

关键问题包括：

- 哪些层最重要？
- top-k layers 能否保留大部分 full-LoRA 质量？
- attention LoRA 和 MLP LoRA 是否同等重要？
- early、middle、late layers 的贡献是否不同？

### Challenge 3：隐私约束难以形式化

topic 需要明确 privacy 或 ownership model：

- LoRA 权重是否敏感？
- activation 是否敏感？
- 返回的 delta 是否可能泄露 adapter 信息？
- 云端是否是 honest-but-curious？
- 云端是否允许临时 cache 某些 layer？
- layer-level privacy label 从哪里来？

如果缺少这个模型，privacy-aware placement 容易显得只是工程启发式，而不
是系统贡献。

### Challenge 4：Activation Compression 会改变 LoRA Delta

远程 LoRA 计算的是：

```text
delta = xAB
```

如果 `x` 被 quantization、sparsification 或 projection，得到的 delta 会
偏离 full-precision LoRA。不同层对这种误差的敏感度可能不同。

### Challenge 5：Jetson 侧 Compute / Memory / I/O 瓶颈复杂

潜在瓶颈包括：

- SSD 到 CPU 的 adapter loading；
- CPU pinned buffer 到 GPU 的传输；
- Jetson GPU 上 LoRA GEMV/GEMM latency；
- multi-adapter batching efficiency；
- GPU hot cache replacement；
- network buffer serialization / deserialization。

### Challenge 6：云边网络状态动态变化

云边网络不等价于 NVLink 或 InfiniBand。RTT、bandwidth、jitter、packet
loss、Jetson load 和 cache state 都可能随时间变化。系统需要 runtime
fallback：

- 减少 remote layers；
- 提高 compression ratio；
- 使用 cloud-cached layers；
- 临时切换到 base-only generation；
- 使用 approximate personalization。

### Challenge 7：Privacy、Quality 和 Latency 互相冲突

这不是单目标优化问题：

- all-cloud placement 快，但暴露 adapters；
- all-edge remote execution 隐私好，但慢；
- no-LoRA 快，但损失 personalization；
- selective placement 试图找到更好的 Pareto tradeoff。

### Challenge 8：与已有工作的边界要讲清楚

需要明确区别于：

- S-LoRA 和 Chameleon：数据中心内 multi-LoRA cache 和 scheduling；
- InfiniLoRA：数据中心内 LoRA/base disaggregation；
- 已有 EdgeLoRA：边缘设备上的 multi-tenant LLM serving；
- cloud-edge split inference：拆的是 base model computation；
- federated / personalized LoRA：关注 training 和 ownership，不关注
  online serving。

novelty 可以表述为：

> edge-owned adapters + cloud base model + selective remote LoRA residual
> serving + privacy/SLO-aware placement.

## 6. 需要收集的实验数据

### 6.1 Communication Microbenchmark

测量不同 hidden size、batch size、token 数和 compression format 下，
activation 与 delta 的传输开销。

变量：

- hidden size：例如 2048、4096、5120；
- dtype：FP16、INT8、INT4；
- sparsity：dense、top-k sparse；
- network：direct、1 ms RTT、5 ms RTT、20 ms RTT；
- payload：activation only、delta only、activation + delta。

指标：

- RTT；
- bandwidth；
- bytes/token；
- send latency；
- receive latency；
- serialization overhead；
- end-to-end communication latency。

### 6.2 Naive Full Remote LoRA Latency

目的：量化 full remote LoRA 在云边 RTT 下有多差。

变量：

- remote layers：1、2、4、8、16、32；
- RTT：direct、1 ms、5 ms、20 ms；
- rank：4、8、16、32；
- compression：FP16、INT8、INT4。

指标：

- TTFT；
- TPOT；
- p95 latency；
- throughput；
- SLO violation rate；
- bytes/token；
- Jetson compute latency；
- send/receive latency。

### 6.3 Layer / Block Sensitivity Ablation

目的：证明 selective placement 有意义。

对比：

- full LoRA；
- no LoRA；
- top-k sensitive layers；
- random-k layers；
- early layers only；
- middle layers only；
- late layers only；
- attention-only LoRA；
- MLP-only LoRA。

指标：

- task accuracy；
- perplexity；
- win rate；
- domain QA score；
- style similarity；
- persona consistency；
- personalization score。

### 6.4 Compression Sensitivity

目的：证明 compression policy 应该 layer-sensitive，而不是 uniform。

对每个 layer 或 block 评估：

- FP16；
- INT8；
- INT4；
- sparse top-k；
- low-rank projection。

指标：

- LoRA delta error；
- final task quality loss；
- network byte reduction；
- TPOT reduction；
- quality/latency tradeoff。

### 6.5 Jetson Cache / Storage Benchmark

目的：证明 Jetson 作为 private multi-LoRA repository/cache 有价值。

变量：

- adapter count：64、128、512、1024；
- hot set size：16、32、64、128；
- rank：8、16、32；
- cache policy：LRU、LFU、hotness-aware；
- loading granularity：full adapter vs layer-wise loading。

指标：

- SSD to CPU latency；
- CPU to GPU latency；
- cache hit rate；
- adapter switch overhead；
- multi-LoRA throughput；
- batching efficiency。

### 6.6 End-to-End Tradeoff Evaluation

Baselines：

- no-LoRA；
- all-cloud LoRA；
- full upload per request；
- all-edge remote LoRA；
- naive full remote LoRA；
- selective edge-owned LoRA placement。

指标：

- TTFT；
- TPOT；
- p95/p99 latency；
- throughput；
- SLO attainment；
- quality；
- privacy exposure；
- cache hit rate；
- fallback frequency。

privacy exposure 可以先用简单 proxy metrics：

- 上传的 layer 数量；
- 上传的 adapter weight 字节数；
- cloud cache residency duration；
- 使用 cloud-cached private LoRA 的 request 比例。

## 7. Motivation Experiments

### Motivation 1：Full Remote LoRA 不可行

目标：

证明把所有 LoRA layers 都放在 Jetson 远程执行不可行，因为细粒度通信主导
decode latency。

方法：

1. 在云端 base model 中插入 hook，提取 selected layers 的 hidden states；
2. 将 hidden states 发送到 Jetson LoRA server 或 localhost simulator；
3. 计算 LoRA delta 并返回云端；
4. sweep remote layers 数量和模拟 RTT。

变量：

- remote layers：1、2、4、8、16、32；
- RTT：direct、1 ms、5 ms、20 ms；
- dtype：FP16、INT8、INT4；
- rank：4、8、16、32。

预期结果：

随着 remote layer 数量和 RTT 增加，TPOT 与 p95 latency 快速上升。这证明
full remote LoRA 不适合作为最终设计。

预期图：

- x 轴：remote layers 数量；
- y 轴：TPOT 或 p95 latency；
- 不同曲线：不同 RTT。

### Motivation 2：少数 LoRA Layers 可以保留大部分质量

目标：

证明 selective LoRA execution 是可能的，因为不同层贡献不均匀。

方法：

1. 训练或加载 task-specific / persona-specific LoRA adapters；
2. 评估 full LoRA 和 no-LoRA；
3. 评估只保留 selected layers 或 blocks 的变体；
4. 比较 top-k sensitive layers 和 random-k layers。

预期结果：

top-k layers 明显优于 random-k layers，并且少数重要 layers 可以保留大部
分 full-LoRA 收益。

预期图：

- x 轴：保留 LoRA layers 数量；
- y 轴：quality retention；
- 曲线：top-k、random-k、early-only、middle-only、late-only。

### Motivation 3：不同 Layers 对 Compression 的敏感度不同

目标：

证明 uniform compression policy 不是最优选择。

方法：

1. 对每个 layer 使用 INT8、INT4、sparse top-k 或 low-rank projection 压
   缩 activation / delta；
2. 测量 LoRA delta error 和最终任务质量；
3. 比较不同 layer 的 sensitivity。

预期结果：

有些 layers 可以激进压缩且质量损失很小，而有些 layers 必须保持较高精
度。

预期图：

- x 轴：layer id；
- y 轴：quality loss 或 delta error；
- 柱状：FP16、INT8、INT4、sparse。

### Motivation 4：Jetson 适合作为 Private LoRA Repository / Cache

目标：

证明 Jetson 的价值不只是远程计算，还包括 private adapter storage 和
multi-LoRA cache management。

方法：

1. 在 Jetson SSD 上保存大量 LoRA adapters；
2. 实现简单 SSD/CPU/GPU cache hierarchy；
3. replay Zipf-like adapter access trace；
4. 比较不同 cache policy 和 loading granularity。

预期结果：

hot adapter / layer caching 可以显著降低 adapter switch overhead，并支撑
大量 private adapters。

预期图：

- cache hit rate vs adapter count；
- adapter switch latency vs hot set size；
- SSD/CPU/GPU loading breakdown。

### Motivation 5：Selective Placement 提供更好的 Pareto Tradeoff

目标：

证明 proposed design 优于 all-cloud 和 all-edge 两个极端。

方法：

比较以下模式：

- no-LoRA；
- all-cloud LoRA；
- all-edge remote LoRA；
- full upload per request；
- selective placement。

指标：

- latency；
- quality；
- privacy exposure；
- SLO attainment。

预期结果：

all-cloud 快但暴露 adapters；all-edge 隐私好但慢；no-LoRA 快但损失
personalization；selective placement 可以取得更好的综合 tradeoff。

预期图：

- Pareto plot：privacy exposure vs latency vs quality；
- bar chart：不同 RTT 下的 SLO attainment。

## 8. 最小原型路线

### Stage 1：Local Simulator 和 Negative Result

- 使用 HuggingFace/PyTorch 或 vLLM prototype；
- 将 cloud 和 LoRA server 作为两个本地进程运行；
- 用 sleep 或 network emulation 模拟 RTT；
- 产出 Motivation 1 和 communication microbenchmark。

### Stage 2：Jetson Remote LoRA Sidecar

- 将 LoRA server 迁移到 Jetson；
- 使用 TCP/ZeroMQ 传输 binary activation 和 delta payload；
- 实现 FP16 和 INT8 activation exchange；
- 测量 Jetson compute 和 transfer breakdown。

### Stage 3：Selective Layer / Block Placement

- 进行 layer/block ablation；
- 选择 top-k layers 或 blocks 进行 remote execution；
- 加入基于 sensitivity、RTT 和 cache state 的简单 placement policy。

### Stage 4：Cache 和 Fallback

- 加入 Jetson SSD/CPU/GPU cache hierarchy；
- 加入 layer-wise prefetch；
- 当 RTT、Jetson load 或 cache miss 导致 SLO 风险时进行 fallback。

### Stage 5：End-to-End Evaluation

- 与 no-LoRA、all-cloud、all-edge、naive full remote baselines 对比；
- 报告 latency、throughput、quality、privacy exposure 和 SLO attainment。

## 9. 最终 Storyline

现有 Multi-LoRA serving 通常假设 adapters 由云端管理。InfiniLoRA 证明了
LoRA execution 可以在数据中心内从 base-model inference 中解耦。然而，未
来的个性化 LoRA adapters 可能由用户或边缘设备拥有，而 base model 仍然
保留在云端。

直接将所有 LoRA execution 移到边缘并不可行，因为 decode 阶段的细粒度
activation 往返会主导 TPOT。关键观察是：不同 LoRA layers 在质量贡献、
隐私敏感度和通信代价上并不相同。因此，一个 edge-owned LoRA serving 系
统应该使用 selective layer/block placement、sensitivity-aware
compression 和 Jetson-side multi-LoRA caching，在 privacy、quality、
latency 和 throughput 之间进行动态权衡。

