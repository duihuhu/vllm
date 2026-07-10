# Network Topology Sensitivity（2026-07-02）

## Scope

这份实验不是新的 WAN 在线测量，而是在 `r48/r64, max_tokens=32` 真实 serving 结果上，额外加入不同入口网络 RTT，回答：用户到 Jetson 和用户到 cloud 延迟不同时，端到端 TTFT/e2e 如何变化。

两种 ours 入口模型：

- `ours cloud-fronted`：用户仍然直接请求 cloud API；网络入口 RTT 与 all-cloud 相同。
- `ours edge-fronted`：用户先请求本地/边缘 Jetson gateway，再由 Jetson 请求 cloud base；入口 RTT 近似为 `user->Jetson RTT + Jetson->cloud RTT`。

边界：当前 projection 不重新缩放 provider residual RPC RTT；它最适合解释 bounded/warmed cache path，因为前台 provider RPC 已基本被 cache/reuse/bounded guard 移出 critical path。

## Profiles

| profile | user-cloud RTT | user-edge RTT | edge-cloud RTT | note |
|---|---:|---:|---:|---|
| same_region_good | 10.00 ms | 2.00 ms | 10.00 ms | User, edge gateway, and cloud are all close. |
| current_overlay_like | 60.00 ms | 2.00 ms | 57.44 ms | Close to the measured 5090->Jetson overlay RTT. |
| mobile_user_edge_gateway | 80.00 ms | 5.00 ms | 30.00 ms | User is closer to edge; edge has better cloud backhaul. |
| cloud_near_user_edge_far | 10.00 ms | 5.00 ms | 80.00 ms | Cloud is close to user, but edge-cloud link is poor. |
| remote_cloud_local_edge | 120.00 ms | 2.00 ms | 30.00 ms | Remote cloud from user, local edge gateway with good backhaul. |

## Projected Results

| rate | profile | mode | p95 TTFT | p95 e2e | throughput | SLO | SLO-goodput |
|---:|---|---|---:|---:|---:|---:|---:|
| 48 | current_overlay_like | all-cloud hot direct | 103.07 ms | 331.53 ms | 41.98 req/s | 1.00 | 41.98 req/s |
| 48 | current_overlay_like | cache-limited cloud direct | 415.71 ms | 544.73 ms | 39.65 req/s | 0.57 | 22.71 req/s |
| 48 | current_overlay_like | ours cloud-fronted | 110.16 ms | 347.46 ms | 42.34 req/s | 1.00 | 42.34 req/s |
| 48 | current_overlay_like | ours edge-fronted | 109.60 ms | 346.90 ms | 42.35 req/s | 1.00 | 42.35 req/s |
| 48 | mobile_user_edge_gateway | all-cloud hot direct | 123.07 ms | 351.53 ms | 41.61 req/s | 1.00 | 41.61 req/s |
| 48 | mobile_user_edge_gateway | cache-limited cloud direct | 435.71 ms | 564.73 ms | 39.32 req/s | 0.43 | 16.79 req/s |
| 48 | mobile_user_edge_gateway | ours cloud-fronted | 130.16 ms | 367.46 ms | 41.97 req/s | 1.00 | 41.97 req/s |
| 48 | mobile_user_edge_gateway | ours edge-fronted | 85.16 ms | 322.46 ms | 42.82 req/s | 1.00 | 42.82 req/s |
| 48 | cloud_near_user_edge_far | all-cloud hot direct | 53.07 ms | 281.53 ms | 42.91 req/s | 1.00 | 42.91 req/s |
| 48 | cloud_near_user_edge_far | cache-limited cloud direct | 365.71 ms | 494.73 ms | 40.48 req/s | 0.61 | 24.88 req/s |
| 48 | cloud_near_user_edge_far | ours cloud-fronted | 60.16 ms | 297.46 ms | 43.30 req/s | 1.00 | 43.30 req/s |
| 48 | cloud_near_user_edge_far | ours edge-fronted | 135.16 ms | 372.46 ms | 41.88 req/s | 1.00 | 41.88 req/s |
| 48 | remote_cloud_local_edge | all-cloud hot direct | 163.07 ms | 391.53 ms | 40.90 req/s | 1.00 | 40.90 req/s |
| 48 | remote_cloud_local_edge | cache-limited cloud direct | 475.71 ms | 604.73 ms | 38.69 req/s | 0.42 | 16.12 req/s |
| 48 | remote_cloud_local_edge | ours cloud-fronted | 170.16 ms | 407.46 ms | 41.25 req/s | 1.00 | 41.25 req/s |
| 48 | remote_cloud_local_edge | ours edge-fronted | 82.16 ms | 319.46 ms | 42.87 req/s | 1.00 | 42.87 req/s |
| 64 | current_overlay_like | all-cloud hot direct | 108.36 ms | 328.85 ms | 55.76 req/s | 1.00 | 55.76 req/s |
| 64 | current_overlay_like | cache-limited cloud direct | 413.86 ms | 535.40 ms | 49.86 req/s | 0.55 | 27.27 req/s |
| 64 | current_overlay_like | ours cloud-fronted | 120.29 ms | 439.38 ms | 56.78 req/s | 1.00 | 56.78 req/s |
| 64 | current_overlay_like | ours edge-fronted | 119.73 ms | 438.82 ms | 56.79 req/s | 1.00 | 56.79 req/s |
| 64 | mobile_user_edge_gateway | all-cloud hot direct | 128.36 ms | 348.85 ms | 55.27 req/s | 1.00 | 55.27 req/s |
| 64 | mobile_user_edge_gateway | cache-limited cloud direct | 433.86 ms | 555.40 ms | 49.48 req/s | 0.46 | 22.81 req/s |
| 64 | mobile_user_edge_gateway | ours cloud-fronted | 140.29 ms | 459.38 ms | 56.28 req/s | 1.00 | 56.28 req/s |
| 64 | mobile_user_edge_gateway | ours edge-fronted | 95.29 ms | 414.38 ms | 57.41 req/s | 1.00 | 57.41 req/s |
| 64 | cloud_near_user_edge_far | all-cloud hot direct | 58.36 ms | 278.85 ms | 57.00 req/s | 1.00 | 57.00 req/s |
| 64 | cloud_near_user_edge_far | cache-limited cloud direct | 363.86 ms | 485.40 ms | 50.85 req/s | 0.64 | 32.58 req/s |
| 64 | cloud_near_user_edge_far | ours cloud-fronted | 70.29 ms | 389.38 ms | 58.06 req/s | 1.00 | 58.06 req/s |
| 64 | cloud_near_user_edge_far | ours edge-fronted | 145.29 ms | 464.38 ms | 56.15 req/s | 1.00 | 56.15 req/s |
| 64 | remote_cloud_local_edge | all-cloud hot direct | 168.36 ms | 388.85 ms | 54.34 req/s | 1.00 | 54.34 req/s |
| 64 | remote_cloud_local_edge | cache-limited cloud direct | 473.86 ms | 595.40 ms | 48.73 req/s | 0.46 | 22.46 req/s |
| 64 | remote_cloud_local_edge | ours cloud-fronted | 180.29 ms | 499.38 ms | 55.30 req/s | 1.00 | 55.30 req/s |
| 64 | remote_cloud_local_edge | ours edge-fronted | 92.29 ms | 411.38 ms | 57.49 req/s | 1.00 | 57.49 req/s |

## Grid Summary

Grid 扫描 `user-cloud RTT=[10,30,60,100] ms`、`user-edge RTT=[1,5,20] ms`、`edge-cloud RTT=[10,30,60,100] ms`，共 48 个拓扑点。

| rate | edge-front TTFT wins vs hot | edge-front e2e wins vs hot | edge-front TTFT wins vs cache | edge-front e2e wins vs cache | edge-front SLO-goodput wins vs cache | cloud-front TTFT wins vs hot |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 17/48 | 15/48 | 48/48 | 48/48 | 48/48 | 0/48 |
| 64 | 16/48 | 0/48 | 48/48 | 47/48 | 48/48 | 0/48 |

## Reading

- `ours cloud-fronted` 与 all-cloud 使用同一个 user-cloud RTT，所以网络拓扑不会让它额外获得入口延迟优势；它的优势仍主要来自 edge-owned adapter、cloud memory 和 cache-limited baseline。
- `ours edge-fronted` 只有在 `user->Jetson + Jetson->cloud` 小于直接 `user->cloud`，或者 cloud cache-limited tail 很大时，才会在端到端 TTFT/e2e 上进一步放大优势。
- 如果 cloud 很靠近用户而 Jetson-cloud 链路很差，edge-fronted 反而会增加入口延迟；这种拓扑下不应 claim latency 优势，只能保留 privacy/deployment/cost claim。
- r64/t32 grid 中，edge-fronted 对 hot-cache 的 p95 TTFT 只在部分拓扑获胜，但对 cache-limited cloud 的 TTFT/e2e/SLO-goodput 几乎全面获胜。这说明最终论文表述应把 hot-cache 作为上界，把 cache-limited/multi-adapter working-set 作为主要胜出场景。

## Boundary

Projection over measured localhost OpenAI serving runs. It adds front-door RTT for user/cloud or user/edge/cloud topology. It does not re-measure WAN links and does not rescale provider residual RPC cost; this is most appropriate for warmed/bounded cache paths where provider RPC is mostly off the foreground critical path.
