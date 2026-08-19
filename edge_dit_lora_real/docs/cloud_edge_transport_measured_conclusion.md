# Cloud–Edge 传输方案与实测结论

更新时间：2026-08-12。所有表格中的 transport 数字均来自真实 framed Edge worker
协议，且明确标记为 `[Measured]`。计划中的 `0.200 ms/RPC` 与 `2.000 ms/RPC`
敏感性值是 `[Estimated]`，不能替代本页测量。

## 两套方案

| 方案 | Cloud 到 Edge 的实际地址 | 用途 | 当前状态 |
| --- | --- | --- | --- |
| TCP 直连 | Docker -> `100.119.106.3:9262` | 直接访问 Edge worker | 可连接但不可用于大 activation |
| SSH 隧道 | Docker -> `172.17.0.1:19262` -> host SSH -> `10.204.109.116:80` -> Edge `127.0.0.1:9262` | 使用内部 SSH 管理 endpoint 转发 worker | 当前唯一可用的大帧路径 |

`10.204.109.116:80` 是 SSH 登录/管理 endpoint，而不是已验证的 worker TCP port。
因此“使用内网 IP”在 SSH 方案中是通过该 endpoint 建隧道；直连方案实际使用已测的
overlay worker 地址 `100.119.106.3:9262`。

## 实测数据

| 方案 | Payload | 结果 | Payload send | 全交换 elapsed | Goodput |
| --- | ---: | --- | ---: | ---: | ---: |
| TCP 直连 | 1 MiB | 成功 | 5111.900 ms | 9431.733 ms | 1.641 Mbps |
| TCP 直连 | 4 MiB | 成功 | 33294.526 ms | 39726.647 ms | 1.008 Mbps |
| TCP 直连 | 16 MiB | timeout | NOT MEASURED | timeout at 120 s | NOT MEASURED |
| SSH 隧道 | 1 MiB | 成功 | 3.453 ms | 79.882 ms | 2429.600 Mbps |
| SSH 隧道 | 4 MiB | 成功 | 4.964 ms | 152.977 ms | 6759.878 Mbps |
| SSH 隧道 | 30 MiB | 成功 | 2100.091 ms | 2884.153 ms | 119.832 Mbps |

原始结果：

```text
results/raw/network/transport_direct_20260812T075620Z/
results/raw/network/transport_ssh_tunnel_20260812T080233Z/
results/raw/network/transport_ssh_tunnel_30m_20260812T080347Z/
```

## 解释与选择

1. **SSH 不是理论上更快。** 两方案底层都使用 TCP；SSH 还增加加密和端口转发。
   当前差异是环境特定的、实测的路由/overlay 数据面行为。
2. 直接 overlay TCP 已验证可达，因此不能写作“不可用”；但 1–4 MiB 已退化到约
   1 Mbps，16 MiB timeout。它不适合真实 LoRA activation。
3. SSH 隧道能完成 30 MiB framed payload，但端到端仍为 2.884 s；这同样不支持把
   当前路径称为低延迟 full E2E 数据面。
4. 所以当前推荐 SSH tunnel 仅作为**可用的管理面 fallback / 有界 smoke 数据面**。
   要使 direct TCP 成为正式数据面，需要先修复 Netmaker/overlay 路由、MTU 或
   相关限速，再用本页同一脚本复测 1/4/16/30 MiB。

## 可复制命令

Edge worker：

```bash
cd /mnt/ssd/cyn/vllm/edge_dit_lora_real
./scripts/start_edge_dit_lora_worker.sh
```

SSH tunnel（Cloud host；交互式输入密码）：

```bash
cd /home/hucc/cyn/vllm/edge_dit_lora_real
LOCAL_BIND_HOST=0.0.0.0 LOCAL_FORWARD_PORT=19262 \
  ./scripts/start_cloud_edge_full_rpc_tunnel.sh
```

Docker 内测 tunnel：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/measure_edge_transport.py \
    --host 172.17.0.1 --port 19262 --payload-bytes 4194304 \
    --warmup-runs 1 --measured-runs 1 --timeout-s 120 \
    --transport-label ssh_tunnel_recheck
'
```

Docker 内测 direct TCP：

```bash
docker exec vllm-adapter bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm-env &&
  cd /workspace/edge_dit_lora_real &&
  python scripts/measure_edge_transport.py \
    --host 100.119.106.3 --port 9262 --payload-bytes 1048576 \
    --warmup-runs 1 --measured-runs 1 --timeout-s 120 \
    --transport-label direct_tcp_recheck
'
```

## 与延迟模型的关系

- `[Estimated]` 0.200 ms/RPC 与 2.000 ms/RPC：计划规定的 what-if 敏感性情景。
- `[Measured]` 本页 elapsed：当前部署路径的 framed worker 全交换时间，包含 socket、
  payload transport、Edge 响应以及 Python protocol 开销。
- `[Measured]` SSH 有界 remote smoke 曾成功执行一个真实模块；它不是 238-module
  完整 E2E，也不能抵消本实验的 B_max 门槛否决。
