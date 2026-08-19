# Cloud-Edge Bandwidth Probe

The probe ran from the formal `vllm-adapter` container to Jetson
`100.119.106.3`, using the real TCP path and a 2 MiB payload in each
direction. Goodput is calculated at the receiving endpoint.

| Direction | Payload | Receiver time | Goodput |
| --- | ---: | ---: | ---: |
| Cloud -> Edge | 2,097,152 B | 18,425.49 ms | 0.9105 Mbps |
| Edge -> Cloud | 2,097,152 B | 19,209.29 ms | 0.8734 Mbps |

The bidirectional application goodput is therefore approximately **0.89
Mbps**, or **0.11 MB/s**. This is measured TCP goodput between the selected
container and Jetson, not the NIC's negotiated physical link rate. It should be
used as the network input for theoretical communication and cost models.

The repeatable probe is
`scripts/measure_cloud_edge_bandwidth.py`.
