# Gate 2 A10 Hot-Cold R8 Readiness（2026-06-30）

Status: `blocked`

## Remote Status

| item | value |
|---|---:|
| host | 100.119.106.8 |
| GPU 3 memory used | 18648 MiB |
| GPU 3 utilization | 38% |
| port 8016 HTTP | 000 |

## Blockers

- GPU 3 memory used 18648 MiB exceeds 2048 MiB
- GPU 3 utilization 38% exceeds 5%
- blocking process: DefensiveKV run_key_quant_iso_bit_study.py on CUDA_VISIBLE_DEVICES=3

## Dry-Run Evidence

- dry-run: `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun.json`
- validation: `multiLora/experiments/real_serving_cloud_weakness_suite_20260630_gate2_overlap_a10_hotcold_r8_weak_dryrun_validation.json`
- commands: 3
- validation valid: True

## Next

Use `multiLora/experiments/gate2_a10_hotcold_r8_weak_scenario_runbook_20260630.md` when status becomes `ready`.
