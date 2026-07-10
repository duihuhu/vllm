#!/usr/bin/env python3
"""Run persistent-worker replay for every module in a real LoRA manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any


def ssh_base(identity: str | None, host: str) -> list[str]:
    cmd = ["ssh"]
    if identity:
        cmd.extend(["-i", identity])
    cmd.append(host)
    return cmd


def read_remote_json(identity: str | None, host: str, path: str) -> dict[str, Any]:
    result = subprocess.run(
        ssh_base(identity, host) + [f"cat {path}"],
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def run_module(args: argparse.Namespace, entry: dict[str, Any]) -> dict[str, Any]:
    module = str(entry["module"])
    layer = int(entry["layer"])
    rank = int(entry["rank"])
    in_features = int(entry["in_features"])
    out_features = int(entry["out_features"])
    scaling = float(entry["scaling"])
    a_path = f"{args.edge_weight_dir}/{entry['a']['file']}"
    b_path = f"{args.edge_weight_dir}/{entry['b']['file']}"
    output = f"{args.cloud_output_dir}/layer{layer:02d}_{module}_{args.dtype}_b{args.batch}_{args.limit}_{args.tag}.json"

    server = (
        f"cd {args.edge_repo} && "
        f"./multiLora/experiments/remote_lora_block_persistent_cuda_server "
        f"--host 0.0.0.0 --port {args.port} "
        f"--weight-a {a_path} --weight-b {b_path} "
        f"--weight-in {in_features} --weight-out {out_features} "
        f"--weight-rank {rank} --weight-scaling {scaling}"
    )
    server_proc = subprocess.Popen(
        ssh_base(args.identity, args.edge_host) + [server],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(args.server_startup_s)
    client = (
        f"cd {args.cloud_repo} && "
        f".venv/bin/python multiLora/experiments/remote_lora_trace_replay_client.py "
        f"--host {args.edge_ip} --port {args.port} "
        f"--trace {args.trace} --policy {args.policy} --limit {args.limit} "
        f"--hidden-size {in_features} --out-size {out_features} "
        f"--rank {rank} --batch {args.batch} --block-size {args.block_size} "
        f"--balanced-wire-dtype {args.dtype} --output {output}"
    )
    client_result = subprocess.run(
        ssh_base(args.identity, args.cloud_host) + [client],
        text=True,
        capture_output=True,
    )
    try:
      server_stdout, server_stderr = server_proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
      server_proc.kill()
      server_stdout, server_stderr = server_proc.communicate(timeout=30)

    row: dict[str, Any] = {
        "layer": layer,
        "module": module,
        "in_features": in_features,
        "out_features": out_features,
        "rank": rank,
        "scaling": scaling,
        "output": output,
        "server_returncode": server_proc.returncode,
        "client_returncode": client_result.returncode,
        "server_stdout": server_stdout.strip().splitlines(),
        "server_stderr": server_stderr.strip().splitlines(),
        "client_stdout": client_result.stdout.strip().splitlines(),
        "client_stderr": client_result.stderr.strip().splitlines(),
    }
    if client_result.returncode == 0 and client_result.stdout.strip():
        row["summary"] = json.loads(client_result.stdout.strip().splitlines()[-1])
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity")
    parser.add_argument("--edge-host", default="root@100.119.106.3")
    parser.add_argument("--edge-ip", default="100.119.106.3")
    parser.add_argument("--edge-repo", default="/mnt/ssd/vllm")
    parser.add_argument("--cloud-host", default="root@100.119.106.8")
    parser.add_argument("--cloud-repo", default="/home/hucc/vllm")
    parser.add_argument("--edge-weight-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--policy", default="edge_hot_prefetch_int8_cuda")
    parser.add_argument("--dtype", default="int8",
                        choices=["fp16", "int8", "int4"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--port", type=int, default=9053)
    parser.add_argument("--server-startup-s", type=float, default=1.0)
    parser.add_argument("--modules", nargs="*")
    parser.add_argument("--cloud-output-dir", required=True)
    parser.add_argument("--tag", default="20260628")
    parser.add_argument("--summary-output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = read_remote_json(args.identity, args.edge_host, args.manifest)
    modules = set(args.modules or [])
    entries = [
        entry for entry in manifest["entries"]
        if not modules or str(entry["module"]) in modules
    ]
    rows = []
    for entry in entries:
        row = run_module(args, entry)
        rows.append(row)
        print(json.dumps({
            "module": row["module"],
            "client_returncode": row["client_returncode"],
            "server_returncode": row["server_returncode"],
            "summary": row.get("summary", {}),
        }, ensure_ascii=False, sort_keys=True), flush=True)
        if row["client_returncode"] != 0 or row["server_returncode"] != 0:
            break

    summary = {
        "benchmark": "real_lora_module_protocol_suite",
        "manifest": args.manifest,
        "edge_weight_dir": args.edge_weight_dir,
        "trace": args.trace,
        "policy": args.policy,
        "dtype": args.dtype,
        "batch": args.batch,
        "block_size": args.block_size,
        "limit": args.limit,
        "rows": rows,
    }
    Path(args.summary_output).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
