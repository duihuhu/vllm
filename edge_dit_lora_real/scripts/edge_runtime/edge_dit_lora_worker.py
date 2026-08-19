#!/usr/bin/env python3
# edge_dit_lora_real/scripts/edge_dit_lora_worker.py
"""Persistent edge worker for DiT LoRA residual GEMMs.

Jetson 推荐扁平部署（四个 py 同目录）::

    /mnt/ssd/cyn/edge_dit_lora/
      edge_dit_lora_worker.py
      dit_lora_common.py
      edge_dit_lora_wire.py
      edge_dit_lora_provider.py
      adapters/catalog/synth_r4_id000/

或用 --lora-lib-dir 指向含 wire/provider 的目录。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent


def _candidate_lib_dirs() -> list[Path]:
    """Search order for edge_dit_lora_{wire,provider}.py."""
    env = os.environ.get("EDGE_DIT_LORA_LIB_DIR", "").strip()
    out: list[Path] = []
    if env:
        out.append(Path(env).expanduser().resolve())
    # Flat deploy: same dir as this worker
    out.append(_HERE)
    # Repo layout: <repo>/edge_dit_lora_real/scripts/this.py
    # -> <repo>/vllm-omni/vllm_omni/diffusion/lora
    if len(Path(__file__).resolve().parents) >= 3:
        repo = Path(__file__).resolve().parents[2]
        out.append(repo / "vllm-omni" / "vllm_omni" / "diffusion" / "lora")
    # Jetson layout seen in the wild: /mnt/ssd/cyn/edge_dit_lora_real/scripts
    # with libs at /mnt/ssd/cyn/vllm-omni/...  OR /mnt/ssd/cyn/edge_dit_lora/lib
    cyn = Path("/mnt/ssd/cyn")
    out.append(cyn / "vllm-omni" / "vllm_omni" / "diffusion" / "lora")
    out.append(cyn / "edge_dit_lora" / "lib")
    out.append(cyn / "edge_dit_lora")
    # Dedup preserve order
    seen = set()
    uniq: list[Path] = []
    for p in out:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def _find_mod_path(name: str, extra: Path | None = None) -> Path:
    dirs = []
    if extra is not None:
        dirs.append(extra)
    dirs.extend(_candidate_lib_dirs())
    tried = []
    for d in dirs:
        path = d / f"{name}.py"
        tried.append(str(path))
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Cannot find {name}.py. Tried:\n  - {tried}\n"
        "Fix: scp wire/provider next to the worker, or pass --lora-lib-dir, "
        "or export EDGE_DIT_LORA_LIB_DIR.".format(
            name=name, tried="\n  - ".join(tried)
        )
    )


def _load_mod(name: str, lib_dir: Path | None = None):
    if name in sys.modules:
        return sys.modules[name]
    path = _find_mod_path(name, lib_dir)
    # Ensure wire is loaded before provider (provider imports wire helpers).
    if name != "edge_dit_lora_wire":
        _load_mod("edge_dit_lora_wire", lib_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_dit_lora_common():
    # Prefer sibling dit_lora_common.py (Jetson flat / scripts dir)
    for d in (_HERE, Path.cwd()):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from dit_lora_common import (  # type: ignore
        load_peft_ab_weights,
        local_lora_module_delta,
        lora_module_dimensions,
    )

    return load_peft_ab_weights, local_lora_module_delta, lora_module_dimensions


def _serve(
    host: str,
    port: int,
    catalog: dict,
    device: str,
    wire,
    local_lora_module_delta,
    lora_module_dimensions,
    default_adapter_id: str,
) -> None:
    """Serve residuals.

    ``catalog`` maps adapter_id to normal or fused LoRA module branches.
    """
    print(
        json.dumps(
            {
                "event": "ready",
                "host": host,
                "port": port,
                "adapter_ids": sorted(catalog.keys()),
                "default_adapter_id": default_adapter_id,
                "modules_sample": sorted(
                    next(iter(catalog.values())).keys()
                )
                if catalog
                else [],
                "device": device,
            }
        ),
        flush=True,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    while True:
        conn, _addr = srv.accept()
        conn.settimeout(30.0)
        try:
            header = json.loads(wire.recv_frame(conn).decode("utf-8"))
            # Always drain the activation frame before validating so a header
            # rejection does not race the client's second sendall (BrokenPipe).
            act_payload = wire.recv_frame(conn)
            op = str(header.get("op") or "lora_residual")
            if op == "transport_ping":
                wire.send_frame(
                    conn,
                    json.dumps(
                        {
                            "ok": True,
                            "event": "transport_ok",
                            "request_bytes": len(act_payload),
                            "adapter_id": str(
                                header.get("adapter_id") or default_adapter_id
                            ),
                            "module": str(header.get("module_name", "")),
                        }
                    ).encode("utf-8"),
                )
                print(
                    json.dumps(
                        {
                            "event": "transport_ok",
                            "request_bytes": len(act_payload),
                        }
                    ),
                    flush=True,
                )
                continue
            if op != "lora_residual":
                raise ValueError("unsupported op {0}".format(header.get("op")))
            adapter_id = str(header.get("adapter_id") or default_adapter_id)
            if adapter_id not in catalog:
                # allow numeric id -> synth_r4_idXXX
                if adapter_id.isdigit():
                    alt = "synth_r4_id{0:03d}".format(int(adapter_id))
                    if alt in catalog:
                        adapter_id = alt
                if adapter_id not in catalog:
                    raise KeyError(
                        "unknown adapter_id {0}; known={1}".format(
                            adapter_id, sorted(catalog.keys())[:8]
                        )
                    )
            warmed = catalog[adapter_id]
            module = str(header["module_name"])
            if module not in warmed:
                raise KeyError("unknown module {0}".format(module))
            rows = int(header["rows"])
            in_features = int(header["in_features"])
            out_features = int(header["out_features"])
            precision = str(header["precision"])
            x = wire.decode_activation(
                act_payload, (rows, in_features), precision
            ).to(device=device)
            module_weights = warmed[module]
            module_in_features, module_out_features = lora_module_dimensions(
                module_weights
            )
            if module_in_features != in_features:
                raise ValueError(
                    "in_features mismatch for {0}: A.in={1} vs {2}".format(
                        module, module_in_features, in_features
                    )
                )
            if module_out_features != out_features:
                raise ValueError(
                    "out_features mismatch for {0}: {1} vs {2}".format(
                        module, module_out_features, out_features
                    )
                )
            t0 = time.perf_counter()
            delta = local_lora_module_delta(x, module_weights)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            gemm_ms = (time.perf_counter() - t0) * 1000.0
            wire.send_frame(
                conn, wire.encode_delta(delta.detach().cpu(), precision)
            )
            print(
                json.dumps(
                    {
                        "event": "ok",
                        "adapter_id": adapter_id,
                        "module": module,
                        "gemm_ms": gemm_ms,
                        "rows": rows,
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            try:
                wire.send_frame(
                    conn,
                    json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"),
                )
            except Exception:
                pass
            print(json.dumps({"event": "error", "error": str(exc)}), flush=True)
        finally:
            try:
                conn.close()
            except OSError:
                pass


def _load_catalog(
    adapter_dir: str,
    adapters_root: str,
    device: str,
    load_peft_ab_weights,
) -> tuple:
    """Return (catalog, default_adapter_id)."""
    catalog = {}
    if adapters_root:
        root = Path(adapters_root)
        if not root.is_dir():
            raise FileNotFoundError("adapters-root not found: {0}".format(root))
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if not (child / "adapter_model.safetensors").is_file():
                continue
            raw = load_peft_ab_weights(child)
            warmed = {
                name: tuple(
                    (a.to(device=device), b.to(device=device))
                    for a, b in module_weights
                )
                for name, module_weights in raw.items()
            }
            catalog[child.name] = warmed
        if not catalog:
            raise RuntimeError("no adapters under {0}".format(root))
        default_id = sorted(catalog.keys())[0]
        return catalog, default_id

    if not adapter_dir:
        raise ValueError("provide --adapter-dir or --adapters-root")
    raw = load_peft_ab_weights(Path(adapter_dir))
    warmed = {
        name: tuple(
            (a.to(device=device), b.to(device=device))
            for a, b in module_weights
        )
        for name, module_weights in raw.items()
    }
    default_id = Path(adapter_dir).name
    catalog[default_id] = warmed
    # also register empty / "synth" aliases for single-adapter smoke
    catalog[""] = warmed
    catalog["synth"] = warmed
    return catalog, default_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9260)
    parser.add_argument(
        "--adapter-dir",
        default="",
        help="Single PEFT adapter directory (legacy)",
    )
    parser.add_argument(
        "--adapters-root",
        default="",
        help="Catalog root; each subdirectory is one adapter_id",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--lora-lib-dir",
        default="",
        help="Directory containing edge_dit_lora_wire.py and "
        "edge_dit_lora_provider.py",
    )
    args = parser.parse_args()

    lib_dir = Path(args.lora_lib_dir).expanduser() if args.lora_lib_dir else None
    if lib_dir is not None:
        lib_dir = lib_dir.resolve()

    wire = _load_mod("edge_dit_lora_wire", lib_dir)
    _load_mod("edge_dit_lora_provider", lib_dir)
    (
        load_peft_ab_weights,
        local_lora_module_delta,
        lora_module_dimensions,
    ) = _load_dit_lora_common()

    device = str(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    catalog, default_id = _load_catalog(
        str(args.adapter_dir),
        str(args.adapters_root),
        device,
        load_peft_ab_weights,
    )
    print(
        json.dumps(
            {
                "event": "boot",
                "wire": str(
                    getattr(
                        wire,
                        "__file__",
                        _find_mod_path("edge_dit_lora_wire", lib_dir),
                    )
                ),
                "adapters_root": str(args.adapters_root),
                "adapter_dir": str(args.adapter_dir),
                "num_adapters": len(
                    [k for k in catalog.keys() if k not in ("", "synth")]
                ),
                "default_adapter_id": default_id,
                "device": device,
            }
        ),
        flush=True,
    )
    _serve(
        str(args.host),
        int(args.port),
        catalog,
        device,
        wire,
        local_lora_module_delta,
        lora_module_dimensions,
        default_id,
    )


if __name__ == "__main__":
    main()
