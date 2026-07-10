#!/usr/bin/env python3
"""Verify metadata-driven edge-LoRA provider resolution."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_provider_module():
    module_path = ROOT / "vllm/lora/edge_lora_provider.py"
    spec = importlib.util.spec_from_file_location("edge_lora_provider", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DummyProvider:
    def __init__(
        self,
        host: str,
        port: int,
        rank: int,
        block_size: int = 1,
        dtype: str = "fp16",
        codec_backend: str = "python",
        timeout_s: float = 60.0,
    ) -> None:
        self.host = host
        self.port = port
        self.rank = rank
        self.block_size = block_size
        self.dtype = dtype
        self.codec_backend = codec_backend
        self.timeout_s = timeout_s
        self.closed = False

    @property
    def config_key(
        self,
    ) -> tuple[str, int, int, int, str, str, float, int, bool, int, bool, int, int]:
        return (
            self.host,
            self.port,
            self.rank,
            self.block_size,
            self.dtype,
            self.codec_backend,
            self.timeout_s,
            int(os.environ.get("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "1")),
            os.environ.get("VLLM_EDGE_LORA_ASYNC_REFRESH", "").strip().lower()
            in {"1", "true", "yes", "on"},
            int(os.environ.get("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "0")),
            os.environ.get(
                "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM", ""
            ).strip().lower() in {"1", "true", "yes", "on"},
            int(os.environ.get("VLLM_EDGE_LORA_PREWARM_PORT", "0")),
            int(os.environ.get("VLLM_EDGE_LORA_ASYNC_REFRESH_MIN_GAP_CALLS", "0")),
        )

    def close(self) -> None:
        self.closed = True


class DummyLayer:
    class BaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    base_layer = BaseLayer()


def main() -> None:
    for key in (
            "VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N",
            "VLLM_EDGE_LORA_ASYNC_REFRESH",
            "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE",
            "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM",
            "VLLM_EDGE_LORA_PREWARM_PORT",
            "VLLM_EDGE_LORA_ASYNC_REFRESH_MIN_GAP_CALLS",
    ):
        os.environ.pop(key, None)
    module = load_provider_module()
    original_cls = module.EdgeLoRAResidualProvider
    module.EdgeLoRAResidualProvider = DummyProvider
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    try:
        none_meta = {"req_a": {"chosen_precision": "int8"}}
        no_provider = module.resolve_edge_lora_residual_provider(none_meta, None)
        checks["no_explicit_provider_is_noop"] = no_provider is None

        nested_meta = {
            "req_a": {
                "edge_lora_provider": {
                    "type": "jetson_cuda",
                    "host": "100.119.106.3",
                    "port": 9062,
                    "rank": 64,
                    "block_size": 1,
                    "dtype": "fp16",
                    "timeout_s": 12.5,
                }
            }
        }
        provider = module.resolve_edge_lora_residual_provider(nested_meta, None)
        checks["nested_provider_created"] = isinstance(provider, DummyProvider)
        details["nested_key"] = list(provider.config_key)

        reused = module.resolve_edge_lora_residual_provider(nested_meta, provider)
        checks["same_provider_reused"] = reused is provider and not provider.closed

        flat_meta = {
            "req_a": {
                "edge_worker_host": "100.119.106.3",
                "edge_worker_port": 9063,
                "rank": 64,
                "block_size": 1,
            }
        }
        switched = module.resolve_edge_lora_residual_provider(flat_meta, provider)
        checks["old_provider_closed_on_switch"] = provider.closed
        checks["flat_provider_created"] = (
            isinstance(switched, DummyProvider)
            and switched.port == 9063
            and switched.rank == 64
        )

        mixed_meta = {
            "req_a": {
                "edge_worker_host": "100.119.106.3",
                "edge_worker_port": 9063,
                "rank": 64,
            },
            "req_b": {
                "edge_worker_host": "100.119.106.4",
                "edge_worker_port": 9063,
                "rank": 64,
            },
        }
        try:
            module.resolve_edge_lora_residual_provider(mixed_meta, switched)
        except ValueError as exc:
            details["mixed_error"] = str(exc)
            checks["mixed_endpoints_rejected"] = (
                "multiple provider configurations" in str(exc)
            )
        else:
            checks["mixed_endpoints_rejected"] = False
    finally:
        module.EdgeLoRAResidualProvider = original_cls

    identity_provider = original_cls("127.0.0.1", 9, 24)
    try:
        details["adapter_a_exact_key"] = list(
            identity_provider._exact_cache_key(  # noqa: SLF001
                torch.empty((4, 8)),
                "adapter_a",
            )
        )
        details["adapter_b_exact_key"] = list(
            identity_provider._exact_cache_key(  # noqa: SLF001
                torch.empty((4, 8)),
                "adapter_b",
            )
        )
        checks["adapter_identity_in_cache_key"] = (
            details["adapter_a_exact_key"] != details["adapter_b_exact_key"]
            and details["adapter_a_exact_key"][0] == "adapter_a"
            and details["adapter_b_exact_key"][0] == "adapter_b"
        )

        mixed_adapter_meta = {
            "req_a": {
                "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                "edge_lora_adapter_identity": "adapter_a",
            },
            "req_b": {
                "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                "edge_lora_adapter_identity": "adapter_b",
            },
        }
        try:
            identity_provider._adapter_identity(  # noqa: SLF001
                DummyLayer(),
                mixed_adapter_meta,
            )
        except ValueError as exc:
            details["mixed_adapter_error"] = str(exc)
            checks["mixed_adapter_identities_rejected"] = (
                "multiple adapter identities" in str(exc)
            )
        else:
            checks["mixed_adapter_identities_rejected"] = False

        single_adapter_meta = {
            "req_a": {
                "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                "edge_lora_adapter_identity": "adapter_a",
            }
        }
        checks["single_adapter_identity_resolved"] = (
            identity_provider._adapter_identity(  # noqa: SLF001
                DummyLayer(),
                single_adapter_meta,
            )
            == "adapter_a"
        )
    finally:
        identity_provider.close()

    result = {
        "benchmark": "edge_lora_provider_resolver_verify",
        "date": "2026-06-28",
        "checks": checks,
        "details": details,
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "Uses a dummy provider class so it verifies metadata-driven "
            "resolution without opening sockets.",
            "End-to-end socket execution is covered by "
            "edge_lora_provider_loopback_verify and Jetson smoke tests.",
        ],
    }
    output = (
        ROOT / "multiLora/experiments/"
        "edge_lora_provider_resolver_verify_20260628.json"
    )
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
