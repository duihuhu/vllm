#!/usr/bin/env python3
"""Self-check request-row routing for mixed Edge LoRA RPC batches."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
OMNI_ROOT = ROOT.parent / "vllm-omni"


def load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


for package in (
    "vllm_omni",
    "vllm_omni.diffusion",
    "vllm_omni.diffusion.lora",
):
    sys.modules.setdefault(package, types.ModuleType(package))

load_module(
    "vllm_omni.diffusion.experiment_telemetry",
    OMNI_ROOT / "vllm_omni/diffusion/experiment_telemetry.py",
)
overlap = load_module(
    "vllm_omni.diffusion.lora.dit_lora_overlap",
    OMNI_ROOT / "vllm_omni/diffusion/lora/dit_lora_overlap.py",
)
edge_runtime = load_module(
    "vllm_omni.diffusion.lora.edge_dit_lora_runtime",
    OMNI_ROOT / "vllm_omni/diffusion/lora/edge_dit_lora_runtime.py",
)

runtime = overlap.runtime
edge_dit_lora_runtime_state = edge_runtime.edge_dit_lora_runtime_state
maybe_edge_dit_lora_residual = edge_runtime.maybe_edge_dit_lora_residual
reset_edge_dit_lora_runtime_state = edge_runtime.reset_edge_dit_lora_runtime_state


class FakeProvider:
    def __init__(self, adapter_id: str, value: float) -> None:
        self.host = "edge"
        self.port = 9262
        self.adapter_id = adapter_id
        self.precision = "fp16"
        self.fail_closed = True
        self.timeout_s = 1.0
        self.value = value
        self.calls: list[torch.Tensor] = []
        self.last_meta: dict[str, Any] | None = None

    def compute_residual(
        self,
        module_name: str,
        x: torch.Tensor,
        out_features: int,
        precision: str | None = None,
    ) -> torch.Tensor:
        del module_name, precision
        self.calls.append(x.clone())
        self.last_meta = {
            "activation_payload_bytes": x.numel() * x.element_size(),
            "response_payload_bytes": x.shape[0] * out_features * 2,
            "provider_roundtrip_ms": 0.1,
        }
        return torch.full(
            (x.shape[0], out_features),
            self.value,
            dtype=x.dtype,
            device=x.device,
        )


def decision(adapter_id: str) -> dict[str, Any]:
    module_name = "transformer.noise_refiner.0.attention.to_out.0"
    return {
        "target_module_names": [module_name],
        "placement_by_module": {module_name: "edge_remote"},
        "wire_precision": "fp16",
        "edge_worker_host": "edge",
        "edge_worker_port": 9262,
        "adapter_id": adapter_id,
        "scale": 1.0,
    }


def main() -> None:
    reset_edge_dit_lora_runtime_state()
    state = edge_dit_lora_runtime_state()
    provider_a = FakeProvider("adapter-a", 1.0)
    provider_b = FakeProvider("adapter-b", 2.0)
    state.metadata = {
        "req-a": decision("adapter-a"),
        "req-b": decision("adapter-b"),
    }
    state.providers = {"req-a": provider_a, "req-b": provider_b}

    context = runtime()
    context.request_id = "req-a"
    context.batch_request_ids = ("req-a", "req-b")
    context.batch_repeat = 2
    context.step_index = 3

    x = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    module_name = "transformer.noise_refiner.0.attention.to_out.0"
    delta = maybe_edge_dit_lora_residual(module_name, x, 2)
    assert delta is not None
    expected = torch.tensor(
        [[1.0]] * 2 + [[2.0]] * 2 + [[1.0]] * 2 + [[2.0]] * 2
    ).expand(-1, 2)
    torch.testing.assert_close(delta, expected)
    assert len(provider_a.calls) == 1
    assert len(provider_b.calls) == 1
    torch.testing.assert_close(
        provider_a.calls[0], torch.cat([x[0:2], x[4:6]], dim=0)
    )
    torch.testing.assert_close(
        provider_b.calls[0], torch.cat([x[2:4], x[6:8]], dim=0)
    )
    assert state.call_counts["calls"] == 2
    print("mixed Edge RPC routing self-check passed: 2 adapter groups, 2 RPCs")


if __name__ == "__main__":
    main()
