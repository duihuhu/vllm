# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA utilities for the Model Runner V2 and cudagraph."""

from collections.abc import Callable
import os
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_captured_lora_counts

if TYPE_CHECKING:
    from vllm.config.compilation import CompilationConfig
    from vllm.config.lora import LoRAConfig

NO_LORA_ID = 0
EDGE_LORA_EAGER_CUDAGRAPH_ENV = "VLLM_EDGE_LORA_EAGER_CUDAGRAPH"


def edge_lora_requires_eager_cudagraph(
    edge_lora_execution_metadata: dict[str, dict[str, Any]] | None,
) -> bool:
    """Return whether edge LoRA residuals must bypass cudagraph replay.

    Edge-owned residual providers currently run host-side/provider work from
    the Python LoRA hook. CUDA graph replay does not re-execute that Python
    hook, so request-scoped activation residuals would only be computed during
    graph capture. Keep the serving path eager until a graph-safe fused
    provider path exists. The env flag is an experimental escape hatch for
    validating future graph-safe implementations.
    """
    if not edge_lora_execution_metadata:
        return False
    raw = os.environ.get(EDGE_LORA_EAGER_CUDAGRAPH_ENV, "1")
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def get_lora_capture_cases(
    lora_config: "LoRAConfig | None",
    compilation_config: "CompilationConfig",
) -> list[int]:
    """
    Return num_active_loras values for cudagraph capture.

    When cudagraph_specialize_lora=True: powers of 2 up to max_loras, plus
    max_loras+1. When False: [0, max_loras+1]. When LoRA disabled: [0].
    """
    if lora_config is None:
        return [0]
    if compilation_config.cudagraph_specialize_lora:
        specialize = getattr(lora_config, "specialize_active_lora", False)
        captured = get_captured_lora_counts(lora_config.max_loras, specialize)
        return [0] + [c for c in captured if c > 0]
    return [0, lora_config.max_loras + 1]


def get_num_active_loras_for_dispatch(
    lora_config: "LoRAConfig | None",
    lora_state: "LoraState",
    req_ids: list[str],
    dummy_run: bool,
) -> int:
    """Compute num_active_loras for cudagraph dispatch."""
    if lora_config and not dummy_run:
        return len(lora_state.get_activate_loras(req_ids))
    if dummy_run and lora_config:
        return lora_config.max_loras + 1
    return 0


def create_lora_capture_hook(
    lora_config: "LoRAConfig | None",
    runner: Any,
) -> Callable[[int, int, int], None] | None:
    """Create a hook to set up LoRA state before each cudagraph capture."""
    if lora_config is None:
        return None

    def hook(num_active_loras: int, num_reqs: int, num_tokens: int) -> None:
        num_scheduled = np.full(num_reqs, num_tokens // num_reqs, dtype=np.int32)
        num_scheduled[-1] += num_tokens % num_reqs
        with runner.maybe_select_dummy_loras(
            lora_config, num_scheduled, num_active_loras=num_active_loras
        ):
            pass

    return hook


class LoraState:
    def __init__(self, max_num_reqs: int):
        self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
        self.lora_ids.fill(NO_LORA_ID)
        # req_id -> lora_request
        self.lora_requests: dict[str, LoRARequest] = {}
        self.edge_lora_execution_metadata: dict[str, dict[str, Any]] = {}

    def add_request(
        self, req_id: str, req_index: int, lora_request: LoRARequest | None
    ) -> None:
        if lora_request is not None:
            self.lora_requests[req_id] = lora_request
            self.lora_ids[req_index] = lora_request.lora_int_id
        else:
            self.lora_ids[req_index] = NO_LORA_ID

    def remove_request(self, req_id: str) -> None:
        self.lora_requests.pop(req_id, None)
        self.edge_lora_execution_metadata.pop(req_id, None)

    def update_edge_lora_execution_metadata(
        self,
        metadata: dict[str, dict[str, Any]] | None,
        scheduled_req_ids: set[str],
    ) -> None:
        try:
            from vllm.lora.edge_lora_metadata import trace_edge_lora_debug_event

            trace_edge_lora_debug_event("lora_state_update", {
                "metadata_request_ids": sorted(metadata or {}),
                "scheduled_req_ids": sorted(scheduled_req_ids),
            })
        except Exception:
            pass
        if metadata is None:
            self.edge_lora_execution_metadata.clear()
            return
        self.edge_lora_execution_metadata = {
            req_id: value
            for req_id, value in metadata.items()
            if req_id in scheduled_req_ids
        }

    def make_lora_inputs(
        self,
        req_ids: list[str],
        idx_mapping: np.ndarray,
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[
        tuple[int, ...],
        tuple[int, ...],
        set[LoRARequest],
        dict[str, dict[str, Any]] | None,
        tuple[str | None, ...] | None,
    ]:
        lora_ids = self.lora_ids[idx_mapping]
        prompt_lora_mapping = tuple(lora_ids)
        token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
        active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
        metadata = {
            req_id: value
            for req_id, value in self.edge_lora_execution_metadata.items()
            if req_id in req_ids
        }
        token_adapter_identities: list[str | None] = []
        for req_id, scheduled_tokens in zip(req_ids, num_scheduled_tokens):
            decision = metadata.get(req_id)
            identity = None
            if isinstance(decision, dict):
                identity = decision.get(
                    "edge_lora_physical_adapter_identity",
                    decision.get(
                        "edge_lora_adapter_identity",
                        decision.get("adapter_identity", req_id),
                    ),
                )
                if identity is not None:
                    identity = str(identity)
            token_adapter_identities.extend([identity] * int(scheduled_tokens))
        try:
            from vllm.lora.edge_lora_metadata import trace_edge_lora_debug_event

            trace_edge_lora_debug_event("lora_state_make_inputs", {
                "req_ids": list(req_ids),
                "idx_mapping": idx_mapping.tolist(),
                "stored_metadata_request_ids": sorted(
                    self.edge_lora_execution_metadata),
                "returned_metadata_request_ids": sorted(metadata),
                "active_lora_count": len(active_lora_requests),
                "has_token_adapter_identities": bool(token_adapter_identities),
            })
        except Exception:
            pass
        return (
            prompt_lora_mapping,
            token_lora_mapping,
            active_lora_requests,
            metadata or None,
            tuple(token_adapter_identities) if metadata else None,
        )

    def get_activate_loras(self, req_ids: list[str]) -> set[LoRARequest]:
        active_lora_requests: set[LoRARequest] = set()
        for req_id in req_ids:
            lora_request = self.lora_requests.get(req_id)
            if lora_request is not None:
                active_lora_requests.add(lora_request)
        return active_lora_requests
