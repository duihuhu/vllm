# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import concurrent.futures
import json
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    LogitsProcessorWithLoRA,
    LoRAMapping,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithShardedLoRA,
    MergedQKVParallelLinearWithLoRA,
    MergedQKVParallelLinearWithShardedLoRA,
    QKVParallelLinearWithLoRA,
    QKVParallelLinearWithShardedLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
    RowParallelLinearWithShardedLoRA,
    VocabParallelEmbeddingWithLoRA,
)
from vllm.lora.layers.base_linear import (
    maybe_bind_edge_lora_remote_residual_output,
    maybe_apply_edge_lora_remote_residual,
    maybe_finish_edge_lora_remote_residual,
    maybe_submit_edge_lora_remote_residual,
    maybe_submit_edge_lora_remote_residual_pre_base,
)
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.lora.punica_wrapper import get_punica_wrapper
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.models.deepseek_v2 import DeepSeekV2FusedQkvAProjLinear
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from .utils import DummyLoRAManager

TOLERANCES = {
    torch.float16: (5e-3, 5e-3),
    torch.float32: (5e-3, 5e-3),
    torch.bfloat16: (3e-2, 2e-2),
}

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda_alike()
        or current_platform.is_cpu()
        or current_platform.is_xpu()
    ),
    reason="Backend not supported",
)

DEVICE_TYPE = current_platform.device_type
DEVICES = (
    [
        f"{DEVICE_TYPE}:{i}"
        for i in range(1 if torch.accelerator.device_count() == 1 else 2)
    ]
    if (current_platform.is_cuda_alike() or current_platform.is_xpu())
    else ["cpu"]
)

# prefill stage(True) or decode stage(False)
STAGES = [True, False]

NUM_RANDOM_SEEDS = 2

VOCAB_PARALLEL_EMBEDDING_TEST_NUM_RANDOM_SEEDS = 2


@pytest.mark.skip_global_cleanup
def test_lora_mapping_preserves_edge_lora_metadata():
    metadata = {"req_a": {"precision": "int8", "block_layers": 12}}
    mapping = LoRAMapping(
        index_mapping=[1, 1],
        prompt_mapping=[1],
        edge_lora_execution_metadata=metadata,
    )

    assert mapping.index_mapping == (1, 1)
    assert mapping.prompt_mapping == (1,)
    assert mapping.edge_lora_execution_metadata == metadata


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_hook_is_noop():
    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "precision": "int8",
                "module_names": ["q_proj"],
            }
        }

    class DummyLayer:
        punica_wrapper = DummyWrapper()

    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    hooked = maybe_apply_edge_lora_remote_residual(DummyLayer(), x, output)

    assert hooked is output
    assert torch.equal(hooked, output)


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_hook_adds_provider_output():
    calls = []

    def provider(*, layer, x, output, metadata,
                 token_adapter_identities=None):
        assert token_adapter_identities is None
        calls.append((layer, x, output, metadata))
        return torch.full_like(output, 2.0)

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.q_proj"

    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "precision": "int8",
                "module_names": ["q_proj"],
            }
        }
        edge_lora_residual_provider = staticmethod(provider)

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    hooked = maybe_apply_edge_lora_remote_residual(DummyLayer(), x, output)

    assert torch.equal(hooked, torch.full_like(output, 3.0))
    assert calls[0][1] is x
    assert calls[0][2] is output
    assert calls[0][3] == {
        "req_a": {
            "precision": "int8",
            "module_names": ["q_proj"],
        }
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_hook_traces_result(monkeypatch, tmp_path):
    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))

    class Provider:

        def __init__(self):
            self.last_meta = {
                "adapter_identity": "adapter_a",
                "provider_roundtrip_ms": 12.5,
                "request_wire_dtype": "int8",
                "stale_residual_reused": False,
            }

        def __call__(self, *, layer, x, output, metadata,
                     token_adapter_identities=None):
            assert token_adapter_identities is None
            return torch.full_like(output, 2.0)

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.q_proj"

    class DummyWrapper:
        is_prefill = True
        edge_lora_execution_metadata = {
            "req_a": {
                "precision": "int8",
                "module_names": ["q_proj"],
            }
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    hooked = maybe_apply_edge_lora_remote_residual(DummyLayer(), x, output)

    assert torch.equal(hooked, torch.full_like(output, 3.0))
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert len(result) == 1
    assert result[0]["residual_applied"] is True
    assert result[0]["is_prefill"] is True
    assert result[0]["input_shape"] == [2, 3]
    assert result[0]["output_shape"] == [2, 4]
    assert result[0]["residual_shape"] == [2, 4]
    assert result[0]["provider_meta"] == {
        "adapter_identity": "adapter_a",
        "provider_roundtrip_ms": 12.5,
        "request_wire_dtype": "int8",
        "stale_residual_reused": False,
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_hook_skips_unmatched_layer():
    calls = []

    def provider(*, layer, x, output, metadata,
                 token_adapter_identities=None):
        assert token_adapter_identities is None
        calls.append((layer, x, output, metadata))
        return torch.full_like(output, 2.0)

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.k_proj"

    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "precision": "int8",
                "module_names": ["q_proj"],
            }
        }
        edge_lora_residual_provider = staticmethod(provider)

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    hooked = maybe_apply_edge_lora_remote_residual(DummyLayer(), x, output)

    assert hooked is output
    assert calls == []


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_submit_is_opt_in(monkeypatch):
    class Provider:
        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.q_proj"

    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["q_proj"],
            }
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.delenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", raising=False)

    future = maybe_submit_edge_lora_remote_residual(
        DummyLayer(), torch.ones(2, 3), torch.ones(2, 4))

    assert future is None


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_submit_and_finish(monkeypatch, tmp_path):
    calls = []
    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))

    class Provider:
        last_meta = {
            "request_scope_overlap_future": True,
            "provider_ready_ms": 3.0,
            "provider_wait_ms": 1.0,
            "provider_hidden_ms": 2.0,
            "provider_hidden_fraction": 0.5,
        }

        def submit_request_scope_residual(self, **kwargs):
            calls.append(("submit", kwargs))
            return "future"

        def finish_request_scope_residual(self, future):
            calls.append(("finish", future))
            return torch.full((2, 4), 2.0)

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.q_proj"

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["q_proj"],
            }
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")

    layer = DummyLayer()
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(layer, x, output)
    hooked = maybe_finish_edge_lora_remote_residual(layer, x, output, future)

    assert future == "future"
    assert torch.equal(hooked, torch.full((2, 4), 3.0))
    assert calls[0][0] == "submit"
    assert calls[0][1]["layer"] is layer
    assert calls[0][1]["x"] is x
    assert calls[0][1]["output"] is output
    assert calls[1] == ("finish", "future")
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    submit = [row for row in rows if row["event"] == "lora_hook_submit"]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert len(submit) == 1
    assert submit[0]["request_scope_overlap_path"] == "single_future"
    assert submit[0]["future"]["future_type"] == "str"
    assert submit[0]["provider_meta"]["provider_ready_ms"] == 3.0
    assert len(result) == 1
    assert result[0]["overlap_meta"]["hook_finish_wait_ms"] >= 0.0
    assert result[0]["overlap_meta"]["future"]["future_type"] == "str"


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_ready_group_scheduler_opt_in(
        monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
    )

    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))

    class Provider:

        def __init__(self):
            self.submitted = []
            self.last_meta = {
                "request_scope_grouped_future": True,
                "provider_hidden_fraction": 0.25,
            }

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted.append((items, group_id))
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected per-layer submit: {kwargs}")

        def finish_request_scope_residual(self, future):
            raise AssertionError(f"unexpected per-layer finish: {future}")

        def finish_grouped_request_scope_residuals(self, grouped_future):
            assert grouped_future.group_id == "layer0_attn"
            return (torch.full((2, 4), 2.0), )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "2")

    layer = DummyLayer()
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(layer, x, output)
    hooked = maybe_finish_edge_lora_remote_residual(layer, x, output, future)

    provider = layer.punica_wrapper.edge_lora_residual_provider
    assert future.group_id == "layer0_attn"
    assert torch.equal(hooked, torch.full((2, 4), 3.0))
    assert len(provider.submitted) == 1
    submitted_items, submitted_group_id = provider.submitted[0]
    assert submitted_group_id == "layer0_attn"
    assert len(submitted_items) == 1
    assert torch.equal(submitted_items[0]["x"], x)
    assert hasattr(layer.punica_wrapper, "edge_lora_ready_group_scheduler")
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    submit = [row for row in rows if row["event"] == "lora_hook_submit"]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert len(submit) == 1
    assert submit[0]["request_scope_overlap_path"] == "ready_group_flush"
    assert submit[0]["future"]["future_type"] == "EdgeLoRAGroupedResidualFuture"
    assert submit[0]["future"]["group_id"] == "layer0_attn"
    assert result[0]["overlap_meta"]["future"]["grouped_future_count"] == 0


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_hook_supports_grouped_only_provider(
        monkeypatch):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
    )

    class Provider:

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )

        def finish_grouped_request_scope_residuals(self, grouped_future):
            assert grouped_future.group_id == "layer0_attn"
            return (torch.full((2, 4), 2.0), )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "2")

    layer = DummyLayer()
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(
        layer,
        torch.ones(2, 3),
        output,
    )
    hooked = maybe_finish_edge_lora_remote_residual(
        layer,
        torch.ones(2, 3),
        output,
        future,
    )

    assert future.group_id == "layer0_attn"
    assert torch.equal(hooked, torch.full((2, 4), 3.0))


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_hook_forces_immediate_scheduler(monkeypatch):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupScheduler,
    )

    class Provider:

        def __init__(self):
            self.grouped_submits = 0

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.grouped_submits += 1
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected per-layer submit: {kwargs}")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()
        edge_lora_ready_group_scheduler = EdgeLoRAReadyGroupScheduler(
            edge_lora_residual_provider,
            max_group_size=2,
        )

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "2")

    layer = DummyLayer()
    future = maybe_submit_edge_lora_remote_residual(
        layer,
        torch.ones(2, 3),
        torch.ones(2, 4),
    )

    provider = layer.punica_wrapper.edge_lora_residual_provider
    scheduler = layer.punica_wrapper.edge_lora_ready_group_scheduler
    assert future is not None
    assert future.group_id == "layer0_attn"
    assert scheduler.max_group_size == 2
    assert scheduler.pending_count() == 0
    assert provider.grouped_submits == 1


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_hook_can_defer_flush_to_finish(
        monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAPendingBatchFuture,
        EdgeLoRAReadyGroupKey,
    )

    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))

    class Provider:

        def __init__(self):
            self.grouped_submits = 0
            self.grouped_sizes = []

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.grouped_submits += 1
            self.grouped_sizes.append(len(items))
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
                item_ids=tuple(item.get("edge_lora_item_id", -1)
                               for item in items),
            )

        def finish_grouped_request_scope_residuals(self, grouped_future):
            return tuple(
                torch.full((2, 4), float(index + 2))
                for index, _ in enumerate(grouped_future.item_ids or (0, ))
            )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "2")
    monkeypatch.setenv("VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH", "1")

    layer = DummyLayer()
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(layer, x, output)

    provider = layer.punica_wrapper.edge_lora_residual_provider
    assert isinstance(future, EdgeLoRAPendingBatchFuture)
    assert provider.grouped_submits == 0

    hooked = maybe_finish_edge_lora_remote_residual(layer, x, output, future)

    assert provider.grouped_submits == 1
    assert provider.grouped_sizes == [1]
    assert torch.equal(hooked, torch.full((2, 4), 3.0))
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    submit = [row for row in rows if row["event"] == "lora_hook_submit"]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert submit[0]["request_scope_overlap_path"] == "ready_group_deferred"
    assert submit[0]["future"]["edge_lora_pending_batch"] is True
    assert result[0]["overlap_meta"]["future"]["edge_lora_pending_batch"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_runtime_deferred_flush_reuses_batch_results():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupRuntime,
        EdgeLoRAReadyGroupScheduler,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class Provider:

        def __init__(self):
            self.submitted_sizes = []
            self.finished = 0

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted_sizes.append(len(items))
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
                item_ids=tuple(item["edge_lora_item_id"] for item in items),
            )

        def finish_grouped_request_scope_residuals(self, grouped_future):
            self.finished += 1
            return tuple(
                torch.full((1, 4), float(index + 10))
                for index, _ in enumerate(grouped_future.item_ids)
            )

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = Provider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider, max_group_size=4)
    runtime = EdgeLoRAReadyGroupRuntime(provider)
    first = scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
        group_id="layer0_attn",
        defer_until_finish=True,
    )
    second = scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.full((1, 3), 2.0),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
        group_id="layer0_attn",
        defer_until_finish=True,
    )

    first_result = runtime.finish_ready_outputs([first])[0]
    second_result = runtime.finish_ready_outputs([second])[0]

    assert provider.submitted_sizes == [2]
    assert provider.finished == 1
    assert torch.equal(first_result[0], torch.full((1, 4), 10.0))
    assert torch.equal(second_result[0], torch.full((1, 4), 11.0))
    assert scheduler.pending_count() == 0


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_hook_supports_batch_plan_only_provider(
        monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchFuture,
        EdgeLoRAReadyGroupKey,
    )

    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))

    class Provider:

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected per-layer submit: {kwargs}")

    class BatchPlanProvider:

        def __init__(self):
            self.last_meta = None
            self.plans = []

        def submit_batch_plan(self, plan):
            self.plans.append(plan)
            self.last_meta = {
                "edge_lora_batch_plan": True,
                "edge_lora_batch_plan_size": len(plan.items),
                "edge_lora_batch_plan_cross_request": plan.is_cross_request,
            }
            return EdgeLoRABatchFuture(
                plan=plan,
                futures=(),
                provider_start_s=time.perf_counter(),
                residuals=(torch.full((2, 4), 2.0), ),
                meta=self.last_meta,
            )

        def finish_batch_plan(self, batch_future):
            self.last_meta = {
                **batch_future.meta,
                "edge_lora_batch_plan_finished": True,
                "edge_lora_batch_plan_result_count":
                len(batch_future.residuals or ()),
            }
            return batch_future.residuals

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()
        edge_lora_batch_plan_provider = BatchPlanProvider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "2")

    layer = DummyLayer()
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    future = maybe_submit_edge_lora_remote_residual(layer, x, output)
    hooked = maybe_finish_edge_lora_remote_residual(layer, x, output, future)

    batch_provider = layer.punica_wrapper.edge_lora_batch_plan_provider
    scheduler = layer.punica_wrapper.edge_lora_ready_group_scheduler
    assert scheduler.force_batch_plan is True
    assert isinstance(future, EdgeLoRABatchFuture)
    assert len(batch_provider.plans) == 1
    assert batch_provider.plans[0].batch_key.group_id == "layer0_attn"
    assert torch.equal(hooked, torch.full((2, 4), 3.0))

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    submit = [row for row in rows if row["event"] == "lora_hook_submit"]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert len(submit) == 1
    assert submit[0]["request_scope_overlap_path"] == "ready_group_flush"
    assert submit[0]["future"]["edge_lora_batch_plan"] is True
    assert submit[0]["future"]["edge_lora_batch_plan_size"] == 1
    assert result[0]["provider_meta"]["edge_lora_batch_plan_finished"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_finish_hook_accepts_batch_future(monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchFuture,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanProvider,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualFuture,
    )

    trace_path = tmp_path / "edge_lora_debug.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_DEBUG_JSONL", str(trace_path))
    qkv = "model.layers.0.self_attn.qkv_proj"

    class Provider:

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

        def finish_request_scope_residual(self, residual_future):
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyWrapper:
        is_prefill = False
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
            },
        }
        edge_lora_residual_provider = Provider()
        edge_lora_batch_plan_provider = EdgeLoRABatchPlanProvider(
            edge_lora_residual_provider)

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(2, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({
            "layer": DummyLayer(),
            "x": torch.ones(2, 3),
            "output": torch.zeros(2, 4),
            "metadata": {"req_a": {}},
        }, ),
        ready_keys=(EdgeLoRAReadyGroupKey(
            group_id="layer0_attn",
            layer_name=qkv,
            request_ids=("req_a", ),
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(2, 4),
            dependency_stage="attention_input",
        ), ),
    )
    future = concurrent.futures.Future()
    future.set_result(torch.full((2, 4), 2.0))
    batch_future = EdgeLoRABatchFuture(
        plan=plan,
        futures=(EdgeLoRAResidualFuture(
            provider=DummyWrapper.edge_lora_residual_provider,
            future=future,
            layer_name=qkv,
            provider_start_s=time.perf_counter(),
        ), ),
        provider_start_s=time.perf_counter(),
        meta={
            "edge_lora_batch_plan": True,
            "edge_lora_batch_plan_size": 1,
            "edge_lora_batch_plan_unique_request_count": 1,
            "edge_lora_batch_plan_unique_request_ids": ["req_a"],
        },
    )

    layer = DummyLayer()
    output = torch.ones(2, 4)
    hooked = maybe_finish_edge_lora_remote_residual(
        layer,
        torch.ones(2, 3),
        output,
        batch_future,
    )

    assert torch.equal(hooked, torch.full((2, 4), 3.0))
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    result = [row for row in rows if row["event"] == "lora_hook_result"]
    assert len(result) == 1
    assert result[0]["residual_applied"] is True
    assert result[0]["provider_meta"]["edge_lora_batch_plan"] is True
    assert result[0]["provider_meta"]["edge_lora_batch_plan_size"] == 1
    assert result[0]["provider_meta"][
        "edge_lora_batch_plan_unique_request_count"] == 1


@pytest.mark.skip_global_cleanup
def test_edge_lora_future_summary_marks_stage_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchFuture,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
    )
    from vllm.lora.layers.base_linear import _edge_lora_future_summary

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def plan_for(layer_name: str, x_width: int) -> EdgeLoRABatchPlan:
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = layer_name
        batch_key = EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=layer_name,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
            response_wire_dtype="int4" if layer_name == qkv else "int8",
        )
        return EdgeLoRABatchPlan(
            batch_key=batch_key,
            items=({
                "layer": DummyLayer(),
                "x": torch.ones(1, x_width),
                "output": torch.zeros(1, 4),
                "metadata": {"req_a": {}},
            }, ),
            ready_keys=(EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
                response_wire_dtype="int4" if layer_name == qkv else "int8",
            ), ),
        )

    stage_plan = EdgeLoRAStageBatchPlan(
        group_id="layer0_attn",
        dependency_stage="attention_input",
        plans=(plan_for(qkv, 3), plan_for(out, 4)),
    )
    future = EdgeLoRABatchFuture(
        plan=stage_plan,
        futures=(),
        provider_start_s=time.perf_counter(),
    )

    summary = _edge_lora_future_summary(future)

    assert summary["edge_lora_batch_plan"] is True
    assert summary["edge_lora_stage_batch_plan"] is True
    assert summary["edge_lora_stage_batch_plan_layer_names"] == [qkv, out]
    assert summary["edge_lora_stage_batch_plan_segment_count"] == 2
    assert summary[
        "edge_lora_stage_batch_plan_dependency_stage"] == "attention_input"


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_payload_preserves_segments():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
        build_stage_batch_payload,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def plan_for(layer_name: str, x_width: int) -> EdgeLoRABatchPlan:
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = layer_name
        batch_key = EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=layer_name,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
        )
        return EdgeLoRABatchPlan(
            batch_key=batch_key,
            items=({
                "layer": DummyLayer(),
                "x": torch.ones(1, x_width),
                "output": torch.zeros(1, 4),
                "metadata": {"req_a": {}},
            }, ),
            ready_keys=(EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            ), ),
        )

    stage_plan = EdgeLoRAStageBatchPlan(
        group_id="layer0_attn",
        dependency_stage="attention_input",
        plans=(plan_for(qkv, 3), plan_for(out, 4)),
    )

    payload = build_stage_batch_payload(stage_plan, codec_backend="python")

    assert payload.plan is stage_plan
    assert payload.codec_backend == "python"
    assert len(payload.segments) == 2
    assert payload.total_activation_payload_bytes == sum(
        segment["activation_payload_bytes"] for segment in payload.segments)
    assert payload.segments[0]["layer_name"] == qkv
    assert payload.segments[1]["layer_name"] == out
    assert payload.segments[0]["x_width"] == 3
    assert payload.segments[1]["x_width"] == 4
    assert payload.segments[0]["dtype_id"] == 1
    assert payload.segments[0]["response_dtype_id"] == 2
    assert payload.segments[0]["response_wire_dtype"] == "int4"
    assert payload.segments[1]["response_dtype_id"] == 1
    assert payload.segments[1]["activation_codec_backend"] == "python"
    assert payload.segments[0]["cache_policy"] == (
        "execute_only_no_activation_cache")
    assert payload.segments[0]["activation_cache_read"] is False
    assert payload.segments[0]["activation_cache_write"] is False
    assert isinstance(payload.segments[0]["activation_payload"], bytes)


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_payload_preserves_response_slices():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
        build_stage_batch_payload,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    response_slices = ((0, 2, "int8"), (2, 4, "int4"))

    class DummyBaseLayer:
        pass

    class DummyLayer:
        base_layer = DummyBaseLayer()

    DummyLayer.base_layer.prefix = qkv
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
        response_wire_dtype="int8",
        response_slice_dtypes=response_slices,
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {"req_a": {}},
        }, ),
        ready_keys=(EdgeLoRAReadyGroupKey(
            group_id="layer0_attn",
            layer_name=qkv,
            request_ids=("req_a", ),
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
            response_wire_dtype="int8",
            response_slice_dtypes=response_slices,
        ), ),
    )

    payload = build_stage_batch_payload(
        EdgeLoRAStageBatchPlan(
            group_id="layer0_attn",
            dependency_stage="attention_input",
            plans=(plan, ),
        ),
        codec_backend="python",
    )

    assert payload.segments[0]["response_slices"] == [
        {
            "start": 0,
            "end": 2,
            "response_wire_dtype": "int8",
            "response_dtype_id": 1,
        },
        {
            "start": 2,
            "end": 4,
            "response_wire_dtype": "int4",
            "response_dtype_id": 2,
        },
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_frame_round_trip():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
        build_stage_batch_payload,
        encode_stage_batch_worker_response,
        encode_stage_batch_worker_request,
        parse_stage_batch_worker_response,
        parse_stage_batch_worker_request,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def plan_for(layer_name: str, x_width: int) -> EdgeLoRABatchPlan:
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = layer_name
        batch_key = EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=layer_name,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
        )
        return EdgeLoRABatchPlan(
            batch_key=batch_key,
            items=({
                "layer": DummyLayer(),
                "x": torch.ones(1, x_width),
                "output": torch.zeros(1, 4),
                "metadata": {"req_a": {}},
            }, ),
            ready_keys=(EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            ), ),
        )

    payload = build_stage_batch_payload(
        EdgeLoRAStageBatchPlan(
            group_id="layer0_attn",
            dependency_stage="attention_input",
            plans=(plan_for(qkv, 3), plan_for(out, 4)),
        ),
        codec_backend="python",
    )

    frame = encode_stage_batch_worker_request(payload)
    meta, segments = parse_stage_batch_worker_request(frame)

    assert meta["request_type"] == "edge_lora_stage_batch_v1"
    assert meta["group_id"] == "layer0_attn"
    assert meta["dependency_stage"] == "attention_input"
    assert meta["segment_count"] == 2
    assert meta["cache_policy"] == "execute_only_no_activation_cache"
    assert meta["activation_cache_read"] is False
    assert meta["activation_cache_write"] is False
    assert len(segments) == 2
    assert segments[0]["segment_index"] == 0
    assert segments[0]["layer_name"] == qkv
    assert segments[1]["layer_name"] == out
    assert segments[0]["x_width"] == 3
    assert segments[1]["x_width"] == 4
    assert segments[0]["activation_payload"] == payload.segments[0][
        "activation_payload"]
    assert segments[1]["activation_payload"] == payload.segments[1][
        "activation_payload"]

    response_segments = tuple({
        **segment,
        "delta_payload": torch.full(
            tuple(segment["output_shape"]),
            float(segment["segment_index"] + 1),
            dtype=torch.float16,
        ).numpy().tobytes(),
    } for segment in segments)
    response_frame = encode_stage_batch_worker_response(
        meta,
        response_segments,
        worker_meta={"backend": "fake_stage_worker"},
    )
    response_meta, parsed_response_segments = (
        parse_stage_batch_worker_response(response_frame))

    assert response_meta["response_type"] == "edge_lora_stage_batch_v1"
    assert response_meta["request_type"] == "edge_lora_stage_batch_v1"
    assert response_meta["group_id"] == "layer0_attn"
    assert response_meta["dependency_stage"] == "attention_input"
    assert response_meta["segment_count"] == 2
    assert response_meta["cache_policy"] == (
        "execute_only_no_activation_cache")
    assert response_meta["activation_cache_read"] is False
    assert response_meta["activation_cache_write"] is False
    assert response_meta["worker_meta"]["backend"] == "fake_stage_worker"
    assert len(parsed_response_segments) == 2
    assert parsed_response_segments[0]["segment_index"] == 0
    assert parsed_response_segments[1]["segment_index"] == 1
    assert parsed_response_segments[0]["layer_name"] == qkv
    assert parsed_response_segments[1]["layer_name"] == out
    assert parsed_response_segments[0]["delta_payload"] == (
        response_segments[0]["delta_payload"])
    assert parsed_response_segments[1]["delta_payload"] == (
        response_segments[1]["delta_payload"])


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_response_rejects_bad_segments():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        encode_stage_batch_worker_response,
        parse_stage_batch_worker_response,
    )

    request_meta = {
        "request_type": "edge_lora_stage_batch_v1",
        "group_id": "layer0_attn",
        "dependency_stage": "attention_input",
    }
    good_segments = ({
        "segment_index": 0,
        "layer_name": "qkv",
        "output_shape": [1, 2],
        "delta_payload": b"aa",
    }, {
        "segment_index": 1,
        "layer_name": "out",
        "output_shape": [1, 3],
        "delta_payload": b"bbb",
    })
    frame = encode_stage_batch_worker_response(request_meta, good_segments)
    meta_size, body_size = edge_provider.HEADER.unpack(
        frame[:edge_provider.HEADER.size])
    meta_start = edge_provider.HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(frame[meta_start:body_start])
    body = frame[body_start:body_start + body_size]

    bad_order_meta = dict(meta)
    bad_order_segments = [dict(segment) for segment in meta["segments"]]
    bad_order_segments[1]["segment_index"] = 0
    bad_order_meta["segments"] = bad_order_segments
    bad_order_meta_bytes = json.dumps(bad_order_meta).encode("utf-8")
    bad_order_frame = (
        edge_provider.HEADER.pack(len(bad_order_meta_bytes), len(body))
        + bad_order_meta_bytes
        + body
    )
    with pytest.raises(ValueError, match="segment order mismatch"):
        parse_stage_batch_worker_response(bad_order_frame)

    bad_size_meta = dict(meta)
    bad_size_segments = [dict(segment) for segment in meta["segments"]]
    bad_size_segments[0]["delta_payload_size"] += 1
    bad_size_meta["segments"] = bad_size_segments
    bad_size_meta_bytes = json.dumps(bad_size_meta).encode("utf-8")
    bad_size_frame = (
        edge_provider.HEADER.pack(len(bad_size_meta_bytes), len(body))
        + bad_size_meta_bytes
        + body
    )
    with pytest.raises(ValueError, match="payload size mismatch"):
        parse_stage_batch_worker_response(bad_size_frame)


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_response_decodes_residuals():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
        decode_stage_batch_worker_response_segments,
        encode_stage_batch_worker_response,
        parse_stage_batch_worker_response,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def plan_for(
        layer_name: str,
        x_width: int,
        output_width: int,
        value: float,
    ) -> EdgeLoRABatchPlan:
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = layer_name
        batch_key = EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=layer_name,
            adapter_identity="adapter_a",
            wire_dtype="fp16",
            request_shape=(1, output_width),
            dependency_stage="attention_input",
        )
        return EdgeLoRABatchPlan(
            batch_key=batch_key,
            items=({
                "layer": DummyLayer(),
                "x": torch.ones(1, x_width),
                "output": torch.zeros(1, output_width, dtype=torch.float16),
                "metadata": {"req_a": {}},
                "expected_value": value,
            }, ),
            ready_keys=(EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="fp16",
                request_shape=(1, output_width),
                dependency_stage="attention_input",
            ), ),
        )

    plan = EdgeLoRAStageBatchPlan(
        group_id="layer0_attn",
        dependency_stage="attention_input",
        plans=(plan_for(qkv, 3, 4, 1.5), plan_for(out, 4, 5, 2.5)),
    )
    response_segments = tuple({
        "segment_index": index,
        "layer_name": item["layer"].base_layer.prefix,
        "wire_dtype": "fp16",
        "output_shape": list(item["output"].shape),
        "delta_payload": torch.full_like(
            item["output"],
            item["expected_value"],
        ).numpy().tobytes(),
    } for index, item in enumerate(plan.items))
    frame = encode_stage_batch_worker_response(
        {
            "request_type": "edge_lora_stage_batch_v1",
            "group_id": "layer0_attn",
            "dependency_stage": "attention_input",
        },
        response_segments,
        worker_meta={"backend": "fake_stage_worker"},
    )
    response_meta, parsed_segments = parse_stage_batch_worker_response(frame)
    residuals, decode_meta = decode_stage_batch_worker_response_segments(
        plan,
        response_meta,
        parsed_segments,
        codec_backend="python",
    )

    assert len(residuals) == 2
    assert torch.equal(residuals[0], torch.full((1, 4), 1.5,
                                                dtype=torch.float16))
    assert torch.equal(residuals[1], torch.full((1, 5), 2.5,
                                                dtype=torch.float16))
    assert decode_meta["request_scope_stage_batch_response_decoded"] is True
    assert decode_meta[
        "request_scope_stage_batch_response_segment_count"] == 2
    assert decode_meta[
        "request_scope_stage_batch_response_layer_names"] == [qkv, out]
    assert decode_meta["request_scope_stage_batch_response_cache_policy"] == (
        "execute_only_no_activation_cache")
    assert decode_meta["stage_batch_response_activation_cache_read"] is False
    assert decode_meta["stage_batch_response_activation_cache_write"] is False
    assert decode_meta["stage_batch_response_worker_meta"]["backend"] == (
        "fake_stage_worker")
    assert decode_meta["stage_batch_response_delta_codec_backends"] == [
        "python", "python"
    ]

    bad_segments = [dict(segment) for segment in parsed_segments]
    bad_segments[1]["layer_name"] = qkv
    with pytest.raises(ValueError, match="layer order mismatch"):
        decode_stage_batch_worker_response_segments(
            plan,
            response_meta,
            tuple(bad_segments),
            codec_backend="python",
        )


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_response_decodes_response_slices():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAStageBatchPlan,
        _append_u64,
        _encode_activation,
        decode_stage_batch_worker_response_segments,
        encode_stage_batch_worker_response,
        parse_stage_batch_worker_response,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    response_slices = ((0, 2, "int8"), (2, 4, "int4"))

    class DummyBaseLayer:
        pass

    class DummyLayer:
        base_layer = DummyBaseLayer()

    DummyLayer.base_layer.prefix = qkv
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
        response_wire_dtype="int8",
        response_slice_dtypes=response_slices,
    )
    plan = EdgeLoRAStageBatchPlan(
        group_id="layer0_attn",
        dependency_stage="attention_input",
        plans=(EdgeLoRABatchPlan(
            batch_key=batch_key,
            items=({
                "layer": DummyLayer(),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4, dtype=torch.float16),
                "metadata": {"req_a": {}},
            }, ),
            ready_keys=(EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
                response_wire_dtype="int8",
                response_slice_dtypes=response_slices,
            ), ),
        ), ),
    )

    parts: list[bytes] = []
    _append_u64(parts, len(response_slices))
    for start, end, dtype in response_slices:
        _, slice_payload, _ = _encode_activation(
            torch.full((1, end - start), 1.0 if start == 0 else 2.0),
            dtype,
            codec_backend="python",
        )
        _append_u64(parts, start)
        _append_u64(parts, end)
        _append_u64(parts, 1 if dtype == "int8" else 2)
        _append_u64(parts, len(slice_payload))
        parts.append(slice_payload)

    frame = encode_stage_batch_worker_response(
        {
            "request_type": "edge_lora_stage_batch_v1",
            "group_id": "layer0_attn",
            "dependency_stage": "attention_input",
        },
        ({
            "segment_index": 0,
            "layer_name": qkv,
            "wire_dtype": "mixed",
            "response_wire_dtype": "mixed",
            "activation_wire_dtype": "int8",
            "response_slices": [
                {
                    "start": 0,
                    "end": 2,
                    "response_wire_dtype": "int8",
                    "response_dtype_id": 1,
                },
                {
                    "start": 2,
                    "end": 4,
                    "response_wire_dtype": "int4",
                    "response_dtype_id": 2,
                },
            ],
            "output_shape": [1, 4],
            "delta_payload": b"".join(parts),
        }, ),
        worker_meta={"backend": "fake_stage_worker"},
    )

    response_meta, parsed_segments = parse_stage_batch_worker_response(frame)
    residuals, decode_meta = decode_stage_batch_worker_response_segments(
        plan,
        response_meta,
        parsed_segments,
        codec_backend="python",
    )

    assert torch.allclose(
        residuals[0],
        torch.tensor([[1.0, 1.0, 2.0, 2.0]], dtype=torch.float16),
    )
    assert decode_meta[
        "request_scope_stage_batch_response_slice_dtypes"] == [
            [(0, 2, "int8"), (2, 4, "int4")]
        ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_remote_residual_ready_group_scheduler_needs_opt_in(
        monkeypatch):
    class Provider:

        def __init__(self):
            self.submit_calls = 0

        def ready_group_key(self, **kwargs):
            raise AssertionError(f"unexpected ready group key: {kwargs}")

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            raise AssertionError(f"unexpected grouped submit: {items}")

        def submit_request_scope_residual(self, **kwargs):
            self.submit_calls += 1
            return "future"

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyWrapper:
        edge_lora_execution_metadata = {
            "req_a": {
                "module_names": ["qkv_proj"],
                "edge_lora_provider_group_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "layer0_attn",
                },
            },
        }
        edge_lora_residual_provider = Provider()

    class DummyLayer:
        base_layer = DummyBaseLayer()
        punica_wrapper = DummyWrapper()

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.delenv("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER", raising=False)

    layer = DummyLayer()
    future = maybe_submit_edge_lora_remote_residual(
        layer,
        torch.ones(2, 3),
        torch.ones(2, 4),
    )

    provider = layer.punica_wrapper.edge_lora_residual_provider
    assert future == "future"
    assert provider.submit_calls == 1


@pytest.mark.skip_global_cleanup
def test_punica_base_metadata_keeps_edge_lora_provider(monkeypatch):
    metadata = {
        "req_a": {
            "edge_lora_provider": {
                "host": "100.119.106.3",
                "port": 9066,
                "rank": 64,
                "block_size": 1,
                "dtype": "fp16",
            }
        }
    }
    resolved_provider = object()
    calls = []

    def resolver(edge_metadata, existing_provider):
        calls.append((edge_metadata, existing_provider))
        return resolved_provider

    import vllm.lora.punica_wrapper.punica_base as punica_base

    monkeypatch.setattr(
        punica_base,
        "_resolve_edge_lora_residual_provider",
        resolver,
    )
    monkeypatch.setattr(
        punica_base,
        "convert_mapping",
        lambda *args: (
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            torch.tensor([[1], [1]], dtype=torch.long),
            [1, 1, 1, 1],
        ),
    )

    class ConcretePunicaWrapper(PunicaWrapperBase):
        def add_shrink(self, *args, **kwargs):
            raise NotImplementedError

        def add_expand(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_embedding(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_linear(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_logits(self, *args, **kwargs):
            raise NotImplementedError

    wrapper = object.__new__(ConcretePunicaWrapper)
    wrapper._token_lora_indices = torch.empty(1, dtype=torch.long)
    wrapper._sampler_indices = torch.empty(1, dtype=torch.long)
    wrapper._sampler_indices_padded = torch.empty(1, dtype=torch.long)
    wrapper._embeddings_indices = torch.empty(2, 1, dtype=torch.long)
    wrapper.indices_len = [None] * 4
    wrapper.device = torch.device("cpu")
    wrapper.edge_lora_residual_provider = None
    wrapper.edge_lora_batch_plan_provider = None
    monkeypatch.delenv("VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER", raising=False)
    mapping = LoRAMapping([1], [1], edge_lora_execution_metadata=metadata)

    ConcretePunicaWrapper._update_base_metadata(
        wrapper,
        mapping,
        lora_index_to_id=[],
        max_loras=0,
        vocab_size=0,
    )

    assert wrapper.edge_lora_execution_metadata is metadata
    assert wrapper.edge_lora_residual_provider is resolved_provider
    assert wrapper.edge_lora_batch_plan_provider is None
    assert calls == [(metadata, None)]


@pytest.mark.skip_global_cleanup
def test_punica_base_metadata_sets_batch_plan_provider_when_enabled(monkeypatch):
    metadata = {
        "req_a": {
            "edge_lora_provider": {
                "host": "100.119.106.3",
                "port": 9066,
                "rank": 64,
                "block_size": 1,
                "dtype": "fp16",
            }
        }
    }

    class ResolvedProvider:

        def submit_batch_plan(self, plan):
            raise NotImplementedError

        def finish_batch_plan(self, batch_future):
            raise NotImplementedError

    resolved_provider = ResolvedProvider()
    calls = []

    def resolver(edge_metadata, existing_provider):
        calls.append((edge_metadata, existing_provider))
        return resolved_provider

    import vllm.lora.punica_wrapper.punica_base as punica_base

    monkeypatch.setattr(
        punica_base,
        "_resolve_edge_lora_residual_provider",
        resolver,
    )
    monkeypatch.setattr(
        punica_base,
        "convert_mapping",
        lambda *args: (
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            torch.tensor([[1], [1]], dtype=torch.long),
            [1, 1, 1, 1],
        ),
    )
    monkeypatch.setenv("VLLM_EDGE_LORA_BATCH_PLAN_PROVIDER", "1")

    class ConcretePunicaWrapper(PunicaWrapperBase):
        def add_shrink(self, *args, **kwargs):
            raise NotImplementedError

        def add_expand(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_embedding(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_linear(self, *args, **kwargs):
            raise NotImplementedError

        def add_lora_logits(self, *args, **kwargs):
            raise NotImplementedError

    wrapper = object.__new__(ConcretePunicaWrapper)
    wrapper._token_lora_indices = torch.empty(1, dtype=torch.long)
    wrapper._sampler_indices = torch.empty(1, dtype=torch.long)
    wrapper._sampler_indices_padded = torch.empty(1, dtype=torch.long)
    wrapper._embeddings_indices = torch.empty(2, 1, dtype=torch.long)
    wrapper.indices_len = [None] * 4
    wrapper.device = torch.device("cpu")
    wrapper.edge_lora_residual_provider = None
    wrapper.edge_lora_batch_plan_provider = None
    mapping = LoRAMapping([1], [1], edge_lora_execution_metadata=metadata)

    ConcretePunicaWrapper._update_base_metadata(
        wrapper,
        mapping,
        lora_index_to_id=[],
        max_loras=0,
        vocab_size=0,
    )

    assert wrapper.edge_lora_execution_metadata is metadata
    assert wrapper.edge_lora_residual_provider is resolved_provider
    assert wrapper.edge_lora_batch_plan_provider is resolved_provider
    assert calls == [(metadata, None)]


@pytest.mark.skip_global_cleanup
def test_edge_lora_layer_routed_provider_dispatches_by_layer():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    calls = []

    class DummyProvider:
        def __init__(self, name):
            self.name = name
            self.config_key = (name,)
            self.closed = False

        def close(self):
            self.closed = True

        def __call__(self, *, layer, x, output, metadata,
                     token_adapter_identities=None):
            assert token_adapter_identities is None
            calls.append((self.name, layer.base_layer.prefix, metadata))
            return torch.full_like(output, 2.0 if self.name == "layer0" else 3.0)

    class DummyBaseLayer:
        def __init__(self, prefix):
            self.prefix = prefix

    class DummyLayer:
        def __init__(self, prefix):
            self.base_layer = DummyBaseLayer(prefix)

    provider = LayerRoutedEdgeLoRAResidualProvider({
        "model.layers.0.self_attn.qkv_proj": DummyProvider("layer0"),
        "model.layers.1.self_attn.qkv_proj": DummyProvider("layer1"),
    })
    x = torch.ones(2, 3)
    output = torch.ones(2, 4)
    metadata = {"req": {"policy": "edge"}}

    layer0 = provider(
        layer=DummyLayer("model.layers.0.self_attn.qkv_proj"),
        x=x,
        output=output,
        metadata=metadata,
    )
    layer1 = provider(
        layer=DummyLayer("model.layers.1.self_attn.qkv_proj"),
        x=x,
        output=output,
        metadata=metadata,
    )
    skipped = provider(
        layer=DummyLayer("model.layers.2.self_attn.qkv_proj"),
        x=x,
        output=output,
        metadata=metadata,
    )

    assert EdgeLoRAResidualProvider
    assert torch.equal(layer0, torch.full_like(output, 2.0))
    assert torch.equal(layer1, torch.full_like(output, 3.0))
    assert skipped is None
    assert calls == [
        ("layer0", "model.layers.0.self_attn.qkv_proj", metadata),
        ("layer1", "model.layers.1.self_attn.qkv_proj", metadata),
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_layer_routed_provider_annotates_group_meta():
    from vllm.lora.edge_lora_provider import LayerRoutedEdgeLoRAResidualProvider

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self):
            self.last_meta = None

        def __call__(self, *, layer, x, output, metadata,
                     token_adapter_identities=None):
            del layer, x, metadata, token_adapter_identities
            self.last_meta = {"provider_roundtrip_ms": 1.0}
            return torch.ones_like(output)

        def close(self):
            pass

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            "model.layers.0.self_attn.qkv_proj": DummyProvider(),
        },
        provider_groups={
            "layer0_full": {
                "layer_names": [
                    "model.layers.0.self_attn.qkv_proj",
                    "model.layers.0.self_attn.o_proj",
                ],
                "module_names": ["qkv_proj", "o_proj"],
                "request_scope_only": True,
            },
        },
        group_by_layer={
            "model.layers.0.self_attn.qkv_proj": "layer0_full",
        },
    )

    residual = routed(
        layer=DummyLayer(),
        x=torch.ones(1, 1),
        output=torch.zeros(1, 2),
        metadata={"req_a": {}},
    )

    assert residual is not None
    assert routed.last_meta["edge_lora_provider_group_id"] == "layer0_full"
    assert routed.last_meta["edge_lora_provider_group_modules"] == [
        "qkv_proj",
        "o_proj",
    ]
    assert routed.last_meta[
        "edge_lora_provider_group_request_scope_only"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_resolver_creates_layer_routed_provider(monkeypatch):
    import vllm.lora.edge_lora_provider as edge_lora_provider

    created = []

    class DummyProvider:
        def __init__(self, **config):
            self.config = config
            self.config_key = (
                config["host"],
                config["port"],
                config["rank"],
                config["block_size"],
                config["dtype"],
                config["timeout_s"],
            )
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        edge_lora_provider,
        "EdgeLoRAResidualProvider",
        DummyProvider,
    )

    metadata = {
        "req_a": {
            "edge_lora_providers": {
                "model.layers.0.self_attn.qkv_proj": {
                    "host": "100.119.106.3",
                    "port": 9152,
                    "rank": 24,
                    "block_size": 1,
                    "dtype": "fp16",
                },
                "model.layers.1.self_attn.qkv_proj": {
                    "host": "100.119.106.3",
                    "port": 9153,
                    "rank": 24,
                    "block_size": 1,
                    "dtype": "fp16",
                },
            }
        }
    }

    routed = edge_lora_provider.resolve_edge_lora_residual_provider(
        metadata, None)
    assert isinstance(
        routed, edge_lora_provider.LayerRoutedEdgeLoRAResidualProvider)
    assert sorted(routed.providers) == [
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.1.self_attn.qkv_proj",
    ]
    assert len(created) == 2

    reused = edge_lora_provider.resolve_edge_lora_residual_provider(
        metadata, routed)
    assert reused is not routed
    assert all(not provider.closed for provider in routed.providers.values())
    assert reused.providers == routed.providers


@pytest.mark.skip_global_cleanup
def test_edge_lora_resolver_preserves_provider_groups(monkeypatch):
    import vllm.lora.edge_lora_provider as edge_lora_provider

    class DummyProvider:
        def __init__(self, **config):
            self.config_key = (
                config["host"],
                config["port"],
                config["rank"],
                config["block_size"],
                config["dtype"],
                config["codec_backend"],
                config["timeout_s"],
            )

        def close(self):
            pass

    monkeypatch.setattr(
        edge_lora_provider,
        "EdgeLoRAResidualProvider",
        DummyProvider,
    )

    metadata = {
        "req_a": {
            "edge_lora_providers": {
                "model.layers.0.self_attn.qkv_proj": {
                    "host": "100.119.106.3",
                    "port": 9180,
                    "rank": 24,
                },
            },
            "edge_lora_provider_groups": {
                "layer0_full": {
                    "layer_names": [
                        "model.layers.0.self_attn.qkv_proj",
                    ],
                    "module_names": ["qkv_proj"],
                    "request_scope_only": True,
                },
            },
            "edge_lora_provider_group_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "layer0_full",
            },
        },
    }

    routed = edge_lora_provider.resolve_edge_lora_residual_provider(
        metadata, None)

    assert isinstance(
        routed, edge_lora_provider.LayerRoutedEdgeLoRAResidualProvider)
    assert routed.provider_groups["layer0_full"]["module_names"] == [
        "qkv_proj",
    ]
    assert routed.group_by_layer == {
        "model.layers.0.self_attn.qkv_proj": "layer0_full",
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_metadata_wire_precision():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "chosen_precision": "int8",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        }
    }

    assert provider._wire_dtype(DummyLayer(), metadata) == "int8"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_rejects_conflicting_wire_precision():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "chosen_precision": "int8",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "chosen_precision": "int4",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    with pytest.raises(ValueError, match="multiple wire precisions"):
        provider._wire_dtype(DummyLayer(), metadata)


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_routes_mixed_adapter_rows(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "2")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del wire_dtype, use_prewarm_port, adapter_identity
        value = 10.0 if float(x_flat[0, 0]) == 1.0 else 20.0
        calls.append((x_flat.detach().clone(), output_flat.shape))
        return torch.full_like(output_flat, value), {
            "provider_roundtrip_ms": value,
            "request_payload_bytes": int(value),
            "response_payload_bytes": int(value),
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_b",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }
    x = torch.tensor([[[1.0], [2.0], [3.0], [1.0]]])
    output = torch.zeros(1, 4, 2)

    residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata,
        token_adapter_identities=("adapter_a", "adapter_b", None,
                                  "adapter_a"),
    )

    expected = torch.tensor([[[10.0, 10.0], [20.0, 20.0], [0.0, 0.0],
                              [10.0, 10.0]]])
    assert torch.equal(residual, expected)
    assert len(calls) == 2
    assert sorted(key[0] for key in provider._stale_cached_deltas) == [
        "adapter_a",
        "adapter_b",
    ]
    assert provider.last_meta is not None
    assert provider.last_meta["adapter_routed"] is True
    assert provider.last_meta["adapter_route_plain_rows"] is True
    assert provider.last_meta["adapter_route_count"] == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_fast_paths_single_adapter_prefix(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del output, wire_dtype, use_prewarm_port
        calls.append((x_flat.detach().clone(), output_flat.shape,
                      adapter_identity))
        return torch.full_like(output_flat, 7.0), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }
    x = torch.tensor([[[1.0], [2.0], [0.0], [0.0]]])
    output = torch.zeros(1, 4, 2)

    residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata,
        token_adapter_identities=("adapter_a", "adapter_a", None, None),
    )

    expected = torch.tensor([[[7.0, 7.0], [7.0, 7.0], [0.0, 0.0],
                              [0.0, 0.0]]])
    assert torch.equal(residual, expected)
    assert len(calls) == 1
    assert tuple(calls[0][1]) == (2, 2)
    assert calls[0][2] == "adapter_a"
    assert provider.last_meta is not None
    assert provider.last_meta["adapter_routed_prefix_fast_path"] is True
    assert provider.last_meta["adapter_route_count"] == 1
    assert provider.last_meta["adapter_route_plain_rows"] is True
    assert provider.last_meta["adapter_route_prefix_rows"] == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cache_key_separates_wire_dtype(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="auto",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, use_prewarm_port, adapter_identity
        calls.append(wire_dtype)
        value = 1.0 if wire_dtype == "fp16" else 2.0
        return torch.full_like(output_flat, value), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
            "request_wire_dtype": wire_dtype,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata_fp16 = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
            "wire_dtypes_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "fp16",
            },
        },
    }
    metadata_int8 = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
            "wire_dtypes_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "int8",
            },
        },
    }
    x = torch.ones(1, 2, 1)
    output = torch.zeros(1, 2, 2)

    fp16_residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_fp16,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )
    int8_residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_int8,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )
    reused_int8_residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_int8,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )

    assert torch.equal(fp16_residual, torch.full_like(output, 1.0))
    assert torch.equal(int8_residual, torch.full_like(output, 2.0))
    assert torch.equal(reused_int8_residual, torch.full_like(output, 2.0))
    assert calls == ["fp16", "int8"]
    assert len(provider._stale_cached_deltas) == 2
    assert sorted(key[-2] for key in provider._stale_cached_deltas) == [
        "fp16",
        "int8",
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cache_key_separates_request_scope(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        calls.append(tuple(output_flat.shape))
        return torch.full_like(output_flat, float(len(calls))), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata_a = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }
    metadata_b = {
        "req_b": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }
    x = torch.ones(1, 2, 1)
    output = torch.zeros(1, 2, 2)

    first = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_a,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )
    second = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_b,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )
    reused_second = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata_b,
        token_adapter_identities=("adapter_a", "adapter_a"),
    )

    assert torch.equal(first, torch.full_like(output, 1.0))
    assert torch.equal(second, torch.full_like(output, 2.0))
    assert torch.equal(reused_second, torch.full_like(output, 2.0))
    assert calls == [(2, 2), (2, 2)]
    assert sorted(key[1] for key in provider._stale_cached_deltas) == [
        "req_a",
        "req_b",
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_routes_mixed_adapter_rows_in_parallel(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_ROUTE_PARALLELISM", "3")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, wire_dtype, use_prewarm_port, adapter_identity
        time.sleep(0.2)
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 200.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_b",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_c": {
            "edge_lora_adapter_identity": "adapter_c",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }
    x = torch.ones(1, 3, 1)
    output = torch.zeros(1, 3, 2)

    start = time.perf_counter()
    residual = provider(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata=metadata,
        token_adapter_identities=("adapter_a", "adapter_b", "adapter_c"),
    )
    elapsed = time.perf_counter() - start

    assert residual is not None
    assert torch.equal(residual, torch.ones_like(output))
    assert elapsed < 0.45
    assert provider.last_meta is not None
    assert provider.last_meta["adapter_route_count"] == 3


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_remote_timeout_falls_back(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    def fake_request_remote_delta(*args, **kwargs):
        del args, kwargs
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    residual = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )

    assert residual is None
    assert provider.last_meta is not None
    assert provider.last_meta["provider_fallback"] is True
    assert provider.last_meta["provider_fallback_reason"] == (
        "remote_delta_failed")
    assert provider.last_meta["provider_error_type"] == "TimeoutError"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_async_refresh_failure_is_bounded(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    future = concurrent.futures.Future()
    future.set_exception(TimeoutError("background timeout"))
    provider._async_refresh_futures[("adapter_a", "req_a", "fp16")] = future

    provider._finish_async_refresh(wait=True, adapter_identity="adapter_a")

    assert ("adapter_a", "req_a", "fp16") not in provider._async_refresh_futures
    assert provider.last_meta is not None
    assert provider.last_meta["provider_fallback"] is True
    assert provider.last_meta["provider_fallback_reason"] == (
        "async_refresh_failed")
    assert provider.last_meta["provider_error_type"] == "TimeoutError"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_bucket_cache_with_scheduler_prewarm(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        calls.append(tuple(output_flat.shape))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert first is not None
    assert second is not None
    assert calls == [(8, 2)]
    assert torch.equal(second, torch.ones(1, 5, 2))
    assert provider.last_meta is not None
    assert provider.last_meta["stale_residual_reused"] is True
    assert provider.last_meta["stale_residual_refresh_reason"] == "reuse"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cache_scope_defaults_to_request_id():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    scope = provider._cache_scope(DummyLayer(), metadata, "adapter_a")

    assert scope == "req_a|req_b"
    assert provider._cache_scope_request_count(scope) == 2
    assert provider._activation_cache_reuse_allowed(scope) is False


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_global_cache_scope_requires_opt_in(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    scope = provider._cache_scope(DummyLayer(), metadata, "adapter_a")

    assert scope == "shared_adapter_scope"
    assert provider._cache_scope_request_count(scope) == 1
    assert provider._activation_cache_reuse_allowed(scope) is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_does_not_cache_multi_request_scope(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        calls.append(tuple(output_flat.shape))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert first is not None
    assert second is not None
    assert calls == [(3, 2), (5, 2)]
    assert provider._stale_cached_deltas == {}
    assert provider.last_meta is not None
    assert provider.last_meta["cache_scope"] == "req_a|req_b"
    assert provider.last_meta["cache_scope_reuse_allowed"] is False


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_multi_request_scope_disables_approx_fallbacks(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        calls.append(tuple(output_flat.shape))
        return torch.full_like(output_flat, 3.0), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "edge_lora_cache_scope": "shared_adapter_scope",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    first_meta = dict(provider.last_meta)
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert torch.equal(first, torch.full((1, 3, 2), 3.0))
    assert torch.equal(second, torch.full((1, 5, 2), 3.0))
    assert calls == [(3, 2), (5, 2)]
    assert provider._stale_cached_deltas == {}
    assert first_meta["cache_scope"] == "req_a|req_b"
    assert first_meta["cache_scope_request_count"] == 2
    assert first_meta["cache_scope_reuse_allowed"] is False
    assert first_meta["stale_residual_reused"] is False
    assert "cold_miss_stale_first" not in first_meta
    assert "bounded_large_shape_miss" not in first_meta
    assert provider.last_meta["cache_scope"] == "req_a|req_b"
    assert provider.last_meta["cache_scope_reuse_allowed"] is False
    assert provider.last_meta["stale_residual_reused"] is False
    assert provider.last_meta["request_output_shape"] == [5, 2]


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_request_scope_future_records_overlap(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        time.sleep(0.01)
        return torch.full_like(output_flat, 2.0), {
            "provider_roundtrip_ms": 10.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    residual_future = provider.submit_request_scope_residual(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    assert residual_future is not None
    time.sleep(0.02)
    residual = provider.finish_request_scope_residual(residual_future)

    assert residual is not None
    assert torch.equal(residual, torch.full((1, 3, 2), 2.0))
    assert provider.last_meta is not None
    assert provider.last_meta["request_scope_overlap_future"] is True
    assert provider.last_meta["provider_wait_ms"] >= 0.0
    assert provider.last_meta["provider_hidden_ms"] >= 0.0
    assert 0.0 <= provider.last_meta["provider_hidden_fraction"] <= 1.0
    assert provider.last_meta["cache_scope_reuse_allowed"] is True


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_forwards_future_meta():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self):
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            del kwargs
            future = concurrent.futures.Future()
            future.set_result(torch.ones(1, 2))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name="model.layers.0.self_attn.qkv_proj",
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {
                "request_scope_overlap_future": True,
                "provider_hidden_fraction": 0.25,
            }
            return residual_future.future.result()

    provider = DummyProvider()
    routed = LayerRoutedEdgeLoRAResidualProvider({
        "model.layers.0.self_attn.qkv_proj": provider,
    })
    future = routed.submit_request_scope_residual(
        layer=DummyLayer(),
        x=torch.ones(1, 1),
        output=torch.zeros(1, 2),
        metadata={"req_a": {}},
    )

    residual = routed.finish_request_scope_residual(future)

    assert residual is not None
    assert routed.last_meta is provider.last_meta
    assert routed.last_meta["request_scope_overlap_future"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_ready_group_key_tracks_scheduler_dims(
        monkeypatch):
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "2")

    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_request_scope": "req_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
            "wire_dtypes_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "int8",
            },
            "edge_lora_dependency_stage_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "attention_input",
            },
        },
    }

    key = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 3),
        output=torch.zeros(1, 5, 4),
        metadata=metadata,
        group_id="layer0_attn",
    )

    assert key.group_id == "layer0_attn"
    assert key.layer_name == "model.layers.0.self_attn.qkv_proj"
    assert key.request_ids == ("req_a", )
    assert key.adapter_identity == "adapter_a"
    assert key.wire_dtype == "int8"
    assert key.request_shape == (8, 4)
    assert key.dependency_stage == "attention_input"


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_key_separates_cache_from_batch(
        monkeypatch):
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "2")

    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    def metadata_for(request_id: str):
        return {
            request_id: {
                "edge_lora_adapter_identity": "adapter_a",
                "edge_lora_request_scope": request_id,
                "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                "wire_dtypes_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "int8",
                },
                "edge_lora_dependency_stage_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "attention_input",
                },
            },
        }

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    key_a = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 3),
        output=torch.zeros(1, 5, 4),
        metadata=metadata_for("req_a"),
        group_id="layer0_attn",
    )
    key_b = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 3),
        output=torch.zeros(1, 5, 4),
        metadata=metadata_for("req_b"),
        group_id="layer0_attn",
    )

    assert key_a != key_b
    assert key_a.request_ids == ("req_a", )
    assert key_b.request_ids == ("req_b", )
    assert key_a.batch_key == key_b.batch_key


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_batch_key_tracks_provider_dims(
        monkeypatch):
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "2")

    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    def metadata_for(wire_dtype: str):
        return {
            "req_a": {
                "edge_lora_adapter_identity": "adapter_a",
                "edge_lora_request_scope": "req_a",
                "layer_names": ["model.layers.0.self_attn.qkv_proj"],
                "wire_dtypes_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": wire_dtype,
                },
                "edge_lora_dependency_stage_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "attention_input",
                },
            },
        }

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    int8_key = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 3),
        output=torch.zeros(1, 5, 4),
        metadata=metadata_for("int8"),
        group_id="layer0_attn",
    )
    int4_key = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 3),
        output=torch.zeros(1, 5, 4),
        metadata=metadata_for("int4"),
        group_id="layer0_attn",
    )
    larger_shape_key = provider.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 9, 3),
        output=torch.zeros(1, 9, 4),
        metadata=metadata_for("int8"),
        group_id="layer0_attn",
    )

    assert int8_key.batch_key != int4_key.batch_key
    assert int8_key.batch_key != larger_shape_key.batch_key


@pytest.mark.skip_global_cleanup
def test_layer_routed_ready_group_key_delegates_to_layer_provider():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider:
        config_key = ("dummy", )

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

    routed = LayerRoutedEdgeLoRAResidualProvider({
        "model.layers.0.self_attn.qkv_proj": DummyProvider(),
    })

    key = routed.ready_group_key(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )

    assert key is not None
    assert key.group_id == "layer0_attn"
    assert key.layer_name == "model.layers.0.self_attn.qkv_proj"


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_scheduler_flushes_by_batch_key():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupScheduler,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider:

        def __init__(self):
            self.submitted = []

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted.append((items, group_id))
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )

    provider = DummyProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider, max_group_size=2)
    x1 = torch.ones(1, 3)
    x2 = torch.full((1, 3), 2.0)
    output = torch.zeros(1, 4)

    first = scheduler.enqueue(
        layer=DummyLayer(),
        x=x1,
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    second = scheduler.enqueue(
        layer=DummyLayer(),
        x=x2,
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )

    assert first is None
    assert second is not None
    assert second.group_id == "layer0_attn"
    assert scheduler.pending_count() == 0
    assert len(provider.submitted) == 1
    submitted_items, submitted_group_id = provider.submitted[0]
    assert submitted_group_id == "layer0_attn"
    assert len(submitted_items) == 2
    assert torch.equal(submitted_items[0]["x"], x1)
    assert torch.equal(submitted_items[1]["x"], x2)


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_scheduler_cross_request_returns_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupScheduler,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider:

        def __init__(self):
            self.submitted = []

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted.append((items, group_id))
            raise AssertionError("cross-request batch must not use grouped submit")

    provider = DummyProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider, max_group_size=2)
    output = torch.zeros(1, 4)

    first = scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    second = scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.full((1, 3), 2.0),
        output=output,
        metadata={"req_b": {}},
        group_id="layer0_attn",
    )

    assert first is None
    assert isinstance(second, EdgeLoRABatchPlan)
    assert second.is_cross_request is True
    assert second.request_ids == (("req_a", ), ("req_b", ))
    assert len(second.items) == 2
    assert second.batch_key == second.ready_keys[0].batch_key
    assert second.ready_keys[0].batch_key == second.ready_keys[1].batch_key
    assert provider.submitted == []
    assert scheduler.pending_count() == 0


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_submits_same_request_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self):
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {"request_scope_overlap_future": True}
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", ),
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=qkv,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
        ),
        items=({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {"req_a": {}},
        }, ),
        ready_keys=(ready_key, ),
    )
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider()},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )

    batch_future = routed.submit_batch_plan(plan)
    residuals = routed.finish_batch_plan(batch_future)

    assert batch_future.group_id == "layer0_attn"
    assert batch_future.request_ids == ("req_a", )
    assert len(residuals) == 1
    assert residuals[0] is not None


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_rejects_cross_request_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    ready_keys = tuple(
        EdgeLoRAReadyGroupKey(
            group_id="layer0_attn",
            layer_name=qkv,
            request_ids=(request_id, ),
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
        )
        for request_id in ("req_a", "req_b")
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {request_id: {}},
        } for request_id in ("req_a", "req_b")),
        ready_keys=ready_keys,
    )
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider()},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="fused provider"):
        routed.submit_batch_plan(plan)


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_forwards_batch_plan_to_child():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            output_flat = kwargs["output_flat"]
            values = torch.arange(
                output_flat.numel(),
                dtype=output_flat.dtype,
                device=output_flat.device,
            ).reshape_as(output_flat)
            return values, {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    request_ids = ("req_a", "req_b")
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": metadata_for(request_id),
        } for request_id in request_ids),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in request_ids
        ),
    )
    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: provider},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )

    batch_future = routed.submit_batch_plan(plan)
    residuals = routed.finish_batch_plan(batch_future)

    assert len(provider.remote_calls) == 1
    assert provider.remote_calls[0]["x_flat"].shape == (2, 3)
    assert provider.remote_calls[0]["output_flat"].shape == (2, 4)
    assert len(residuals) == 2
    assert torch.equal(residuals[0], torch.arange(4).reshape(1, 4))
    assert torch.equal(residuals[1], torch.arange(4, 8).reshape(1, 4))
    assert routed.last_meta["request_scope_batch_plan"] is True
    assert routed.last_meta["batch_plan_cross_request"] is True
    assert routed.last_meta["edge_lora_provider_group_id"] == "layer0_attn"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_submits_batch_plan_as_single_remote_call():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            output_flat = kwargs["output_flat"]
            values = torch.arange(
                output_flat.numel(),
                dtype=output_flat.dtype,
                device=output_flat.device,
            ).reshape_as(output_flat)
            return values, {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    request_ids = ("req_a", "req_b")
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": metadata_for(request_id),
        } for request_id in request_ids),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in request_ids
        ),
    )
    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    batch_future = provider.submit_batch_plan(plan)
    residuals = provider.finish_batch_plan(batch_future)

    assert len(provider.remote_calls) == 1
    assert provider.remote_calls[0]["x_flat"].shape == (2, 3)
    assert provider.remote_calls[0]["output_flat"].shape == (2, 4)
    assert provider.remote_calls[0]["wire_dtype"] == "int8"
    assert provider.remote_calls[0]["adapter_identity"] == "adapter_a"
    assert len(residuals) == 2
    assert torch.equal(residuals[0], torch.arange(4).reshape(1, 4))
    assert torch.equal(residuals[1], torch.arange(4, 8).reshape(1, 4))
    assert provider.last_meta["request_scope_batch_plan"] is True
    assert provider.last_meta["batch_plan_cross_request"] is True
    assert provider.last_meta[
        "request_scope_batch_plan_cache_policy"] == (
            "execute_only_no_activation_cache")
    assert provider.last_meta["batch_plan_activation_cache_read"] is False
    assert provider.last_meta["batch_plan_activation_cache_write"] is False
    assert provider._stale_cached_deltas == {}
    assert provider.last_meta["batch_plan_request_ids"] == [
        ["req_a"],
        ["req_b"],
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_traces_batch_plan_remote_call(monkeypatch,
                                                          tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    trace_path = tmp_path / "provider.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL", str(trace_path))

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def _request_remote_delta(self, **kwargs):
            output_flat = kwargs["output_flat"]
            return torch.ones_like(output_flat), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    request_ids = ("req_a", "req_b")
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": metadata_for(request_id),
        } for request_id in request_ids),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in request_ids
        ),
    )
    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    provider.submit_batch_plan(plan)

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["layer_name"] == "__edge_lora_residual_batch_plan__"
    assert rows[0]["request_scope_batch_plan"] is True
    assert rows[0]["batch_plan_item_count"] == 2
    assert rows[0]["batch_plan_cross_request"] is True
    assert rows[0]["request_scope_batch_plan_cache_policy"] == (
        "execute_only_no_activation_cache")
    assert rows[0]["batch_plan_activation_cache_read"] is False
    assert rows[0]["batch_plan_activation_cache_write"] is False
    assert rows[0]["batch_plan_request_ids"] == [["req_a"], ["req_b"]]
    assert rows[0]["batch_plan_row_counts"] == [1, 1]
    assert rows[0]["batch_plan_total_rows"] == 2
    assert rows[0]["batch_plan_unique_request_count"] == 2
    assert rows[0]["request_payload_bytes"] == 10
    assert rows[0]["response_payload_bytes"] == 20


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_rejects_batch_plan_mismatched_dtype():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    def metadata_for(request_id: str, dtype: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: dtype},
            },
        }

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=(
            {
                "layer": DummyLayer(),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": metadata_for("req_a", "int8"),
            },
            {
                "layer": DummyLayer(),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": metadata_for("req_b", "int4"),
            },
        ),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype=dtype,
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id, dtype in (("req_a", "int8"), ("req_b", "int4"))
        ),
    )
    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="wire dtype"):
        provider.submit_batch_plan(plan)


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_provider_preserves_item_order():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanProvider,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualFuture,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:

        def __init__(self):
            self.submitted_request_ids = []

        def submit_request_scope_residual(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            self.submitted_request_ids.append(request_id)
            future = concurrent.futures.Future()
            value = 1.0 if request_id == "req_a" else 2.0
            future.set_result(torch.full_like(kwargs["output"], value))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {request_id: {}},
        } for request_id in ("req_a", "req_b")),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in ("req_a", "req_b")
        ),
    )
    provider = DummyProvider()
    batch_provider = EdgeLoRABatchPlanProvider(provider)

    batch_future = batch_provider.submit_batch_plan(plan)
    residuals = batch_provider.finish_batch_plan(batch_future)

    assert batch_future.plan is plan
    assert plan.is_cross_request is True
    assert provider.submitted_request_ids == ["req_a", "req_b"]
    assert len(residuals) == 2
    assert torch.equal(residuals[0], torch.ones(1, 4))
    assert torch.equal(residuals[1], torch.full((1, 4), 2.0))
    assert batch_provider.last_meta is not None
    assert batch_provider.last_meta["edge_lora_batch_plan"] is True
    assert batch_provider.last_meta["edge_lora_batch_plan_cross_request"] is True
    assert batch_provider.last_meta["edge_lora_batch_plan_size"] == 2
    assert batch_provider.last_meta[
        "edge_lora_batch_plan_unique_request_ids"] == ["req_a", "req_b"]
    assert batch_provider.last_meta[
        "edge_lora_batch_plan_unique_request_count"] == 2
    assert batch_provider.last_meta[
        "edge_lora_batch_plan_result_count"] == 2
    assert 0.0 <= batch_provider.last_meta["provider_hidden_fraction"] <= 1.0


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_provider_traces_summary(monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanProvider,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualFuture,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    trace_path = tmp_path / "provider.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL", str(trace_path))

    class DummyProvider:

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {request_id: {}},
        } for request_id in ("req_a", "req_b")),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in ("req_a", "req_b")
        ),
    )
    batch_provider = EdgeLoRABatchPlanProvider(DummyProvider())

    batch_future = batch_provider.submit_batch_plan(plan)
    batch_provider.finish_batch_plan(batch_future)

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["layer_name"] == "__edge_lora_batch_plan__"
    assert rows[0]["provider_port"] is None
    assert rows[0]["edge_lora_batch_plan_size"] == 2
    assert rows[0]["edge_lora_batch_plan_unique_request_ids"] == [
        "req_a",
        "req_b",
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_provider_requires_all_items():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanProvider,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualFuture,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:

        def submit_request_scope_residual(self, **kwargs):
            if "req_b" in kwargs["metadata"]:
                return None
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=tuple({
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {request_id: {}},
        } for request_id in ("req_a", "req_b")),
        ready_keys=tuple(
            EdgeLoRAReadyGroupKey(
                group_id="layer0_attn",
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=(1, 4),
                dependency_stage="attention_input",
            )
            for request_id in ("req_a", "req_b")
        ),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="all items"):
        EdgeLoRABatchPlanProvider(DummyProvider()).submit_batch_plan(plan)


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_runtime_submits_and_finishes_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanProvider,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupRuntime,
        EdgeLoRAReadyGroupScheduler,
        EdgeLoRAResidualFuture,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            raise AssertionError("cross-request plan must use batch provider")

        def submit_request_scope_residual(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            future = concurrent.futures.Future()
            value = 1.0 if request_id == "req_a" else 2.0
            future.set_result(torch.full_like(kwargs["output"], value))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = DummyProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider, max_group_size=2)
    output = torch.zeros(1, 4)

    scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    ready_output = scheduler.enqueue(
        layer=DummyLayer(),
        x=torch.full((1, 3), 2.0),
        output=output,
        metadata={"req_b": {}},
        group_id="layer0_attn",
    )
    assert isinstance(ready_output, EdgeLoRABatchPlan)

    runtime = EdgeLoRAReadyGroupRuntime(
        provider,
        batch_plan_provider=EdgeLoRABatchPlanProvider(provider),
    )
    futures = runtime.submit_ready_outputs([ready_output])
    results = runtime.finish_ready_outputs(futures)

    assert len(futures) == 1
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.ones(1, 4))
    assert torch.equal(results[0][1], torch.full((1, 4), 2.0))


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_accumulator_batches_cross_request_remote_call():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            output_flat = kwargs["output_flat"]
            values = torch.arange(
                output_flat.numel(),
                dtype=output_flat.dtype,
                device=output_flat.device,
            ).reshape_as(output_flat)
            return values, {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=2,
    )
    output = torch.zeros(1, 4)

    first = accumulator.enqueue(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=output,
        metadata=metadata_for("req_a"),
        group_id="layer0_attn",
    )
    second = accumulator.enqueue(
        layer=DummyLayer(),
        x=torch.full((1, 3), 2.0),
        output=output,
        metadata=metadata_for("req_b"),
        group_id="layer0_attn",
    )
    results = accumulator.finish(second)

    assert first == []
    assert accumulator.pending_count() == 0
    assert len(second) == 1
    assert len(provider.remote_calls) == 1
    assert provider.remote_calls[0]["x_flat"].shape == (2, 3)
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.arange(4).reshape(1, 4))
    assert torch.equal(results[0][1], torch.arange(4, 8).reshape(1, 4))
    assert provider.last_meta["request_scope_batch_plan"] is True
    assert provider.last_meta["batch_plan_cross_request"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_accumulator_flushes_pending_work():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.ones_like(kwargs["output_flat"]), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=8,
    )
    output = torch.zeros(1, 4)

    assert accumulator.enqueue(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=output,
        metadata=metadata_for("req_a"),
        group_id="layer0_attn",
    ) == []
    assert accumulator.pending_count() == 1

    futures = accumulator.flush_submit()
    results = accumulator.finish(futures)

    assert accumulator.pending_count() == 0
    assert len(futures) == 1
    assert len(provider.remote_calls) == 1
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.ones(1, 4))


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_accumulator_flushes_one_dependency_stage():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            stage = "attention_output" if layer_name == out else (
                "attention_input")
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage=stage,
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.ones_like(kwargs["output_flat"]), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str, layer_name: str):
        return {
            request_id: {
                "layer_names": [layer_name],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {layer_name: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=8,
    )
    output = torch.zeros(1, 4)

    accumulator.enqueue(
        layer=layer(qkv),
        x=torch.ones(1, 3),
        output=output,
        metadata=metadata_for("req_a", qkv),
        group_id="layer0_attn",
    )
    accumulator.enqueue(
        layer=layer(out),
        x=torch.ones(1, 4),
        output=output,
        metadata=metadata_for("req_a", out),
        group_id="layer0_attn",
    )

    assert accumulator.pending_count_stage("attention_input") == 1
    assert accumulator.pending_count_stage("attention_output") == 1

    input_futures = accumulator.flush_submit_stage("attention_input")
    input_results = accumulator.finish(input_futures)

    assert len(input_futures) == 1
    assert len(input_results) == 1
    assert len(provider.remote_calls) == 1
    assert accumulator.pending_count_stage("attention_input") == 0
    assert accumulator.pending_count_stage("attention_output") == 1

    output_futures = accumulator.flush_submit_stage("attention_output")
    accumulator.finish(output_futures)

    assert len(provider.remote_calls) == 2
    assert accumulator.pending_count() == 0


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_accumulator_stage_batches_cross_request():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            output_flat = kwargs["output_flat"]
            values = torch.arange(
                output_flat.numel(),
                dtype=output_flat.dtype,
                device=output_flat.device,
            ).reshape_as(output_flat)
            return values, {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=8,
    )
    output = torch.zeros(1, 4)

    for request_id, value in (("req_a", 1.0), ("req_b", 2.0)):
        accumulator.enqueue(
            layer=DummyLayer(),
            x=torch.full((1, 3), value),
            output=output,
            metadata=metadata_for(request_id),
            group_id="layer0_attn",
        )

    futures = accumulator.flush_submit_stage("attention_input")
    results = accumulator.finish(futures)

    assert len(futures) == 1
    assert len(provider.remote_calls) == 1
    assert provider.remote_calls[0]["x_flat"].shape == (2, 3)
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.arange(4).reshape(1, 4))
    assert torch.equal(results[0][1], torch.arange(4, 8).reshape(1, 4))
    assert provider.last_meta["request_scope_batch_plan"] is True
    assert provider.last_meta["batch_plan_cross_request"] is True
    assert provider.last_meta["batch_plan_item_count"] == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_groups_same_request_modules():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self, value):
            self.value = value
            self.last_meta = None

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_request_scope_residual(self, **kwargs):
            from vllm.lora.edge_lora_provider import EdgeLoRAResidualFuture

            future = concurrent.futures.Future()
            future.set_result(torch.full_like(kwargs["output"], self.value))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {"request_scope_overlap_future": True}
            return residual_future.future.result()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: DummyProvider(1.0),
            out: DummyProvider(2.0),
        },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    accumulator.enqueue(
        layer=layer(qkv),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata=metadata,
        group_id="layer0_attn",
    )
    accumulator.enqueue(
        layer=layer(out),
        x=torch.ones(1, 4),
        output=torch.zeros(1, 4),
        metadata=metadata,
        group_id="layer0_attn",
    )

    futures = accumulator.flush_submit_stage("attention_input")
    results = accumulator.finish(futures)

    assert len(futures) == 1
    assert futures[0].stage_batch_plan is True
    assert futures[0].item_ids == (0, 1)
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.full((1, 4), 1.0))
    assert torch.equal(results[0][1], torch.full((1, 4), 2.0))
    assert routed.last_meta["request_scope_stage_batch_plan"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_module_count"] == 2
    assert routed.last_meta[
        "request_scope_stage_batch_plan_layer_names"] == [qkv, out]
    assert routed.last_meta[
        "request_scope_stage_batch_plan_request_ids"] == ["req_a"]
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == "routed_child_futures"
    assert routed.last_meta["request_scope_stage_batch_plan_fused"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_single_external_frame"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_proxy_coalesced"] is False
    assert routed.last_meta["request_scope_stage_batch_plan_cuda_fused"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution_kind"] == "child_futures"
    assert routed.last_meta["grouped_future_count"] == 2
    assert routed.last_meta["grouped_layer_names"] == [qkv, out]
    assert routed.last_meta["edge_lora_provider_group_id"] == "layer0_attn"


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_prefers_fused_provider_hook():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchFuture,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupRuntime,
        EdgeLoRAReadyGroupScheduler,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FusedProvider:

        def __init__(self):
            self.stage_submitted = None
            self.stage_finished = None
            self.batch_submit_called = False
            self.batch_finish_called = False

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=("req_a", ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_stage_batch_plan(self, plan):
            self.stage_submitted = plan
            return EdgeLoRABatchFuture(
                plan=plan,
                futures=(),
                provider_start_s=time.perf_counter(),
                residuals=(
                    torch.full((1, 4), 1.0),
                    torch.full((1, 4), 2.0),
                ),
                provider_meta={
                    "request_scope_stage_batch_plan": True,
                    "request_scope_stage_batch_plan_execution":
                    "fused_provider",
                    "request_scope_stage_batch_plan_fused": True,
                    "multi_module_plan_module_count": len(plan.plans),
                    "multi_module_plan_segment_count":
                    len(plan.segment_descriptors),
                    "multi_module_plan_segments":
                    list(plan.segment_descriptors),
                },
            )

        def finish_stage_batch_plan(self, future):
            self.stage_finished = future
            return future.residuals

        def submit_batch_plan(self, plan):
            self.batch_submit_called = True
            raise AssertionError("stage plan should use fused submit hook")

        def finish_batch_plan(self, future):
            self.batch_finish_called = True
            raise AssertionError("stage plan should use fused finish hook")

    provider = FusedProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(
        provider,
        max_group_size=0,
        force_batch_plan=True,
    )
    runtime = EdgeLoRAReadyGroupRuntime(provider)
    metadata = {"req_a": {}}

    for prefix, width in ((qkv, 3), (out, 4)):
        scheduler.enqueue(
            layer=layer(prefix),
            x=torch.ones(1, width),
            output=torch.zeros(1, 4),
            metadata=metadata,
            group_id="layer0_attn",
            defer_until_finish=True,
        )

    outputs = []
    plans = []
    for key in scheduler.pending_keys():
        plans.append(scheduler.flush_key(key))
    assert all(isinstance(plan, EdgeLoRABatchPlan) for plan in plans)
    from vllm.lora.edge_lora_provider import EdgeLoRAStageBatchPlan

    stage_plan = EdgeLoRAStageBatchPlan(
        group_id="layer0_attn",
        dependency_stage="attention_input",
        plans=tuple(plans),
    )
    outputs.extend(runtime.submit_ready_outputs([stage_plan]))
    results = runtime.finish_ready_outputs(outputs)

    assert provider.stage_submitted is stage_plan
    assert provider.stage_finished is outputs[0]
    assert provider.batch_submit_called is False
    assert provider.batch_finish_called is False
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.full((1, 4), 1.0))
    assert torch.equal(results[0][1], torch.full((1, 4), 2.0))
    assert provider.last_meta[
        "request_scope_stage_batch_plan_execution"] == "fused_provider"
    assert provider.last_meta["request_scope_stage_batch_plan_fused"] is True
    assert provider.last_meta["multi_module_plan_segment_count"] == 2
    assert provider.last_meta["multi_module_plan_segments"][0]["layer_name"] == qkv
    assert provider.last_meta["multi_module_plan_segments"][1]["layer_name"] == out
    assert provider.last_meta["multi_module_plan_segments"][0]["x_width"] == 3
    assert provider.last_meta["multi_module_plan_segments"][1]["x_width"] == 4


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_uses_coalesced_proxy_provider():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FakeSocket:
        closed = False

        def setsockopt(self, *args):
            del args

        def close(self):
            self.closed = True

    fake_sock = FakeSocket()
    sent_frames = []
    create_calls = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9999)
        assert timeout == 3.0
        create_calls.append((address, timeout))
        return fake_sock

    def fake_send_frame(sock, request_id, payload):
        assert sock is fake_sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        assert sock is fake_sock
        request_id, payload = sent_frames[-1]
        assert request_id == 1
        offset = 0
        segment_count, offset = edge_provider._read_u64(payload, offset)
        body_parts = []
        edge_provider._append_u64(body_parts, segment_count)
        for _ in range(segment_count):
            port, offset = edge_provider._read_u64(payload, offset)
            payload_size, offset = edge_provider._read_u64(payload, offset)
            worker_payload = payload[offset:offset + payload_size]
            offset += payload_size
            fields = edge_provider.struct.unpack("!QQQQQQ", worker_payload[:48])
            rows = int(fields[2]) * int(fields[3])
            dtype_id = int(fields[4])
            out_features = int(fields[5])
            assert dtype_id == 0
            delta = torch.full((rows, out_features),
                               float(port - 8999),
                               dtype=torch.float16).numpy().tobytes()
            worker_meta = {
                "backend": "fake_worker",
                "provider_roundtrip_ms": float(port - 8990),
            }
            worker_meta_bytes = json.dumps(worker_meta).encode("utf-8")
            worker_response = (
                edge_provider.HEADER.pack(len(worker_meta_bytes), len(delta))
                + worker_meta_bytes
                + delta
            )
            edge_provider._append_u64(body_parts, int(port))
            edge_provider._append_u64(body_parts, len(worker_response))
            body_parts.append(worker_response)
        body = b"".join(body_parts)
        proxy_meta = {
            "backend": "fake_coalesced_proxy",
            "segment_count": int(segment_count),
        }
        proxy_meta_bytes = json.dumps(proxy_meta).encode("utf-8")
        response = (
            edge_provider.HEADER.pack(len(proxy_meta_bytes), len(body))
            + proxy_meta_bytes
            + body
        )
        return request_id, response

    providers = {
        qkv: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9001,
            rank=1,
            dtype="fp16",
        ),
        out: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9002,
            rank=1,
            dtype="fp16",
        ),
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        providers,
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "coalesced_host": "127.0.0.1",
                "coalesced_port": 9999,
                "coalesced_timeout_s": 3.0,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        def run_once():
            accumulator.enqueue(
                layer=layer(qkv),
                x=torch.ones(1, 2),
                output=torch.zeros(1, 2),
                metadata=metadata,
                group_id="layer0_attn",
            )
            accumulator.enqueue(
                layer=layer(out),
                x=torch.ones(1, 2),
                output=torch.zeros(1, 3),
                metadata=metadata,
                group_id="layer0_attn",
            )
            futures = accumulator.flush_submit_stage("attention_input")
            return futures, accumulator.finish(futures)

        futures, results = run_once()
        second_futures, second_results = run_once()
        assert len(second_futures) == 1
        assert len(second_results) == 1
        assert [frame[0] for frame in sent_frames] == [1, 1]
        assert create_calls == [(("127.0.0.1", 9999), 3.0)]
        routed.close()
        assert sent_frames[-1] == (0, b"")
        assert fake_sock.closed is True

    assert len(futures) == 1
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.full((1, 2), 2.0))
    assert torch.equal(results[0][1], torch.full((1, 3), 3.0))
    assert sent_frames[0][0] == 1
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == (
            "coalesced_proxy_provider")
    assert routed.last_meta["request_scope_stage_batch_plan_fused"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_single_external_frame"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_proxy_coalesced"] is True
    assert routed.last_meta["request_scope_stage_batch_plan_cuda_fused"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution_kind"] == "single_frame_proxy"
    assert routed.last_meta["coalesced_stage_persistent_socket"] is True
    assert routed.last_meta["coalesced_stage_segment_count"] == 2
    assert routed.last_meta["coalesced_stage_proxy_port"] == 9999
    assert routed.last_meta["coalesced_stage_proxy_meta"]["segment_count"] == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_coalesced_stage_submit_overlaps_until_finish():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FakeSocket:
        closed = False

        def setsockopt(self, *args):
            del args

        def close(self):
            self.closed = True

    fake_sock = FakeSocket()
    sent_frames = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9998)
        assert timeout == 3.0
        return fake_sock

    def fake_send_frame(sock, request_id, payload):
        assert sock is fake_sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        assert sock is fake_sock
        time.sleep(0.05)
        request_id, payload = sent_frames[-1]
        offset = 0
        segment_count, offset = edge_provider._read_u64(payload, offset)
        body_parts = []
        edge_provider._append_u64(body_parts, segment_count)
        for _ in range(segment_count):
            port, offset = edge_provider._read_u64(payload, offset)
            payload_size, offset = edge_provider._read_u64(payload, offset)
            worker_payload = payload[offset:offset + payload_size]
            offset += payload_size
            fields = edge_provider.struct.unpack("!QQQQQQ", worker_payload[:48])
            rows = int(fields[2]) * int(fields[3])
            dtype_id = int(fields[4])
            out_features = int(fields[5])
            assert dtype_id == 0
            delta = torch.full((rows, out_features),
                               float(port - 8999),
                               dtype=torch.float16).numpy().tobytes()
            worker_meta = {
                "backend": "fake_worker",
                "provider_roundtrip_ms": float(port - 8990),
            }
            worker_meta_bytes = json.dumps(worker_meta).encode("utf-8")
            worker_response = (
                edge_provider.HEADER.pack(len(worker_meta_bytes), len(delta))
                + worker_meta_bytes
                + delta
            )
            edge_provider._append_u64(body_parts, int(port))
            edge_provider._append_u64(body_parts, len(worker_response))
            body_parts.append(worker_response)
        body = b"".join(body_parts)
        proxy_meta = {
            "backend": "fake_coalesced_proxy",
            "segment_count": int(segment_count),
        }
        proxy_meta_bytes = json.dumps(proxy_meta).encode("utf-8")
        response = (
            edge_provider.HEADER.pack(len(proxy_meta_bytes), len(body))
            + proxy_meta_bytes
            + body
        )
        return request_id, response

    providers = {
        qkv: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9001,
            rank=1,
            dtype="fp16",
        ),
        out: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9002,
            rank=1,
            dtype="fp16",
        ),
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        providers,
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "coalesced_host": "127.0.0.1",
                "coalesced_port": 9998,
                "coalesced_timeout_s": 3.0,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        accumulator.enqueue(
            layer=layer(qkv),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 2, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        accumulator.enqueue(
            layer=layer(out),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 3, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )

        submit_start = time.perf_counter()
        futures = accumulator.flush_submit_stage("attention_input")
        submit_ms = (time.perf_counter() - submit_start) * 1000.0
        assert len(futures) == 1
        assert submit_ms < 30.0

        results = accumulator.finish(futures)

    assert torch.equal(results[0][0], torch.full((1, 2), 2.0,
                                                dtype=torch.float16))
    assert torch.equal(results[0][1], torch.full((1, 3), 3.0,
                                                dtype=torch.float16))
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == (
            "coalesced_proxy_provider")
    assert routed.last_meta[
        "request_scope_stage_batch_overlap_future"] is True
    assert routed.last_meta["provider_hidden_ms"] > 0.0
    assert routed.last_meta["provider_hidden_fraction"] > 0.0


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_uses_stage_batch_worker():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FakeSocket:
        closed = False

        def setsockopt(self, *args):
            del args

        def close(self):
            self.closed = True

    fake_sock = FakeSocket()
    sent_frames = []
    create_calls = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9777)
        assert timeout == 4.0
        create_calls.append((address, timeout))
        return fake_sock

    def fake_send_frame(sock, request_id, payload):
        assert sock is fake_sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        assert sock is fake_sock
        request_id, request_frame = sent_frames[-1]
        request_meta, request_segments = (
            edge_provider.parse_stage_batch_worker_request(request_frame))
        assert request_meta["request_type"] == "edge_lora_stage_batch_v1"
        assert request_meta["segment_count"] == 2
        assert request_meta["cache_policy"] == (
            "execute_only_no_activation_cache")
        assert request_segments[0]["rank"] == 1
        assert request_segments[0]["block_size"] == 1
        assert request_segments[0]["worker_host"] == "127.0.0.1"
        assert request_segments[0]["worker_port"] == 9001
        assert request_segments[1]["rank"] == 1
        assert request_segments[1]["block_size"] == 1
        assert request_segments[1]["worker_host"] == "127.0.0.1"
        assert request_segments[1]["worker_port"] == 9002
        response_segments = []
        for segment in request_segments:
            response_segments.append({
                **segment,
                "delta_payload": torch.full(
                    tuple(segment["output_shape"]),
                    float(segment["segment_index"] + 1),
                    dtype=torch.float16,
                ).numpy().tobytes(),
            })
        response_frame = edge_provider.encode_stage_batch_worker_response(
            request_meta,
            response_segments,
            worker_meta={
                "backend": "fake_stage_batch_worker",
                "cuda_fused": True,
            },
        )
        return request_id, response_frame

    providers = {
        qkv: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9001,
            rank=1,
            dtype="fp16",
        ),
        out: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9002,
            rank=1,
            dtype="fp16",
        ),
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        providers,
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9777,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        def run_once():
            accumulator.enqueue(
                layer=layer(qkv),
                x=torch.ones(1, 2),
                output=torch.zeros(1, 2, dtype=torch.float16),
                metadata=metadata,
                group_id="layer0_attn",
            )
            accumulator.enqueue(
                layer=layer(out),
                x=torch.ones(1, 2),
                output=torch.zeros(1, 3, dtype=torch.float16),
                metadata=metadata,
                group_id="layer0_attn",
            )
            futures = accumulator.flush_submit_stage("attention_input")
            return futures, accumulator.finish(futures)

        futures, results = run_once()
        second_futures, second_results = run_once()
        assert len(second_futures) == 1
        assert len(second_results) == 1
        assert [frame[0] for frame in sent_frames] == [1, 1]
        assert create_calls == [(("127.0.0.1", 9777), 4.0)]
        routed.close()
        assert sent_frames[-1] == (0, b"")
        assert fake_sock.closed is True

    assert len(futures) == 1
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.full((1, 2), 1.0,
                                                dtype=torch.float16))
    assert torch.equal(results[0][1], torch.full((1, 3), 2.0,
                                                dtype=torch.float16))
    assert sent_frames[0][0] == 1
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == "stage_batch_worker"
    assert routed.last_meta["request_scope_stage_batch_plan_fused"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_single_external_frame"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_proxy_coalesced"] is False
    assert routed.last_meta["request_scope_stage_batch_plan_cuda_fused"] is True
    assert routed.last_meta["stage_batch_worker_port"] == 9777
    assert routed.last_meta["stage_batch_worker_persistent_socket"] is True
    assert routed.last_meta["stage_batch_worker_segment_count"] == 2
    assert routed.last_meta[
        "request_scope_stage_batch_response_decoded"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_response_layer_names"] == [qkv, out]
    assert routed.last_meta[
        "request_scope_stage_batch_response_cache_policy"] == (
            "execute_only_no_activation_cache")
    assert routed.last_meta[
        "stage_batch_response_worker_meta"]["backend"] == (
            "fake_stage_batch_worker")


@pytest.mark.skip_global_cleanup
def test_edge_lora_single_segment_stage_batch_uses_stage_batch_worker():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class FakeSocket:
        payload = b""

        def setsockopt(self, *args):
            del args

        def close(self):
            pass

    fake_sock = FakeSocket()
    sent_frames = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9776)
        assert timeout == 4.0
        return fake_sock

    def fake_send_frame(sock, request_id, payload):
        assert sock is fake_sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        assert sock is fake_sock
        request_id, request_frame = sent_frames[-1]
        request_meta, request_segments = (
            edge_provider.parse_stage_batch_worker_request(request_frame))
        assert request_meta["segment_count"] == 1
        assert request_meta["dependency_stage"] == "attention_input"
        response_frame = edge_provider.encode_stage_batch_worker_response(
            request_meta,
            [{
                **request_segments[0],
                "delta_payload": torch.full(
                    tuple(request_segments[0]["output_shape"]),
                    3.0,
                    dtype=torch.float16,
                ).numpy().tobytes(),
            }],
            worker_meta={
                "backend": "fake_stage_batch_worker",
                "cuda_fused": True,
            },
        )
        return request_id, response_frame

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: EdgeLoRAResidualProvider(
                host="127.0.0.1",
                port=9001,
                rank=1,
                dtype="fp16",
            ),
        },
        provider_groups={
            "layer0_full__attention_input": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "dependency_stage_count": 1,
                "stage_batch_safe": True,
                "request_scope_only": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9776,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={qkv: "layer0_full__attention_input"},
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=4,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        accumulator.scheduler.enqueue_pending(
            layer=DummyLayer(),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 2, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_full__attention_input",
        )
        futures = accumulator.flush_submit_stage("attention_input")
        results = accumulator.finish(futures)

    assert len(futures) == 1
    assert futures[0].plan.item_ids == (0, )
    assert torch.equal(results[0][0], torch.full((1, 2),
                                                3.0,
                                                dtype=torch.float16))
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == "stage_batch_worker"
    assert routed.last_meta["request_scope_stage_batch_plan_fused"] is True
    assert routed.last_meta["stage_batch_worker_segment_count"] == 1
    assert routed.last_meta[
        "edge_lora_provider_group_id"] == "layer0_full__attention_input"


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_splits_large_item_by_row_cap():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class FakeSocket:

        def setsockopt(self, *args):
            del args

        def close(self):
            pass

    sent_frames = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9781)
        assert timeout == 4.0
        return FakeSocket()

    def fake_send_frame(sock, request_id, payload):
        assert request_id == 1
        sock.payload = payload
        sent_frames.append(payload)

    def fake_recv_frame(sock):
        request_meta, request_segments = (
            edge_provider.parse_stage_batch_worker_request(sock.payload))
        assert request_meta["segment_count"] == 1
        assert request_segments[0]["x_shape"] == [1, 2]
        assert request_segments[0]["output_shape"] == [1, 3]
        activation = torch.frombuffer(
            bytearray(request_segments[0]["activation_payload"]),
            dtype=torch.float16,
        )
        value = float(activation[0])
        response_frame = edge_provider.encode_stage_batch_worker_response(
            request_meta,
            [{
                **request_segments[0],
                "delta_payload": torch.full(
                    (1, 3),
                    value,
                    dtype=torch.float16,
                ).numpy().tobytes(),
            }],
            worker_meta={
                "backend": "fake_stage_batch_worker",
                "cuda_fused": True,
            },
        )
        return 1, response_frame

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: EdgeLoRAResidualProvider(
                host="127.0.0.1",
                port=9001,
                rank=1,
                dtype="fp16",
            ),
        },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "dependency_stage_count": 1,
                "request_scope_only": True,
                "stage_batch_safe": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9781,
                "stage_batch_timeout_s": 4.0,
                "stage_batch_max_rows": 1,
                "stage_batch_parallel_subframes": True,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=4,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        accumulator.scheduler.enqueue_pending(
            layer=DummyLayer(),
            x=torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
            output=torch.zeros(2, 3, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        futures = accumulator.flush_submit_stage("attention_input")
        results = accumulator.finish(futures)

    assert len(sent_frames) == 2
    assert len(results) == 1
    expected = torch.tensor([[1.0, 1.0, 1.0],
                             [2.0, 2.0, 2.0]], dtype=torch.float16)
    assert torch.equal(results[0][0], expected)
    assert routed.last_meta["stage_batch_worker_capped"] is True
    assert routed.last_meta["stage_batch_worker_parallel_subframes"] is True
    assert routed.last_meta["stage_batch_worker_subframe_count"] == 2
    assert routed.last_meta["stage_batch_worker_subframe_row_counts"] == [1, 1]
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution_kind"] == (
            "stage_batch_worker_capped")


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_worker_submit_overlaps_until_finish():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FakeSocket:
        closed = False

        def setsockopt(self, *args):
            del args

        def close(self):
            self.closed = True

    fake_sock = FakeSocket()
    sent_frames = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9778)
        assert timeout == 4.0
        return fake_sock

    def fake_send_frame(sock, request_id, payload):
        assert sock is fake_sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        assert sock is fake_sock
        time.sleep(0.05)
        request_id, request_frame = sent_frames[-1]
        request_meta, request_segments = (
            edge_provider.parse_stage_batch_worker_request(request_frame))
        response_segments = []
        for segment in request_segments:
            response_segments.append({
                **segment,
                "delta_payload": torch.full(
                    tuple(segment["output_shape"]),
                    float(segment["segment_index"] + 1),
                    dtype=torch.float16,
                ).numpy().tobytes(),
            })
        response_frame = edge_provider.encode_stage_batch_worker_response(
            request_meta,
            response_segments,
            worker_meta={
                "backend": "fake_stage_batch_worker",
                "cuda_fused": False,
            },
        )
        return request_id, response_frame

    providers = {
        qkv: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9001,
            rank=1,
            dtype="fp16",
        ),
        out: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9002,
            rank=1,
            dtype="fp16",
        ),
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        providers,
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9778,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        accumulator.enqueue(
            layer=layer(qkv),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 2, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        accumulator.enqueue(
            layer=layer(out),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 3, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )

        submit_start = time.perf_counter()
        futures = accumulator.flush_submit_stage("attention_input")
        submit_ms = (time.perf_counter() - submit_start) * 1000.0
        assert len(futures) == 1
        assert submit_ms < 30.0

        results = accumulator.finish(futures)

    assert torch.equal(results[0][0], torch.full((1, 2), 1.0,
                                                dtype=torch.float16))
    assert torch.equal(results[0][1], torch.full((1, 3), 2.0,
                                                dtype=torch.float16))
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == "stage_batch_worker"
    assert routed.last_meta[
        "request_scope_stage_batch_overlap_future"] is True
    assert routed.last_meta["provider_hidden_ms"] > 0.0
    assert routed.last_meta["provider_hidden_fraction"] > 0.0


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_payload_build_runs_after_submit(monkeypatch):
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class FakeSocket:

        def setsockopt(self, *args):
            del args

        def close(self):
            pass

    build_started = concurrent.futures.Future()
    release_build = concurrent.futures.Future()
    original_build = edge_provider.build_stage_batch_payload

    def delayed_build(*args, **kwargs):
        build_started.set_result(True)
        release_build.result(timeout=2.0)
        return original_build(*args, **kwargs)

    sent_frames = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9778)
        assert timeout == 4.0
        return FakeSocket()

    def fake_send_frame(sock, request_id, payload):
        del sock
        sent_frames.append((request_id, payload))

    def fake_recv_frame(sock):
        del sock
        request_id, request_frame = sent_frames[-1]
        request_meta, request_segments = (
            edge_provider.parse_stage_batch_worker_request(request_frame))
        response_segments = []
        for segment in request_segments:
            response_segments.append({
                **segment,
                "delta_payload": torch.ones(
                    tuple(segment["output_shape"]),
                    dtype=torch.float16,
                ).numpy().tobytes(),
            })
        response_frame = edge_provider.encode_stage_batch_worker_response(
            request_meta,
            response_segments,
            worker_meta={"backend": "fake_stage_batch_worker"},
        )
        return request_id, response_frame, 0.1, 0.2

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=9001,
        rank=1,
        dtype="fp16",
    )
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: provider},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "stage_batch_safe": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9778,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame_timed",
                         side_effect=fake_recv_frame), \
            patch.object(edge_provider, "build_stage_batch_payload",
                         side_effect=delayed_build):
        accumulator.enqueue(
            layer=DummyLayer(),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 2, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )

        submit_start = time.perf_counter()
        futures = accumulator.flush_submit_stage("attention_input")
        submit_ms = (time.perf_counter() - submit_start) * 1000.0

        assert len(futures) == 1
        assert submit_ms < 30.0
        assert build_started.result(timeout=2.0) is True

        release_build.set_result(True)
        results = accumulator.finish(futures)

    assert torch.equal(results[0][0], torch.ones(1, 2, dtype=torch.float16))
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution"] == "stage_batch_worker"
    assert routed.last_meta["stage_batch_worker_payload_build_ms"] > 0.0
    assert routed.last_meta["stage_batch_worker_request_encode_ms"] >= 0.0
    assert routed.last_meta["stage_batch_worker_socket_connect_ms"] >= 0.0
    assert routed.last_meta["stage_batch_worker_socket_send_ms"] >= 0.0
    assert routed.last_meta["stage_batch_worker_socket_recv_ms"] >= 0.0
    assert routed.last_meta[
        "stage_batch_worker_socket_recv_header_ms"] >= 0.0
    assert routed.last_meta[
        "stage_batch_worker_socket_recv_payload_ms"] >= 0.0
    assert routed.last_meta[
        "stage_batch_worker_response_parse_decode_ms"] >= 0.0


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_future_timeout_falls_back_to_skip_residual():
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class FakeSocket:

        def setsockopt(self, *args):
            del args

        def close(self):
            pass

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9779)
        assert timeout == 4.0
        return FakeSocket()

    def fake_send_frame(sock, request_id, payload):
        del sock, request_id, payload

    def fake_recv_frame(sock):
        del sock
        raise TimeoutError("stage worker timed out")

    providers = {
        qkv: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9001,
            rank=1,
            dtype="fp16",
        ),
        out: EdgeLoRAResidualProvider(
            host="127.0.0.1",
            port=9002,
            rank=1,
            dtype="fp16",
        ),
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        providers,
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9779,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        accumulator.enqueue(
            layer=layer(qkv),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 2, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )
        accumulator.enqueue(
            layer=layer(out),
            x=torch.ones(1, 2),
            output=torch.zeros(1, 3, dtype=torch.float16),
            metadata=metadata,
            group_id="layer0_attn",
        )

        futures = accumulator.flush_submit_stage("attention_input")
        results = accumulator.finish(futures)

    assert results == [(None, None)]
    assert routed.last_meta["provider_fallback"] is True
    assert routed.last_meta[
        "provider_fallback_reason"] == "stage_batch_remote_failed"
    assert routed.last_meta["provider_error_type"] == "TimeoutError"
    assert routed.last_meta[
        "request_scope_stage_batch_fallback_skip_residual"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_execution_kind"] == (
            "fallback_skip_residual")
    assert routed.last_meta[
        "request_scope_stage_batch_overlap_future"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_overlap_trace_validator(tmp_path):
    import importlib.util

    validator_path = (
        Path(__file__).parents[2]
        / "multiLora"
        / "experiments"
        / "validate_stage_overlap_trace_20260706.py"
    )
    spec = importlib.util.spec_from_file_location(
        "validate_stage_overlap_trace_20260706",
        validator_path,
    )
    assert spec is not None and spec.loader is not None
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)

    positive_trace = tmp_path / "positive.jsonl"
    positive_trace.write_text(
        json.dumps({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_request_ids": ["req_a"],
            "request_scope_stage_batch_overlap_future": True,
            "provider_hidden_fraction": 0.75,
            "provider_wait_ms": 8.0,
            "provider_ready_ms": 32.0,
            "provider_fallback": False,
        }) + "\n",
        encoding="utf-8",
    )
    negative_trace = tmp_path / "negative.jsonl"
    negative_trace.write_text(
        json.dumps({
            "request_scope_batch_plan": True,
            "provider_roundtrip_ms": 57.0,
        }) + "\n",
        encoding="utf-8",
    )
    cross_request_trace = tmp_path / "cross_request.jsonl"
    cross_request_trace.write_text(
        json.dumps({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_request_ids": ["req_a", "req_b"],
            "request_scope_stage_batch_overlap_future": True,
            "provider_hidden_fraction": 0.75,
            "provider_wait_ms": 8.0,
            "provider_ready_ms": 32.0,
            "provider_fallback": False,
        }) + "\n",
        encoding="utf-8",
    )
    quality_safe_trace = tmp_path / "quality_safe.jsonl"
    quality_safe_trace.write_text(
        json.dumps({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_request_ids": ["req_a"],
            "request_scope_stage_batch_overlap_future": True,
            "provider_hidden_fraction": 0.75,
            "provider_wait_ms": 8.0,
            "provider_ready_ms": 32.0,
            "provider_fallback": False,
            "stage_batch_response_worker_meta": {
                "quality_safe": True,
                "real_weight_segments": 2,
                "segment_count": 2,
            },
        }) + "\n",
        encoding="utf-8",
    )
    unsafe_worker_trace = tmp_path / "unsafe_worker.jsonl"
    unsafe_worker_trace.write_text(
        json.dumps({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_request_ids": ["req_a"],
            "request_scope_stage_batch_overlap_future": True,
            "provider_hidden_fraction": 0.75,
            "provider_wait_ms": 8.0,
            "provider_ready_ms": 32.0,
            "provider_fallback": False,
            "stage_batch_response_worker_meta": {
                "quality_safe": False,
                "real_weight_segments": 0,
                "synthetic_weight_segments": 2,
                "segment_count": 2,
            },
        }) + "\n",
        encoding="utf-8",
    )
    unsafe_dependency_trace = tmp_path / "unsafe_dependency.jsonl"
    unsafe_dependency_trace.write_text(
        json.dumps({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_request_ids": ["req_a"],
            "request_scope_stage_batch_overlap_future": True,
            "provider_hidden_fraction": 0.75,
            "provider_wait_ms": 8.0,
            "provider_ready_ms": 32.0,
            "provider_fallback": False,
            "edge_lora_provider_group_dependency_stages": [
                "attention_input",
                "attention_output",
            ],
            "edge_lora_provider_group_dependency_stage_count": 2,
            "edge_lora_provider_group_stage_batch_safe": False,
        }) + "\n",
        encoding="utf-8",
    )

    class Args:

        def __init__(self,
                     trace,
                     allow_cross_request_stage=False,
                     require_quality_safe_worker=False,
                     allow_cross_dependency_stage_batch=False):
            self.trace = trace
            self.min_stage_rows = 1
            self.min_overlap_coverage = 1.0
            self.min_hidden_fraction = 0.5
            self.max_fallback_rows = 0
            self.allow_fallback = False
            self.max_p95_wait_ms = 20.0
            self.allow_cross_request_stage = allow_cross_request_stage
            self.require_quality_safe_worker = require_quality_safe_worker
            self.allow_cross_dependency_stage_batch = (
                allow_cross_dependency_stage_batch)

    positive = validator.summarize(
        validator.load_jsonl(positive_trace), Args(positive_trace))
    negative = validator.summarize(
        validator.load_jsonl(negative_trace), Args(negative_trace))
    cross_request = validator.summarize(
        validator.load_jsonl(cross_request_trace), Args(cross_request_trace))
    allowed_cross_request = validator.summarize(
        validator.load_jsonl(cross_request_trace),
        Args(cross_request_trace, allow_cross_request_stage=True),
    )
    quality_safe = validator.summarize(
        validator.load_jsonl(quality_safe_trace),
        Args(quality_safe_trace, require_quality_safe_worker=True),
    )
    unsafe_worker = validator.summarize(
        validator.load_jsonl(unsafe_worker_trace),
        Args(unsafe_worker_trace, require_quality_safe_worker=True),
    )
    unsafe_dependency = validator.summarize(
        validator.load_jsonl(unsafe_dependency_trace),
        Args(unsafe_dependency_trace),
    )
    allowed_cross_dependency = validator.summarize(
        validator.load_jsonl(unsafe_dependency_trace),
        Args(
            unsafe_dependency_trace,
            allow_cross_dependency_stage_batch=True,
        ),
    )

    assert positive["status"] == "pass"
    assert positive["counts"]["stage_rows"] == 1
    assert positive["counts"]["cross_request_stage_rows"] == 0
    assert positive["metrics"]["min_hidden_fraction"] == 0.75
    assert negative["status"] == "fail"
    assert negative["pass_conditions"]["has_stage_rows"] is False
    assert negative["pass_conditions"]["has_expected_execution"] is False
    assert cross_request["status"] == "fail"
    assert cross_request["pass_conditions"]["request_scope_only"] is False
    assert cross_request["counts"]["cross_request_stage_rows"] == 1
    assert allowed_cross_request["status"] == "pass"
    assert quality_safe["status"] == "pass"
    assert quality_safe["counts"]["unsafe_worker_rows"] == 0
    assert unsafe_worker["status"] == "fail"
    assert unsafe_worker["pass_conditions"]["quality_safe_worker"] is False
    assert unsafe_worker["counts"]["unsafe_worker_rows"] == 1
    assert unsafe_dependency["status"] == "fail"
    assert unsafe_dependency[
        "pass_conditions"]["dependency_stage_safe"] is False
    assert unsafe_dependency["counts"]["unsafe_dependency_stage_rows"] == 1
    assert allowed_cross_dependency["status"] == "pass"


@pytest.mark.skip_global_cleanup
def test_edge_lora_e2e_provider_trace_validator(tmp_path):
    import importlib.util

    validator_path = (
        Path(__file__).parents[2]
        / "multiLora"
        / "experiments"
        / "validate_e2e_provider_trace_20260706.py"
    )
    spec = importlib.util.spec_from_file_location(
        "validate_e2e_provider_trace_20260706",
        validator_path,
    )
    assert spec is not None and spec.loader is not None
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)

    sync_trace = tmp_path / "sync.jsonl"
    sync_trace.write_text(
        json.dumps({
            "provider_roundtrip_ms": 42.0,
            "provider_request_port": 9180,
            "layer_name": "model.layers.0.self_attn.qkv_proj",
            "cache_scope_reuse_allowed": True,
            "cache_scope": "req_a",
            "stale_residual_reused": False,
        }) + "\n",
        encoding="utf-8",
    )
    weak_overlap_trace = tmp_path / "weak_overlap.jsonl"
    weak_overlap_trace.write_text(
        json.dumps({
            "provider_roundtrip_ms": 42.0,
            "provider_ready_ms": 43.0,
            "provider_wait_ms": 42.8,
            "provider_hidden_fraction": 0.004,
            "request_scope_overlap_future": True,
            "provider_request_port": 9180,
            "layer_name": "model.layers.0.self_attn.qkv_proj",
            "cache_scope": "req_a",
        }) + "\n",
        encoding="utf-8",
    )
    fused_trace = tmp_path / "fused.jsonl"
    fused_trace.write_text(
        json.dumps({
            "provider_roundtrip_ms": 24.0,
            "provider_ready_ms": 60.0,
            "provider_wait_ms": 10.0,
            "provider_hidden_fraction": 0.83,
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_fused": True,
            "request_scope_stage_batch_overlap_future": True,
            "request_scope_stage_batch_plan_request_ids": ["req_a"],
            "provider_request_port": 9220,
            "layer_name": "__edge_lora_grouped_request_scope__",
            "cache_scope": "req_a",
        }) + "\n",
        encoding="utf-8",
    )
    unsafe_trace = tmp_path / "unsafe.jsonl"
    unsafe_trace.write_text(
        json.dumps({
            "provider_roundtrip_ms": 42.0,
            "provider_request_port": 9180,
            "layer_name": "model.layers.0.self_attn.qkv_proj",
            "cache_scope": "req_a|req_b",
            "allow_global_cache_scope": True,
        }) + "\n",
        encoding="utf-8",
    )

    class Args:

        def __init__(self,
                     trace,
                     require_overlap=False,
                     require_effective_overlap=False,
                     require_fused=False,
                     allow_unsafe_scope=False):
            self.trace = trace
            self.min_provider_rows = 1
            self.max_fallback_rows = 0
            self.allow_fallback = False
            self.allow_unsafe_scope = allow_unsafe_scope
            self.require_overlap = require_overlap
            self.require_effective_overlap = require_effective_overlap
            self.min_overlap_rows = 1
            self.min_hidden_fraction = 0.5
            self.require_fused = require_fused
            self.min_fused_rows = 1
            self.max_p95_roundtrip_ms = 0.0
            self.max_p95_wait_ms = 0.0

    sync = validator.summarize(
        validator.load_jsonl(sync_trace), Args(sync_trace))
    sync_need_overlap = validator.summarize(
        validator.load_jsonl(sync_trace),
        Args(sync_trace, require_overlap=True),
    )
    weak_overlap = validator.summarize(
        validator.load_jsonl(weak_overlap_trace),
        Args(
            weak_overlap_trace,
            require_overlap=True,
            require_effective_overlap=True,
        ),
    )
    fused = validator.summarize(
        validator.load_jsonl(fused_trace),
        Args(
            fused_trace,
            require_overlap=True,
            require_effective_overlap=True,
            require_fused=True,
        ),
    )
    unsafe = validator.summarize(
        validator.load_jsonl(unsafe_trace), Args(unsafe_trace))
    allowed_unsafe = validator.summarize(
        validator.load_jsonl(unsafe_trace),
        Args(unsafe_trace, allow_unsafe_scope=True),
    )

    assert sync["status"] == "pass"
    assert sync["counts"]["provider_rows"] == 1
    assert sync_need_overlap["status"] == "fail"
    assert sync_need_overlap["pass_conditions"]["overlap_present"] is False
    assert weak_overlap["status"] == "fail"
    assert weak_overlap["pass_conditions"]["overlap_present"] is True
    assert weak_overlap["pass_conditions"]["overlap_effective"] is False
    assert fused["status"] == "pass"
    assert fused["counts"]["fused_rows"] == 1
    assert unsafe["status"] == "fail"
    assert unsafe["pass_conditions"]["request_scope_safe"] is False
    assert allowed_unsafe["status"] == "pass"


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_does_not_group_cross_request_modules():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self, value):
            self.value = value
            self.last_meta = None

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_request_scope_residual(self, **kwargs):
            from vllm.lora.edge_lora_provider import EdgeLoRAResidualFuture

            future = concurrent.futures.Future()
            future.set_result(torch.full_like(kwargs["output"], self.value))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {"request_scope_overlap_future": True}
            return residual_future.future.result()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: DummyProvider(1.0),
            out: DummyProvider(2.0),
        },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )

    accumulator.enqueue(
        layer=layer(qkv),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    accumulator.enqueue(
        layer=layer(out),
        x=torch.ones(1, 4),
        output=torch.zeros(1, 4),
        metadata={"req_b": {}},
        group_id="layer0_attn",
    )

    futures = accumulator.flush_submit_stage("attention_input")
    results = accumulator.finish(futures)

    assert len(futures) == 2
    assert all(not future.stage_batch_plan for future in futures)
    assert len(results) == 2
    assert torch.equal(results[0][0], torch.full((1, 4), 1.0))
    assert torch.equal(results[1][0], torch.full((1, 4), 2.0))


@pytest.mark.skip_global_cleanup
def test_edge_lora_stage_batch_plan_can_batch_cross_request_when_enabled(
        monkeypatch):
    from vllm.lora import edge_lora_provider as edge_provider
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
        encode_stage_batch_worker_response,
        parse_stage_batch_worker_request,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class Provider(EdgeLoRAResidualProvider):

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="fp16",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

    class FakeSocket:

        def setsockopt(self, *args):
            del args

        def close(self):
            pass

    sent_payloads = []

    def fake_create_connection(address, timeout=None):
        assert address == ("127.0.0.1", 9779)
        assert timeout == 4.0
        return FakeSocket()

    def fake_send_frame(sock, request_id, payload):
        del sock
        assert request_id == 1
        sent_payloads.append(payload)

    def fake_recv_frame(sock):
        del sock
        request_meta, segments = parse_stage_batch_worker_request(
            sent_payloads[-1])
        response_segments = []
        for index, segment in enumerate(segments):
            output_shape = segment["output_shape"]
            delta = torch.full(
                tuple(output_shape),
                float(index + 1),
                dtype=torch.float16,
            )
            response_segments.append({
                "segment_index": index,
                "layer_name": segment["layer_name"],
                "dtype_id": 0,
                "delta_payload": delta.numpy().tobytes(),
            })
        response = encode_stage_batch_worker_response(
            {
                **request_meta,
                "worker_meta": {
                    "backend": "fake_stage_batch_worker",
                    "quality_safe": True,
                    "real_weight_segments": len(segments),
                },
            },
            response_segments,
        )
        return 1, response

    monkeypatch.setenv("VLLM_EDGE_LORA_ALLOW_CROSS_REQUEST_STAGE_BATCH", "1")

    provider = Provider(
        host="127.0.0.1",
        port=9001,
        rank=1,
        dtype="fp16",
    )
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: provider},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "dependency_stage_count": 1,
                "request_scope_only": True,
                "stage_batch_safe": True,
                "stage_batch_host": "127.0.0.1",
                "stage_batch_port": 9779,
                "stage_batch_timeout_s": 4.0,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )
    accumulator = EdgeLoRAReadyGroupAccumulator(
        routed,
        batch_plan_provider=routed,
        max_group_size=8,
    )

    for request_id, value in (("req_a", 1.0), ("req_b", 2.0)):
        accumulator.enqueue(
            layer=layer(qkv),
            x=torch.full((1, 2), value),
            output=torch.zeros(1, 3, dtype=torch.float16),
            metadata={"req_" + request_id[-1]: {}},
            group_id="layer0_attn",
        )

    with patch.object(edge_provider.socket, "create_connection",
                      side_effect=fake_create_connection), \
            patch.object(edge_provider, "_send_frame",
                         side_effect=fake_send_frame), \
            patch.object(edge_provider, "_recv_frame",
                         side_effect=fake_recv_frame):
        futures = accumulator.flush_submit_stage("attention_input")
        results = accumulator.finish(futures)

    assert len(futures) == 1
    assert len(sent_payloads) == 1
    assert len(results) == 1
    assert torch.equal(results[0][0], torch.full((1, 3), 1.0))
    assert torch.equal(results[0][1], torch.full((1, 3), 2.0))
    assert routed.last_meta["request_scope_stage_batch_plan"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_plan_cross_request"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_cross_request_batch_only"] is True
    assert routed.last_meta[
        "request_scope_stage_batch_activation_cache_read"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_activation_cache_write"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_request_ids"] == ["req_a", "req_b"]


@pytest.mark.skip_global_cleanup
def test_edge_lora_accumulator_does_not_create_cross_request_stage_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchFuture,
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class BatchProvider:

        def __init__(self):
            self.submitted_plans = []

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=("req_a", "req_b"),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_batch_plan(self, plan):
            self.submitted_plans.append(plan)
            return EdgeLoRABatchFuture(
                plan=plan,
                futures=(),
                provider_start_s=time.perf_counter(),
                residuals=tuple(torch.zeros_like(item["output"])
                                for item in plan.items),
                provider_meta={
                    "request_scope_batch_plan": True,
                    "batch_plan_cross_request": plan.is_cross_request,
                },
            )

        def finish_batch_plan(self, future):
            return future.residuals

    provider = BatchProvider()
    accumulator = EdgeLoRAReadyGroupAccumulator(
        provider,
        batch_plan_provider=provider,
        max_group_size=8,
    )
    metadata = {
        "req_a": {},
        "req_b": {},
    }
    accumulator.enqueue(
        layer=layer(qkv),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata=metadata,
        group_id="layer0_attn",
    )
    accumulator.enqueue(
        layer=layer(out),
        x=torch.ones(1, 4),
        output=torch.zeros(1, 4),
        metadata=metadata,
        group_id="layer0_attn",
    )

    futures = accumulator.flush_submit_stage("attention_input")
    results = accumulator.finish(futures)

    assert len(futures) == 2
    assert all(isinstance(future, EdgeLoRABatchFuture) for future in futures)
    assert all(not hasattr(future.plan, "plans") for future in futures)
    assert [plan.batch_key.layer_name for plan in provider.submitted_plans] == [
        qkv,
        out,
    ]
    assert all(plan.is_cross_request for plan in provider.submitted_plans)
    assert len(results) == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_request_scope_coordinator_flushes_stage_results():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRARequestScopeCoordinator,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            output_flat = kwargs["output_flat"]
            values = torch.arange(
                output_flat.numel(),
                dtype=output_flat.dtype,
                device=output_flat.device,
            ).reshape_as(output_flat)
            return values, {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {qkv: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    coordinator = EdgeLoRARequestScopeCoordinator(
        EdgeLoRAReadyGroupAccumulator(
            provider,
            batch_plan_provider=provider,
            max_group_size=8,
        ))
    output = torch.zeros(1, 4)

    first_id = coordinator.enqueue_ready(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=output,
        metadata=metadata_for("req_a"),
        group_id="layer0_attn",
    )
    second_id = coordinator.enqueue_ready(
        layer=DummyLayer(),
        x=torch.full((1, 3), 2.0),
        output=output,
        metadata=metadata_for("req_b"),
        group_id="layer0_attn",
    )

    assert coordinator.pending_count_stage("attention_input") == 2
    assert coordinator.pending_item_count() == 2

    completed = coordinator.flush_stage("attention_input")

    assert completed == [first_id, second_id]
    assert len(provider.remote_calls) == 1
    assert provider.remote_calls[0]["x_flat"].shape == (2, 3)
    assert torch.equal(coordinator.pop_result(first_id),
                       torch.arange(4).reshape(1, 4))
    assert torch.equal(coordinator.pop_result(second_id),
                       torch.arange(4, 8).reshape(1, 4))
    assert coordinator.pending_item_count() == 0


@pytest.mark.skip_global_cleanup
def test_edge_lora_request_scope_coordinator_keeps_later_stage_pending():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupAccumulator,
        EdgeLoRAReadyGroupKey,
        EdgeLoRARequestScopeCoordinator,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            stage = "attention_output" if layer_name == out else (
                "attention_input")
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage=stage,
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.ones_like(kwargs["output_flat"]), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str, layer_name: str):
        return {
            request_id: {
                "layer_names": [layer_name],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {layer_name: "int8"},
            },
        }

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    coordinator = EdgeLoRARequestScopeCoordinator(
        EdgeLoRAReadyGroupAccumulator(
            provider,
            batch_plan_provider=provider,
            max_group_size=8,
        ))
    output = torch.zeros(1, 4)

    input_id = coordinator.enqueue_ready(
        layer=layer(qkv),
        x=torch.ones(1, 3),
        output=output,
        metadata=metadata_for("req_a", qkv),
        group_id="layer0_attn",
    )
    output_id = coordinator.enqueue_ready(
        layer=layer(out),
        x=torch.ones(1, 4),
        output=output,
        metadata=metadata_for("req_a", out),
        group_id="layer0_attn",
    )

    completed = coordinator.flush_stage("attention_input")

    assert completed == [input_id]
    assert coordinator.pop_result(input_id) is not None
    assert coordinator.pending_item_count() == 1
    assert coordinator.pop_result(output_id) is None
    assert coordinator.pending_item_count() == 1
    assert len(provider.remote_calls) == 1

    completed = coordinator.flush_stage("attention_output")

    assert completed == [output_id]
    assert coordinator.pop_result(output_id) is not None
    assert coordinator.pending_item_count() == 0
    assert len(provider.remote_calls) == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_hook_request_scope_coordinator_is_forward_scoped(
        monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyPunicaWrapper:
        edge_lora_token_adapter_identities = None
        is_prefill = True

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.ones_like(kwargs["output_flat"]), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    def metadata_for(request_id: str):
        return {
            request_id: {
                "layer_names": [qkv],
                "edge_lora_adapter_identity": "adapter_a",
                "wire_dtypes_by_layer": {
                    qkv: "int8",
                },
                "edge_lora_dependency_stage_by_layer": {
                    qkv: "attention_input",
                },
            },
        }

    def forward_context():
        return ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
        )

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "8")

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    wrapper = DummyPunicaWrapper()
    wrapper.edge_lora_residual_provider = provider
    wrapper.edge_lora_batch_plan_provider = provider
    layer = DummyLayer()
    layer.punica_wrapper = wrapper

    with override_forward_context(forward_context()):
        wrapper.edge_lora_execution_metadata = metadata_for("req_a")
        output = torch.zeros(1, 4)
        future_a = maybe_submit_edge_lora_remote_residual(
            layer,
            torch.ones(1, 3),
            output,
        )
        assert type(future_a).__name__ == "EdgeLoRACoordinatedPendingFuture"
        maybe_finish_edge_lora_remote_residual(layer, torch.ones(1, 3),
                                               output, future_a)
        assert torch.equal(output, torch.ones_like(output))

    with override_forward_context(forward_context()):
        wrapper.edge_lora_execution_metadata = metadata_for("req_b")
        output = torch.zeros(1, 4)
        future_b = maybe_submit_edge_lora_remote_residual(
            layer,
            torch.ones(1, 3),
            output,
        )
        assert type(future_b).__name__ == "EdgeLoRACoordinatedPendingFuture"
        assert future_b.coordinator is not future_a.coordinator
        maybe_finish_edge_lora_remote_residual(layer, torch.ones(1, 3),
                                               output, future_b)
        assert torch.equal(output, torch.ones_like(output))

    assert len(provider.remote_calls) == 2
    assert [call["x_flat"].shape[0] for call in provider.remote_calls] == [1, 1]


@pytest.mark.skip_global_cleanup
def test_edge_lora_hook_waits_for_model_stage_flush(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyPunicaWrapper:
        edge_lora_token_adapter_identities = None
        is_prefill = True

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.full_like(kwargs["output_flat"], 3.0), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    metadata = {
        "req_a": {
            "layer_names": [qkv],
            "edge_lora_adapter_identity": "adapter_a",
            "wire_dtypes_by_layer": {
                qkv: "int8",
            },
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
    )
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "8")

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    wrapper = DummyPunicaWrapper()
    wrapper.edge_lora_execution_metadata = metadata
    wrapper.edge_lora_residual_provider = provider
    wrapper.edge_lora_batch_plan_provider = provider
    layer = DummyLayer()
    layer.punica_wrapper = wrapper
    output = torch.zeros(1, 4)

    with override_forward_context(context):
        future = maybe_submit_edge_lora_remote_residual(
            layer,
            torch.ones(1, 3),
            output,
        )
        assert type(future).__name__ == "EdgeLoRACoordinatedPendingFuture"
        maybe_finish_edge_lora_remote_residual(layer, torch.ones(1, 3),
                                               output, future)

        assert len(provider.remote_calls) == 0
        assert torch.equal(output, torch.zeros_like(output))

        completed = flush_edge_lora_request_scope_stage("attention_input")

        assert completed == [future.item_id]
        assert len(provider.remote_calls) == 1
        assert torch.equal(output, torch.full_like(output, 3.0))
        assert future.applied is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_pre_base_submit_rebinds_stage_flush_output(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyPunicaWrapper:
        edge_lora_token_adapter_identities = None
        is_prefill = True

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.full_like(kwargs["output_flat"], 5.0), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    metadata = {
        "req_a": {
            "layer_names": [qkv],
            "edge_lora_adapter_identity": "adapter_a",
            "wire_dtypes_by_layer": {
                qkv: "int8",
            },
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
    )
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_PRE_BASE_SUBMIT", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "8")

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    wrapper = DummyPunicaWrapper()
    wrapper.edge_lora_execution_metadata = metadata
    wrapper.edge_lora_residual_provider = provider
    wrapper.edge_lora_batch_plan_provider = provider
    layer = DummyLayer()
    layer.punica_wrapper = wrapper

    with override_forward_context(context):
        future = maybe_submit_edge_lora_remote_residual_pre_base(
            layer,
            torch.ones(2, 3),
            output_size=4,
        )
        assert type(future).__name__ == "EdgeLoRACoordinatedPendingFuture"
        template_output = future.output
        assert template_output is not None
        assert tuple(template_output.shape) == (2, 4)

        real_output = torch.zeros(2, 4)
        maybe_bind_edge_lora_remote_residual_output(future, real_output)
        maybe_finish_edge_lora_remote_residual(
            layer,
            torch.ones(2, 3),
            real_output,
            future,
        )

        assert len(provider.remote_calls) == 0
        assert torch.equal(real_output, torch.zeros_like(real_output))

        completed = flush_edge_lora_request_scope_stage("attention_input")

        assert completed == [future.item_id]
        assert len(provider.remote_calls) == 1
        assert torch.equal(real_output, torch.full_like(real_output, 5.0))
        assert future.applied is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_pre_base_submit_can_send_on_enqueue(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        EdgeLoRAResidualProvider,
    )
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyPunicaWrapper:
        edge_lora_token_adapter_identities = None
        is_prefill = True

    class DummyProvider(EdgeLoRAResidualProvider):

        def __post_init__(self):
            super().__post_init__()
            self.remote_calls = []

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def _request_remote_delta(self, **kwargs):
            self.remote_calls.append(kwargs)
            return torch.full_like(kwargs["output_flat"], 7.0), {
                "provider_roundtrip_ms": 1.0,
                "request_payload_bytes": 10,
                "response_payload_bytes": 20,
            }

    metadata = {
        "req_a": {
            "layer_names": [qkv],
            "edge_lora_adapter_identity": "adapter_a",
            "wire_dtypes_by_layer": {
                qkv: "int8",
            },
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
    )
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_PRE_BASE_SUBMIT", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "8")

    provider = DummyProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    wrapper = DummyPunicaWrapper()
    wrapper.edge_lora_execution_metadata = metadata
    wrapper.edge_lora_residual_provider = provider
    wrapper.edge_lora_batch_plan_provider = provider
    layer = DummyLayer()
    layer.punica_wrapper = wrapper

    with override_forward_context(context):
        future = maybe_submit_edge_lora_remote_residual_pre_base(
            layer,
            torch.ones(2, 3),
            output_size=4,
        )
        assert type(future).__name__ == "EdgeLoRACoordinatedPendingFuture"

        assert len(provider.remote_calls) == 1

        real_output = torch.zeros(2, 4)
        maybe_bind_edge_lora_remote_residual_output(future, real_output)
        maybe_finish_edge_lora_remote_residual(
            layer,
            torch.ones(2, 3),
            real_output,
            future,
        )
        assert torch.equal(real_output, torch.zeros_like(real_output))

        completed = flush_edge_lora_request_scope_stage("attention_input")

        assert completed == [future.item_id]
        assert torch.equal(real_output, torch.full_like(real_output, 7.0))
        assert future.applied is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_submit_on_enqueue_failure_is_bounded(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
    )
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyPunicaWrapper:
        edge_lora_token_adapter_identities = None
        is_prefill = True

    class Provider:

        def __init__(self):
            self.last_meta = None

        def ready_group_key(self, **kwargs):
            request_id = next(iter(kwargs["metadata"]))
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=qkv,
                request_ids=(request_id, ),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_batch_plan(self, plan):
            del plan
            raise EdgeLoRABatchPlanUnsupportedError("remote batch failed")

    metadata = {
        "req_a": {
            "layer_names": [qkv],
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
            },
        },
    }
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
    )
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_PRE_BASE_SUBMIT", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_READY_GROUP_SIZE", "8")

    provider = Provider()
    wrapper = DummyPunicaWrapper()
    wrapper.edge_lora_execution_metadata = metadata
    wrapper.edge_lora_residual_provider = provider
    wrapper.edge_lora_batch_plan_provider = provider
    layer = DummyLayer()
    layer.punica_wrapper = wrapper
    output = torch.zeros(2, 4)

    with override_forward_context(context):
        future = maybe_submit_edge_lora_remote_residual_pre_base(
            layer,
            torch.ones(2, 3),
            output_size=4,
        )
        assert type(future).__name__ == "EdgeLoRACoordinatedPendingFuture"

        maybe_bind_edge_lora_remote_residual_output(future, output)
        maybe_finish_edge_lora_remote_residual(
            layer,
            torch.ones(2, 3),
            output,
            future,
        )
        completed = flush_edge_lora_request_scope_stage("attention_input")

        assert completed == [future.item_id]
        assert torch.equal(output, torch.zeros_like(output))
        assert future.applied is False


@pytest.mark.skip_global_cleanup
def test_edge_lora_request_scope_stage_flush_helper(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    class DummyCoordinator:

        def __init__(self, completed):
            self.completed = completed
            self.flushed_stages = []

        def flush_stage(self, dependency_stage):
            self.flushed_stages.append(dependency_stage)
            return list(self.completed)

    first = DummyCoordinator([1, 2])
    second = DummyCoordinator([3])
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={
            ("__edge_lora_request_scope_coordinator__", 1): first,
            ("__edge_lora_request_scope_coordinator__", 2): second,
            "unrelated": DummyCoordinator([999]),
        },
    )

    monkeypatch.setenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR", "1")

    with override_forward_context(context):
        completed = flush_edge_lora_request_scope_stage("attention_input")

    assert completed == [1, 2, 3]
    assert first.flushed_stages == ["attention_input"]
    assert second.flushed_stages == ["attention_input"]
    assert context.additional_kwargs["unrelated"].flushed_stages == []


@pytest.mark.skip_global_cleanup
def test_edge_lora_request_scope_stage_flush_helper_is_opt_in(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.lora.layers.base_linear import (
        flush_edge_lora_request_scope_stage,
    )

    class DummyCoordinator:

        def __init__(self):
            self.flushed = False

        def flush_stage(self, dependency_stage):
            self.flushed = True
            return [1]

    coordinator = DummyCoordinator()
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={
            ("__edge_lora_request_scope_coordinator__", 1): coordinator,
        },
    )

    monkeypatch.delenv("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR",
                       raising=False)

    with override_forward_context(context):
        completed = flush_edge_lora_request_scope_stage("attention_input")

    assert completed == []
    assert coordinator.flushed is False


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_runtime_rejects_batch_plan_without_consumer():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchPlan,
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupRuntime,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"

    class DummyProvider:
        pass

    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", ),
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({
            "layer": object(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {"req_a": {}},
        }, ),
        ready_keys=(ready_key, ),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="batch-plan submit"):
        EdgeLoRAReadyGroupRuntime(DummyProvider()).submit_ready_outputs([plan])


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_rejects_mismatched_ready_key_count():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", ),
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({}, {}),
        ready_keys=(ready_key, ),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="item/key count"):
        plan.validate()


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_rejects_empty_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanUnsupportedError,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    plan = EdgeLoRABatchPlan(
        batch_key=EdgeLoRABatchGroupKey(
            group_id="layer0_attn",
            layer_name=qkv,
            adapter_identity="adapter_a",
            wire_dtype="int8",
            request_shape=(1, 4),
            dependency_stage="attention_input",
        ),
        items=(),
        ready_keys=(),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="at least one item"):
        plan.validate()


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_marks_multi_request_item_cross_request():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRAReadyGroupKey,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(2, 4),
        dependency_stage="attention_input",
    )
    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", "req_b"),
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(2, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({}, ),
        ready_keys=(ready_key, ),
    )

    plan.validate()
    assert plan.unique_request_ids == ("req_a", "req_b")
    assert plan.is_cross_request is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_batch_plan_rejects_ready_key_outside_batch_key():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", ),
        adapter_identity="adapter_a",
        wire_dtype="int4",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({}, ),
        ready_keys=(ready_key, ),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="outside batch key"):
        plan.validate()


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_runtime_rejects_invalid_batch_plan():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRABatchGroupKey,
        EdgeLoRABatchPlan,
        EdgeLoRABatchPlanUnsupportedError,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupRuntime,
    )

    class DummyProvider:

        def submit_batch_plan(self, plan):
            raise AssertionError("runtime should validate before provider")

    qkv = "model.layers.0.self_attn.qkv_proj"
    batch_key = EdgeLoRABatchGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        adapter_identity="adapter_a",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    ready_key = EdgeLoRAReadyGroupKey(
        group_id="layer0_attn",
        layer_name=qkv,
        request_ids=("req_a", ),
        adapter_identity="adapter_b",
        wire_dtype="int8",
        request_shape=(1, 4),
        dependency_stage="attention_input",
    )
    plan = EdgeLoRABatchPlan(
        batch_key=batch_key,
        items=({}, ),
        ready_keys=(ready_key, ),
    )

    with pytest.raises(EdgeLoRABatchPlanUnsupportedError,
                       match="outside batch key"):
        EdgeLoRAReadyGroupRuntime(DummyProvider()).submit_ready_outputs([plan])


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_scheduler_snapshots_activation():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupScheduler,
    )

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    class DummyProvider:

        def __init__(self):
            self.submitted = []

        def ready_group_key(self, **kwargs):
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=kwargs["layer"].base_layer.prefix,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage="attention_input",
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted.append((items, group_id))
            return None

    provider = DummyProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider)
    x = torch.ones(1, 3)
    output = torch.zeros(1, 4)

    scheduler.enqueue(
        layer=DummyLayer(),
        x=x,
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    x.add_(9.0)
    futures = scheduler.flush_all()

    assert futures == []
    submitted_items, _ = provider.submitted[0]
    assert torch.equal(submitted_items[0]["x"], torch.ones(1, 3))


@pytest.mark.skip_global_cleanup
def test_edge_lora_ready_group_scheduler_separates_dependency_stages():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAGroupedResidualFuture,
        EdgeLoRAReadyGroupKey,
        EdgeLoRAReadyGroupScheduler,
    )

    class DummyProvider:

        def __init__(self):
            self.submitted = []

        def ready_group_key(self, **kwargs):
            layer_name = kwargs["layer"].base_layer.prefix
            stage = "attention_output" if layer_name.endswith("o_proj") else (
                "attention_input")
            return EdgeLoRAReadyGroupKey(
                group_id=kwargs["group_id"],
                layer_name=layer_name,
                request_ids=tuple(sorted(kwargs["metadata"])),
                adapter_identity="adapter_a",
                wire_dtype="int8",
                request_shape=tuple(kwargs["output"].shape),
                dependency_stage=stage,
            )

        def submit_grouped_request_scope_residuals(self, items, *, group_id=None):
            self.submitted.append((items, group_id))
            return EdgeLoRAGroupedResidualFuture(
                futures=(),
                request_ids=tuple(sorted(items[0]["metadata"])),
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    provider = DummyProvider()
    scheduler = EdgeLoRAReadyGroupScheduler(provider)
    output = torch.zeros(1, 4)

    scheduler.enqueue(
        layer=layer("model.layers.0.self_attn.qkv_proj"),
        x=torch.ones(1, 3),
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    scheduler.enqueue(
        layer=layer("model.layers.0.self_attn.o_proj"),
        x=torch.ones(1, 4),
        output=output,
        metadata={"req_a": {}},
        group_id="layer0_attn",
    )
    futures = scheduler.flush_all()

    assert len(futures) == 2
    assert len(provider.submitted) == 2
    assert all(len(items) == 1 for items, _ in provider.submitted)


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_groups_same_request_scope():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self, name: str):
            self.name = name
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.full_like(kwargs["output"], 2.0))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {
                "request_scope_overlap_future": True,
                "layer_name": residual_future.layer_name,
                "provider_hidden_fraction": 0.5,
            }
            return residual_future.future.result()

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"
    routed = LayerRoutedEdgeLoRAResidualProvider({
        qkv: DummyProvider("qkv"),
        out: DummyProvider("out"),
    },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        })
    metadata = {"req_a": {"layer_names": [qkv, out]}}
    metadata["req_a"]["edge_lora_dependency_stage_by_layer"] = {
        qkv: "attention_input",
        out: "attention_input",
    }

    grouped = routed.submit_grouped_request_scope_residuals(
        [
            {
                "layer": layer(qkv),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
            {
                "layer": layer(out),
                "x": torch.ones(1, 4),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
        ],
        group_id="layer0_attn",
    )
    residuals = routed.finish_grouped_request_scope_residuals(grouped)

    assert grouped is not None
    assert len(residuals) == 2
    assert all(residual is not None for residual in residuals)
    assert routed.last_meta["request_scope_grouped_future"] is True
    assert routed.last_meta["request_ids"] == ["req_a"]
    assert routed.last_meta["grouped_future_count"] == 2
    assert routed.last_meta["grouped_layer_names"] == [qkv, out]
    assert routed.last_meta["edge_lora_provider_group_id"] == "layer0_attn"
    assert routed.last_meta["grouped_child_provider_ready_ms"] == [0.0, 0.0]
    assert routed.last_meta["grouped_child_provider_sum_ready_ms"] == 0.0
    assert routed.last_meta["grouped_child_provider_max_ready_ms"] == 0.0
    assert routed.last_meta["edge_lora_provider_group_modules"] == [
        "qkv_proj",
        "o_proj",
    ]
    assert 0.0 <= routed.last_meta["provider_hidden_fraction"] <= 1.0


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_rejects_cross_request_group():
    from vllm.lora.edge_lora_provider import LayerRoutedEdgeLoRAResidualProvider

    class DummyProvider:
        config_key = ("dummy", )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider({
        "model.layers.0.self_attn.qkv_proj": DummyProvider(),
    })

    with pytest.raises(ValueError, match="same request ids"):
        routed.submit_grouped_request_scope_residuals([
            {
                "layer": DummyLayer(),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": {"req_a": {}},
            },
            {
                "layer": DummyLayer(),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": {"req_b": {}},
            },
        ])


@pytest.mark.skip_global_cleanup
def test_layer_routed_grouped_future_traces_summary(monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    trace_path = tmp_path / "provider.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL", str(trace_path))

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self):
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {"request_scope_overlap_future": True}
            return residual_future.future.result()

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider()},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attn"},
    )

    grouped = routed.submit_grouped_request_scope_residuals(
        [{
            "layer": DummyLayer(),
            "x": torch.ones(1, 3),
            "output": torch.zeros(1, 4),
            "metadata": {"req_a": {}},
        }],
        group_id="layer0_attn",
    )
    routed.finish_grouped_request_scope_residuals(grouped)

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[-1]["request_scope_grouped_future"] is True
    assert rows[-1]["layer_name"] == "__edge_lora_grouped_request_scope__"
    assert rows[-1]["edge_lora_provider_group_id"] == "layer0_attn"
    assert rows[-1]["grouped_child_provider_ready_ms"] == [0.0]


@pytest.mark.skip_global_cleanup
def test_layer_routed_child_provider_trace_includes_group_meta(
        monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    trace_path = tmp_path / "provider.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL", str(trace_path))

    class TraceProvider(EdgeLoRAResidualProvider):

        def __call__(self, *, layer, x, output, metadata,
                     token_adapter_identities=None):
            self.last_meta = {"provider_roundtrip_ms": 1.0}
            self._trace_provider_event(layer, self.last_meta)
            return torch.ones_like(output)

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: TraceProvider(host="127.0.0.1", port=9010, rank=8)},
        provider_groups={
            "layer0_attention_input": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "dependency_stage_count": 1,
                "stage_batch_safe": True,
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attention_input"},
    )

    residual = routed(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
    )

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert residual is not None
    assert rows[-1]["layer_name"] == qkv
    assert rows[-1]["provider_port"] == 9010
    assert rows[-1]["edge_lora_provider_group_id"] == (
        "layer0_attention_input")
    assert rows[-1]["edge_lora_provider_group_dependency_stages"] == [
        "attention_input"
    ]
    assert rows[-1]["edge_lora_provider_group_stage_batch_safe"] is True
    assert routed.last_meta["edge_lora_provider_group_id"] == (
        "layer0_attention_input")


@pytest.mark.skip_global_cleanup
def test_layer_routed_request_scope_trace_includes_group_meta(
        monkeypatch, tmp_path):
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualProvider,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    trace_path = tmp_path / "provider.jsonl"
    monkeypatch.setenv("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL", str(trace_path))

    class TraceProvider(EdgeLoRAResidualProvider):

        def __call__(self, *, layer, x, output, metadata,
                     token_adapter_identities=None):
            self.last_meta = {"provider_roundtrip_ms": 1.0}
            self._trace_provider_event(layer, self.last_meta)
            return torch.ones_like(output)

    class DummyBaseLayer:
        prefix = qkv

    class DummyLayer:
        base_layer = DummyBaseLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: TraceProvider(host="127.0.0.1", port=9011, rank=8)},
        provider_groups={
            "layer0_attention_input": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "dependency_stages": ["attention_input"],
                "dependency_stage_count": 1,
                "stage_batch_safe": True,
                "request_scope_only": True,
            },
        },
        group_by_layer={qkv: "layer0_attention_input"},
    )

    future = routed.submit_request_scope_residual(
        layer=DummyLayer(),
        x=torch.ones(1, 3),
        output=torch.zeros(1, 4),
        metadata={"req_a": {}},
    )
    residual = routed.finish_request_scope_residual(future)

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert residual is not None
    assert len(rows) == 2
    assert all(row["layer_name"] == qkv for row in rows)
    assert all(row["provider_port"] == 9011 for row in rows)
    assert all(row["edge_lora_provider_group_id"] == (
        "layer0_attention_input") for row in rows)
    assert all(row["edge_lora_provider_group_stage_batch_safe"] is True
               for row in rows)
    assert rows[-1]["request_scope_overlap_future"] is True


@pytest.mark.skip_global_cleanup
def test_layer_routed_stage_fallback_records_child_timing_meta():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self, ready_ms: float):
            self.ready_ms = ready_ms
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {
                "request_scope_overlap_future": True,
                "provider_ready_ms": self.ready_ms,
                "provider_wait_ms": self.ready_ms / 4.0,
            }
            return residual_future.future.result()

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {
            qkv: DummyProvider(10.0),
            out: DummyProvider(20.0),
        },
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input"],
                "request_scope_only": True,
            },
        },
        group_by_layer={
            qkv: "layer0_attn",
            out: "layer0_attn",
        },
    )
    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_input",
            },
        },
    }

    grouped = routed.submit_grouped_request_scope_residuals(
        [
            {
                "layer": layer(qkv),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
            {
                "layer": layer(out),
                "x": torch.ones(1, 4),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
        ],
        group_id="layer0_attn",
    )

    routed.finish_grouped_request_scope_residuals(grouped)

    assert routed.last_meta["grouped_child_provider_ready_ms"] == [10.0, 20.0]
    assert routed.last_meta["grouped_child_provider_wait_ms"] == [2.5, 5.0]
    assert routed.last_meta["grouped_child_provider_sum_ready_ms"] == 30.0
    assert routed.last_meta["grouped_child_provider_max_ready_ms"] == 20.0
    assert routed.last_meta[
        "request_scope_stage_batch_plan_single_external_frame"] is False
    assert routed.last_meta[
        "request_scope_stage_batch_plan_proxy_coalesced"] is False
    assert routed.last_meta["request_scope_stage_batch_plan_cuda_fused"] is False
    assert routed.last_meta[
        "grouped_child_provider_parallelism_ratio"] >= 0.0


@pytest.mark.skip_global_cleanup
def test_layer_routed_edge_lora_provider_rejects_group_external_layer():
    from vllm.lora.edge_lora_provider import LayerRoutedEdgeLoRAResidualProvider

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider(), out: DummyProvider()},
        provider_groups={
            "qkv_only": {
                "layer_names": [qkv],
                "module_names": ["qkv_proj"],
                "request_scope_only": True,
            },
        },
    )

    with pytest.raises(ValueError, match="outside group qkv_only"):
        routed.submit_grouped_request_scope_residuals(
            [{
                "layer": layer(out),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": {"req_a": {}},
            }],
            group_id="qkv_only",
        )


@pytest.mark.skip_global_cleanup
def test_layer_routed_grouped_future_rejects_cross_dependency_stage():
    from vllm.lora.edge_lora_provider import LayerRoutedEdgeLoRAResidualProvider

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def submit_request_scope_residual(self, **kwargs):
            raise AssertionError(f"unexpected submit: {kwargs}")

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_output",
            },
        },
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider(), out: DummyProvider()},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input", "attention_output"],
                "request_scope_only": True,
            },
        },
    )

    with pytest.raises(ValueError, match="crosses dependency stages"):
        routed.submit_grouped_request_scope_residuals(
            [
                {
                    "layer": layer(qkv),
                    "x": torch.ones(1, 3),
                    "output": torch.zeros(1, 4),
                    "metadata": metadata,
                },
                {
                    "layer": layer(out),
                    "x": torch.ones(1, 4),
                    "output": torch.zeros(1, 4),
                    "metadata": metadata,
                },
            ],
            group_id="layer0_attn",
        )


@pytest.mark.skip_global_cleanup
def test_layer_routed_grouped_future_allows_explicit_cross_dependency_stage():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualFuture,
        LayerRoutedEdgeLoRAResidualProvider,
    )

    qkv = "model.layers.0.self_attn.qkv_proj"
    out = "model.layers.0.self_attn.o_proj"

    class DummyProvider:
        config_key = ("dummy", )

        def __init__(self):
            self.last_meta = None

        def submit_request_scope_residual(self, **kwargs):
            future = concurrent.futures.Future()
            future.set_result(torch.ones_like(kwargs["output"]))
            return EdgeLoRAResidualFuture(
                provider=self,
                future=future,
                layer_name=kwargs["layer"].base_layer.prefix,
                provider_start_s=time.perf_counter(),
            )

        def finish_request_scope_residual(self, residual_future):
            self.last_meta = {"request_scope_overlap_future": True}
            return residual_future.future.result()

    def layer(prefix: str):
        class DummyBaseLayer:
            pass

        class DummyLayer:
            base_layer = DummyBaseLayer()

        DummyLayer.base_layer.prefix = prefix
        return DummyLayer()

    metadata = {
        "req_a": {
            "edge_lora_dependency_stage_by_layer": {
                qkv: "attention_input",
                out: "attention_output",
            },
        },
    }
    routed = LayerRoutedEdgeLoRAResidualProvider(
        {qkv: DummyProvider(), out: DummyProvider()},
        provider_groups={
            "layer0_attn": {
                "layer_names": [qkv, out],
                "module_names": ["qkv_proj", "o_proj"],
                "dependency_stages": ["attention_input", "attention_output"],
                "allow_cross_dependency": True,
                "request_scope_only": True,
            },
        },
    )

    grouped = routed.submit_grouped_request_scope_residuals(
        [
            {
                "layer": layer(qkv),
                "x": torch.ones(1, 3),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
            {
                "layer": layer(out),
                "x": torch.ones(1, 4),
                "output": torch.zeros(1, 4),
                "metadata": metadata,
            },
        ],
        group_id="layer0_attn",
    )
    residuals = routed.finish_grouped_request_scope_residuals(grouped)

    assert grouped is not None
    assert grouped.group_id == "layer0_attn"
    assert len(residuals) == 2


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_physical_identity_for_alias_cache():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "meow_alias_3",
            "edge_lora_physical_adapter_identity": "meow",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    identity = provider._adapter_identity(DummyLayer(), metadata)

    assert identity == "meow"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_prefers_adapter_port_map_for_physical_identity():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=9210,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "oink_alias_2",
            "edge_lora_physical_adapter_identity": "qwen3_0p6b_oink",
            "edge_lora_provider_port": 9210,
            "edge_lora_provider_port_by_adapter": {
                "qwen3_0p6b_meow": 9210,
                "qwen3_0p6b_oink": 9212,
                "qwen3_0p6b_woof": 9213,
            },
        },
    }

    provider._update_adapter_ports_from_metadata(metadata)

    assert provider._adapter_ports["qwen3_0p6b_oink"] == 9212


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_scheduler_prewarm_syncs_bucket_cache(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        calls.append(tuple(output_flat.shape))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert first is not None
    assert second is not None
    assert calls == [(8, 2)]
    assert torch.equal(first, torch.ones(1, 3, 2))
    assert torch.equal(second, torch.ones(1, 5, 2))
    assert provider.last_meta is not None
    assert provider.last_meta["stale_residual_reused"] is True
    assert provider.last_meta["stale_residual_refresh_reason"] == "reuse"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cold_miss_stale_first_starts_prewarm(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, adapter_identity
        calls.append((tuple(output_flat.shape), use_prewarm_port))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.full((1, 3, 2), 7.0),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    provider._finish_async_refresh(wait=True)
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert torch.equal(first, torch.zeros(1, 3, 2))
    assert calls == [((8, 2), False)]
    assert second is not None
    assert torch.equal(second, torch.ones(1, 5, 2))


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cold_miss_async_fallback_without_prewarm(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, adapter_identity
        calls.append((tuple(output_flat.shape), use_prewarm_port))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    first = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.full((1, 3, 2), 7.0),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )
    first_meta = dict(provider.last_meta)
    provider._finish_async_refresh(wait=True)
    second = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 5, 1),
        output=torch.zeros(1, 5, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 5,
    )

    assert torch.equal(first, torch.zeros(1, 3, 2))
    assert first_meta["stale_residual_reused"] is True
    assert first_meta["cold_miss_async_fallback"] is True
    assert first_meta["stale_residual_refresh_reason"] == (
        "cold_miss_stale_first_started")
    assert calls == [((8, 2), False)]
    assert second is not None
    assert torch.equal(second, torch.ones(1, 5, 2))
    assert provider.last_meta is not None
    assert provider.last_meta["stale_residual_reused"] is True
    assert provider.last_meta["stale_residual_refresh_reason"] == "reuse"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cold_miss_stale_first_is_per_adapter(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ROUTE_PARALLELISM", "2")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype
        calls.append((adapter_identity, tuple(output_flat.shape),
                      use_prewarm_port))
        time.sleep(0.05)
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
        "req_b": {
            "edge_lora_adapter_identity": "adapter_b",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    residual = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 2, 1),
        output=torch.zeros(1, 2, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", "adapter_b"),
    )

    assert torch.equal(residual, torch.zeros(1, 2, 2))
    route_meta = provider.last_meta["adapter_route_metas"]
    assert [meta["stale_residual_refresh_reason"] for meta in route_meta] == [
        "cold_miss_stale_first_started",
        "cold_miss_stale_first_started",
    ]
    provider._finish_async_refresh(wait=True)
    assert sorted(calls) == [
        ("adapter_a", (8, 2), False),
        ("adapter_b", (8, 2), False),
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cold_miss_wait_can_use_real_residual(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_WAIT_MS", "100")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        return torch.full_like(output_flat, 3.0), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    residual = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )

    assert torch.equal(residual, torch.full((1, 3, 2), 3.0))
    assert provider.last_meta is not None
    assert provider.last_meta["cold_miss_wait_hit"] is True
    assert provider.last_meta[
        "stale_residual_refresh_reason"] == "cold_miss_waited_real_residual"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_cold_miss_wait_timeout_uses_zero(monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_COLD_MISS_WAIT_MS", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype, use_prewarm_port, adapter_identity
        time.sleep(0.05)
        return torch.full_like(output_flat, 3.0), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    residual = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 3, 1),
        output=torch.zeros(1, 3, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 3,
    )

    assert torch.equal(residual, torch.zeros(1, 3, 2))
    assert provider.last_meta is not None
    assert provider.last_meta["cold_miss_wait_hit"] is False
    assert provider.last_meta["cold_miss_stale_first_zero_residual"] is True
    provider._finish_async_refresh(wait=True)


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_bounded_large_shape_miss_uses_small_cache(
        monkeypatch):
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    monkeypatch.setenv("VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_ASYNC_REFRESH", "1")
    monkeypatch.setenv("VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE", "8")
    monkeypatch.setenv("VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS", "1")

    class DummyBaseLayer:
        prefix = "model.layers.0.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    calls = []

    def fake_request_remote_delta(*, x_flat, output_flat, output, wire_dtype,
                                  use_prewarm_port=False,
                                  adapter_identity=None):
        del x_flat, output, wire_dtype
        calls.append((adapter_identity, tuple(output_flat.shape),
                      use_prewarm_port))
        return torch.ones_like(output_flat), {
            "provider_roundtrip_ms": 1.0,
            "request_payload_bytes": 1,
            "response_payload_bytes": 1,
        }

    monkeypatch.setattr(provider, "_request_remote_delta",
                        fake_request_remote_delta)
    metadata = {
        "req_a": {
            "edge_lora_adapter_identity": "adapter_a",
            "edge_lora_prewarm": True,
            "layer_names": ["model.layers.0.self_attn.qkv_proj"],
        },
    }

    warm = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 8, 1),
        output=torch.zeros(1, 8, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 8,
    )
    large = provider(
        layer=DummyLayer(),
        x=torch.ones(1, 12, 1),
        output=torch.zeros(1, 12, 2),
        metadata=metadata,
        token_adapter_identities=("adapter_a", ) * 12,
    )

    assert warm is not None
    assert large is not None
    assert calls == [
        ("adapter_a", (8, 2), False),
        ("adapter_a", (16, 2), False),
    ]
    assert torch.equal(large[:, :8], torch.ones(1, 8, 2))
    assert torch.equal(large[:, 8:], torch.zeros(1, 4, 2))
    assert provider.last_meta is not None
    assert provider.last_meta["bounded_large_shape_miss"] is True
    assert provider.last_meta["bounded_large_shape_miss_covered_rows"] == 8
    assert provider.last_meta["bounded_large_shape_miss_zero_rows"] == 4
    assert provider.last_meta[
        "stale_residual_refresh_reason"] == "bounded_large_shape_miss_started"
    provider._finish_async_refresh(wait=True)


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_layer_wire_dtype_map():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.1.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "chosen_precision": "int8",
            "layer_names": [
                "model.layers.0.self_attn.qkv_proj",
                "model.layers.1.self_attn.qkv_proj",
            ],
            "wire_dtypes_by_layer": {
                "model.layers.0.self_attn.qkv_proj": "int8",
                "model.layers.1.self_attn.qkv_proj": "int4",
            },
        }
    }

    assert provider._wire_dtype(DummyLayer(), metadata) == "int4"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_layer_response_wire_dtype_map():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.1.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "layer_names": [
                "model.layers.0.self_attn.qkv_proj",
                "model.layers.1.self_attn.qkv_proj",
            ],
            "wire_dtypes_by_layer": {
                "model.layers.1.self_attn.qkv_proj": "int8",
            },
            "response_wire_dtypes_by_layer": {
                "model.layers.1.self_attn.qkv_proj": "int4",
            },
        }
    }

    request_dtype = provider._wire_dtype(DummyLayer(), metadata)

    assert request_dtype == "int8"
    assert provider._response_wire_dtype(
        DummyLayer(), metadata, request_dtype) == "int4"


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_uses_layer_response_slice_dtype_map():
    from vllm.lora.edge_lora_provider import EdgeLoRAResidualProvider

    class DummyBaseLayer:
        prefix = "model.layers.1.self_attn.qkv_proj"

    class DummyLayer:
        base_layer = DummyBaseLayer()

    provider = EdgeLoRAResidualProvider(
        host="127.0.0.1",
        port=1,
        rank=8,
        dtype="fp16",
    )
    metadata = {
        "req_a": {
            "layer_names": [
                "model.layers.1.self_attn.qkv_proj",
            ],
            "response_slice_dtypes_by_layer": {
                "model.layers.1.self_attn.qkv_proj": [
                    {
                        "start": 0,
                        "end": 2048,
                        "response_wire_dtype": "int8",
                    },
                    {
                        "start": 2048,
                        "end": 4096,
                        "response_wire_dtype": "int4",
                    },
                ],
            },
        }
    }

    assert provider._response_slice_dtypes(DummyLayer(), metadata) == (
        (0, 2048, "int8"),
        (2048, 4096, "int4"),
    )


@pytest.mark.skip_global_cleanup
def test_edge_lora_provider_config_includes_codec_backend():
    from vllm.lora.edge_lora_provider import (
        EdgeLoRAResidualProvider,
        _normalize_provider_config,
    )

    config = _normalize_provider_config({
        "edge_lora_provider": {
            "host": "127.0.0.1",
            "port": 1234,
            "rank": 8,
            "codec_backend": "torch_cuda",
        }
    })

    assert config is not None
    assert config["codec_backend"] == "torch_cuda"
    provider = EdgeLoRAResidualProvider(**config)
    assert provider.config_key == (
        "127.0.0.1",
        1234,
        8,
        1,
        "fp16",
        "torch_cuda",
        60.0,
        1,
        False,
        0,
        False,
        0,
        0,
        1,
        False,
        False,
        0.0,
        False,
    )


@pytest.mark.skip_global_cleanup
def test_edge_lora_torch_cuda_codec_round_trip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for torch_cuda edge LoRA codec")

    from vllm.lora.edge_lora_provider import _decode_delta, _encode_activation

    x = torch.tensor(
        [[-1.0, -0.5, 0.0, 0.5, 1.0]],
        device="cuda",
        dtype=torch.float16,
    )
    output = torch.empty_like(x)

    dtype_id, payload, encode_backend = _encode_activation(
        x, "int4", codec_backend="torch_cuda")
    decoded, decode_backend = _decode_delta(
        payload, output.shape, output, "int4", codec_backend="torch_cuda")

    assert dtype_id == 2
    assert encode_backend == "torch_cuda"
    assert decode_backend == "torch_cuda"
    assert len(payload) == 7
    assert decoded.device.type == "cuda"
    assert decoded.shape == x.shape
    assert torch.allclose(decoded, x, atol=0.15)


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_routed_providers_by_module():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    providers_by_module = {
        "qkv_proj": {
            "host": "100.119.106.3",
            "port": 9180,
            "rank": 24,
        },
        "o_proj": {
            "host": "100.119.106.3",
            "port": 9181,
            "rank": 8,
        },
        "gate_up_proj": {
            "host": "100.119.106.3",
            "port": 9182,
            "rank": 16,
        },
        "down_proj": {
            "host": "100.119.106.3",
            "port": 9183,
            "rank": 8,
        },
    }
    module_paths = {
        "qkv_proj": "self_attn.qkv_proj",
        "o_proj": "self_attn.o_proj",
        "gate_up_proj": "mlp.gate_up_proj",
        "down_proj": "mlp.down_proj",
    }

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_runtime_modules",
                "layer_ids": [0],
                "module_names": list(providers_by_module),
            }
        },
        total_layers=28,
        module_paths=module_paths,
        provider_configs_by_module=providers_by_module,
    )

    req = metadata["req_a"]
    assert req["layer_names"] == [
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
    ]
    assert sorted(req["edge_lora_providers"]) == sorted(req["layer_names"])
    assert req["edge_lora_providers"][
        "model.layers.0.self_attn.qkv_proj"]["rank"] == 24
    assert req["edge_lora_providers"][
        "model.layers.0.mlp.gate_up_proj"]["port"] == 9182


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_provider_group_metadata():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_grouped",
                "edge_lora_provider_group_id": "layer0_full",
                "layer_ids": [0],
                "module_names": [
                    "qkv_proj",
                    "o_proj",
                    "gate_up_proj",
                    "down_proj",
                ],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                    "o_proj": "self_attn.o_proj",
                    "gate_up_proj": "mlp.gate_up_proj",
                    "down_proj": "mlp.down_proj",
                },
            },
        },
        total_layers=28,
    )

    req = metadata["req_a"]
    group = req["edge_lora_provider_groups"]["layer0_full"]
    assert group["layer_names"] == [
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
    ]
    assert group["layers"] == [0]
    assert group["module_names"] == [
        "qkv_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    ]
    assert group["dependency_stages"] == [
        "attention_input",
        "attention_output",
        "mlp_input",
        "mlp_output",
    ]
    assert group["dependency_stage_count"] == 4
    assert group["stage_batch_safe"] is False
    assert group["allow_cross_dependency"] is False
    assert group["request_scope_only"] is True
    assert req["edge_lora_dependency_stage_by_layer"] == {
        "model.layers.0.self_attn.qkv_proj": "attention_input",
        "model.layers.0.self_attn.o_proj": "attention_output",
        "model.layers.0.mlp.gate_up_proj": "mlp_input",
        "model.layers.0.mlp.down_proj": "mlp_output",
    }
    assert req["edge_lora_provider_group_by_layer"] == {
        layer_name: "layer0_full"
        for layer_name in req["layer_names"]
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_coalesced_provider_group_transport():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_grouped_coalesced",
                "edge_lora_provider_group_id": "layer0_full",
                "edge_lora_coalesced_host": "100.119.106.3",
                "edge_lora_coalesced_port": "9300",
                "edge_lora_coalesced_timeout_s": "7.5",
                "layer_ids": [0],
                "module_names": ["qkv_proj", "o_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                    "o_proj": "self_attn.o_proj",
                },
            },
        },
        total_layers=28,
    )

    group = metadata["req_a"]["edge_lora_provider_groups"]["layer0_full"]
    assert group["coalesced_host"] == "100.119.106.3"
    assert group["coalesced_port"] == 9300
    assert group["coalesced_timeout_s"] == 7.5
    assert group["request_scope_only"] is True
    assert metadata["req_a"]["edge_lora_provider_group_by_layer"] == {
        layer_name: "layer0_full"
        for layer_name in metadata["req_a"]["layer_names"]
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_stage_batch_provider_group_transport():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_grouped_stage_batch",
                "edge_lora_provider_group_id": "layer0_full",
                "edge_lora_stage_batch_host": "100.119.106.3",
                "edge_lora_stage_batch_port": "9220",
                "edge_lora_stage_batch_timeout_s": "8.5",
                "edge_lora_stage_batch_codec_backend": "torch_cuda",
                "layer_ids": [0],
                "module_names": ["qkv_proj", "o_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                    "o_proj": "self_attn.o_proj",
                },
            },
        },
        total_layers=28,
    )

    group = metadata["req_a"]["edge_lora_provider_groups"]["layer0_full"]
    assert group["stage_batch_host"] == "100.119.106.3"
    assert group["stage_batch_port"] == 9220
    assert group["stage_batch_timeout_s"] == 8.5
    assert group["stage_batch_codec_backend"] == "torch_cuda"
    assert group["dependency_stages"] == ["attention_input", "attention_output"]
    assert group["dependency_stage_count"] == 2
    assert group["stage_batch_safe"] is False
    assert group["request_scope_only"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_marks_single_stage_group_stage_batch_safe():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_attention_input_stage_batch",
                "edge_lora_provider_group_id": "layer0_attn_input",
                "layer_ids": [0],
                "module_names": ["qkv_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                },
            },
        },
        total_layers=28,
    )

    group = metadata["req_a"]["edge_lora_provider_groups"][
        "layer0_attn_input"]
    assert group["dependency_stages"] == ["attention_input"]
    assert group["dependency_stage_count"] == 1
    assert group["stage_batch_safe"] is True


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_splits_provider_group_by_dependency_stage():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_grouped_stage_safe",
                "edge_lora_provider_group_id": "layer0_full",
                "edge_lora_split_provider_groups_by_stage": True,
                "edge_lora_stage_batch_host": "100.119.106.3",
                "edge_lora_stage_batch_port": "9220",
                "layer_ids": [0],
                "module_names": [
                    "qkv_proj",
                    "o_proj",
                    "gate_up_proj",
                    "down_proj",
                ],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                    "o_proj": "self_attn.o_proj",
                    "gate_up_proj": "mlp.gate_up_proj",
                    "down_proj": "mlp.down_proj",
                },
            },
        },
        total_layers=28,
    )

    req = metadata["req_a"]
    groups = req["edge_lora_provider_groups"]
    assert set(groups) == {
        "layer0_full__attention_input",
        "layer0_full__attention_output",
        "layer0_full__mlp_input",
        "layer0_full__mlp_output",
    }
    assert "layer0_full" not in groups
    for group in groups.values():
        assert group["parent_group_id"] == "layer0_full"
        assert group["dependency_stage_count"] == 1
        assert group["stage_batch_safe"] is True
        assert group["stage_batch_port"] == 9220
        assert group["request_scope_only"] is True
    assert req["edge_lora_provider_group_by_layer"] == {
        "model.layers.0.self_attn.qkv_proj": (
            "layer0_full__attention_input"),
        "model.layers.0.self_attn.o_proj": (
            "layer0_full__attention_output"),
        "model.layers.0.mlp.gate_up_proj": "layer0_full__mlp_input",
        "model.layers.0.mlp.down_proj": "layer0_full__mlp_output",
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_preserves_manual_provider_group_transport():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "chosen_policy": "layer0_full_grouped_coalesced",
                "edge_lora_provider_group_id": "layer0_full",
                "edge_lora_provider_groups": {
                    "layer0_full": {
                        "coalesced_host": "100.119.106.4",
                        "coalesced_port": 9400,
                        "coalesced_timeout_s": 9.0,
                    },
                },
                "layer_ids": [0],
                "module_names": ["qkv_proj", "o_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                    "o_proj": "self_attn.o_proj",
                },
            },
        },
        total_layers=28,
    )

    group = metadata["req_a"]["edge_lora_provider_groups"]["layer0_full"]
    assert group["coalesced_host"] == "100.119.106.4"
    assert group["coalesced_port"] == 9400
    assert group["coalesced_timeout_s"] == 9.0
    assert group["layer_names"] == [
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
    ]


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_selects_auto_candidate():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "base_latency_ms": 25.0,
                "latency_budget_ms": 240.0,
                "min_quality_retention": 0.9,
                "auto_candidates": [
                    {
                        "name": "partial_int4_k8_b12",
                        "dtype": "int4",
                        "placement": "partial_k8",
                        "active_layers": 8,
                        "block_layers": 12,
                        "remote_ms": 124.5,
                        "quality_retention": 0.89,
                    },
                    {
                        "name": "balanced_k8_b12",
                        "dtype": "int8",
                        "placement": "quality_balanced_k8",
                        "active_layers": 8,
                        "block_layers": 12,
                        "remote_ms": 176.7,
                        "quality_retention": 1.05,
                    },
                ],
            }
        },
        total_layers=36,
    )

    decision = metadata["req_a"]
    assert decision["auto_policy_selected"] == "balanced_k8_b12"
    assert decision["auto_policy_feasible"] is True
    assert decision["chosen_precision"] == "int8"
    assert decision["chosen_placement"] == "quality_balanced_k8"
    assert decision["layers"] == [0, 1, 2, 3, 32, 33, 34, 35]


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_auto_candidate_falls_back_to_latency():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "base_latency_ms": 25.0,
                "latency_budget_ms": 120.0,
                "min_quality_retention": 0.9,
                "auto_candidates": [
                    {
                        "name": "partial_int4_k8_b12",
                        "dtype": "int4",
                        "placement": "partial_k8",
                        "active_layers": 8,
                        "block_layers": 12,
                        "remote_ms": 124.5,
                        "quality_retention": 0.89,
                    },
                    {
                        "name": "balanced_k8_b12",
                        "dtype": "int8",
                        "placement": "quality_balanced_k8",
                        "active_layers": 8,
                        "block_layers": 12,
                        "remote_ms": 176.7,
                        "quality_retention": 1.05,
                    },
                ],
            }
        },
        total_layers=36,
    )

    decision = metadata["req_a"]
    assert decision["auto_policy_selected"] == "partial_int4_k8_b12"
    assert decision["auto_policy_feasible"] is False
    assert decision["chosen_precision"] == "int4"
    assert decision["chosen_placement"] == "partial_k8"


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_wire_dtypes_by_layer():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "layer_ids": [0, 1],
                "module_names": ["qkv_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                },
                "wire_dtypes_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "int8",
                },
                "wire_dtypes_by_module": {
                    "qkv_proj": "int4",
                },
            }
        },
        total_layers=28,
        modules=("qkv_proj",),
        module_paths={
            "qkv_proj": "self_attn.qkv_proj",
        },
    )

    decision = metadata["req_a"]
    assert decision["wire_dtypes_by_layer"] == {
        "model.layers.0.self_attn.qkv_proj": "int8",
        "model.layers.1.self_attn.qkv_proj": "int4",
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_response_wire_dtypes_by_layer():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "layer_ids": [0, 1],
                "module_names": ["qkv_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                },
                "response_wire_dtypes_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": "int8",
                },
                "response_wire_dtypes_by_module": {
                    "qkv_proj": "int4",
                },
            }
        },
        total_layers=28,
        modules=("qkv_proj",),
        module_paths={
            "qkv_proj": "self_attn.qkv_proj",
        },
    )

    decision = metadata["req_a"]
    assert decision["response_wire_dtypes_by_layer"] == {
        "model.layers.0.self_attn.qkv_proj": "int8",
        "model.layers.1.self_attn.qkv_proj": "int4",
    }


@pytest.mark.skip_global_cleanup
def test_edge_lora_materializer_adds_response_slice_dtypes_by_layer():
    from vllm.lora.edge_lora_metadata import (
        materialize_edge_lora_runtime_metadata,
    )

    qkv_slices = [
        {
            "start": 0,
            "end": 2048,
            "response_wire_dtype": "int8",
        },
        {
            "start": 2048,
            "end": 4096,
            "response_wire_dtype": "int4",
        },
    ]
    metadata = materialize_edge_lora_runtime_metadata(
        {
            "req_a": {
                "layer_ids": [0, 1],
                "module_names": ["qkv_proj"],
                "module_paths": {
                    "qkv_proj": "self_attn.qkv_proj",
                },
                "response_slice_dtypes_by_layer": {
                    "model.layers.0.self_attn.qkv_proj": qkv_slices,
                },
                "response_slice_dtypes_by_module": {
                    "qkv_proj": qkv_slices,
                },
            }
        },
        total_layers=28,
        modules=("qkv_proj",),
        module_paths={
            "qkv_proj": "self_attn.qkv_proj",
        },
    )

    decision = metadata["req_a"]
    assert decision["response_slice_dtypes_by_layer"] == {
        "model.layers.0.self_attn.qkv_proj": qkv_slices,
        "model.layers.1.self_attn.qkv_proj": qkv_slices,
    }


@pytest.fixture(autouse=True)
def clean_cache_reset_device(reset_default_device):
    # Release any memory we might be holding on to. CI runs OOMs otherwise.
    from vllm.lora.ops.triton_ops.utils import _LORA_A_PTR_DICT, _LORA_B_PTR_DICT

    _LORA_B_PTR_DICT.clear()
    _LORA_A_PTR_DICT.clear()

    yield


@pytest.fixture(autouse=True)
def skip_cuda_with_stage_false(request):
    """
    On cuda-like platforms, we use the same kernels for prefill and decode
    stage, and 'stage' is generally ignored, so we only need to test once.
    """
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        try:
            if hasattr(request.node, "callspec") and hasattr(
                request.node.callspec, "params"
            ):
                params = request.node.callspec.params
                if "stage" in params and params["stage"] is False:
                    pytest.skip("Skip test when stage=False")
        except Exception:
            pass
    yield


def get_random_id_to_index(
    num_loras: int, num_slots: int, log: bool = True
) -> list[int | None]:
    """Creates a random lora_id_to_index mapping.

    Args:
        num_loras: The number of active loras in the mapping.
        num_slots: The number of slots in the mapping. Must be larger
            than num_loras.
        log: Whether to log the output.
    """

    if num_loras > num_slots:
        raise ValueError(
            f"num_loras is higher than num_slots: {num_loras} > {num_slots}. "
            "num_loras must be less than or equal to num_slots."
        )

    slots: list[int | None] = [None] * num_slots
    random_slot_selections = (torch.randperm(num_slots)[:num_loras]).tolist()
    for lora_id, slot_idx in enumerate(random_slot_selections, start=1):
        slots[slot_idx] = lora_id

    if log:
        print(f"Created lora_id_to_index mapping: {slots}.")

    return slots


def populate_loras(
    id_to_index: list[int | None],
    layer: BaseLayerWithLoRA,
    layer_weights: torch.Tensor,
    repeats: int = 1,
) -> tuple[dict[int, LoRALayerWeights], dict[int, list[LoRALayerWeights]]]:
    """This method populates the lora layers with lora weights.

    Args:
        id_to_index: a list of lora ids. The index of the lora id
            represents which memory slot the lora matrices are
            stored in. A None value indicates a free slot.
        layer: the LoRAlayer to populate.
        layer_weights: the PyTorch tensor containing the layer's
            weights.
        repeats: must only be set for column parallel packed
            layers. Indicates the number of loras to compose
            together to create a single lora layer.
    """

    # Dictionary that maps the lora ID to the
    # corresponding lora weights.
    lora_dict: dict[int, LoRALayerWeights] = dict()

    # Dictionary that maps the lora ID to the
    # corresponding subloras.
    sublora_dict: dict[int, list[LoRALayerWeights]] = dict()

    for slot_idx, lora_id in enumerate(id_to_index):
        if lora_id is not None:
            subloras: list[LoRALayerWeights] = []
            sublora_len = layer_weights.shape[0] // repeats
            for i in range(repeats):
                sublora = DummyLoRAManager(layer_weights.device).init_random_lora(
                    module_name=f"fake_{i}",
                    weight=layer_weights,
                )
                sublora.lora_b = sublora.lora_b[
                    (sublora_len * i) : (sublora_len * (i + 1)), :
                ]
                sublora.optimize()
                subloras.append(sublora)

            lora = PackedLoRALayerWeights.pack(subloras) if repeats > 1 else subloras[0]

            layer.set_lora(
                slot_idx,
                lora_a=lora.lora_a,
                lora_b=lora.lora_b,
            )

            lora_dict[lora_id] = lora
            sublora_dict[lora_id] = subloras

    return lora_dict, sublora_dict


def create_random_inputs(
    active_lora_ids: list[int],
    num_inputs: int,
    input_size: tuple[int, ...],
    input_range: tuple[float, float],
    input_type: torch.dtype = torch.int,
    device: torch.device = DEVICE_TYPE,
) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """Creates random inputs.

    Args:
        active_lora_ids: lora IDs of active lora weights.
        num_inputs: the number of inputs to create.
        input_size: the size of each individual input.
        input_range: the range of values to include in the input.
            input_range[0] <= possible input values < input_range[1]
        input_type: the type of values in the input.
    """

    low, high = input_range

    inputs: list[torch.Tensor] = []
    index_mapping: list[int] = []
    prompt_mapping: list[int] = []

    for _ in range(num_inputs):
        if input_type == torch.int:
            inputs.append(
                torch.randint(
                    low=int(low), high=int(high), size=input_size, device=device
                )
            )
        else:
            inputs.append(
                torch.rand(size=input_size, dtype=input_type, device=device) * high
                + low
            )

        lora_id = random.choice(active_lora_ids)
        index_mapping += [lora_id] * input_size[0]
        prompt_mapping += [lora_id]

    return inputs, index_mapping, prompt_mapping


def check_punica_wrapper(punica_wrapper) -> bool:
    if current_platform.is_cuda_alike():
        from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

        return type(punica_wrapper) is PunicaWrapperGPU
    elif current_platform.is_cpu():
        from vllm.lora.punica_wrapper.punica_cpu import PunicaWrapperCPU

        return type(punica_wrapper) is PunicaWrapperCPU
    elif current_platform.is_xpu():
        from vllm.lora.punica_wrapper.punica_xpu import PunicaWrapperXPU

        return type(punica_wrapper) is PunicaWrapperXPU
    else:
        return False


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vocab_size", [512, 32000, 64000, 128000])
@pytest.mark.parametrize("stage", STAGES)
def test_embeddings(
    default_vllm_config, dist_init, num_loras, device, vocab_size, stage
) -> None:
    # For multi-GPU testing of Triton kernel, we must explicitly set the CUDA
    # device, see: https://github.com/triton-lang/triton/issues/2925
    # Same below.
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_embedding_layer():
        embedding = VocabParallelEmbedding(vocab_size, 256)
        embedding.weight.data = torch.rand_like(embedding.weight.data)
        embedding.weight.data[vocab_size:, :] = 0
        lora_embedding = VocabParallelEmbeddingWithLoRA(embedding)
        lora_embedding.create_lora_weights(max_loras, lora_config)

        return embedding, lora_embedding

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        embedding, lora_embedding = create_random_embedding_layer()
        lora_embedding.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_embedding,
            layer_weights=embedding.weight.T,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=num_loras * 3,
            input_size=(200,),
            input_range=(1, vocab_size),
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )

        lora_result = lora_embedding(torch.cat(inputs))

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = embedding(input_)
            after_a = F.embedding(
                input_,
                lora.lora_a.T,
            )
            result += after_a @ lora.lora_b.T
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_embedding.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=num_loras * 3,
            input_size=(200,),
            input_range=(1, vocab_size),
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )

        lora_result = lora_embedding(torch.cat(inputs))
        expected_result = embedding(torch.cat(inputs))

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vocab_size", [64000, 256512, 258048])
@pytest.mark.parametrize("stage", STAGES)
def test_lm_head_logits_processor(
    default_vllm_config, dist_init, num_loras, device, vocab_size, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def _pretest():
        linear = ParallelLMHead(
            num_embeddings=vocab_size,
            embedding_dim=1024,
            params_dtype=torch.float16,
        )
        linear.weight.data = torch.rand_like(linear.weight.data)
        linear.weight.data[:, vocab_size:] = 0
        logits_processor = LogitsProcessor(vocab_size)
        lora_logits_processor = LogitsProcessorWithLoRA(
            logits_processor, 1024, linear.weight.dtype, linear.weight.device, None
        )
        lora_logits_processor.create_lora_weights(max_loras, lora_config)

        return linear, logits_processor, lora_logits_processor

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, logits_processor, lora_logits_processor = _pretest()
        lora_logits_processor.set_mapping(punica_wrapper)

        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_logits_processor,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=8 * num_loras,  # * 3,
            input_size=(1, 1024),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )
        input_ = torch.rand(20, 1024)

        lora_result = lora_logits_processor._get_logits(
            hidden_states=torch.cat(inputs), lm_head=linear, embedding_bias=None
        )

        original_lm_head = deepcopy(linear)

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = logits_processor._get_logits(
                hidden_states=input_, lm_head=linear, embedding_bias=None
            )

            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_logits_processor.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=8 * num_loras * 3,
            input_size=(1, 1024),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )

        lora_result = lora_logits_processor._get_logits(
            hidden_states=torch.cat(inputs),
            lm_head=original_lm_head,
            embedding_bias=None,
        )[:, :vocab_size]
        expected_result = logits_processor._get_logits(
            hidden_states=torch.cat(inputs),
            lm_head=original_lm_head,
            embedding_bias=None,
        )

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("vocab_size", [258049, 300000])
@pytest.mark.parametrize("device", DEVICES)
def test_lm_head_logits_processor_invalid_vocab_size(
    default_vllm_config, dist_init, vocab_size, device
) -> None:
    """Test that LogitsProcessorWithLoRA raises ValueError for invalid vocab sizes."""
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )

    logits_processor = LogitsProcessor(vocab_size)
    lora_logits_processor = LogitsProcessorWithLoRA(
        logits_processor, 1024, torch.float16, device, None
    )

    with pytest.raises(ValueError, match="vocab size must be <= 258048"):
        lora_logits_processor.create_lora_weights(max_loras, lora_config)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_linear_replicated(
    default_vllm_config,
    dist_init,
    num_loras,
    device,
    stage,
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_linear_replicated_layer(idx: int = 0):
        linear = ReplicatedLinear(
            4096, 4096, bias=False, params_dtype=torch.float16, prefix=f"layer_{idx}"
        )
        linear.weight.data = torch.rand_like(linear.weight.data)
        lora_linear = ReplicatedLinearWithLoRA(linear)

        lora_linear.create_lora_weights(max_loras, lora_config)
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == 1
        )
        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_random_linear_replicated_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = linear(input_)[0]
            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("orientation", ["row", "column"])
@pytest.mark.parametrize("fully_shard", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_linear_parallel(
    default_vllm_config, dist_init, num_loras, orientation, fully_shard, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        fully_sharded_loras=fully_shard,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_linear_parallel_layer(idx: int = 0):
        if orientation == "row":
            linear = RowParallelLinear(
                4096,
                4096,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                RowParallelLinearWithLoRA(linear)
                if not fully_shard
                else RowParallelLinearWithShardedLoRA(linear)
            )
        else:
            linear = ColumnParallelLinear(
                4096,
                4096,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                ColumnParallelLinearWithLoRA(linear)
                if not fully_shard
                else ColumnParallelLinearWithShardedLoRA(linear)
            )
        lora_linear.create_lora_weights(max_loras, lora_config)
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == 1
        )

        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_random_linear_parallel_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = linear(input_)[0]
            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("repeats", [1, 2, 3])
@pytest.mark.parametrize("fully_shard", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_column_parallel_packed(
    default_vllm_config, dist_init, num_loras, repeats, fully_shard, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        fully_sharded_loras=fully_shard,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_column_parallel_packed_layer(idx: int = 0):
        if repeats == 2:
            linear = MergedColumnParallelLinear(
                4096,
                [4096] * repeats,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                MergedColumnParallelLinearWithLoRA(linear)
                if not fully_shard
                else MergedColumnParallelLinearWithShardedLoRA(linear)
            )
        elif repeats == 3:
            linear = QKVParallelLinear(
                4096,
                64,
                32,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                MergedQKVParallelLinearWithLoRA(linear)
                if not fully_shard
                else MergedQKVParallelLinearWithShardedLoRA(linear)
            )
        else:
            linear = QKVParallelLinear(
                4096,
                64,
                32,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                QKVParallelLinearWithLoRA(linear)
                if not fully_shard
                else QKVParallelLinearWithShardedLoRA(linear)
            )

        @dataclass
        class FakeConfig:
            hidden_size = 4096
            num_key_value_heads = 32
            num_attention_heads = 32

        n_slices = repeats
        lora_linear.create_lora_weights(
            max_loras, lora_config, model_config=FakeConfig()
        )
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == n_slices
        )

        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)

        linear, lora_linear = create_column_parallel_packed_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, sublora_dict = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
            repeats=repeats,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            result = linear(input_)[0]
            subloras = sublora_dict[lora_id]
            for i, sublora in enumerate(subloras):
                result[
                    :, sublora.lora_b.shape[0] * i : sublora.lora_b.shape[0] * (i + 1)
                ] += input_ @ sublora.lora_a.T @ sublora.lora_b.T * sublora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("num_slices", [3, 5])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_merged_column_parallel_variable_slice(
    default_vllm_config, dist_init, num_loras, num_slices, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)

    # Set number of output slices
    output_sizes = [1024 + i * 256 for i in range(num_slices)]
    total_output = sum(output_sizes)

    def create_layer(idx: int = 0):
        # Create linear layer
        linear = MergedColumnParallelLinear(
            4096,
            output_sizes,
            bias=False,
            params_dtype=torch.float16,
            prefix=f"layer_{idx}",
        )
        linear.weight.data = torch.rand_like(linear.weight.data)

        # Create linear layer with LoRA adapter
        lora_linear = MergedColumnParallelLinearVariableSliceWithLoRA(linear)
        lora_linear.create_lora_weights(max_loras, lora_config)
        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)
        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_layer(i)
        lora_linear.set_mapping(punica_wrapper)

        # Populate LoRA weights
        lora_dict, sublora_dict = {}, {}
        for slot_idx, lora_id in enumerate(id_to_index):
            if lora_id is not None:
                # Create random LoRA weights
                lora_a = torch.rand(8, 4096, dtype=torch.float16, device=device)
                lora_b = torch.rand(total_output, 8, dtype=torch.float16, device=device)
                lora_linear.set_lora(slot_idx, lora_a, lora_b)
                lora_dict[lora_id] = (lora_a, lora_b)

                # Split lora_b for expected computation
                sublora_dict[lora_id] = torch.split(lora_b, output_sizes, dim=0)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

        # Compute LoRA result
        lora_result = lora_linear(torch.cat(inputs))[0]

        # Compute expected result
        expected_results = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            result = linear(input_)[0]
            lora_a, _ = lora_dict[lora_id]
            offset = 0
            # Compute expected result for each sublora
            for lora_b_slice in sublora_dict[lora_id]:
                sz = lora_b_slice.shape[0]
                result[:, offset : offset + sz] += input_ @ lora_a.T @ lora_b_slice.T
                offset += sz
            expected_results.append(result)

        # Check that the LoRA result is close to the expected result
        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(
            lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
        )

        # Reset LoRA weights and check results with zero LoRA weights
        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

        # After resetting LoRA weights,
        # lora_linear should behave like the base linear layer
        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "seed", list(range(VOCAB_PARALLEL_EMBEDDING_TEST_NUM_RANDOM_SEEDS))
)
def test_vocab_parallel_embedding_indices(tp_size, seed, default_vllm_config):
    random.seed(seed)
    vocab_size = random.randint(4000, 64000)
    added_vocab_size = random.randint(0, 1024)
    org_vocab_size = vocab_size - added_vocab_size
    last_org_vocab_end_index = 0
    last_added_vocab_end_index = org_vocab_size
    computed_vocab_size = 0
    computed_org_vocab_size = 0
    computed_added_vocab_size = 0
    vocab_size_padded = -1

    all_org_tokens: list[int] = []
    all_added_tokens: list[int] = []
    token_ids: list[int] = []

    for tp_rank in range(tp_size):
        with (
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_rank",
                return_value=tp_rank,
            ),
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
        ):
            vocab_embedding = VocabParallelEmbedding(
                vocab_size, 1, org_num_embeddings=org_vocab_size
            )
        vocab_size_padded = vocab_embedding.num_embeddings_padded
        shard_indices = vocab_embedding.shard_indices
        # Assert that the ranges are contiguous
        assert shard_indices.org_vocab_start_index == last_org_vocab_end_index
        assert shard_indices.added_vocab_start_index == last_added_vocab_end_index

        # Ensure that we are not exceeding the vocab size
        computed_vocab_size += shard_indices.num_elements_padded
        computed_org_vocab_size += shard_indices.num_org_elements
        computed_added_vocab_size += shard_indices.num_added_elements

        # Ensure that the ranges are not overlapping
        all_org_tokens.extend(
            range(
                shard_indices.org_vocab_start_index, shard_indices.org_vocab_end_index
            )
        )
        all_added_tokens.extend(
            range(
                shard_indices.added_vocab_start_index,
                shard_indices.added_vocab_end_index,
            )
        )

        token_ids.extend(
            range(
                shard_indices.org_vocab_start_index, shard_indices.org_vocab_end_index
            )
        )
        token_ids.extend(
            [-1]
            * (shard_indices.num_org_elements_padded - shard_indices.num_org_elements)
        )
        token_ids.extend(
            range(
                shard_indices.added_vocab_start_index,
                shard_indices.added_vocab_end_index,
            )
        )
        token_ids.extend(
            [-1]
            * (
                shard_indices.num_added_elements_padded
                - shard_indices.num_added_elements
            )
        )

        last_org_vocab_end_index = shard_indices.org_vocab_end_index
        last_added_vocab_end_index = shard_indices.added_vocab_end_index

    assert computed_vocab_size == vocab_size_padded
    assert computed_org_vocab_size == org_vocab_size
    assert computed_added_vocab_size == added_vocab_size

    # Ensure that the ranges are not overlapping
    assert len(all_org_tokens) == len(set(all_org_tokens))
    assert len(all_added_tokens) == len(set(all_added_tokens))
    assert not set(all_org_tokens).intersection(set(all_added_tokens))

    token_ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    reindex_mapping = vocab_embedding.get_sharded_to_full_mapping()
    assert reindex_mapping is not None or tp_size == 1
    if reindex_mapping is not None:
        reindexed_token_ids = token_ids_tensor[reindex_mapping]
        expected = torch.tensor(list(range(0, vocab_size)))
        assert reindexed_token_ids[:vocab_size].equal(expected)
        assert torch.all(reindexed_token_ids[vocab_size:] == -1)


def test_get_masked_input_and_mask():
    x = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])

    # base tp 1 case, no padding
    modified_x, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        added_vocab_start_index=8,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(x, modified_x)

    # tp 2 case, no padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        added_vocab_start_index=8,
        added_vocab_end_index=10,
        num_org_vocab_padding=0,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 2, 3, 0, 0, 0, 0, 4, 5, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 4, 5])
    )

    # tp 4 case, no padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        added_vocab_start_index=8,
        added_vocab_end_index=9,
        num_org_vocab_padding=0,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=2,
        org_vocab_end_index=4,
        added_vocab_start_index=9,
        added_vocab_end_index=10,
        num_org_vocab_padding=0,
    )
    modified_x_rank_2, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=6,
        added_vocab_start_index=10,
        added_vocab_end_index=11,
        num_org_vocab_padding=0,
    )
    modified_x_rank_3, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=6,
        org_vocab_end_index=8,
        added_vocab_start_index=11,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_2, torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0])
    )
    assert torch.equal(
        modified_x_rank_3, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2])
    )

    # base tp 1 case, with padding
    modified_x, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        added_vocab_start_index=8,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13])
    )

    # tp 2 case, with padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        added_vocab_start_index=8,
        added_vocab_end_index=10,
        num_org_vocab_padding=2,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 2, 3, 0, 0, 0, 0, 6, 7, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 6, 7])
    )

    # tp 4 case, with padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        added_vocab_start_index=8,
        added_vocab_end_index=9,
        num_org_vocab_padding=2,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=2,
        org_vocab_end_index=4,
        added_vocab_start_index=9,
        added_vocab_end_index=10,
        num_org_vocab_padding=2,
    )
    modified_x_rank_2, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=6,
        added_vocab_start_index=10,
        added_vocab_end_index=11,
        num_org_vocab_padding=2,
    )
    modified_x_rank_3, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=6,
        org_vocab_end_index=8,
        added_vocab_start_index=11,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0, 4, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_2, torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 4, 0])
    )
    assert torch.equal(
        modified_x_rank_3, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 4])
    )


def test_variable_slice_lora_class_selection(default_vllm_config, dist_init):
    """Test that MergedColumnParallelLinearVariableSliceWithLoRA is selected
    only for nemotron-h style models (checkpoint has single weight but layer
    has 3+ output slices).

    This verifies that from_layer selects
    MergedColumnParallelLinearVariableSliceWithLoRA
    before ColumnParallelLinearWithLoRA for layers with 3+ output sizes, since
    ColumnParallelLinearWithLoRA's slice_lora_b assumes exactly 2 slices.
    """
    from vllm.lora.utils import from_layer

    lora_config = LoRAConfig(max_loras=8, max_lora_rank=8, lora_dtype=torch.float16)

    # Case 1: MergedColumnParallelLinear with 3+ output sizes and
    # packed_modules_list with 1 item (nemotron-h style)
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should be selected
    layer_3_slices = MergedColumnParallelLinear(
        4096, [1024, 1280, 1536], bias=False, params_dtype=torch.float16
    )
    packed_modules_single = ["mlp"]

    assert MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should handle 3+ slices"

    # ColumnParallelLinearWithLoRA should NOT match 3+ slices
    # (its slice_lora_b assumes exactly 2 slices)
    assert not ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), (
        "ColumnParallelLinearWithLoRA should NOT handle 3+ slices "
        "(slice_lora_b assumes 2 slices)"
    )

    # Verify from_layer selects the correct class (Variable, not base)
    selected_layer = from_layer(
        layer_3_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(
        selected_layer, MergedColumnParallelLinearVariableSliceWithLoRA
    ), (
        f"from_layer should select MergedColumnParallelLinearVariableSliceWithLoRA "
        f"for 3+ slices, got {type(selected_layer).__name__}"
    )

    # Case 2: MergedColumnParallelLinear with 2 output sizes and
    # packed_modules_list with 1 item (standard gate_up style)
    # -> ColumnParallelLinearWithLoRA should be selected
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should NOT match
    layer_2_slices = MergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )

    assert ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "ColumnParallelLinearWithLoRA should handle 2 slices"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should NOT handle 2 slices"

    # Verify from_layer selects ColumnParallelLinearWithLoRA for 2 slices
    selected_layer_2 = from_layer(
        layer_2_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(selected_layer_2, ColumnParallelLinearWithLoRA), (
        f"from_layer should select ColumnParallelLinearWithLoRA "
        f"for 2 slices, got {type(selected_layer_2).__name__}"
    )
    # But NOT the Variable subclass
    assert not isinstance(
        selected_layer_2, MergedColumnParallelLinearVariableSliceWithLoRA
    ), (
        "from_layer should NOT select "
        "MergedColumnParallelLinearVariableSliceWithLoRA for 2 slices"
    )

    # Case 3: MergedColumnParallelLinear with 3+ items in packed_modules_list
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should be selected
    packed_modules_three = ["gate_proj", "up_proj", "down_proj"]

    assert MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_three,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should handle 3+ packed modules"

    # Case 4: MergedColumnParallelLinear with 2 items in packed_modules_list
    # -> MergedColumnParallelLinearWithLoRA should handle this (not Variable)
    packed_modules_two = ["gate_proj", "up_proj"]

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA"
        " should NOT handle 2 packed modules"
    )

    assert MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), "MergedColumnParallelLinearWithLoRA should handle 2 packed modules"

    # Verify from_layer selects MergedColumnParallelLinearWithLoRA for 2 packed modules
    selected_layer_merged = from_layer(
        layer_2_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_layer_merged, MergedColumnParallelLinearWithLoRA), (
        f"from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for 2 packed modules, got {type(selected_layer_merged).__name__}"
    )

    fully_sharded_tp_lora_config = LoRAConfig(
        max_loras=8,
        max_lora_rank=16,
        lora_dtype=torch.float16,
        fully_sharded_loras=True,
    )
    fully_sharded_tp_layer = MergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )
    fully_sharded_tp_layer.tp_size = 2

    assert not MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=fully_sharded_tp_layer,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    ), "Generic merged wrapper should reject fully sharded TP layers"

    assert MergedColumnParallelLinearWithShardedLoRA.can_replace_layer(
        source_layer=fully_sharded_tp_layer,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    ), "Sharded merged wrapper should remain eligible for fully sharded TP layers"

    selected_fully_sharded_tp_layer = from_layer(
        fully_sharded_tp_layer,
        max_loras=8,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(
        selected_fully_sharded_tp_layer,
        MergedColumnParallelLinearWithShardedLoRA,
    ), (
        "from_layer should select MergedColumnParallelLinearWithShardedLoRA "
        "for fully sharded TP merged layers, got "
        f"{type(selected_fully_sharded_tp_layer).__name__}"
    )

    # Case 5: DeepSeek's fused_qkv_a_proj should reuse the generic merged
    # wrapper while preserving its custom base forward path.
    deepseek_fused_layer = DeepSeekV2FusedQkvAProjLinear(
        4096, [2048, 2048], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    selected_deepseek_layer = from_layer(
        deepseek_fused_layer,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_deepseek_layer, MergedColumnParallelLinearWithLoRA), (
        "from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for DeepSeek fused_qkv_a_proj, got {type(selected_deepseek_layer).__name__}"
    )

    fully_sharded_lora_config = LoRAConfig(
        max_loras=8,
        max_lora_rank=16,
        lora_dtype=torch.float16,
        fully_sharded_loras=True,
    )
    selected_fully_sharded_deepseek_layer = from_layer(
        deepseek_fused_layer,
        max_loras=8,
        lora_config=fully_sharded_lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(
        selected_fully_sharded_deepseek_layer,
        MergedColumnParallelLinearWithLoRA,
    ), (
        "from_layer should keep using MergedColumnParallelLinearWithLoRA "
        "for fused_qkv_a_proj when the base layer is effectively unsharded, got "
        f"{type(selected_fully_sharded_deepseek_layer).__name__}"
    )

    # Case 6: Generic subclass of MergedColumnParallelLinear with 2 packed
    # modules should still use the generic merged wrapper.
    class CustomMergedColumnParallelLinear(MergedColumnParallelLinear):
        pass

    custom_merged_layer = CustomMergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )
    assert MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=custom_merged_layer,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), "MergedColumnParallelLinearWithLoRA should handle subclasses"

    selected_custom_layer = from_layer(
        custom_merged_layer,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_custom_layer, MergedColumnParallelLinearWithLoRA), (
        f"from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for subclassed merged layers, got {type(selected_custom_layer).__name__}"
    )

    # Case 7: Plain ColumnParallelLinear (not merged) - common in many models
    # -> ColumnParallelLinearWithLoRA should be selected
    plain_column_parallel = ColumnParallelLinear(
        4096, 4096, bias=False, params_dtype=torch.float16
    )

    assert ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=plain_column_parallel,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "ColumnParallelLinearWithLoRA should handle plain ColumnParallelLinear"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=plain_column_parallel,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA "
        "should NOT handle plain ColumnParallelLinear"
    )

    # Verify from_layer selects ColumnParallelLinearWithLoRA for plain layer
    selected_plain = from_layer(
        plain_column_parallel,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(selected_plain, ColumnParallelLinearWithLoRA), (
        f"from_layer should select ColumnParallelLinearWithLoRA "
        f"for plain ColumnParallelLinear, got {type(selected_plain).__name__}"
    )

    # Case 8: MergedColumnParallelLinear with exactly 2 output sizes
    # and empty packed_modules_list
    # -> ColumnParallelLinearWithLoRA should NOT match (packed_modules_list != 1)
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should NOT match (< 3 slices)
    assert not ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=[],
    ), "ColumnParallelLinearWithLoRA should NOT handle empty packed_modules_list"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=[],
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA "
        "should NOT handle 2 slices even with empty packed_modules_list"
    )


@pytest.mark.parametrize(
    "wrapper_cls",
    [ColumnParallelLinearWithLoRA, ColumnParallelLinearWithShardedLoRA],
)
def test_get_and_maybe_dequant_weights_accepts_lora_wrappers(dist_init, wrapper_cls):
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    linear = ColumnParallelLinear(4096, 4096, bias=False, params_dtype=torch.float16)
    lora_linear = wrapper_cls(linear)

    # Should work with LoRA wrappers and return [out, in] weights.
    dequant_weight = get_and_maybe_dequant_weights(lora_linear, out_dtype=torch.float16)
    assert dequant_weight.shape == linear.weight.shape


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("fully_sharded", [False, True])
def test_deepseek_fused_qkv_a_proj_lora_preserves_base_forward(
    default_vllm_config, dist_init, device, stage, fully_sharded
):
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    dtype = (
        torch.float16
        if (current_platform.is_cuda_alike() or current_platform.is_xpu())
        else torch.float32
    )
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        lora_dtype=dtype,
        fully_sharded_loras=fully_sharded,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    class OffsetDeepSeekFusedQkvAProjLinear(DeepSeekV2FusedQkvAProjLinear):
        def forward(self, input_):
            output, output_bias = super().forward(input_)
            return output + 1, output_bias

    layer = OffsetDeepSeekFusedQkvAProjLinear(
        32, [16, 16], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    layer.weight.data = torch.rand_like(layer.weight.data, dtype=dtype)

    lora_layer = MergedColumnParallelLinearWithLoRA(layer)
    lora_layer.create_lora_weights(max_loras, lora_config)
    lora_layer.set_mapping(punica_wrapper)

    id_to_index = get_random_id_to_index(1, max_loras, log=False)
    active_slot = next(i for i, lora_id in enumerate(id_to_index) if lora_id == 1)
    lora_a = [
        torch.rand(8, 32, dtype=dtype, device=device),
        torch.rand(8, 32, dtype=dtype, device=device),
    ]
    lora_b = [
        torch.rand(16, 8, dtype=dtype, device=device),
        torch.rand(16, 8, dtype=dtype, device=device),
    ]
    lora_layer.set_lora(active_slot, lora_a=lora_a, lora_b=lora_b)

    inputs, index_mapping, prompt_mapping = create_random_inputs(
        active_lora_ids=[1],
        num_inputs=4,
        input_size=(1, 32),
        input_range=(0, 1),
        input_type=dtype,
        device=device,
    )
    lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
    punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

    lora_result = lora_layer(torch.cat(inputs))[0]

    expected_results = []
    for input_ in inputs:
        result = layer(input_)[0]
        result[:, :16] += input_ @ lora_a[0].T @ lora_b[0].T
        result[:, 16:] += input_ @ lora_a[1].T @ lora_b[1].T
        expected_results.append(result)

    rtol, atol = TOLERANCES[lora_result.dtype]
    torch.testing.assert_close(
        lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
    )

    merged_layer = OffsetDeepSeekFusedQkvAProjLinear(
        32, [16, 16], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    merged_layer.weight.data = layer.weight.data.clone()
    merged_layer.weight.data[:16].add_(lora_b[0] @ lora_a[0])
    merged_layer.weight.data[16:].add_(lora_b[1] @ lora_a[1])
    merged_result = merged_layer(torch.cat(inputs))[0]

    torch.testing.assert_close(lora_result, merged_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_replicated_lora_preserves_base_forward_for_subclasses(
    default_vllm_config, dist_init, device, stage
):
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    dtype = (
        torch.float16
        if current_platform.is_cuda_alike() or current_platform.is_xpu()
        else torch.float32
    )
    max_loras = 8
    lora_config = LoRAConfig(max_loras=max_loras, max_lora_rank=8, lora_dtype=dtype)
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    class OffsetReplicatedLinear(ReplicatedLinear):
        def forward(self, input_):
            output, output_bias = super().forward(input_)
            return output + 1, output_bias

    layer = OffsetReplicatedLinear(32, 16, bias=False, params_dtype=dtype)
    layer.weight.data = torch.rand_like(layer.weight.data, dtype=dtype)

    lora_layer = ReplicatedLinearWithLoRA(layer)
    lora_layer.create_lora_weights(max_loras, lora_config)
    lora_layer.set_mapping(punica_wrapper)

    id_to_index = get_random_id_to_index(1, max_loras, log=False)
    active_slot = next(i for i, lora_id in enumerate(id_to_index) if lora_id == 1)
    lora_a = torch.rand(8, 32, dtype=dtype, device=device)
    lora_b = torch.rand(16, 8, dtype=dtype, device=device)
    lora_layer.set_lora(active_slot, lora_a=lora_a, lora_b=lora_b)

    inputs, index_mapping, prompt_mapping = create_random_inputs(
        active_lora_ids=[1],
        num_inputs=4,
        input_size=(1, 32),
        input_range=(0, 1),
        input_type=dtype,
        device=device,
    )
    lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
    punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

    lora_result = lora_layer(torch.cat(inputs))[0]

    expected_results = []
    for input_ in inputs:
        result = layer(input_)[0]
        result += input_ @ lora_a.T @ lora_b.T
        expected_results.append(result)

    rtol, atol = TOLERANCES[lora_result.dtype]
    torch.testing.assert_close(
        lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
    )

    merged_layer = OffsetReplicatedLinear(32, 16, bias=False, params_dtype=dtype)
    merged_layer.weight.data = layer.weight.data.clone()
    merged_layer.weight.data.add_(lora_b @ lora_a)
    merged_result = merged_layer(torch.cat(inputs))[0]

    torch.testing.assert_close(lora_result, merged_result, rtol=rtol, atol=atol)
