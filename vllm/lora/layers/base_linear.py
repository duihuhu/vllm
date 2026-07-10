# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from functools import cache
from typing import Any

import torch
from transformers import PretrainedConfig

from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.config.lora import LoRAConfig
from vllm.distributed.utils import divide
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    is_forward_context_available,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.lora.edge_lora_metadata import (
    should_apply_edge_lora_remote_residual as should_apply_edge_lora_layer,
    trace_edge_lora_debug_event,
)

from .base import BaseLayerWithLoRA
from .utils import _get_lora_aux_cuda_stream, _get_lora_device


def _edge_lora_layer_name(layer: BaseLayerWithLoRA) -> str:
    base_layer = getattr(layer, "base_layer", None)
    prefix = getattr(base_layer, "prefix", None)
    if prefix:
        return str(prefix)
    layer_name = getattr(layer, "layer_name", None)
    if layer_name:
        return str(layer_name).removesuffix(".lora_linear_async")
    return layer.__class__.__name__


def should_apply_edge_lora_remote_residual(
    layer: BaseLayerWithLoRA,
    metadata: dict[str, dict[str, Any]],
) -> bool:
    layer_name = _edge_lora_layer_name(layer)
    return should_apply_edge_lora_layer(layer_name, metadata)


@cache
def _edge_lora_break_layers() -> frozenset[str]:
    raw = os.environ.get("VLLM_EDGE_LORA_BREAK_LAYERS")
    if not raw:
        return frozenset()
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def _should_record_edge_lora_break(layer_name: str) -> bool:
    break_layers = _edge_lora_break_layers()
    return not break_layers or layer_name in break_layers


def _edge_lora_request_scope_overlap_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_REQUEST_SCOPE_OVERLAP")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _edge_lora_ready_group_scheduler_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_READY_GROUP_SCHEDULER")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _edge_lora_defer_ready_group_flush_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_DEFER_READY_GROUP_FLUSH")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _edge_lora_request_scope_coordinator_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_REQUEST_SCOPE_COORDINATOR")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _edge_lora_wait_for_stage_flush_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_WAIT_FOR_STAGE_FLUSH")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _edge_lora_pre_base_submit_enabled() -> bool:
    raw = os.environ.get("VLLM_EDGE_LORA_PRE_BASE_SUBMIT")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


_EDGE_LORA_REQUEST_SCOPE_COORDINATOR_KEY = (
    "__edge_lora_request_scope_coordinator__")


def _edge_lora_ready_group_size() -> int:
    raw = os.environ.get("VLLM_EDGE_LORA_READY_GROUP_SIZE")
    if raw is None:
        return 1
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return 1


def _edge_lora_provider_group_id(
    *,
    layer_name: str,
    metadata: dict[str, dict[str, Any]],
) -> str | None:
    for decision in metadata.values():
        if not isinstance(decision, dict):
            continue
        group_by_layer = decision.get("edge_lora_provider_group_by_layer")
        if isinstance(group_by_layer, dict) and layer_name in group_by_layer:
            return str(group_by_layer[layer_name])
    return None


def _edge_lora_apply_coordinated_future_result(future: Any) -> bool:
    if getattr(future, "applied", False):
        return True
    output = getattr(future, "output", None)
    if output is None:
        return False
    coordinator = getattr(future, "coordinator", None)
    if coordinator is None or not hasattr(coordinator, "pop_result"):
        return False
    residual = coordinator.pop_result(future.item_id)
    if residual is None:
        return False
    output.add_(residual)
    future.applied = True
    return True


def flush_edge_lora_request_scope_stage(
    dependency_stage: str | None,
) -> list[int]:
    """Flush request-scope edge LoRA work for one dependency stage."""
    if not _edge_lora_request_scope_coordinator_enabled():
        return []
    try:
        forward_context = get_forward_context()
    except AssertionError:
        return []
    completed_item_ids: list[int] = []
    for key, coordinator in list(forward_context.additional_kwargs.items()):
        if not (isinstance(key, tuple)
                and key
                and key[0] == _EDGE_LORA_REQUEST_SCOPE_COORDINATOR_KEY):
            continue
        if not hasattr(coordinator, "flush_stage"):
            continue
        completed_item_ids.extend(coordinator.flush_stage(dependency_stage))
    for future in list(forward_context.additional_kwargs.get(
            "__edge_lora_coordinated_pending_futures__", [])):
        if getattr(future, "dependency_stage", None) != dependency_stage:
            continue
        _edge_lora_apply_coordinated_future_result(future)
    if completed_item_ids:
        trace_edge_lora_debug_event("lora_request_scope_stage_flush", {
            "dependency_stage": dependency_stage,
            "completed_item_ids": completed_item_ids,
        })
    return completed_item_ids


def _edge_lora_dependency_stage(
    *,
    layer_name: str,
    metadata: dict[str, dict[str, Any]],
) -> str | None:
    for decision in metadata.values():
        if not isinstance(decision, dict):
            continue
        stage_by_layer = decision.get("edge_lora_dependency_stage_by_layer")
        if isinstance(stage_by_layer, dict) and layer_name in stage_by_layer:
            return str(stage_by_layer[layer_name])
    return None


def _edge_lora_provider_meta_summary(provider: Any) -> dict[str, Any] | None:
    meta = getattr(provider, "last_meta", None)
    if not isinstance(meta, dict):
        return None
    summary_keys = (
        "adapter_identity",
        "actual_output_shape",
        "async_refresh_background",
        "async_refresh_enabled",
        "cache_entries",
        "cache_scope",
        "cold_miss_async_fallback",
        "cold_miss_stale_first_zero_residual",
        "edge_lora_batch_plan",
        "edge_lora_batch_plan_cross_request",
        "edge_lora_batch_plan_finished",
        "edge_lora_batch_plan_result_count",
        "edge_lora_batch_plan_size",
        "edge_lora_batch_plan_unique_request_count",
        "edge_lora_batch_plan_unique_request_ids",
        "layer_name",
        "provider_port",
        "provider_request_port",
        "provider_ready_ms",
        "provider_roundtrip_ms",
        "provider_hidden_fraction",
        "provider_hidden_ms",
        "provider_wait_ms",
        "request_scope_batch_plan",
        "batch_plan_item_count",
        "batch_plan_cross_request",
        "batch_plan_request_ids",
        "batch_plan_row_counts",
        "request_scope_overlap_future",
        "edge_lora_provider_group_id",
        "edge_lora_provider_group_layers",
        "edge_lora_provider_group_modules",
        "edge_lora_provider_group_dependency_stages",
        "edge_lora_provider_group_dependency_stage_count",
        "edge_lora_provider_group_stage_batch_safe",
        "edge_lora_provider_group_request_scope_only",
        "request_output_shape",
        "request_payload_bytes",
        "request_wire_dtype",
        "response_payload_bytes",
        "stale_residual_every_n",
        "stale_residual_reused",
        "stale_residual_refresh_reason",
    )
    return {key: meta[key] for key in summary_keys if key in meta}


def _edge_lora_future_summary(future: Any | None) -> dict[str, Any] | None:
    if future is None:
        return None
    if isinstance(future, list):
        return {
            "future_type": "list",
            "future_count": len(future),
            "future_items": [
                _edge_lora_future_summary(item) for item in future
            ],
        }
    summary: dict[str, Any] = {
        "future_type": type(future).__name__,
    }
    provider_start_s = getattr(future, "provider_start_s", None)
    if isinstance(provider_start_s, (float, int)):
        summary["provider_start_known"] = True
    if hasattr(future, "plan"):
        plan = future.plan
        summary.update({
            "edge_lora_batch_plan": True,
            "edge_lora_batch_plan_size": len(getattr(plan, "items", ())),
            "edge_lora_batch_plan_cross_request":
            bool(getattr(plan, "is_cross_request", False)),
            "edge_lora_stage_batch_plan":
            type(plan).__name__ == "EdgeLoRAStageBatchPlan",
        })
        layer_names = getattr(plan, "layer_names", None)
        if layer_names is not None:
            summary["edge_lora_stage_batch_plan_layer_names"] = list(
                layer_names)
        segment_descriptors = getattr(plan, "segment_descriptors", None)
        if segment_descriptors is not None:
            summary["edge_lora_stage_batch_plan_segment_count"] = len(
                segment_descriptors)
        dependency_stage = getattr(plan, "dependency_stage", None)
        if dependency_stage is not None:
            summary["edge_lora_stage_batch_plan_dependency_stage"] = (
                dependency_stage)
    if hasattr(future, "batch_key") and hasattr(future, "item_id"):
        batch_key = future.batch_key
        summary.update({
            "edge_lora_pending_batch": True,
            "edge_lora_pending_item_id": getattr(future, "item_id", None),
            "edge_lora_pending_layer_name": getattr(batch_key, "layer_name", None),
            "edge_lora_pending_group_id": getattr(batch_key, "group_id", None),
        })
    if hasattr(future, "coordinator") and hasattr(future, "item_id"):
        summary.update({
            "edge_lora_coordinated_pending": True,
            "edge_lora_pending_item_id": getattr(future, "item_id", None),
            "edge_lora_pending_dependency_stage":
            getattr(future, "dependency_stage", None),
            "edge_lora_pending_group_id": getattr(future, "group_id", None),
        })
        if getattr(future, "applied", None) is not None:
            summary["edge_lora_pending_applied"] = bool(
                getattr(future, "applied", False))
    if hasattr(future, "futures"):
        summary["grouped_future_count"] = len(getattr(future, "futures", ()))
    request_ids = getattr(future, "request_ids", None)
    if request_ids is not None:
        summary["request_ids"] = list(request_ids)
    group_id = getattr(future, "group_id", None)
    if group_id is not None:
        summary["group_id"] = group_id
    return summary


def _edge_lora_future_provider_start_s(future: Any | None) -> float | None:
    if future is None:
        return None
    if isinstance(future, list):
        starts = [
            start for item in future
            if (start := _edge_lora_future_provider_start_s(item)) is not None
        ]
        return min(starts) if starts else None
    provider_start_s = getattr(future, "provider_start_s", None)
    if isinstance(provider_start_s, (float, int)):
        return float(provider_start_s)
    return None


def _trace_edge_lora_hook_submit(
    *,
    layer_name: str,
    punica_wrapper: Any,
    metadata: dict[str, dict[str, Any]] | None,
    provider: Any,
    x: torch.Tensor,
    output: torch.Tensor,
    future: Any | None,
    path: str,
) -> None:
    trace_edge_lora_debug_event("lora_hook_submit", {
        "layer": layer_name,
        "request_ids": sorted(metadata or {}),
        "has_metadata": bool(metadata),
        "has_provider": provider is not None,
        "provider_type": type(provider).__name__ if provider is not None else None,
        "is_prefill": bool(getattr(punica_wrapper, "is_prefill", False)),
        "has_token_adapter_identities": getattr(
            punica_wrapper, "edge_lora_token_adapter_identities", None)
        is not None,
        "input_shape": list(x.shape),
        "output_shape": list(output.shape),
        "request_scope_overlap_path": path,
        "future": _edge_lora_future_summary(future),
        "provider_meta": _edge_lora_provider_meta_summary(provider),
    })


def _trace_edge_lora_hook_result(
    *,
    layer_name: str,
    punica_wrapper: Any,
    metadata: dict[str, dict[str, Any]] | None,
    provider: Any,
    x: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor | None,
    residual_applied: bool,
    skip_reason: str | None = None,
    overlap_meta: dict[str, Any] | None = None,
) -> None:
    trace_edge_lora_debug_event("lora_hook_result", {
        "layer": layer_name,
        "request_ids": sorted(metadata or {}),
        "has_metadata": bool(metadata),
        "has_provider": provider is not None,
        "provider_type": type(provider).__name__ if provider is not None else None,
        "is_prefill": bool(getattr(punica_wrapper, "is_prefill", False)),
        "has_token_adapter_identities": getattr(
            punica_wrapper, "edge_lora_token_adapter_identities", None)
        is not None,
        "input_shape": list(x.shape),
        "output_shape": list(output.shape),
        "residual_shape": list(residual.shape)
        if residual is not None else None,
        "residual_applied": residual_applied,
        "skip_reason": skip_reason,
        "overlap_meta": overlap_meta,
        "provider_meta": _edge_lora_provider_meta_summary(provider),
    })


def maybe_apply_edge_lora_remote_residual(
    layer: BaseLayerWithLoRA,
    x: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Hook for edge-owned LoRA residuals.

    The scheduler metadata already reaches the Punica wrapper. This hook is a
    no-op until a remote residual backend is attached.
    """
    layer_name = _edge_lora_layer_name(layer)
    if not _should_record_edge_lora_break(layer_name):
        return output
    return _apply_edge_lora_remote_residual(layer=layer, x=x, output=output)


def maybe_submit_edge_lora_remote_residual(
    layer: BaseLayerWithLoRA,
    x: torch.Tensor,
    output: torch.Tensor,
) -> Any | None:
    if not _edge_lora_request_scope_overlap_enabled():
        return None
    layer_name = _edge_lora_layer_name(layer)
    if not _should_record_edge_lora_break(layer_name):
        return None
    punica_wrapper = layer.punica_wrapper
    metadata = getattr(punica_wrapper, "edge_lora_execution_metadata", None)
    provider = getattr(punica_wrapper, "edge_lora_residual_provider", None)
    if (not metadata or provider is None
            or not should_apply_edge_lora_remote_residual(layer, metadata)):
        return None
    batch_plan_provider = getattr(
        punica_wrapper,
        "edge_lora_batch_plan_provider",
        None,
    )
    force_batch_plan = batch_plan_provider is not None
    if (_edge_lora_request_scope_coordinator_enabled()
            and hasattr(provider, "ready_group_key")):
        try:
            forward_context = get_forward_context()
        except AssertionError:
            forward_context = None
        if forward_context is not None:
            from vllm.lora.edge_lora_provider import (
                EdgeLoRACoordinatedPendingFuture,
                EdgeLoRAReadyGroupAccumulator,
                EdgeLoRARequestScopeCoordinator,
            )

            max_group_size = _edge_lora_ready_group_size()
            coordinator_key = (
                _EDGE_LORA_REQUEST_SCOPE_COORDINATOR_KEY,
                id(provider),
                max_group_size,
                force_batch_plan,
            )
            coordinator = forward_context.additional_kwargs.get(
                coordinator_key)
            if coordinator is None:
                coordinator = EdgeLoRARequestScopeCoordinator(
                    EdgeLoRAReadyGroupAccumulator(
                        provider,
                        batch_plan_provider=batch_plan_provider,
                        max_group_size=max_group_size,
                        force_batch_plan=force_batch_plan,
                    ))
                forward_context.additional_kwargs[
                    coordinator_key] = coordinator
            group_id = _edge_lora_provider_group_id(
                layer_name=layer_name,
                metadata=metadata,
            )
            item_id = coordinator.enqueue_ready(
                layer=layer,
                x=x,
                output=output,
                metadata=metadata,
                token_adapter_identities=getattr(
                    punica_wrapper,
                    "edge_lora_token_adapter_identities",
                    None),
                group_id=group_id,
            )
            if item_id is not None:
                future = EdgeLoRACoordinatedPendingFuture(
                    coordinator=coordinator,
                    item_id=item_id,
                    dependency_stage=_edge_lora_dependency_stage(
                        layer_name=layer_name,
                        metadata=metadata,
                    ),
                    provider_start_s=time.perf_counter(),
                    group_id=group_id,
                    output=output,
                )
                forward_context.additional_kwargs.setdefault(
                    "__edge_lora_coordinated_pending_futures__", []).append(
                        future)
                _trace_edge_lora_hook_submit(
                    layer_name=layer_name,
                    punica_wrapper=punica_wrapper,
                    metadata=metadata,
                    provider=provider,
                    x=x,
                    output=output,
                    future=future,
                    path="request_scope_coordinator",
                )
                return future
    ready_group_available = (
        _edge_lora_ready_group_scheduler_enabled()
        and hasattr(provider, "ready_group_key")
        and (force_batch_plan
             or hasattr(provider, "submit_grouped_request_scope_residuals")))
    if ready_group_available:
        from vllm.lora.edge_lora_provider import (
            EdgeLoRAPendingBatchFuture,
            EdgeLoRAReadyGroupRuntime,
            EdgeLoRAReadyGroupScheduler,
        )

        max_group_size = _edge_lora_ready_group_size()
        scheduler = getattr(punica_wrapper, "edge_lora_ready_group_scheduler",
                            None)
        if (scheduler is None
                or getattr(scheduler, "provider", None) is not provider
                or getattr(scheduler, "max_group_size", None)
                != max_group_size
                or getattr(scheduler, "force_batch_plan", None)
                != force_batch_plan):
            scheduler = EdgeLoRAReadyGroupScheduler(
                provider,
                max_group_size=max_group_size,
                force_batch_plan=force_batch_plan,
            )
            setattr(punica_wrapper, "edge_lora_ready_group_scheduler",
                    scheduler)
        ready_output = scheduler.enqueue(
            layer=layer,
            x=x,
            output=output,
            metadata=metadata,
            token_adapter_identities=getattr(
                punica_wrapper, "edge_lora_token_adapter_identities", None),
            group_id=_edge_lora_provider_group_id(
                layer_name=layer_name,
                metadata=metadata,
            ),
            defer_until_finish=_edge_lora_defer_ready_group_flush_enabled(),
        )
        runtime = EdgeLoRAReadyGroupRuntime(
            provider,
            batch_plan_provider=batch_plan_provider,
        )
        if isinstance(ready_output, EdgeLoRAPendingBatchFuture):
            future = ready_output
            _trace_edge_lora_hook_submit(
                layer_name=layer_name,
                punica_wrapper=punica_wrapper,
                metadata=metadata,
                provider=provider,
                x=x,
                output=output,
                future=future,
                path="ready_group_deferred",
            )
            return future
        if ready_output is not None:
            submitted = runtime.submit_ready_outputs([ready_output])
            future = submitted[0] if submitted else None
            _trace_edge_lora_hook_submit(
                layer_name=layer_name,
                punica_wrapper=punica_wrapper,
                metadata=metadata,
                provider=provider,
                x=x,
                output=output,
                future=future,
                path="ready_group",
            )
            return future
        flushed = runtime.flush_scheduler(scheduler)
        if flushed:
            future = flushed[0] if len(flushed) == 1 else flushed
            _trace_edge_lora_hook_submit(
                layer_name=layer_name,
                punica_wrapper=punica_wrapper,
                metadata=metadata,
                provider=provider,
                x=x,
                output=output,
                future=future,
                path="ready_group_flush",
            )
            return future
    if not hasattr(provider, "submit_request_scope_residual"):
        return None
    future = provider.submit_request_scope_residual(
        layer=layer,
        x=x,
        output=output,
        metadata=metadata,
        token_adapter_identities=getattr(
            punica_wrapper, "edge_lora_token_adapter_identities", None),
    )
    _trace_edge_lora_hook_submit(
        layer_name=layer_name,
        punica_wrapper=punica_wrapper,
        metadata=metadata,
        provider=provider,
        x=x,
        output=output,
        future=future,
        path="single_future",
    )
    return future


def maybe_submit_edge_lora_remote_residual_pre_base(
    layer: BaseLayerWithLoRA,
    x: torch.Tensor,
    output_size: int,
) -> Any | None:
    if not _edge_lora_pre_base_submit_enabled():
        return None
    if x.ndim not in (2, 3):
        return None
    x_flat = x.flatten(0, 1) if x.ndim == 3 else x
    output_template = torch.empty(
        (x_flat.shape[0], output_size),
        device=x_flat.device,
        dtype=x_flat.dtype,
    )
    return maybe_submit_edge_lora_remote_residual(layer, x_flat,
                                                  output_template)


def maybe_bind_edge_lora_remote_residual_output(
    residual_future: Any | None,
    output: torch.Tensor,
) -> None:
    if residual_future is None:
        return
    if hasattr(residual_future, "output"):
        residual_future.output = output


def maybe_finish_edge_lora_remote_residual(
    layer: BaseLayerWithLoRA,
    x: torch.Tensor,
    output: torch.Tensor,
    residual_future: Any | None,
) -> torch.Tensor:
    if residual_future is None:
        return maybe_apply_edge_lora_remote_residual(layer, x, output)
    punica_wrapper = layer.punica_wrapper
    provider = getattr(punica_wrapper, "edge_lora_residual_provider", None)
    if provider is None:
        return output
    trace_provider = provider
    finish_start_s = time.perf_counter()
    provider_start_s = _edge_lora_future_provider_start_s(residual_future)
    future_summary = _edge_lora_future_summary(residual_future)
    if isinstance(residual_future, list):
        from vllm.lora.edge_lora_provider import EdgeLoRAReadyGroupRuntime

        batch_plan_provider = getattr(
            punica_wrapper,
            "edge_lora_batch_plan_provider",
            None,
        )
        runtime = EdgeLoRAReadyGroupRuntime(
            provider,
            batch_plan_provider=batch_plan_provider,
        )
        results = runtime.finish_ready_outputs(residual_future)
        residual = results[0][0] if results and results[0] else None
        trace_provider = batch_plan_provider or provider
    elif hasattr(residual_future, "batch_key") and hasattr(
            residual_future, "item_id"):
        from vllm.lora.edge_lora_provider import EdgeLoRAReadyGroupRuntime

        batch_plan_provider = getattr(
            punica_wrapper,
            "edge_lora_batch_plan_provider",
            None,
        )
        runtime = EdgeLoRAReadyGroupRuntime(
            provider,
            batch_plan_provider=batch_plan_provider,
        )
        results = runtime.finish_ready_outputs([residual_future])
        residual = results[0][0] if results and results[0] else None
        trace_provider = batch_plan_provider or provider
    elif hasattr(residual_future, "coordinator") and hasattr(
            residual_future, "item_id"):
        if _edge_lora_wait_for_stage_flush_enabled():
            _trace_edge_lora_hook_result(
                layer_name=_edge_lora_layer_name(layer),
                punica_wrapper=punica_wrapper,
                metadata=getattr(
                    punica_wrapper, "edge_lora_execution_metadata", None),
                provider=trace_provider,
                x=x,
                output=output,
                residual=None,
                residual_applied=False,
                skip_reason="waiting_for_stage_flush",
                overlap_meta={
                    "future": future_summary,
                },
            )
            return output
        coordinator = residual_future.coordinator
        residual = coordinator.pop_result(residual_future.item_id)
        if residual is None:
            coordinator.flush_stage(residual_future.dependency_stage)
            residual = coordinator.pop_result(residual_future.item_id)
    elif hasattr(residual_future, "plan"):
        from vllm.lora.edge_lora_provider import EdgeLoRAReadyGroupRuntime

        batch_plan_provider = getattr(
            punica_wrapper,
            "edge_lora_batch_plan_provider",
            None,
        )
        runtime = EdgeLoRAReadyGroupRuntime(
            provider,
            batch_plan_provider=batch_plan_provider,
        )
        results = runtime.finish_ready_outputs([residual_future])
        residual = results[0][0] if results and results[0] else None
        trace_provider = batch_plan_provider or provider
    elif (hasattr(residual_future, "futures")
            and hasattr(provider, "finish_grouped_request_scope_residuals")):
        residuals = provider.finish_grouped_request_scope_residuals(
            residual_future)
        residual = residuals[0] if residuals else None
    else:
        if not hasattr(provider, "finish_request_scope_residual"):
            return output
        residual = provider.finish_request_scope_residual(residual_future)
    finish_ready_s = time.perf_counter()
    finish_wait_ms = (finish_ready_s - finish_start_s) * 1000.0
    overlap_meta = {
        "hook_finish_wait_ms": finish_wait_ms,
        "future": future_summary,
    }
    if provider_start_s is not None:
        hook_total_ms = (finish_ready_s - provider_start_s) * 1000.0
        overlap_meta.update({
            "hook_submit_to_finish_ms": hook_total_ms,
            "hook_hidden_ms": max(0.0, hook_total_ms - finish_wait_ms),
            "hook_hidden_fraction": (
                max(0.0, hook_total_ms - finish_wait_ms) / hook_total_ms
                if hook_total_ms > 0.0 else 0.0),
        })
    if residual is None:
        _trace_edge_lora_hook_result(
            layer_name=_edge_lora_layer_name(layer),
            punica_wrapper=punica_wrapper,
            metadata=getattr(punica_wrapper, "edge_lora_execution_metadata", None),
            provider=trace_provider,
            x=x,
            output=output,
            residual=None,
            residual_applied=False,
            skip_reason="provider_future_returned_none",
            overlap_meta=overlap_meta,
        )
        return output
    output.add_(residual)
    _trace_edge_lora_hook_result(
        layer_name=_edge_lora_layer_name(layer),
        punica_wrapper=punica_wrapper,
        metadata=getattr(punica_wrapper, "edge_lora_execution_metadata", None),
        provider=trace_provider,
        x=x,
        output=output,
        residual=residual,
        residual_applied=True,
        overlap_meta=overlap_meta,
    )
    return output


@eager_break_during_capture
def _apply_edge_lora_remote_residual(
    layer: BaseLayerWithLoRA,
    x: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Apply edge-owned residuals with graph-safe output semantics."""
    punica_wrapper = layer.punica_wrapper
    metadata = getattr(punica_wrapper, "edge_lora_execution_metadata", None)
    provider = getattr(punica_wrapper, "edge_lora_residual_provider", None)
    trace_edge_lora_debug_event("lora_hook_metadata", {
        "layer": _edge_lora_layer_name(layer),
        "request_ids": sorted(metadata or {}),
        "has_metadata": bool(metadata),
        "has_provider": provider is not None,
        "has_token_adapter_identities": getattr(
            punica_wrapper, "edge_lora_token_adapter_identities", None)
        is not None,
    })
    if not metadata or provider is None:
        _trace_edge_lora_hook_result(
            layer_name=_edge_lora_layer_name(layer),
            punica_wrapper=punica_wrapper,
            metadata=metadata,
            provider=provider,
            x=x,
            output=output,
            residual=None,
            residual_applied=False,
            skip_reason="missing_metadata_or_provider",
        )
        return output
    if not should_apply_edge_lora_remote_residual(layer, metadata):
        _trace_edge_lora_hook_result(
            layer_name=_edge_lora_layer_name(layer),
            punica_wrapper=punica_wrapper,
            metadata=metadata,
            provider=provider,
            x=x,
            output=output,
            residual=None,
            residual_applied=False,
            skip_reason="unmatched_layer",
        )
        return output
    residual = provider(
        layer=layer,
        x=x,
        output=output,
        metadata=metadata,
        token_adapter_identities=getattr(
            punica_wrapper, "edge_lora_token_adapter_identities", None),
    )
    if residual is None:
        _trace_edge_lora_hook_result(
            layer_name=_edge_lora_layer_name(layer),
            punica_wrapper=punica_wrapper,
            metadata=metadata,
            provider=provider,
            x=x,
            output=output,
            residual=None,
            residual_applied=False,
            skip_reason="provider_returned_none",
        )
        return output
    output.add_(residual)
    _trace_edge_lora_hook_result(
        layer_name=_edge_lora_layer_name(layer),
        punica_wrapper=punica_wrapper,
        metadata=metadata,
        provider=provider,
        x=x,
        output=output,
        residual=residual,
        residual_applied=True,
    )
    return output


if envs.VLLM_LORA_ENABLE_DUAL_STREAM:

    def lora_linear_async(
        layer_name: str,
        output_size: int,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        forward_context: ForwardContext = get_forward_context()
        self = forward_context.no_compile_layers[layer_name]
        return self._apply_async_impl(x, bias)

    def lora_linear_async_fake(
        layer_name: str,
        output_size: int,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The real function reshapes output back to the original 3D shape
        # when the input has an extra batch dimension (transformers backend).
        if x.ndim == 3:
            return torch.empty(
                (x.size(0), x.size(1), output_size),
                device=x.device,
                dtype=x.dtype,
            )
        return torch.empty(
            (x.size(0), output_size),
            device=x.device,
            dtype=x.dtype,
        )

    direct_register_custom_op(
        op_name="lora_linear_async",
        op_func=lora_linear_async,
        fake_impl=lora_linear_async_fake,
    )


class BaseLinearLayerWithLoRA(BaseLayerWithLoRA):
    def __init__(self, base_layer: LinearBase):
        super().__init__()

        self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
        self.base_layer = base_layer
        self.input_size = self.base_layer.input_size
        # Ensure tp_size and tp_rank consistency with the base_layer.
        self.tp_size = self.base_layer.tp_size
        self.tp_rank = self.base_layer.tp_rank
        self.device = _get_lora_device(self.base_layer)
        self._init_lora_stream_context()
        self.output_slices: tuple[int, ...]
        self.output_size: int
        self.n_slices: int

    def _init_lora_stream_context(self) -> None:
        if not self._enable_aux_cuda_stream:
            return
        vllm_config = get_current_vllm_config()
        self._lora_stream = _get_lora_aux_cuda_stream()
        assert current_platform.is_cuda_alike()
        self._events = [torch.cuda.Event(), torch.cuda.Event()]
        # lora_linear avoids prefix conflicts with the base layer
        self.layer_name = self.base_layer.prefix + ".lora_linear_async"
        compilation_config = vllm_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError("Duplicate layer name: {}".format(self.layer_name))
        compilation_config.static_forward_context[self.layer_name] = self

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        self.lora_config = lora_config
        if isinstance(self.base_layer, ReplicatedLinear):
            lora_a_out_size = lora_config.max_lora_rank
            lora_b_out_size = self.output_size

        elif isinstance(self.base_layer, ColumnParallelLinear):
            lora_a_out_size = (
                lora_config.max_lora_rank
                if not lora_config.fully_sharded_loras
                else divide(lora_config.max_lora_rank, self.tp_size)
            )
            lora_b_out_size = self.output_size

        elif isinstance(self.base_layer, RowParallelLinear):
            lora_a_out_size = lora_config.max_lora_rank
            lora_b_out_size = (
                self.output_size
                if not lora_config.fully_sharded_loras
                else divide(self.output_size, self.tp_size)
            )
        else:
            raise NotImplementedError

        self.lora_a_stacked = tuple(
            torch.zeros(
                max_loras,
                1,
                lora_a_out_size,
                self.input_size,
                dtype=lora_config.lora_dtype,
                device=self.device,
            )
            for _ in range(self.n_slices)
        )
        self.lora_b_stacked = tuple(
            torch.zeros(
                max_loras,
                1,
                lora_b_out_size,
                lora_config.max_lora_rank,
                dtype=lora_config.lora_dtype,
                device=self.device,
            )
            for _ in range(self.n_slices)
        )
        self.output_slices = (self.lora_b_stacked[0].shape[2],)

    def reset_lora(self, index: int):
        for s_index in range(self.n_slices):
            self.lora_a_stacked[s_index][index] = 0
            self.lora_b_stacked[s_index][index] = 0

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ):
        # Except for QKVParallelLinearWithLoRA and
        # MergedColumnParallelLinearWithLoRA, all other linear LoRA layers
        # store weights in a tuple of size 1. These two layers will
        # override this function.
        assert isinstance(lora_a, torch.Tensor)
        assert isinstance(lora_b, torch.Tensor)
        assert (
            len(self.lora_a_stacked) == len(self.lora_b_stacked) == self.n_slices == 1
        )

        self.reset_lora(index)
        if self.tp_size > 1:
            lora_a = self.slice_lora_a(lora_a)
            lora_b = self.slice_lora_b(lora_b)

        self.lora_a_stacked[0][index, 0, : lora_a.shape[0], : lora_a.shape[1]].copy_(
            lora_a, non_blocking=True
        )
        self.lora_b_stacked[0][index, 0, : lora_b.shape[0], : lora_b.shape[1]].copy_(
            lora_b, non_blocking=True
        )

    def apply(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        # is_forward_context_available for tower modules
        if self._enable_aux_cuda_stream and is_forward_context_available():
            output_size = sum(self.output_slices)
            return torch.ops.vllm.lora_linear_async(
                self.layer_name, output_size, x, bias
            )
        else:
            return self._apply_sync(x, bias)

    def _apply_sync(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual_future = maybe_submit_edge_lora_remote_residual_pre_base(
            self, x, sum(self.output_slices))
        output = self.base_layer.quant_method.apply(self.base_layer, x, bias)
        return self._apply_lora_to_output(x, output, residual_future)

    def _apply_base_forward(self, x: torch.Tensor) -> torch.Tensor:
        residual_future = maybe_submit_edge_lora_remote_residual_pre_base(
            self, x, sum(self.output_slices))
        base_output = self.base_layer(x)
        output = base_output[0] if isinstance(base_output, tuple) else base_output
        return self._apply_lora_to_output(x, output, residual_future)

    def _apply_lora_to_output(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        residual_future: Any | None = None,
    ) -> torch.Tensor:
        original_shape = output.shape if output.ndim == 3 else None

        # In transformers backend, x and output have extra batch dimension like
        # (1, seq_len, hidden_dim), while punica expects (seq_len, hidden_dim),
        # therefore we need to flatten the batch dimensions.
        if x.ndim == 3 and output.ndim == 3:
            output = output.flatten(0, 1)
            x = x.flatten(0, 1)

        maybe_bind_edge_lora_remote_residual_output(residual_future, output)
        if residual_future is None:
            residual_future = maybe_submit_edge_lora_remote_residual(
                self, x, output)
        lora_output: torch.Tensor | None = self.punica_wrapper.add_lora_linear(
            output, x, self.lora_a_stacked, self.lora_b_stacked, 1.0, self.output_slices
        )
        if not current_platform.can_update_inplace():
            output = lora_output
        maybe_bind_edge_lora_remote_residual_output(residual_future, output)
        output = maybe_finish_edge_lora_remote_residual(
            self, x, output, residual_future)

        # Reshape the flattened output back to its original shape,
        # as some MM encoders cannot handle flattened inputs.
        if original_shape is not None:
            output = output.reshape(original_shape)

        return output

    def _apply_async_impl(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Forward pass with base linear and LoRA on separate CUDA streams
        for overlap, using maybe_execute_in_parallel.
        Base layer runs on default stream; LoRA runs on aux stream.
        """
        assert envs.VLLM_LORA_ENABLE_DUAL_STREAM
        assert x.ndim in (2, 3)
        num_tokens = x.size(0) if x.ndim == 2 else x.size(1)
        output_size = sum(self.output_slices)

        def base_fn() -> torch.Tensor:
            return self.base_layer.quant_method.apply(self.base_layer, x, bias)

        def lora_fn() -> torch.Tensor:
            # Must be zeros, not empty: _lora_expand_kernel exits early (without
            # writing) when lora_id == -1 (no active LoRA). If uninitialized,
            # output.add_(lora_result) below would corrupt the base output.
            lora_output = torch.zeros(
                (num_tokens, output_size),
                device=self.device,
                dtype=x.dtype,
            )

            # Flatten the batch dimension for the transformers backend
            # (which uses shape (1, seq_len, hidden)), matching _apply_sync.
            x_2d = x.flatten(0, 1) if x.ndim == 3 else x
            self.punica_wrapper.add_lora_linear(
                lora_output,
                x_2d,
                self.lora_a_stacked,
                self.lora_b_stacked,
                1.0,
                self.output_slices,
                add_inputs=False,
            )
            return lora_output

        output, lora_result = maybe_execute_in_parallel(
            base_fn,
            lora_fn,
            self._events[0],
            self._events[1],
            self._lora_stream,
        )

        original_shape = output.shape if output.ndim == 3 else None

        # In transformers backend, x and output have extra batch dimension like
        # (1, seq_len, hidden_dim), while punica expects (seq_len, hidden_dim),
        # therefore we need to flatten the batch dimensions.
        if x.ndim == 3 and output.ndim == 3:
            output = output.flatten(0, 1)
            x = x.flatten(0, 1)

        output.add_(lora_result)

        # Reshape the flattened output back to its original shape,
        # as some MM encoders cannot handle flattened inputs.
        if original_shape is not None:
            output = output.reshape(original_shape)

        return output

    @property
    def weight(self) -> torch.Tensor:
        # unquantizedLinear
        if hasattr(self.base_layer, "weight"):
            return self.base_layer.weight
        # Compressed Tensor
        elif hasattr(self.base_layer, "weight_packed"):
            return self.base_layer.weight_packed
        # GPTQ/AWQ
        elif hasattr(self.base_layer, "qweight"):
            return self.base_layer.qweight
        # marlin
        elif hasattr(self.base_layer, "B"):
            return self.base_layer.B
        else:
            raise ValueError(f"Unsupported base layer: {self.base_layer}")

    @property
    def bias(self) -> torch.Tensor | None:
        if hasattr(self.base_layer, "bias"):
            return self.base_layer.bias
        else:
            return None
