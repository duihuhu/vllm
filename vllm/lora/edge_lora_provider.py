# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental provider for edge-owned LoRA residuals."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch


HEADER = struct.Struct("!QQ")
STALE_RESIDUAL_EVERY_N_ENV = "VLLM_EDGE_LORA_STALE_RESIDUAL_EVERY_N"
ASYNC_REFRESH_ENV = "VLLM_EDGE_LORA_ASYNC_REFRESH"
CACHE_ROW_BUCKET_ENV = "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_SIZE"
CACHE_ROW_BUCKET_PREWARM_ENV = "VLLM_EDGE_LORA_CACHE_ROW_BUCKET_PREWARM"
PREWARM_PORT_ENV = "VLLM_EDGE_LORA_PREWARM_PORT"
ASYNC_REFRESH_MIN_GAP_CALLS_ENV = (
    "VLLM_EDGE_LORA_ASYNC_REFRESH_MIN_GAP_CALLS")
ROUTE_PARALLELISM_ENV = "VLLM_EDGE_LORA_ROUTE_PARALLELISM"
COLD_MISS_STALE_FIRST_ENV = "VLLM_EDGE_LORA_COLD_MISS_STALE_FIRST"
COLD_MISS_ASYNC_FALLBACK_ENV = "VLLM_EDGE_LORA_COLD_MISS_ASYNC_FALLBACK"
COLD_MISS_WAIT_MS_ENV = "VLLM_EDGE_LORA_COLD_MISS_WAIT_MS"
BOUNDED_LARGE_SHAPE_MISS_ENV = (
    "VLLM_EDGE_LORA_BOUNDED_LARGE_SHAPE_MISS")
ALLOW_GLOBAL_CACHE_SCOPE_ENV = (
    "VLLM_EDGE_LORA_ALLOW_GLOBAL_CACHE_SCOPE")
SUBMIT_ON_ENQUEUE_ENV = "VLLM_EDGE_LORA_SUBMIT_ON_ENQUEUE"
CROSS_REQUEST_STAGE_BATCH_ENV = (
    "VLLM_EDGE_LORA_ALLOW_CROSS_REQUEST_STAGE_BATCH")
STAGE_BATCH_MAX_ROWS_ENV = "VLLM_EDGE_LORA_STAGE_BATCH_MAX_ROWS"
STAGE_BATCH_MAX_ACTIVATION_BYTES_ENV = (
    "VLLM_EDGE_LORA_STAGE_BATCH_MAX_ACTIVATION_BYTES")
STAGE_BATCH_PARALLEL_SUBFRAMES_ENV = (
    "VLLM_EDGE_LORA_STAGE_BATCH_PARALLEL_SUBFRAMES")
CACHE_KEY_VERSION = "request_scope_v1"
REQUEST_SCOPE_SEPARATOR = "|"
EdgeLoRACacheKey = tuple[str, str, tuple[int, ...], str, str, str, str]
EdgeLoRAAsyncKey = tuple[str, str, str]


def _request_scope_submit_on_enqueue_enabled() -> bool:
    raw = os.environ.get(SUBMIT_ON_ENQUEUE_ENV)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _cross_request_stage_batch_enabled() -> bool:
    raw = os.environ.get(CROSS_REQUEST_STAGE_BATCH_ENV)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _truthy_env(name: str) -> bool:
    raw = os.environ.get(name)
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _positive_int_env(name: str) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


@dataclass
class EdgeLoRAResidualFuture:
    provider: Any
    future: concurrent.futures.Future[torch.Tensor | None]
    layer_name: str
    provider_start_s: float
    trace_meta_overlay: dict[str, Any] | None = None


@dataclass
class EdgeLoRAGroupedResidualFuture:
    futures: tuple[EdgeLoRAResidualFuture, ...]
    request_ids: tuple[str, ...]
    provider_start_s: float
    group_id: str | None = None
    item_ids: tuple[int, ...] = ()
    stage_batch_plan: bool = False
    dependency_stage: str | None = None
    stage_batch_plan_layer_names: tuple[str, ...] = ()
    stage_batch_plan_request_ids: tuple[str, ...] = ()
    stage_batch_plan_execution: str | None = None


@dataclass
class EdgeLoRABatchFuture:
    """Future set for one provider batch plan."""

    plan: "EdgeLoRABatchPlan | EdgeLoRAStageBatchPlan"
    futures: tuple[EdgeLoRAResidualFuture, ...]
    provider_start_s: float
    residuals: tuple[torch.Tensor | None, ...] | None = None
    provider_meta: dict[str, Any] | None = None
    result_future: concurrent.futures.Future[
        tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]
    ] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeLoRAStageBatchPayload:
    """Encoded segmented payload for a future stage-level fused worker."""

    plan: "EdgeLoRAStageBatchPlan"
    segments: tuple[dict[str, Any], ...]
    total_activation_payload_bytes: int
    codec_backend: str


@dataclass(frozen=True)
class EdgeLoRABatchGroupKey:
    """Stable key for provider-side batching of ready residual work."""

    group_id: str | None
    layer_name: str
    adapter_identity: str
    wire_dtype: str
    request_shape: tuple[int, ...]
    dependency_stage: str | None
    response_wire_dtype: str | None = None
    response_slice_dtypes: tuple[tuple[int, int, str], ...] | None = None


@dataclass
class EdgeLoRAPendingBatchFuture:
    """Handle for ready work that has not been submitted yet."""

    scheduler: "EdgeLoRAReadyGroupScheduler"
    batch_key: EdgeLoRABatchGroupKey
    item_id: int
    provider_start_s: float
    group_id: str | None = None


@dataclass
class EdgeLoRACoordinatedPendingFuture:
    """Handle for request-scope coordinator owned residual work."""

    coordinator: "EdgeLoRARequestScopeCoordinator"
    item_id: int
    dependency_stage: str | None
    provider_start_s: float
    group_id: str | None = None
    output: torch.Tensor | None = None
    applied: bool = False


@dataclass(frozen=True)
class EdgeLoRAReadyGroupKey:
    """Stable key for dependency-ready edge residual grouping."""

    group_id: str | None
    layer_name: str
    request_ids: tuple[str, ...]
    adapter_identity: str
    wire_dtype: str
    request_shape: tuple[int, ...]
    dependency_stage: str | None
    response_wire_dtype: str | None = None
    response_slice_dtypes: tuple[tuple[int, int, str], ...] | None = None

    @property
    def batch_key(self) -> EdgeLoRABatchGroupKey:
        """Return the provider batching key without residual cache identity."""
        return EdgeLoRABatchGroupKey(
            group_id=self.group_id,
            layer_name=self.layer_name,
            adapter_identity=self.adapter_identity,
            wire_dtype=self.wire_dtype,
            response_wire_dtype=self.response_wire_dtype,
            request_shape=self.request_shape,
            dependency_stage=self.dependency_stage,
            response_slice_dtypes=self.response_slice_dtypes,
        )


@dataclass
class EdgeLoRABatchPlan:
    """Provider batch plan that preserves per-item request-scope identity."""

    batch_key: EdgeLoRABatchGroupKey
    items: tuple[dict[str, Any], ...]
    ready_keys: tuple[EdgeLoRAReadyGroupKey, ...]
    item_ids: tuple[int, ...] = ()

    @property
    def request_ids(self) -> tuple[tuple[str, ...], ...]:
        return tuple(key.request_ids for key in self.ready_keys)

    @property
    def unique_request_ids(self) -> tuple[str, ...]:
        return tuple(sorted({
            request_id
            for item_request_ids in self.request_ids
            for request_id in item_request_ids
        }))

    @property
    def is_cross_request(self) -> bool:
        return len(self.unique_request_ids) > 1

    def validate(self) -> None:
        if not self.items:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan requires at least one item")
        if len(self.items) != len(self.ready_keys):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan item/key count mismatch")
        if self.item_ids and len(self.item_ids) != len(self.items):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan item/id count mismatch")
        for ready_key in self.ready_keys:
            if ready_key.batch_key != self.batch_key:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA batch plan contains ready key outside "
                    "batch key")


@dataclass
class EdgeLoRAStageBatchPlan:
    """Multi-key request-scope plan for one dependency stage.

    This contract groups already-ready work across runtime modules without
    turning activation residuals into a cross-request cache entry. Providers may
    consume it with a true fused worker; the current routed provider uses it as a
    unified submit/finish boundary over child request-scope futures.
    """

    group_id: str | None
    dependency_stage: str | None
    plans: tuple[EdgeLoRABatchPlan, ...]

    @property
    def items(self) -> tuple[dict[str, Any], ...]:
        return tuple(item for plan in self.plans for item in plan.items)

    @property
    def ready_keys(self) -> tuple[EdgeLoRAReadyGroupKey, ...]:
        return tuple(key for plan in self.plans for key in plan.ready_keys)

    @property
    def item_ids(self) -> tuple[int, ...]:
        return tuple(item_id for plan in self.plans for item_id in plan.item_ids)

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(plan.batch_key.layer_name for plan in self.plans)

    @property
    def request_id_sets(self) -> tuple[tuple[str, ...], ...]:
        return tuple(plan.unique_request_ids for plan in self.plans)

    @property
    def unique_request_ids(self) -> tuple[str, ...]:
        return tuple(sorted({
            request_id
            for request_ids in self.request_id_sets
            for request_id in request_ids
        }))

    @property
    def is_multi_module(self) -> bool:
        return len(set(self.layer_names)) > 1

    @property
    def segment_descriptors(self) -> tuple[dict[str, Any], ...]:
        """Describe stage-plan tensor segments for a future fused worker."""
        descriptors: list[dict[str, Any]] = []
        for plan in self.plans:
            for item_index, item in enumerate(plan.items):
                x = item["x"]
                output = item["output"]
                ready_key = plan.ready_keys[item_index]
                descriptors.append({
                    "layer_name": plan.batch_key.layer_name,
                    "group_id": plan.batch_key.group_id,
                    "dependency_stage": plan.batch_key.dependency_stage,
                    "adapter_identity": plan.batch_key.adapter_identity,
                    "wire_dtype": plan.batch_key.wire_dtype,
                    "response_wire_dtype": (
                        plan.batch_key.response_wire_dtype
                        or plan.batch_key.wire_dtype),
                    "response_slices": _response_slices_to_payload_meta(
                        plan.batch_key.response_slice_dtypes),
                    "request_ids": list(ready_key.request_ids),
                    "x_shape": list(x.shape),
                    "output_shape": list(output.shape),
                    "x_width": int(x.shape[-1]),
                    "output_width": int(output.shape[-1]),
                    "row_count": int(output.reshape(-1, output.shape[-1]).shape[0]),
                })
        return tuple(descriptors)

    def validate(
        self,
        *,
        allow_cross_request: bool = False,
    ) -> None:
        if not self.plans:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA stage batch plan requires at least one plan")
        request_sets = {plan.unique_request_ids for plan in self.plans}
        if len(request_sets) > 1 and not allow_cross_request:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA stage batch plan spans different request sets")
        for plan in self.plans:
            plan.validate()
            if plan.batch_key.dependency_stage != self.dependency_stage:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA stage batch plan crosses dependency stages")
            if plan.batch_key.group_id != self.group_id:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA stage batch plan crosses provider groups")


class EdgeLoRABatchPlanUnsupportedError(ValueError):
    """Raised when a provider cannot consume a ready-group batch plan."""


@dataclass
class EdgeLoRABatchPlanProvider:
    """Prototype consumer for ready-group batch plans.

    This wrapper preserves per-item request scope while giving future fused
    providers a stable submit/finish contract. It intentionally does not cache
    activation residuals across requests.
    """

    provider: Any
    last_meta: dict[str, Any] | None = None

    def submit_batch_plan(
        self,
        plan: EdgeLoRABatchPlan,
    ) -> EdgeLoRABatchFuture:
        plan.validate()
        if not hasattr(self.provider, "submit_request_scope_residual"):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch-plan provider lacks request-scope submit")
        provider_start_s = time.perf_counter()
        futures: list[EdgeLoRAResidualFuture] = []
        for item in plan.items:
            future = self.provider.submit_request_scope_residual(
                layer=item["layer"],
                x=item["x"],
                output=item["output"],
                metadata=item["metadata"],
                token_adapter_identities=item.get(
                    "token_adapter_identities"),
            )
            if future is not None:
                futures.append(future)
        if len(futures) != len(plan.items):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan did not submit all items")
        request_ids = [list(request_ids) for request_ids in plan.request_ids]
        unique_request_ids = list(plan.unique_request_ids)
        meta = {
            "edge_lora_batch_plan": True,
            "edge_lora_batch_plan_submitted": True,
            "edge_lora_batch_plan_cross_request": plan.is_cross_request,
            "edge_lora_batch_plan_size": len(plan.items),
            "edge_lora_batch_plan_request_ids": request_ids,
            "edge_lora_batch_plan_unique_request_ids": unique_request_ids,
            "edge_lora_batch_plan_unique_request_count":
            len(unique_request_ids),
            "edge_lora_batch_plan_group_id": plan.batch_key.group_id,
            "edge_lora_batch_plan_layer_name": plan.batch_key.layer_name,
            "edge_lora_batch_plan_adapter_identity":
            plan.batch_key.adapter_identity,
            "edge_lora_batch_plan_wire_dtype": plan.batch_key.wire_dtype,
            "edge_lora_batch_plan_request_shape":
            list(plan.batch_key.request_shape),
            "edge_lora_batch_plan_dependency_stage":
            plan.batch_key.dependency_stage,
        }
        self.last_meta = meta
        return EdgeLoRABatchFuture(
            plan=plan,
            futures=tuple(futures),
            provider_start_s=provider_start_s,
            meta=meta,
        )

    def finish_batch_plan(
        self,
        batch_future: EdgeLoRABatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        if not hasattr(self.provider, "finish_request_scope_residual"):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch-plan provider lacks request-scope finish")
        wait_start_s = time.perf_counter()
        residuals = tuple(
            self.provider.finish_request_scope_residual(future)
            for future in batch_future.futures)
        ready_s = time.perf_counter()
        provider_total_ms = (ready_s - batch_future.provider_start_s) * 1000.0
        provider_wait_ms = (ready_s - wait_start_s) * 1000.0
        provider_hidden_ms = max(0.0, provider_total_ms - provider_wait_ms)
        meta = {
            **batch_future.meta,
            "edge_lora_batch_plan_finished": True,
            "edge_lora_batch_plan_result_count": len(residuals),
            "provider_ready_ms": provider_total_ms,
            "provider_wait_ms": provider_wait_ms,
            "provider_hidden_ms": provider_hidden_ms,
            "provider_hidden_fraction": (
                provider_hidden_ms / provider_total_ms
                if provider_total_ms > 0.0 else 0.0),
        }
        self.last_meta = meta
        self._trace_batch_meta(meta)
        return residuals

    def _trace_batch_meta(self, meta: dict[str, Any]) -> None:
        trace_path = os.environ.get("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL")
        if not trace_path:
            return
        trace_meta = {
            **meta,
            "layer_name": "__edge_lora_batch_plan__",
            "provider_port": None,
        }
        with open(trace_path, "a", encoding="utf-8") as trace_file:
            trace_file.write(json.dumps(trace_meta) + "\n")


@dataclass
class EdgeLoRAReadyGroupScheduler:
    """Collect dependency-ready residual work for grouped provider submit."""

    provider: Any
    max_group_size: int = 0
    force_batch_plan: bool = False
    _pending: dict[
        EdgeLoRABatchGroupKey,
        list[tuple[int, EdgeLoRAReadyGroupKey, dict[str, Any]]],
    ] = field(default_factory=dict)
    _next_item_id: int = 0
    _finished_residuals: dict[int, torch.Tensor | None] = field(
        default_factory=dict)

    def enqueue(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
        group_id: str | None = None,
        defer_until_finish: bool = False,
    ) -> EdgeLoRAGroupedResidualFuture | EdgeLoRABatchPlan | EdgeLoRAPendingBatchFuture | None:
        """Queue one activation-ready residual item.

        This scheduler only batches items whose activations already exist. It
        snapshots tensors at enqueue time so later local work cannot mutate
        provider inputs before grouped submit.
        """
        if not hasattr(self.provider, "ready_group_key"):
            return None
        ready_key = self.provider.ready_group_key(
            layer=layer,
            x=x,
            output=output,
            metadata=metadata,
            group_id=group_id,
        )
        if ready_key is None:
            return None
        item: dict[str, Any] = {
            "layer": layer,
            "x": x.detach().clone(),
            "output": torch.empty_like(output),
            "metadata": metadata,
        }
        if token_adapter_identities is not None:
            item["token_adapter_identities"] = token_adapter_identities
        batch_key = ready_key.batch_key
        pending = self._pending.setdefault(batch_key, [])
        item_id = self._next_item_id
        self._next_item_id += 1
        item["edge_lora_item_id"] = item_id
        pending.append((item_id, ready_key, item))
        if self.max_group_size > 0 and len(pending) >= self.max_group_size:
            return self.flush_key(batch_key)
        if defer_until_finish:
            return EdgeLoRAPendingBatchFuture(
                scheduler=self,
                batch_key=batch_key,
                item_id=item_id,
                provider_start_s=time.perf_counter(),
                group_id=group_id,
            )
        return None

    def enqueue_pending(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
        group_id: str | None = None,
    ) -> EdgeLoRAPendingBatchFuture | None:
        previous_max_group_size = self.max_group_size
        self.max_group_size = 0
        try:
            ready_output = self.enqueue(
                layer=layer,
                x=x,
                output=output,
                metadata=metadata,
                token_adapter_identities=token_adapter_identities,
                group_id=group_id,
                defer_until_finish=True,
            )
        finally:
            self.max_group_size = previous_max_group_size
        if isinstance(ready_output, EdgeLoRAPendingBatchFuture):
            return ready_output
        return None

    def pop_finished_residual(
        self,
        item_id: int,
    ) -> torch.Tensor | None:
        return self._finished_residuals.pop(item_id, None)

    def store_finished_residuals(
        self,
        item_ids: tuple[int, ...],
        residuals: tuple[torch.Tensor | None, ...],
    ) -> None:
        for item_id, residual in zip(item_ids, residuals):
            self._finished_residuals[item_id] = residual

    def pending_count(
        self,
        key: EdgeLoRABatchGroupKey | None = None,
    ) -> int:
        if key is not None:
            return len(self._pending.get(key, ()))
        return sum(len(items) for items in self._pending.values())

    def pending_keys(self) -> tuple[EdgeLoRABatchGroupKey, ...]:
        return tuple(self._pending)

    def flush_key(
        self,
        key: EdgeLoRABatchGroupKey,
    ) -> EdgeLoRAGroupedResidualFuture | EdgeLoRABatchPlan | None:
        entries = self._pending.pop(key, [])
        if not entries:
            return None
        item_ids = tuple(item_id for item_id, _, _ in entries)
        ready_keys = tuple(ready_key for _, ready_key, _ in entries)
        items = tuple(item for _, _, item in entries)
        plan = EdgeLoRABatchPlan(
            batch_key=key,
            items=items,
            ready_keys=ready_keys,
            item_ids=item_ids,
        )
        plan.validate()
        if self.force_batch_plan or plan.is_cross_request:
            return plan
        if not hasattr(self.provider, "submit_grouped_request_scope_residuals"):
            raise ValueError("edge LoRA ready-group provider lacks grouped submit")
        grouped_future = self.provider.submit_grouped_request_scope_residuals(
            list(items),
            group_id=key.group_id,
        )
        if grouped_future is not None:
            grouped_future.item_ids = item_ids
        return grouped_future

    def flush_all(
        self,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchPlan]:
        grouped_futures: list[EdgeLoRAGroupedResidualFuture
                              | EdgeLoRABatchPlan] = []
        for key in list(self._pending):
            future = self.flush_key(key)
            if future is not None:
                grouped_futures.append(future)
        return grouped_futures


@dataclass
class EdgeLoRAReadyGroupRuntime:
    """Submit and finish ready-group scheduler outputs."""

    provider: Any
    batch_plan_provider: Any | None = None

    def submit_ready_outputs(
        self,
        outputs: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchPlan
                      | EdgeLoRAStageBatchPlan | EdgeLoRAPendingBatchFuture],
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture
              | EdgeLoRAPendingBatchFuture]:
        submitted: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture
                        | EdgeLoRAPendingBatchFuture] = []
        for output in outputs:
            if isinstance(output, EdgeLoRAStageBatchPlan):
                submitted.append(self._submit_stage_batch_plan(output))
            elif isinstance(output, EdgeLoRABatchPlan):
                submitted.append(self._submit_batch_plan(output))
            else:
                submitted.append(output)
        return submitted

    def flush_scheduler(
        self,
        scheduler: EdgeLoRAReadyGroupScheduler,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture
              | EdgeLoRAPendingBatchFuture]:
        return self.submit_ready_outputs(scheduler.flush_all())

    def finish_ready_outputs(
        self,
        futures: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture
                      | EdgeLoRAPendingBatchFuture],
    ) -> list[tuple[torch.Tensor | None, ...]]:
        results: list[tuple[torch.Tensor | None, ...]] = []
        for future in futures:
            if isinstance(future, EdgeLoRAPendingBatchFuture):
                results.append(self._finish_pending_batch(future))
            elif isinstance(future, EdgeLoRABatchFuture):
                results.append(self._finish_batch_plan(future))
            else:
                results.append(
                    self.provider.finish_grouped_request_scope_residuals(
                        future))
        return results

    def _finish_pending_batch(
        self,
        future: EdgeLoRAPendingBatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        cached = future.scheduler.pop_finished_residual(future.item_id)
        if cached is not None:
            return (cached, )
        ready_output = future.scheduler.flush_key(future.batch_key)
        if ready_output is None:
            return (None, )
        submitted = self.submit_ready_outputs([ready_output])
        if not submitted:
            return (None, )
        submitted_future = submitted[0]
        if isinstance(submitted_future, EdgeLoRAPendingBatchFuture):
            return (None, )
        if isinstance(submitted_future, EdgeLoRABatchFuture):
            residuals = self._finish_batch_plan(submitted_future)
            item_ids = submitted_future.plan.item_ids
        else:
            residuals = self.provider.finish_grouped_request_scope_residuals(
                submitted_future)
            item_ids = submitted_future.item_ids
        if item_ids:
            future.scheduler.store_finished_residuals(item_ids, residuals)
            return (future.scheduler.pop_finished_residual(future.item_id), )
        return (residuals[0] if residuals else None, )

    def _batch_plan_provider(self) -> Any:
        return self.batch_plan_provider or self.provider

    def _submit_batch_plan(
        self,
        plan: EdgeLoRABatchPlan,
    ) -> EdgeLoRABatchFuture:
        plan.validate()
        provider = self._batch_plan_provider()
        if not hasattr(provider, "submit_batch_plan"):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA runtime provider lacks batch-plan submit")
        return provider.submit_batch_plan(plan)

    def _submit_stage_batch_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
    ) -> EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture:
        plan.validate()
        provider = self._batch_plan_provider()
        if hasattr(provider, "submit_stage_batch_plan"):
            return provider.submit_stage_batch_plan(plan)
        if not hasattr(provider, "submit_batch_plan"):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA runtime provider lacks stage batch-plan submit")
        return provider.submit_batch_plan(plan)

    def _finish_batch_plan(
        self,
        future: EdgeLoRABatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        provider = self._batch_plan_provider()
        if (isinstance(future.plan, EdgeLoRAStageBatchPlan)
                and hasattr(provider, "finish_stage_batch_plan")):
            residuals = provider.finish_stage_batch_plan(future)
            if future.provider_meta is not None:
                setattr(provider, "last_meta", future.provider_meta)
            return residuals
        if not hasattr(provider, "finish_batch_plan"):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA runtime provider lacks batch-plan finish")
        return provider.finish_batch_plan(future)


@dataclass
class EdgeLoRAReadyGroupAccumulator:
    """Accumulate ready residual work outside the layer-return hook."""

    provider: Any
    batch_plan_provider: Any | None = None
    max_group_size: int = 0
    force_batch_plan: bool = True
    scheduler: EdgeLoRAReadyGroupScheduler | None = None
    runtime: EdgeLoRAReadyGroupRuntime | None = None

    def __post_init__(self) -> None:
        if self.scheduler is None:
            self.scheduler = EdgeLoRAReadyGroupScheduler(
                self.provider,
                max_group_size=self.max_group_size,
                force_batch_plan=self.force_batch_plan,
            )
        if self.runtime is None:
            self.runtime = EdgeLoRAReadyGroupRuntime(
                self.provider,
                batch_plan_provider=self.batch_plan_provider,
            )

    def enqueue(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
        group_id: str | None = None,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture]:
        ready_output = self.scheduler.enqueue(
            layer=layer,
            x=x,
            output=output,
            metadata=metadata,
            token_adapter_identities=token_adapter_identities,
            group_id=group_id,
        )
        if ready_output is None:
            return []
        return self.runtime.submit_ready_outputs([ready_output])

    def pending_count(
        self,
        key: EdgeLoRABatchGroupKey | None = None,
    ) -> int:
        return self.scheduler.pending_count(key)

    def pending_count_stage(
        self,
        dependency_stage: str | None,
    ) -> int:
        return sum(
            self.scheduler.pending_count(key)
            for key in self.scheduler.pending_keys()
            if key.dependency_stage == dependency_stage
        )

    def flush_submit(self) -> list[EdgeLoRAGroupedResidualFuture
                                  | EdgeLoRABatchFuture]:
        return self.runtime.flush_scheduler(self.scheduler)

    def flush_submit_key(
        self,
        key: EdgeLoRABatchGroupKey,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture]:
        ready_output = self.scheduler.flush_key(key)
        if ready_output is None:
            return []
        if isinstance(ready_output, EdgeLoRABatchPlan):
            group_id = ready_output.batch_key.group_id
            stage = ready_output.batch_key.dependency_stage
            request_ids = ready_output.unique_request_ids
            if len(request_ids) == 1 and self._should_stage_batch_plans(
                    group_id,
                    [ready_output],
            ):
                stage_plan = EdgeLoRAStageBatchPlan(
                    group_id=group_id,
                    dependency_stage=stage,
                    plans=(ready_output, ),
                )
                stage_plan.validate(
                    allow_cross_request=_cross_request_stage_batch_enabled())
                ready_output = stage_plan
        return self.runtime.submit_ready_outputs([ready_output])

    def flush_submit_stage(
        self,
        dependency_stage: str | None,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture]:
        ready_outputs: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchPlan
                            | EdgeLoRAStageBatchPlan] = []
        plans_by_scope: dict[
            tuple[str | None, str | None, tuple[str, ...]],
            list[EdgeLoRABatchPlan],
        ] = {}
        for key in self.scheduler.pending_keys():
            if key.dependency_stage != dependency_stage:
                continue
            ready_output = self.scheduler.flush_key(key)
            if ready_output is not None:
                if isinstance(ready_output, EdgeLoRABatchPlan):
                    scope_key = (
                        ready_output.batch_key.group_id,
                        ready_output.batch_key.dependency_stage,
                        ready_output.unique_request_ids,
                    )
                    plans_by_scope.setdefault(scope_key, []).append(ready_output)
                else:
                    ready_outputs.append(ready_output)
        grouped_by_stage: dict[
            tuple[str | None, str | None, tuple[str, ...]],
            list[EdgeLoRABatchPlan],
        ] = {}
        for (group_id, stage, request_ids), plans in plans_by_scope.items():
            grouped_request_ids = (
                () if _cross_request_stage_batch_enabled() else request_ids)
            grouped_by_stage.setdefault(
                (group_id, stage, grouped_request_ids), []).extend(plans)
        for (group_id, stage, _), plans in grouped_by_stage.items():
            if self._should_stage_batch_plans(
                    group_id,
                    plans,
            ):
                stage_plan = EdgeLoRAStageBatchPlan(
                    group_id=group_id,
                    dependency_stage=stage,
                    plans=tuple(plans),
                )
                stage_plan.validate(
                    allow_cross_request=_cross_request_stage_batch_enabled())
                ready_outputs.append(stage_plan)
            else:
                ready_outputs.extend(plans)
        return self.runtime.submit_ready_outputs(ready_outputs)

    def _should_stage_batch_plans(
        self,
        group_id: str | None,
        plans: list[EdgeLoRABatchPlan],
    ) -> bool:
        if len(plans) > 1:
            return True
        if len(plans) != 1 or group_id is None:
            return False
        group = self._provider_group(group_id)
        if not isinstance(group, dict):
            return False
        if not bool(group.get("stage_batch_safe", False)):
            return False
        return (group.get("stage_batch_port") is not None
                or group.get("coalesced_port") is not None)

    def _provider_group(self, group_id: str) -> dict[str, Any] | None:
        for provider in (self.batch_plan_provider, self.provider):
            groups = getattr(provider, "provider_groups", None)
            if isinstance(groups, dict):
                group = groups.get(group_id)
                if isinstance(group, dict):
                    return group
        return None

    def finish(
        self,
        futures: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture],
    ) -> list[tuple[torch.Tensor | None, ...]]:
        return self.runtime.finish_ready_outputs(futures)


@dataclass
class EdgeLoRARequestScopeCoordinator:
    """Request-scope coordinator for dependency-stage residual work."""

    accumulator: EdgeLoRAReadyGroupAccumulator
    _pending: dict[int, EdgeLoRAPendingBatchFuture] = field(default_factory=dict)
    _submitted: dict[
        int,
        EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture,
    ] = field(default_factory=dict)
    _results: dict[int, torch.Tensor | None] = field(default_factory=dict)

    def enqueue_ready(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
        group_id: str | None = None,
    ) -> int | None:
        pending = self.accumulator.scheduler.enqueue_pending(
            layer=layer,
            x=x,
            output=output,
            metadata=metadata,
            token_adapter_identities=token_adapter_identities,
            group_id=group_id,
        )
        if pending is None:
            return None
        self._pending[pending.item_id] = pending
        if _request_scope_submit_on_enqueue_enabled():
            try:
                futures = self.accumulator.flush_submit_key(pending.batch_key)
            except EdgeLoRABatchPlanUnsupportedError as exc:
                self._record_submit_failure(pending, exc)
                return pending.item_id
            for future in futures:
                for item_id in self._future_item_ids(future):
                    self._submitted[item_id] = future
        return pending.item_id

    def pending_count_stage(
        self,
        dependency_stage: str | None,
    ) -> int:
        return self.accumulator.pending_count_stage(dependency_stage)

    def flush_stage(
        self,
        dependency_stage: str | None,
    ) -> list[int]:
        completed_ids = self._completed_result_ids_for_stage(dependency_stage)
        submitted = self._submitted_futures_for_stage(dependency_stage)
        submitted_results = self.accumulator.finish(submitted)
        for future, residuals in zip(submitted, submitted_results):
            item_ids = self._future_item_ids(future)
            for item_id, residual in zip(item_ids, residuals):
                self._results[item_id] = residual
                self._submitted.pop(item_id, None)
                completed_ids.append(item_id)

        futures = self.accumulator.flush_submit_stage(dependency_stage)
        results = self.accumulator.finish(futures)
        for future, residuals in zip(futures, results):
            item_ids = self._future_item_ids(future)
            for item_id, residual in zip(item_ids, residuals):
                self._results[item_id] = residual
                completed_ids.append(item_id)
        return completed_ids

    def pop_result(
        self,
        item_id: int,
    ) -> torch.Tensor | None:
        if item_id not in self._results:
            return None
        self._pending.pop(item_id, None)
        return self._results.pop(item_id, None)

    def pending_item_count(self) -> int:
        return len(self._pending)

    def _submitted_futures_for_stage(
        self,
        dependency_stage: str | None,
    ) -> list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture]:
        futures: list[EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture] = []
        seen: set[int] = set()
        for item_id, pending in self._pending.items():
            if pending.batch_key.dependency_stage != dependency_stage:
                continue
            future = self._submitted.get(item_id)
            if future is None:
                continue
            future_id = id(future)
            if future_id in seen:
                continue
            seen.add(future_id)
            futures.append(future)
        return futures

    def _completed_result_ids_for_stage(
        self,
        dependency_stage: str | None,
    ) -> list[int]:
        completed: list[int] = []
        for item_id, pending in self._pending.items():
            if pending.batch_key.dependency_stage != dependency_stage:
                continue
            if item_id not in self._results:
                continue
            completed.append(item_id)
        return completed

    def _record_submit_failure(
        self,
        pending: EdgeLoRAPendingBatchFuture,
        exc: BaseException,
    ) -> None:
        ready_s = time.perf_counter()
        provider_total_ms = (ready_s - pending.provider_start_s) * 1000.0
        meta = {
            "provider_fallback": True,
            "provider_fallback_reason": "submit_on_enqueue_failed",
            "provider_error_type": type(exc).__name__,
            "provider_error": str(exc),
            "request_scope_overlap_future": True,
            "request_scope_batch_plan": True,
            "request_scope_batch_plan_execution": "submit_on_enqueue_failed",
            "request_scope_batch_plan_fallback_skip_residual": True,
            "batch_plan_cross_request": False,
            "provider_ready_ms": provider_total_ms,
            "provider_wait_ms": 0.0,
            "provider_hidden_ms": provider_total_ms,
            "provider_hidden_fraction": 1.0 if provider_total_ms > 0.0 else 0.0,
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
            "dependency_stage": pending.batch_key.dependency_stage,
            "edge_lora_provider_group_id": pending.group_id,
            "request_ids": [],
        }
        provider = getattr(self.accumulator, "provider", None)
        if isinstance(provider, LayerRoutedEdgeLoRAResidualProvider):
            provider.last_meta = meta
            provider._annotate_group_meta_for_group_id(pending.group_id)
            provider._trace_grouped_provider_meta(provider.last_meta)
        self._results[pending.item_id] = None

    @staticmethod
    def _future_item_ids(
        future: EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture,
    ) -> tuple[int, ...]:
        if isinstance(future, EdgeLoRABatchFuture):
            return future.plan.item_ids
        return future.item_ids


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_frame(sock: socket.socket, request_id: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(request_id, len(payload)) + payload)


def _recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = _recv_exact(sock, HEADER.size)
    request_id, payload_size = HEADER.unpack(header)
    return request_id, _recv_exact(sock, payload_size)


def _recv_frame_timed(sock: socket.socket) -> tuple[int, bytes, float, float]:
    header_start_s = time.perf_counter()
    header = _recv_exact(sock, HEADER.size)
    header_ms = (time.perf_counter() - header_start_s) * 1000.0
    request_id, payload_size = HEADER.unpack(header)
    payload_start_s = time.perf_counter()
    payload = _recv_exact(sock, payload_size)
    payload_ms = (time.perf_counter() - payload_start_s) * 1000.0
    return request_id, payload, header_ms, payload_ms


def _encode_fp16_activation(x: torch.Tensor) -> bytes:
    return x.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy(
    ).tobytes()


def _quantization_scale(x: torch.Tensor, max_q: float) -> float:
    max_abs = float(x.abs().max().item()) if x.numel() else 0.0
    return max_abs / max_q if max_abs else 1.0


def _encode_int8_activation(x: torch.Tensor) -> bytes:
    x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    scale = _quantization_scale(x_cpu, 127.0)
    quantized = torch.clamp(torch.round(x_cpu / scale), -127, 127).to(
        torch.int8)
    return quantized.numpy().tobytes() + struct.pack("<f", scale)


def _encode_int4_activation(x: torch.Tensor) -> bytes:
    x_cpu = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
    scale = _quantization_scale(x_cpu, 7.0)
    quantized = torch.clamp(torch.round(x_cpu.reshape(-1) / scale), -7,
                            7).to(torch.int16)
    values = quantized.tolist()
    if len(values) % 2:
        values.append(0)
    packed = bytearray(len(values) // 2)
    for index in range(0, len(values), 2):
        low = values[index] & 0x0F
        high = values[index + 1] & 0x0F
        packed[index // 2] = low | (high << 4)
    return bytes(packed) + struct.pack("<f", scale)


def _pack_int4_tensor(quantized: torch.Tensor) -> torch.Tensor:
    values = quantized.reshape(-1)
    if values.numel() % 2:
        values = torch.nn.functional.pad(values, (0, 1))
    values = values.to(dtype=torch.int16)
    low = values[0::2] & 0x0F
    high = values[1::2] & 0x0F
    return (low | (high << 4)).to(dtype=torch.uint8)


def _encode_activation_torch_cuda(x: torch.Tensor,
                                  dtype: str) -> tuple[int, bytes, str]:
    if not x.is_cuda:
        raise ValueError("torch_cuda edge LoRA codec requires CUDA tensors")
    x_gpu = x.detach().contiguous()
    if dtype == "fp16":
        payload = x_gpu.to(dtype=torch.float16).cpu().numpy().tobytes()
        return 0, payload, "torch_cuda"
    if dtype == "int8":
        x_f32 = x_gpu.to(dtype=torch.float32)
        scale = _quantization_scale(x_f32, 127.0)
        quantized = torch.clamp(torch.round(x_f32 / scale), -127, 127).to(
            torch.int8)
        payload = quantized.cpu().numpy().tobytes() + struct.pack("<f", scale)
        return 1, payload, "torch_cuda"
    if dtype == "int4":
        x_f32 = x_gpu.to(dtype=torch.float32)
        scale = _quantization_scale(x_f32, 7.0)
        quantized = torch.clamp(torch.round(x_f32 / scale), -7, 7).to(
            torch.int8)
        packed = _pack_int4_tensor(quantized)
        payload = packed.cpu().numpy().tobytes() + struct.pack("<f", scale)
        return 2, payload, "torch_cuda"
    raise ValueError(f"unsupported edge LoRA wire dtype: {dtype}")


def _encode_activation(
    x: torch.Tensor,
    dtype: str,
    codec_backend: str = "python",
) -> tuple[int, bytes, str]:
    if codec_backend == "torch_cuda":
        return _encode_activation_torch_cuda(x, dtype)
    if codec_backend != "python":
        raise ValueError(f"unsupported edge LoRA codec backend: {codec_backend}")
    if dtype == "fp16":
        return 0, _encode_fp16_activation(x), "python"
    if dtype == "int8":
        return 1, _encode_int8_activation(x), "python"
    if dtype == "int4":
        return 2, _encode_int4_activation(x), "python"
    raise ValueError(f"unsupported edge LoRA wire dtype: {dtype}")


def _wire_dtype_id(dtype: str) -> int:
    if dtype == "fp16":
        return 0
    if dtype == "int8":
        return 1
    if dtype == "int4":
        return 2
    raise ValueError(f"unsupported edge LoRA wire dtype: {dtype}")


def _decode_fp16_delta(payload: bytes, shape: torch.Size,
                       output: torch.Tensor) -> torch.Tensor:
    delta_cpu = torch.frombuffer(bytearray(payload), dtype=torch.float16)
    return delta_cpu.reshape(tuple(shape)).to(device=output.device, dtype=output.dtype)


def _decode_int8_delta(payload: bytes, shape: torch.Size,
                       output: torch.Tensor) -> torch.Tensor:
    elems = 1
    for dim in shape:
        elems *= int(dim)
    raw_size = elems
    if len(payload) != raw_size + 4:
        raise ValueError(
            f"INT8 delta payload has {len(payload)} bytes, expected "
            f"{raw_size + 4}")
    scale = struct.unpack("<f", payload[raw_size:raw_size + 4])[0]
    delta_cpu = torch.frombuffer(bytearray(payload[:raw_size]),
                                 dtype=torch.int8)
    delta_cpu = delta_cpu.to(dtype=torch.float32) * scale
    return delta_cpu.reshape(tuple(shape)).to(device=output.device,
                                              dtype=output.dtype)


def _decode_int4_delta(payload: bytes, shape: torch.Size,
                       output: torch.Tensor) -> torch.Tensor:
    elems = 1
    for dim in shape:
        elems *= int(dim)
    packed_size = (elems + 1) // 2
    if len(payload) != packed_size + 4:
        raise ValueError(
            f"INT4 delta payload has {len(payload)} bytes, expected "
            f"{packed_size + 4}")
    scale = struct.unpack("<f", payload[packed_size:packed_size + 4])[0]
    packed = torch.frombuffer(bytearray(payload[:packed_size]),
                              dtype=torch.uint8)
    low = (packed & 0x0F).to(dtype=torch.int16)
    high = ((packed >> 4) & 0x0F).to(dtype=torch.int16)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    values = torch.empty(packed_size * 2, dtype=torch.int16)
    values[0::2] = low
    values[1::2] = high
    values = values[:elems].to(dtype=torch.float32) * scale
    return values.reshape(tuple(shape)).to(device=output.device,
                                           dtype=output.dtype)


def _decode_int8_delta_torch_cuda(payload: bytes, shape: torch.Size,
                                  output: torch.Tensor) -> torch.Tensor:
    elems = 1
    for dim in shape:
        elems *= int(dim)
    raw_size = elems
    if len(payload) != raw_size + 4:
        raise ValueError(
            f"INT8 delta payload has {len(payload)} bytes, expected "
            f"{raw_size + 4}")
    scale = struct.unpack("<f", payload[raw_size:raw_size + 4])[0]
    delta_cpu = torch.frombuffer(bytearray(payload[:raw_size]),
                                 dtype=torch.int8)
    delta = delta_cpu.to(device=output.device).to(dtype=torch.float32) * scale
    return delta.reshape(tuple(shape)).to(dtype=output.dtype)


def _decode_int4_delta_torch_cuda(payload: bytes, shape: torch.Size,
                                  output: torch.Tensor) -> torch.Tensor:
    elems = 1
    for dim in shape:
        elems *= int(dim)
    packed_size = (elems + 1) // 2
    if len(payload) != packed_size + 4:
        raise ValueError(
            f"INT4 delta payload has {len(payload)} bytes, expected "
            f"{packed_size + 4}")
    scale = struct.unpack("<f", payload[packed_size:packed_size + 4])[0]
    packed_cpu = torch.frombuffer(bytearray(payload[:packed_size]),
                                  dtype=torch.uint8)
    packed = packed_cpu.to(device=output.device)
    low = (packed & 0x0F).to(dtype=torch.int16)
    high = ((packed >> 4) & 0x0F).to(dtype=torch.int16)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    values = torch.empty(packed_size * 2,
                         device=output.device,
                         dtype=torch.int16)
    values[0::2] = low
    values[1::2] = high
    values = values[:elems].to(dtype=torch.float32) * scale
    return values.reshape(tuple(shape)).to(dtype=output.dtype)


def _decode_delta(
    payload: bytes,
    shape: torch.Size,
    output: torch.Tensor,
    dtype: str,
    codec_backend: str = "python",
) -> tuple[torch.Tensor, str]:
    if codec_backend == "torch_cuda":
        if not output.is_cuda:
            raise ValueError(
                "torch_cuda edge LoRA codec requires CUDA output tensors")
        if dtype == "fp16":
            return _decode_fp16_delta(payload, shape, output), "torch_cuda"
        if dtype == "int8":
            return _decode_int8_delta_torch_cuda(payload, shape,
                                                output), "torch_cuda"
        if dtype == "int4":
            return _decode_int4_delta_torch_cuda(payload, shape,
                                                output), "torch_cuda"
        raise ValueError(f"unsupported edge LoRA delta dtype: {dtype}")
    if codec_backend != "python":
        raise ValueError(f"unsupported edge LoRA codec backend: {codec_backend}")
    if dtype == "fp16":
        return _decode_fp16_delta(payload, shape, output), "python"
    if dtype == "int8":
        return _decode_int8_delta(payload, shape, output), "python"
    if dtype == "int4":
        return _decode_int4_delta(payload, shape, output), "python"
    raise ValueError(f"unsupported edge LoRA delta dtype: {dtype}")


def _decode_response_slices_delta(
    payload: bytes,
    output_flat: torch.Tensor,
    slices: tuple[tuple[int, int, str], ...],
    codec_backend: str,
) -> tuple[torch.Tensor, str]:
    offset = 0
    slice_count, offset = _read_u64(payload, offset)
    if int(slice_count) != len(slices):
        raise ValueError("stage batch response slice count mismatch")
    residual = torch.zeros_like(output_flat)
    decode_backends: list[str] = []
    for expected_start, expected_end, expected_dtype in slices:
        start, offset = _read_u64(payload, offset)
        end, offset = _read_u64(payload, offset)
        dtype_id, offset = _read_u64(payload, offset)
        payload_size, offset = _read_u64(payload, offset)
        if (int(start), int(end)) != (expected_start, expected_end):
            raise ValueError("stage batch response slice range mismatch")
        if int(dtype_id) != _wire_dtype_id(expected_dtype):
            raise ValueError("stage batch response slice dtype mismatch")
        slice_payload = payload[offset:offset + payload_size]
        offset += payload_size
        if offset > len(payload):
            raise ValueError("stage batch response slice payload truncated")
        slice_output = output_flat[:, expected_start:expected_end]
        slice_delta, decode_backend = _decode_delta(
            slice_payload,
            slice_output.shape,
            slice_output,
            expected_dtype,
            codec_backend,
        )
        residual[:, expected_start:expected_end] = slice_delta
        decode_backends.append(decode_backend)
    if offset != len(payload):
        raise ValueError("stage batch response slice payload has trailing bytes")
    return residual, "+".join(decode_backends) or codec_backend


def _read_u64(payload: bytes, offset: int) -> tuple[int, int]:
    return struct.unpack("!Q", payload[offset:offset + 8])[0], offset + 8


def _append_u64(parts: list[bytes], value: int) -> None:
    parts.append(struct.pack("!Q", int(value)))


def _parse_worker_delta_response(response: bytes) -> tuple[dict[str, Any], bytes]:
    meta_size, delta_size = HEADER.unpack(response[:HEADER.size])
    meta_start = HEADER.size
    delta_start = meta_start + meta_size
    meta = json.loads(response[meta_start:delta_start])
    delta_payload = response[delta_start:delta_start + delta_size]
    return meta, delta_payload


def _encode_coalesced_worker_request(
    segments: list[dict[str, Any]],
) -> bytes:
    parts: list[bytes] = []
    _append_u64(parts, len(segments))
    for segment in segments:
        payload = segment["payload"]
        _append_u64(parts, int(segment["port"]))
        _append_u64(parts, len(payload))
        parts.append(payload)
    return b"".join(parts)


def _parse_coalesced_worker_response(
    response: bytes,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_size, body_size = HEADER.unpack(response[:HEADER.size])
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(response[meta_start:body_start])
    body = response[body_start:body_start + body_size]
    offset = 0
    segment_count, offset = _read_u64(body, offset)
    segments: list[dict[str, Any]] = []
    for _ in range(segment_count):
        port, offset = _read_u64(body, offset)
        response_size, offset = _read_u64(body, offset)
        worker_response = body[offset:offset + response_size]
        offset += response_size
        worker_meta, delta_payload = _parse_worker_delta_response(
            worker_response)
        segments.append({
            "port": int(port),
            "worker_response_bytes": len(worker_response),
            "worker_meta": worker_meta,
            "delta_payload": delta_payload,
        })
    if offset != len(body):
        raise ValueError("coalesced edge LoRA response has trailing bytes")
    return meta, segments


def build_stage_batch_payload(
    plan: EdgeLoRAStageBatchPlan,
    *,
    codec_backend: str = "python",
) -> EdgeLoRAStageBatchPayload:
    """Encode a stage batch plan into per-module activation segments.

    This is a control-plane contract for a future fused worker. It preserves the
    per-segment boundaries needed to split residuals back to request/module
    scope; it does not read or write activation residual caches.
    """
    plan.validate()
    segments: list[dict[str, Any]] = []
    descriptors = plan.segment_descriptors
    descriptor_index = 0
    total_activation_payload_bytes = 0
    for child_plan in plan.plans:
        for item in child_plan.items:
            x = item["x"]
            x_flat = x.reshape(-1, x.shape[-1])
            descriptor = dict(descriptors[descriptor_index])
            descriptor_index += 1
            dtype_id, activation, encode_backend = _encode_activation(
                x_flat,
                child_plan.batch_key.wire_dtype,
                codec_backend=codec_backend,
            )
            response_wire_dtype = (
                child_plan.batch_key.response_wire_dtype
                or child_plan.batch_key.wire_dtype)
            response_dtype_id = _wire_dtype_id(response_wire_dtype)
            response_slices = _response_slices_to_payload_meta(
                child_plan.batch_key.response_slice_dtypes)
            total_activation_payload_bytes += len(activation)
            segment = {
                **descriptor,
                "dtype_id": dtype_id,
                "response_dtype_id": response_dtype_id,
                "response_wire_dtype": response_wire_dtype,
                "activation_codec_backend": encode_backend,
                "activation_payload_bytes": len(activation),
                "activation_payload": activation,
                "cache_policy": "execute_only_no_activation_cache",
                "activation_cache_read": False,
                "activation_cache_write": False,
            }
            if response_slices is not None:
                segment["response_slices"] = response_slices
            segments.append(segment)
    return EdgeLoRAStageBatchPayload(
        plan=plan,
        segments=tuple(segments),
        total_activation_payload_bytes=total_activation_payload_bytes,
        codec_backend=codec_backend,
    )


def encode_stage_batch_worker_request(
    payload: EdgeLoRAStageBatchPayload,
) -> bytes:
    """Encode segmented stage-batch activations into one worker frame body."""
    meta_segments: list[dict[str, Any]] = []
    body_parts: list[bytes] = []
    _append_u64(body_parts, len(payload.segments))
    for index, segment in enumerate(payload.segments):
        activation_payload = segment["activation_payload"]
        meta_segment = {
            key: value
            for key, value in segment.items()
            if key != "activation_payload"
        }
        meta_segment["segment_index"] = index
        meta_segment["body_payload_offset"] = sum(
            len(part) for part in body_parts)
        meta_segment["activation_payload_size"] = len(activation_payload)
        meta_segments.append(meta_segment)
        _append_u64(body_parts, len(activation_payload))
        body_parts.append(activation_payload)
    body = b"".join(body_parts)
    meta = {
        "request_type": "edge_lora_stage_batch_v1",
        "group_id": payload.plan.group_id,
        "dependency_stage": payload.plan.dependency_stage,
        "codec_backend": payload.codec_backend,
        "segment_count": len(payload.segments),
        "total_activation_payload_bytes":
        payload.total_activation_payload_bytes,
        "cache_policy": "execute_only_no_activation_cache",
        "activation_cache_read": False,
        "activation_cache_write": False,
        "segments": meta_segments,
    }
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    return HEADER.pack(len(meta_bytes), len(body)) + meta_bytes + body


def parse_stage_batch_worker_request(
    frame: bytes,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Parse an encoded stage-batch worker frame without executing it."""
    meta_size, body_size = HEADER.unpack(frame[:HEADER.size])
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(frame[meta_start:body_start])
    body = frame[body_start:body_start + body_size]
    offset = 0
    segment_count, offset = _read_u64(body, offset)
    segments: list[dict[str, Any]] = []
    meta_segments = meta.get("segments", [])
    if int(segment_count) != len(meta_segments):
        raise ValueError("stage batch worker frame segment count mismatch")
    for meta_segment in meta_segments:
        payload_size, offset = _read_u64(body, offset)
        activation_payload = body[offset:offset + payload_size]
        offset += payload_size
        if payload_size != int(meta_segment["activation_payload_size"]):
            raise ValueError("stage batch worker frame payload size mismatch")
        segments.append({
            **meta_segment,
            "activation_payload": activation_payload,
        })
    if offset != len(body):
        raise ValueError("stage batch worker frame has trailing bytes")
    return meta, tuple(segments)


def encode_stage_batch_worker_response(
    request_meta: dict[str, Any],
    segments: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    worker_meta: dict[str, Any] | None = None,
) -> bytes:
    """Encode segmented stage-batch residuals into one worker response frame."""
    meta_segments: list[dict[str, Any]] = []
    body_parts: list[bytes] = []
    _append_u64(body_parts, len(segments))
    for index, segment in enumerate(segments):
        delta_payload = segment["delta_payload"]
        meta_segment = {
            key: value
            for key, value in segment.items()
            if key not in {"activation_payload", "delta_payload"}
        }
        meta_segment.setdefault("segment_index", index)
        meta_segment["body_payload_offset"] = sum(
            len(part) for part in body_parts)
        meta_segment["delta_payload_size"] = len(delta_payload)
        meta_segments.append(meta_segment)
        _append_u64(body_parts, len(delta_payload))
        body_parts.append(delta_payload)
    body = b"".join(body_parts)
    meta = {
        "response_type": "edge_lora_stage_batch_v1",
        "request_type": request_meta.get("request_type"),
        "group_id": request_meta.get("group_id"),
        "dependency_stage": request_meta.get("dependency_stage"),
        "segment_count": len(segments),
        "total_delta_payload_bytes": sum(
            int(segment["delta_payload_size"]) for segment in meta_segments),
        "cache_policy": "execute_only_no_activation_cache",
        "activation_cache_read": False,
        "activation_cache_write": False,
        "worker_meta": worker_meta or {},
        "segments": meta_segments,
    }
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    return HEADER.pack(len(meta_bytes), len(body)) + meta_bytes + body


def parse_stage_batch_worker_response(
    frame: bytes,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Parse an encoded stage-batch worker response without applying deltas."""
    meta_size, body_size = HEADER.unpack(frame[:HEADER.size])
    meta_start = HEADER.size
    body_start = meta_start + meta_size
    meta = json.loads(frame[meta_start:body_start])
    body = frame[body_start:body_start + body_size]
    offset = 0
    segment_count, offset = _read_u64(body, offset)
    segments: list[dict[str, Any]] = []
    meta_segments = meta.get("segments", [])
    if int(segment_count) != len(meta_segments):
        raise ValueError("stage batch worker response segment count mismatch")
    for expected_index, meta_segment in enumerate(meta_segments):
        segment_index = int(meta_segment.get("segment_index", expected_index))
        if segment_index != expected_index:
            raise ValueError("stage batch worker response segment order mismatch")
        payload_size, offset = _read_u64(body, offset)
        delta_payload = body[offset:offset + payload_size]
        offset += payload_size
        if payload_size != int(meta_segment["delta_payload_size"]):
            raise ValueError(
                "stage batch worker response payload size mismatch")
        segments.append({
            **meta_segment,
            "delta_payload": delta_payload,
        })
    if offset != len(body):
        raise ValueError("stage batch worker response has trailing bytes")
    return meta, tuple(segments)


def decode_stage_batch_worker_response_segments(
    plan: EdgeLoRAStageBatchPlan,
    response_meta: dict[str, Any],
    response_segments: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    codec_backend: str = "python",
) -> tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]:
    """Decode parsed stage-batch response segments into residual tensors."""
    plan.validate()
    items = plan.items
    if len(response_segments) != len(items):
        raise ValueError("stage batch response item count mismatch")
    residuals: list[torch.Tensor | None] = []
    decode_backends: list[str] = []
    expected_layers: list[str] = []
    expected_wire_dtypes: list[str] = []
    expected_response_wire_dtypes: list[str] = []
    expected_response_slice_dtypes: list[
        tuple[tuple[int, int, str], ...] | None] = []
    for child_plan in plan.plans:
        for _ in child_plan.items:
            expected_layers.append(child_plan.batch_key.layer_name)
            expected_wire_dtypes.append(child_plan.batch_key.wire_dtype)
            expected_response_wire_dtypes.append(
                child_plan.batch_key.response_wire_dtype
                or child_plan.batch_key.wire_dtype)
            expected_response_slice_dtypes.append(
                child_plan.batch_key.response_slice_dtypes)
    for index, (item, segment, expected_layer, expected_wire_dtype,
                expected_response_wire_dtype, expected_slices) in enumerate(
                    zip(items, response_segments, expected_layers,
                        expected_wire_dtypes, expected_response_wire_dtypes,
                        expected_response_slice_dtypes)):
        segment_index = int(segment.get("segment_index", index))
        if segment_index != index:
            raise ValueError("stage batch response segment order mismatch")
        layer_name = str(segment.get("layer_name", ""))
        if layer_name != expected_layer:
            raise ValueError("stage batch response layer order mismatch")
        output = item["output"]
        output_shape = list(output.shape)
        if list(segment.get("output_shape", output_shape)) != output_shape:
            raise ValueError("stage batch response output shape mismatch")
        activation_wire_dtype = str(
            segment.get("activation_wire_dtype", expected_wire_dtype))
        if activation_wire_dtype != expected_wire_dtype:
            raise ValueError("stage batch response activation wire dtype "
                             "mismatch")
        wire_dtype = str(
            segment.get("response_wire_dtype",
                        segment.get("wire_dtype",
                                    expected_response_wire_dtype)))
        if expected_slices is None and wire_dtype != expected_response_wire_dtype:
            raise ValueError("stage batch response wire dtype mismatch")
        if expected_slices is not None:
            response_slices = _canonical_response_slice_dtypes(
                segment.get("response_slices"))
            if response_slices != expected_slices:
                raise ValueError("stage batch response slices mismatch")
        output_flat = output.reshape(-1, output.shape[-1])
        if expected_slices is None:
            residual, decode_backend = _decode_delta(
                segment["delta_payload"],
                output_flat.shape,
                output,
                wire_dtype,
                codec_backend,
            )
        else:
            residual, decode_backend = _decode_response_slices_delta(
                segment["delta_payload"],
                output_flat,
                expected_slices,
                codec_backend,
            )
        residuals.append(residual.reshape_as(output))
        decode_backends.append(decode_backend)
    meta = {
        "request_scope_stage_batch_response_decoded": True,
        "request_scope_stage_batch_response_segment_count":
        len(response_segments),
        "request_scope_stage_batch_response_layer_names":
        list(expected_layers),
        "request_scope_stage_batch_response_wire_dtypes":
        list(expected_response_wire_dtypes),
        "request_scope_stage_batch_response_slice_dtypes": [
            list(slices) if slices is not None else None
            for slices in expected_response_slice_dtypes
        ],
        "request_scope_stage_batch_response_cache_policy":
        response_meta.get("cache_policy"),
        "stage_batch_response_activation_cache_read":
        bool(response_meta.get("activation_cache_read", False)),
        "stage_batch_response_activation_cache_write":
        bool(response_meta.get("activation_cache_write", False)),
        "stage_batch_response_total_delta_payload_bytes":
        response_meta.get("total_delta_payload_bytes"),
        "stage_batch_response_worker_meta": response_meta.get(
            "worker_meta", {}),
        "stage_batch_response_delta_codec_backends": decode_backends,
    }
    return tuple(residuals), meta


def _canonical_wire_dtype(dtype: Any) -> str | None:
    normalized = str(dtype).lower()
    if normalized in {"fp16", "float16", "half"}:
        return "fp16"
    if normalized in {"int8", "i8"}:
        return "int8"
    if normalized in {"int4", "i4"}:
        return "int4"
    return None


def _canonical_response_slice_dtypes(
    value: Any,
) -> tuple[tuple[int, int, str], ...] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        raw_slices = value.get("slices", value.get("response_slices"))
        if raw_slices is None:
            raw_slices = list(value.values())
    else:
        raw_slices = value
    if not isinstance(raw_slices, (list, tuple)):
        raise ValueError("edge LoRA response slice dtypes must be a list")

    slices: list[tuple[int, int, str]] = []
    for raw_slice in raw_slices:
        if not isinstance(raw_slice, dict):
            raise ValueError("edge LoRA response slice entry must be a dict")
        start = int(raw_slice["start"])
        end = int(raw_slice["end"])
        if start < 0 or end <= start:
            raise ValueError(
                "edge LoRA response slice requires 0 <= start < end")
        dtype = _canonical_wire_dtype(
            raw_slice.get("response_wire_dtype",
                          raw_slice.get("wire_dtype",
                                        raw_slice.get("dtype"))))
        if dtype is None:
            raise ValueError(
                "edge LoRA response slice has unsupported wire dtype")
        slices.append((start, end, dtype))

    sorted_slices = sorted(slices, key=lambda item: (item[0], item[1]))
    previous_end = 0
    for start, end, _ in sorted_slices:
        if start < previous_end:
            raise ValueError("edge LoRA response slices must not overlap")
        previous_end = end
    return tuple(sorted_slices)


def _response_slices_to_payload_meta(
    slices: tuple[tuple[int, int, str], ...] | None,
) -> list[dict[str, Any]] | None:
    if not slices:
        return None
    return [{
        "start": start,
        "end": end,
        "response_wire_dtype": dtype,
        "response_dtype_id": _wire_dtype_id(dtype),
    } for start, end, dtype in slices]


def _positive_int_from_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _nonnegative_int_from_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _nonnegative_float_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = float(raw)
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _bool_from_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class EdgeLoRAResidualProvider:
    """Socket-backed provider for remote LoRA residuals.

    This provider speaks the persistent worker protocol used by the motivation
    experiments. It is intentionally explicit and opt-in; vLLM's default path
    leaves ``edge_lora_residual_provider`` unset.
    """

    host: str
    port: int
    rank: int
    block_size: int = 1
    dtype: str = "fp16"
    codec_backend: str = "python"
    timeout_s: float = 60.0
    request_id: int = 1

    @property
    def config_key(
        self,
    ) -> tuple[
        str, int, int, int, str, str, float, int, bool, int, bool, int, int,
        int, bool, bool, float, bool, bool
    ]:
        return (
            self.host,
            self.port,
            self.rank,
            self.block_size,
            self.dtype,
            self.codec_backend,
            self.timeout_s,
            self._stale_residual_every_n,
            self._async_refresh_enabled,
            self._cache_row_bucket_size,
            self._cache_row_bucket_prewarm,
            self._prewarm_port,
            self._async_refresh_min_gap_calls,
            self._route_parallelism,
            self._cold_miss_stale_first,
            self._cold_miss_async_fallback,
            self._cold_miss_wait_ms,
            self._bounded_large_shape_miss,
            self._allow_global_cache_scope,
        )

    def __post_init__(self) -> None:
        if self.dtype != "auto" and _canonical_wire_dtype(self.dtype) is None:
            raise ValueError(
                f"unsupported EdgeLoRAResidualProvider dtype: {self.dtype}")
        if self.codec_backend not in {"python", "torch_cuda"}:
            raise ValueError(
                "unsupported EdgeLoRAResidualProvider codec_backend: "
                f"{self.codec_backend}")
        self._sock: socket.socket | None = None
        self.last_meta: dict[str, Any] | None = None
        self._stale_residual_every_n = _positive_int_from_env(
            STALE_RESIDUAL_EVERY_N_ENV, 1)
        self._async_refresh_enabled = _bool_from_env(ASYNC_REFRESH_ENV, False)
        self._cache_row_bucket_size = _nonnegative_int_from_env(
            CACHE_ROW_BUCKET_ENV, 0)
        self._cache_row_bucket_prewarm = _bool_from_env(
            CACHE_ROW_BUCKET_PREWARM_ENV, False)
        self._prewarm_port = _nonnegative_int_from_env(PREWARM_PORT_ENV, 0)
        self._async_refresh_min_gap_calls = _nonnegative_int_from_env(
            ASYNC_REFRESH_MIN_GAP_CALLS_ENV, 0)
        self._stale_residual_call_index = 0
        self._last_async_refresh_start_call_index = 0
        self._stale_cached_delta: torch.Tensor | None = None
        self._stale_cached_deltas: dict[EdgeLoRACacheKey, torch.Tensor] = {}
        self._stale_residual_refresh_reason: str | None = None
        self._stale_state_lock = threading.Lock()
        self._socket_lock = threading.Lock()
        self._prewarm_socket_lock = threading.Lock()
        self._adapter_socks: dict[str, socket.socket] = {}
        self._adapter_socket_locks: dict[str, threading.Lock] = {}
        self._adapter_socket_locks_guard = threading.Lock()
        self._adapter_ports: dict[str, int] = {}
        self._request_id_lock = threading.Lock()
        self._prewarm_sock: socket.socket | None = None
        self._async_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._route_parallelism = _positive_int_from_env(
            ROUTE_PARALLELISM_ENV, 1)
        self._cold_miss_stale_first = _bool_from_env(
            COLD_MISS_STALE_FIRST_ENV, False)
        self._cold_miss_async_fallback = _bool_from_env(
            COLD_MISS_ASYNC_FALLBACK_ENV, False)
        self._cold_miss_wait_ms = _nonnegative_float_from_env(
            COLD_MISS_WAIT_MS_ENV, 0.0)
        self._bounded_large_shape_miss = _bool_from_env(
            BOUNDED_LARGE_SHAPE_MISS_ENV, False)
        self._allow_global_cache_scope = _bool_from_env(
            ALLOW_GLOBAL_CACHE_SCOPE_ENV, False)
        self._route_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._trace_meta_overlay_local = threading.local()
        self._async_refresh_futures: dict[
            EdgeLoRAAsyncKey, concurrent.futures.Future[
                tuple[torch.Tensor, dict[str, Any]]]] = {}
        self._async_refresh_keys: dict[EdgeLoRAAsyncKey, EdgeLoRACacheKey] = {}

    def _current_trace_meta_overlay(self) -> dict[str, Any] | None:
        overlay = getattr(self._trace_meta_overlay_local, "meta", None)
        if isinstance(overlay, dict):
            return overlay
        return None

    @contextlib.contextmanager
    def _trace_meta_overlay_context(
        self,
        overlay: dict[str, Any] | None,
    ):
        if not overlay:
            yield
            return
        previous = getattr(self._trace_meta_overlay_local, "meta", None)
        if isinstance(previous, dict):
            active_overlay = {**previous, **overlay}
        else:
            active_overlay = dict(overlay)
        self._trace_meta_overlay_local.meta = active_overlay
        try:
            yield
        finally:
            if previous is None:
                try:
                    del self._trace_meta_overlay_local.meta
                except AttributeError:
                    pass
            else:
                self._trace_meta_overlay_local.meta = previous

    def _wire_dtype(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
    ) -> str:
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        base_layer = getattr(layer, "base_layer", None)
        layer_name = str(getattr(base_layer, "prefix", ""))
        precisions: set[str] = set()
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            layer_dtypes = decision.get("wire_dtypes_by_layer")
            if isinstance(layer_dtypes, dict) and layer_name in layer_dtypes:
                dtype = _canonical_wire_dtype(layer_dtypes[layer_name])
                if dtype is not None:
                    precisions.add(dtype)
                    continue
            for key in ("chosen_precision", "wire_dtype", "precision"):
                dtype = _canonical_wire_dtype(decision.get(key))
                if dtype is not None:
                    precisions.add(dtype)
                    break
        if len(precisions) > 1:
            raise ValueError(
                "edge LoRA metadata contains multiple wire precisions for "
                f"{layer_name or 'unknown layer'}: {sorted(precisions)}")
        if precisions:
            return next(iter(precisions))
        default_dtype = _canonical_wire_dtype(self.dtype)
        return default_dtype or "fp16"

    def _response_wire_dtype(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
        request_wire_dtype: str,
    ) -> str:
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        layer_name = self._layer_name(layer)
        precisions: set[str] = set()
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            layer_dtypes = decision.get("response_wire_dtypes_by_layer")
            if isinstance(layer_dtypes, dict) and layer_name in layer_dtypes:
                dtype = _canonical_wire_dtype(layer_dtypes[layer_name])
                if dtype is not None:
                    precisions.add(dtype)
                    continue
            dtype = _canonical_wire_dtype(decision.get("response_wire_dtype"))
            if dtype is not None:
                precisions.add(dtype)
        if len(precisions) > 1:
            raise ValueError(
                "edge LoRA metadata contains multiple response wire "
                f"precisions for {layer_name or 'unknown layer'}: "
                f"{sorted(precisions)}")
        return next(iter(precisions), request_wire_dtype)

    def _response_slice_dtypes(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
    ) -> tuple[tuple[int, int, str], ...] | None:
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        layer_name = self._layer_name(layer)
        policies: set[tuple[tuple[int, int, str], ...]] = set()
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            layer_slices = decision.get("response_slice_dtypes_by_layer")
            if isinstance(layer_slices, dict) and layer_name in layer_slices:
                slices = _canonical_response_slice_dtypes(
                    layer_slices[layer_name])
                if slices is not None:
                    policies.add(slices)
                    continue
            slices = _canonical_response_slice_dtypes(
                decision.get("response_slice_dtypes"))
            if slices is not None:
                policies.add(slices)
        if len(policies) > 1:
            raise ValueError(
                "edge LoRA metadata contains multiple response slice "
                f"policies for {layer_name or 'unknown layer'}")
        return next(iter(policies), None)

    def _layer_name(self, layer: Any) -> str:
        base_layer = getattr(layer, "base_layer", None)
        return str(getattr(base_layer, "prefix", ""))

    def _metadata_requests_prewarm(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
    ) -> bool:
        if self._cache_row_bucket_size <= 0 or not self._async_refresh_active():
            return False
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        layer_name = self._layer_name(layer)
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            if not decision.get("edge_lora_prewarm"):
                continue
            requested_rows = decision.get("edge_lora_prewarm_bucket_rows")
            if requested_rows is not None:
                requested_rows = int(requested_rows)
                if requested_rows != self._cache_row_bucket_size:
                    continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            return True
        return False

    def ready_group_key(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        group_id: str | None = None,
    ) -> EdgeLoRAReadyGroupKey:
        layer_name = self._layer_name(layer)
        request_ids = tuple(sorted(str(req_id) for req_id in metadata))
        adapter_identity = self._adapter_identity(layer, metadata)
        wire_dtype = self._wire_dtype(layer, metadata)
        response_wire_dtype = self._response_wire_dtype(
            layer, metadata, wire_dtype)
        response_slice_dtypes = self._response_slice_dtypes(layer, metadata)
        cache_scope = self._cache_scope(layer, metadata, adapter_identity)
        cache_reuse_allowed = self._activation_cache_reuse_allowed(cache_scope)
        scheduler_prewarm_requested = self._metadata_requests_prewarm(
            layer, metadata)
        x_flat = x.reshape(-1, x.shape[-1])
        output_flat = output.reshape(-1, output.shape[-1])
        _, output_request = self._bucketed_request_tensors(
            x_flat,
            output_flat,
            use_bucket=cache_reuse_allowed
            and (scheduler_prewarm_requested
                 or not self._cache_row_bucket_prewarm),
        )
        stage = None
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            stages = decision.get("edge_lora_dependency_stage_by_layer")
            if isinstance(stages, dict) and layer_name in stages:
                stage = str(stages[layer_name])
                break
        return EdgeLoRAReadyGroupKey(
            group_id=str(group_id) if group_id is not None else None,
            layer_name=layer_name,
            request_ids=request_ids,
            adapter_identity=adapter_identity,
            wire_dtype=wire_dtype,
            request_shape=tuple(int(dim) for dim in output_request.shape),
            dependency_stage=stage,
            response_wire_dtype=response_wire_dtype,
            response_slice_dtypes=response_slice_dtypes,
        )

    def _adapter_identity(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
    ) -> str:
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        layer_name = self._layer_name(layer)
        identities: set[str] = set()
        for req_id, decision in metadata.items():
            if not isinstance(decision, dict):
                continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            identity = decision.get(
                "edge_lora_physical_adapter_identity",
                decision.get(
                    "edge_lora_adapter_identity",
                    decision.get("adapter_identity", req_id),
                ),
            )
            identities.add(str(identity))
        if len(identities) > 1:
            raise ValueError(
                "edge LoRA residual cache cannot safely serve multiple "
                f"adapter identities for {layer_name}: {sorted(identities)}. "
                "Group scheduled requests by adapter or provide an "
                "adapter-routed edge provider.")
        return next(iter(identities), "__edge_lora_default_adapter__")

    def _cache_scope(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
        adapter_identity: str,
    ) -> str:
        from vllm.lora.edge_lora_metadata import (
            decision_matches_edge_lora_layer,
        )

        layer_name = self._layer_name(layer)
        scopes: set[str] = set()
        for req_id, decision in metadata.items():
            if not isinstance(decision, dict):
                continue
            if layer_name and not decision_matches_edge_lora_layer(
                    decision, layer_name):
                continue
            identity = decision.get(
                "edge_lora_physical_adapter_identity",
                decision.get(
                    "edge_lora_adapter_identity",
                    decision.get("adapter_identity", req_id),
                ),
            )
            if str(identity) != adapter_identity:
                continue
            explicit_global_scope = decision.get("edge_lora_cache_scope")
            if (explicit_global_scope is not None
                    and self._allow_global_cache_scope):
                scope = explicit_global_scope
            else:
                scope = decision.get("edge_lora_request_scope", req_id)
            scopes.add(str(scope))
        if not scopes:
            return "__edge_lora_global_scope__"
        return REQUEST_SCOPE_SEPARATOR.join(sorted(scopes))

    def _cache_scope_request_count(self, cache_scope: str) -> int:
        if not cache_scope or cache_scope == "__edge_lora_global_scope__":
            return 0
        return len(cache_scope.split(REQUEST_SCOPE_SEPARATOR))

    def _activation_cache_reuse_allowed(self, cache_scope: str) -> bool:
        if self._allow_global_cache_scope:
            return True
        return self._cache_scope_request_count(cache_scope) == 1

    def _request_scope_meta(self, cache_scope: str) -> dict[str, Any]:
        return {
            "cache_scope": cache_scope,
            "cache_scope_request_count":
            self._cache_scope_request_count(cache_scope),
            "cache_scope_reuse_allowed":
            self._activation_cache_reuse_allowed(cache_scope),
            "allow_global_cache_scope": self._allow_global_cache_scope,
        }

    def _adapter_identities_by_row(
        self,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None,
        rows: int,
    ) -> list[str | None]:
        if token_adapter_identities is None:
            return [self._adapter_identity(layer, metadata)] * rows
        if len(token_adapter_identities) < rows:
            token_adapter_identities = (
                *token_adapter_identities,
                *((None,) * (rows - len(token_adapter_identities))),
            )
        return [
            str(identity) if identity is not None else None
            for identity in token_adapter_identities[:rows]
        ]

    def _pad_to_block_size(
        self,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        rows = x_flat.shape[0]
        remainder = rows % self.block_size
        if remainder == 0:
            return x_flat, output_flat, rows
        pad_rows = self.block_size - remainder
        x_padding = torch.zeros(
            pad_rows,
            x_flat.shape[-1],
            device=x_flat.device,
            dtype=x_flat.dtype,
        )
        output_padding = torch.empty(
            pad_rows,
            output_flat.shape[-1],
            device=output_flat.device,
            dtype=output_flat.dtype,
        )
        return (
            torch.cat((x_flat, x_padding), dim=0),
            torch.cat((output_flat, output_padding), dim=0),
            rows,
        )

    def _row_groups_by_adapter(
        self,
        row_adapter_identities: list[str | None],
        device: torch.device,
    ) -> list[tuple[str, torch.Tensor]]:
        grouped: dict[str, list[int]] = {}
        for row, adapter_identity in enumerate(row_adapter_identities):
            if adapter_identity is None:
                continue
            grouped.setdefault(adapter_identity, []).append(row)
        return [
            (
                adapter_identity,
                torch.tensor(rows, device=device, dtype=torch.long),
            )
            for adapter_identity, rows in grouped.items()
        ]

    def _single_adapter_prefix(
        self,
        row_adapter_identities: list[str | None],
    ) -> tuple[str, int] | None:
        """Return a fast-path prefix when non-edge rows are only suffix padding."""
        adapter_identity: str | None = None
        prefix_rows = 0
        saw_plain_row = False
        for identity in row_adapter_identities:
            if identity is None:
                saw_plain_row = True
                continue
            if saw_plain_row:
                return None
            if adapter_identity is None:
                adapter_identity = identity
            elif identity != adapter_identity:
                return None
            prefix_rows += 1
        if adapter_identity is None or prefix_rows == len(row_adapter_identities):
            return None
        return adapter_identity, prefix_rows

    def _get_route_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._route_executor is None:
            self._route_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._route_parallelism,
                thread_name_prefix="edge_lora_route",
            )
        return self._route_executor

    def _call_routed_adapter_group(
        self,
        *,
        layer: Any,
        metadata: dict[str, dict[str, Any]],
        adapter_identity: str,
        row_indices: torch.Tensor,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
    ) -> tuple[str, torch.Tensor, int, torch.Tensor | None, dict[str, Any] | None]:
        routed_x = x_flat.index_select(0, row_indices)
        routed_output = output_flat.index_select(0, row_indices)
        padded_x, padded_output, actual_rows = self._pad_to_block_size(
            routed_x, routed_output)
        routed_delta = self._call_single_adapter(
            layer=layer,
            x=padded_x.reshape(1, padded_x.shape[0], padded_x.shape[-1]),
            output=padded_output.reshape(
                1, padded_output.shape[0], padded_output.shape[-1]),
            metadata=metadata,
            adapter_identity=adapter_identity,
        )
        return (
            adapter_identity,
            row_indices,
            actual_rows,
            routed_delta,
            dict(self.last_meta) if self.last_meta is not None else None,
        )

    def _trace_provider_event(
        self,
        layer: Any,
        meta: dict[str, Any],
    ) -> None:
        self._trace_provider_meta(meta, self._layer_name(layer))

    def _trace_provider_meta(
        self,
        meta: dict[str, Any],
        layer_name: str,
    ) -> None:
        trace_path = os.environ.get("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL")
        if not trace_path:
            return
        trace_meta = {
            **meta,
            "layer_name": layer_name,
            "provider_port": self.port,
        }
        overlay = self._current_trace_meta_overlay()
        if overlay:
            trace_meta.update(overlay)
        with open(trace_path, "a", encoding="utf-8") as trace_file:
            trace_file.write(json.dumps(trace_meta) + "\n")

    def _exact_cache_key(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> EdgeLoRACacheKey:
        return (
            adapter_identity,
            cache_scope,
            tuple(int(dim) for dim in output_flat.shape),
            str(output_flat.device),
            str(output_flat.dtype),
            wire_dtype,
            CACHE_KEY_VERSION,
        )

    def _bucket_cache_key(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> EdgeLoRACacheKey:
        shape = tuple(int(dim) for dim in output_flat.shape)
        if self._cache_row_bucket_size > 0 and len(shape) >= 1:
            rows = shape[0]
            bucket = self._cache_row_bucket_size
            bucket_rows = ((rows + bucket - 1) // bucket) * bucket
            shape = (bucket_rows, *shape[1:])
        return (
            adapter_identity,
            cache_scope,
            shape,
            str(output_flat.device),
            str(output_flat.dtype),
            wire_dtype,
            CACHE_KEY_VERSION,
        )

    def _cache_key(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> EdgeLoRACacheKey:
        return self._bucket_cache_key(
            output_flat, adapter_identity, cache_scope, wire_dtype)

    def _cached_delta_for(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> torch.Tensor | None:
        rows = output_flat.shape[0]
        keys = [
            self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)
        ]
        bucket_key = self._bucket_cache_key(
            output_flat, adapter_identity, cache_scope, wire_dtype)
        if bucket_key != keys[0]:
            keys.append(bucket_key)
        for key in keys:
            cached = self._stale_cached_deltas.get(key)
            if cached is None or cached.shape[0] < rows:
                continue
            return cached[:rows]
        return None

    def _smaller_cached_delta_for(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> torch.Tensor | None:
        rows = output_flat.shape[0]
        candidates: list[torch.Tensor] = []
        for key, cached in self._stale_cached_deltas.items():
            (cached_adapter, cached_scope, shape, device, dtype,
             cached_wire_dtype, version) = key
            if cached_adapter != adapter_identity:
                continue
            if cached_scope != cache_scope:
                continue
            if device != str(output_flat.device) or dtype != str(
                    output_flat.dtype):
                continue
            if cached_wire_dtype != wire_dtype or version != CACHE_KEY_VERSION:
                continue
            if len(shape) != len(output_flat.shape):
                continue
            if tuple(shape[1:]) != tuple(int(dim) for dim in output_flat.shape[1:]):
                continue
            if cached.shape[0] >= rows:
                continue
            candidates.append(cached)
        if not candidates:
            return None
        return max(candidates, key=lambda candidate: candidate.shape[0])

    def _bucket_cache_missing(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> bool:
        exact_key = self._exact_cache_key(output_flat, adapter_identity,
                                          cache_scope, wire_dtype)
        bucket_key = self._bucket_cache_key(output_flat, adapter_identity,
                                            cache_scope, wire_dtype)
        return bucket_key != exact_key and bucket_key not in self._stale_cached_deltas

    def _bucketed_request_tensors(
        self,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        *,
        use_bucket: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (not use_bucket or self._cache_row_bucket_size <= 0
                or self._stale_residual_every_n <= 1):
            return x_flat, output_flat
        rows = x_flat.shape[0]
        bucket = self._cache_row_bucket_size
        bucket_rows = ((rows + bucket - 1) // bucket) * bucket
        if bucket_rows == rows:
            return x_flat, output_flat
        pad_rows = bucket_rows - rows
        x_padding = torch.zeros(
            pad_rows,
            x_flat.shape[-1],
            device=x_flat.device,
            dtype=x_flat.dtype,
        )
        output_template = torch.empty(
            bucket_rows,
            output_flat.shape[-1],
            device=output_flat.device,
            dtype=output_flat.dtype,
        )
        return torch.cat((x_flat, x_padding), dim=0), output_template

    def _store_cached_delta(
        self,
        delta: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> torch.Tensor:
        cached = delta.detach()
        self._stale_cached_delta = cached
        self._stale_cached_deltas[
            self._exact_cache_key(
                cached, adapter_identity, cache_scope, wire_dtype)] = cached
        return cached

    def _get_async_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._async_executor is None:
            self._async_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, self._route_parallelism),
                thread_name_prefix="edge_lora_async_refresh",
            )
        return self._async_executor

    def _async_refresh_active(self) -> bool:
        return self._async_refresh_enabled and self._stale_residual_every_n > 1

    def _finish_async_refresh(
        self,
        *,
        wait: bool,
        adapter_identity: str | None = None,
        cache_scope: str | None = None,
        wire_dtype: str | None = None,
    ) -> None:
        if adapter_identity is None:
            adapter_identities = list(self._async_refresh_futures)
        elif cache_scope is not None and wire_dtype is not None:
            adapter_identities = [(adapter_identity, cache_scope, wire_dtype)]
        else:
            adapter_identities = [adapter_identity]
        for identity in adapter_identities:
            future_key = identity if isinstance(identity, tuple) else None
            future = (self._async_refresh_futures.get(future_key)
                      if future_key is not None else None)
            if future is None and not isinstance(identity, tuple):
                matching_keys = [
                    key for key in self._async_refresh_futures
                    if key[0] == identity
                ]
                if not matching_keys:
                    continue
                future_key = matching_keys[0]
                future = self._async_refresh_futures.get(future_key)
            if future is None:
                continue
            if not wait and not future.done():
                continue
            self._async_refresh_futures.pop(future_key, None)
            self._async_refresh_keys.pop(future_key, None)
            try:
                delta, meta = future.result()
            except (OSError, TimeoutError, ConnectionError, RuntimeError) as exc:
                meta = self._remote_fallback_meta(
                    adapter_identity=future_key[0] if future_key else str(identity),
                    wire_dtype=future_key[2] if future_key else "unknown",
                    reason="async_refresh_failed",
                    exc=exc,
                )
                if future_key:
                    meta["cache_scope"] = future_key[1]
                self.last_meta = meta
                self._trace_provider_meta(meta, str(meta.get("layer_name", "")))
                continue
            refreshed_identity = str(
                meta.get("adapter_identity",
                         future_key[0] if future_key else str(identity)))
            refreshed_wire_dtype = str(
                meta.get("request_wire_dtype",
                         future_key[2] if future_key else "unknown"))
            refreshed_cache_scope = str(
                meta.get("cache_scope",
                         future_key[1] if future_key else "__unknown_scope__"))
            self._store_cached_delta(
                delta, refreshed_identity, refreshed_cache_scope,
                refreshed_wire_dtype)
            self.last_meta = meta
            self._trace_provider_meta(meta, str(meta.get("layer_name", "")))

    def _start_async_refresh(
        self,
        *,
        layer: Any,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        call_index: int,
        refresh_reason: str = "async_refresh_completed",
        use_prewarm_port: bool = True,
    ) -> bool:
        future_key = (adapter_identity, cache_scope, wire_dtype)
        if future_key in self._async_refresh_futures:
            return False
        layer_name = self._layer_name(layer)
        x_request, output_template = self._bucketed_request_tensors(
            x_flat, output_flat, use_bucket=True)
        x_snapshot = x_request.detach().clone()
        executor = self._get_async_executor()
        self._async_refresh_keys[future_key] = self._exact_cache_key(
            output_template, adapter_identity, cache_scope, wire_dtype)
        self._async_refresh_futures[future_key] = executor.submit(
            self._async_refresh_worker,
            layer_name,
            x_snapshot,
            output_template,
            wire_dtype,
            adapter_identity,
            cache_scope,
            call_index,
            refresh_reason,
            use_prewarm_port,
        )
        self._last_async_refresh_start_call_index = call_index
        return True

    def _async_refresh_throttled(self, call_index: int) -> bool:
        min_gap = self._async_refresh_min_gap_calls
        if min_gap <= 0 or self._last_async_refresh_start_call_index <= 0:
            return False
        return call_index - self._last_async_refresh_start_call_index < min_gap

    def _pending_async_matches(
        self,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
    ) -> bool:
        future_key = (adapter_identity, cache_scope, wire_dtype)
        future = self._async_refresh_futures.get(future_key)
        if future is None:
            return False
        if future.done():
            return True
        pending_key = self._async_refresh_keys.get(future_key)
        if pending_key is None:
            return True
        requested_keys = {
            self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype),
            self._bucket_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype),
        }
        return pending_key in requested_keys

    def _async_refresh_worker(
        self,
        layer_name: str,
        x_flat: torch.Tensor,
        output_template: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        call_index: int,
        refresh_reason: str,
        use_prewarm_port: bool,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        delta, meta = self._request_remote_delta(
            x_flat=x_flat,
            output_flat=output_template,
            output=output_template,
            wire_dtype=wire_dtype,
            use_prewarm_port=use_prewarm_port,
            adapter_identity=adapter_identity,
        )
        meta.update({
            "async_refresh_background": True,
            "async_refresh_enabled": True,
            "stale_residual_reused": False,
            "stale_residual_every_n": self._stale_residual_every_n,
            "stale_residual_call_index": call_index,
            "stale_residual_refresh_reason": refresh_reason,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_template, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_template, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_template.shape),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "prewarm_port": self._prewarm_port,
            "async_refresh_used_prewarm_port": use_prewarm_port,
            "layer_name": layer_name,
        })
        meta.update(self._request_scope_meta(cache_scope))
        return delta, meta

    def _maybe_start_bucket_prewarm(
        self,
        *,
        layer: Any,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        force: bool = False,
        refresh_reason: str = "bucket_prewarm_completed",
        use_prewarm_port: bool = True,
    ) -> bool:
        if (not (self._cache_row_bucket_prewarm or force)
                or not self._async_refresh_active()
                or not self._activation_cache_reuse_allowed(cache_scope)
                or self._cache_row_bucket_size <= 0
                or not self._bucket_cache_missing(
                    output_flat, adapter_identity, cache_scope, wire_dtype)):
            return False
        return self._start_async_refresh(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            call_index=self._stale_residual_call_index,
            refresh_reason=refresh_reason,
            use_prewarm_port=use_prewarm_port,
        )

    def _maybe_reuse_stale_delta(
        self,
        *,
        layer: Any,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        metadata: dict[str, dict[str, Any]],
    ) -> torch.Tensor | None:
        every_n = self._stale_residual_every_n
        if every_n <= 1:
            self._stale_residual_refresh_reason = "disabled"
            return None

        self._finish_async_refresh(wait=False)
        self._stale_residual_call_index += 1
        call_index = self._stale_residual_call_index
        scheduled_refresh = (call_index - 1) % every_n == 0
        if scheduled_refresh and not self._async_refresh_active():
            self._stale_residual_refresh_reason = "scheduled_refresh"
            return None
        if not self._activation_cache_reuse_allowed(cache_scope):
            self._stale_residual_refresh_reason = (
                "request_scope_reuse_disabled")
            return None
        cached = self._cached_delta_for(
            output_flat, adapter_identity, cache_scope, wire_dtype)
        if cached is None:
            self._stale_residual_refresh_reason = (
                "cache_miss" if not self._stale_cached_deltas else
                "shape_device_dtype_mismatch")
            return None

        async_started = False
        async_pending = False
        scheduler_prewarm_requested = self._metadata_requests_prewarm(
            layer, metadata)
        scheduler_prewarm_started = False
        if (scheduled_refresh and self._async_refresh_active()
                and not self._async_refresh_throttled(call_index)):
            async_started = self._start_async_refresh(
                layer=layer,
                x_flat=x_flat,
                output_flat=output_flat,
                wire_dtype=wire_dtype,
                adapter_identity=adapter_identity,
                cache_scope=cache_scope,
                call_index=call_index,
            )
            async_pending = not async_started
        elif (scheduled_refresh and self._async_refresh_active()
              and self._async_refresh_throttled(call_index)):
            self._stale_residual_refresh_reason = "async_refresh_throttled"
        elif scheduler_prewarm_requested:
            scheduler_prewarm_started = self._maybe_start_bucket_prewarm(
                layer=layer,
                x_flat=x_flat,
                output_flat=output_flat,
                wire_dtype=wire_dtype,
                adapter_identity=adapter_identity,
                cache_scope=cache_scope,
                force=True,
                refresh_reason="scheduler_prewarm_completed",
            )
            async_pending = (
                scheduler_prewarm_requested and not scheduler_prewarm_started
                and self._bucket_cache_missing(
                    output_flat, adapter_identity, cache_scope, wire_dtype)
                and (adapter_identity, cache_scope, wire_dtype)
                in self._async_refresh_futures)
        if async_started:
            self._stale_residual_refresh_reason = "async_refresh_started"
        elif scheduler_prewarm_started:
            self._stale_residual_refresh_reason = "scheduler_prewarm_started"
        elif async_pending:
            self._stale_residual_refresh_reason = (
                "scheduler_prewarm_pending" if scheduler_prewarm_requested else
                "async_refresh_pending")
        elif self._stale_residual_refresh_reason == "async_refresh_throttled":
            pass
        else:
            self._stale_residual_refresh_reason = "reuse"
        self.last_meta = {
            "stale_residual_reused": True,
            "stale_residual_every_n": every_n,
            "stale_residual_call_index": call_index,
            "stale_residual_refresh_reason":
            self._stale_residual_refresh_reason,
            "async_refresh_enabled": self._async_refresh_enabled,
            "async_refresh_started": async_started,
            "async_refresh_pending": async_pending,
            "scheduler_prewarm_requested": scheduler_prewarm_requested,
            "scheduler_prewarm_started": scheduler_prewarm_started,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_flat.shape),
            "cache_entries": len(self._stale_cached_deltas),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "async_refresh_min_gap_calls": self._async_refresh_min_gap_calls,
            "last_async_refresh_start_call_index":
            self._last_async_refresh_start_call_index,
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
        }
        self.last_meta.update(self._request_scope_meta(cache_scope))
        self._trace_provider_event(layer, self.last_meta)
        return cached

    def _reuse_cached_delta_after_async_wait(
        self,
        *,
        layer: Any,
        output_flat: torch.Tensor,
        adapter_identity: str,
        cache_scope: str,
        wire_dtype: str,
        wait_ms: float,
    ) -> torch.Tensor | None:
        if not self._activation_cache_reuse_allowed(cache_scope):
            return None
        cached = self._cached_delta_for(
            output_flat, adapter_identity, cache_scope, wire_dtype)
        if cached is None:
            return None
        self._stale_residual_refresh_reason = "async_refresh_waited_reuse"
        self.last_meta = {
            "stale_residual_reused": True,
            "stale_residual_every_n": self._stale_residual_every_n,
            "stale_residual_call_index": self._stale_residual_call_index,
            "stale_residual_refresh_reason":
            self._stale_residual_refresh_reason,
            "async_refresh_enabled": self._async_refresh_enabled,
            "async_refresh_started": False,
            "async_refresh_pending": False,
            "async_refresh_waited": True,
            "async_refresh_wait_ms": wait_ms,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_flat.shape),
            "cache_entries": len(self._stale_cached_deltas),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
        }
        self.last_meta.update(self._request_scope_meta(cache_scope))
        self._trace_provider_event(layer, self.last_meta)
        return cached

    def _maybe_return_cold_miss_stale_first(
        self,
        *,
        layer: Any,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        scheduler_prewarm_requested: bool,
    ) -> torch.Tensor | None:
        allow_cold_miss_fallback = (
            self._cold_miss_stale_first and (
                scheduler_prewarm_requested
                or self._cold_miss_async_fallback
            )
        )
        if (not allow_cold_miss_fallback or not self._async_refresh_active()
                or not self._activation_cache_reuse_allowed(cache_scope)
                or not self._bucket_cache_missing(
                    output_flat, adapter_identity, cache_scope, wire_dtype)):
            return None
        started = self._maybe_start_bucket_prewarm(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            force=True,
            refresh_reason="cold_miss_stale_first_completed",
            use_prewarm_port=False,
        )
        deferred = (
            not started and (adapter_identity, cache_scope, wire_dtype)
            in self._async_refresh_futures)
        if not started and not deferred:
            return None
        wait_ms = 0.0
        if self._cold_miss_wait_ms > 0.0:
            future = self._async_refresh_futures.get(
                (adapter_identity, cache_scope, wire_dtype))
            if future is not None:
                wait_start = time.perf_counter()
                try:
                    future.result(timeout=self._cold_miss_wait_ms / 1000.0)
                except concurrent.futures.TimeoutError:
                    pass
                wait_ms = (time.perf_counter() - wait_start) * 1000.0
                if future.done():
                    self._finish_async_refresh(
                        wait=False,
                        adapter_identity=adapter_identity,
                        cache_scope=cache_scope,
                        wire_dtype=wire_dtype,
                    )
                    cached = self._cached_delta_for(
                        output_flat, adapter_identity, cache_scope, wire_dtype)
                    if cached is not None:
                        self._stale_residual_refresh_reason = (
                            "cold_miss_waited_real_residual")
                        self.last_meta = {
                            "stale_residual_reused": True,
                            "cold_miss_stale_first": True,
                            "cold_miss_async_fallback":
                            self._cold_miss_async_fallback,
                            "cold_miss_stale_first_zero_residual": False,
                            "cold_miss_wait_ms": self._cold_miss_wait_ms,
                            "cold_miss_wait_observed_ms": wait_ms,
                            "cold_miss_wait_hit": True,
                            "stale_residual_every_n":
                            self._stale_residual_every_n,
                            "stale_residual_call_index":
                            self._stale_residual_call_index,
                            "stale_residual_refresh_reason":
                            self._stale_residual_refresh_reason,
                            "async_refresh_enabled":
                            self._async_refresh_enabled,
                            "async_refresh_started": started,
                            "async_refresh_pending": False,
                            "async_refresh_deferred_by_existing_refresh":
                            deferred,
                            "scheduler_prewarm_requested":
                            scheduler_prewarm_requested,
                            "scheduler_prewarm_started": started,
                            "adapter_identity": adapter_identity,
                            "cache_scope": cache_scope,
                            "cache_key": list(self._cache_key(
                                output_flat, adapter_identity, cache_scope,
                                wire_dtype)),
                            "exact_cache_key": list(self._exact_cache_key(
                                output_flat, adapter_identity, cache_scope,
                                wire_dtype)),
                            "actual_output_shape": list(output_flat.shape),
                            "cache_entries": len(self._stale_cached_deltas),
                            "cache_row_bucket_size":
                            self._cache_row_bucket_size,
                            "cache_row_bucket_prewarm":
                            self._cache_row_bucket_prewarm,
                            "provider_roundtrip_ms": 0.0,
                            "request_payload_bytes": 0,
                            "response_payload_bytes": 0,
                        }
                        self.last_meta.update(
                            self._request_scope_meta(cache_scope))
                        self._trace_provider_event(layer, self.last_meta)
                        return cached
        self._stale_residual_refresh_reason = (
            "cold_miss_stale_first_started" if started else
            "cold_miss_stale_first_deferred")
        self.last_meta = {
            "stale_residual_reused": True,
            "cold_miss_stale_first": True,
            "cold_miss_async_fallback": self._cold_miss_async_fallback,
            "cold_miss_stale_first_zero_residual": True,
            "cold_miss_wait_ms": self._cold_miss_wait_ms,
            "cold_miss_wait_observed_ms": wait_ms,
            "cold_miss_wait_hit": False,
            "stale_residual_every_n": self._stale_residual_every_n,
            "stale_residual_call_index": self._stale_residual_call_index,
            "stale_residual_refresh_reason":
            self._stale_residual_refresh_reason,
            "async_refresh_enabled": self._async_refresh_enabled,
            "async_refresh_started": started,
            "async_refresh_pending": deferred,
            "async_refresh_deferred_by_existing_refresh": deferred,
            "scheduler_prewarm_requested": scheduler_prewarm_requested,
            "scheduler_prewarm_started": started,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_flat.shape),
            "cache_entries": len(self._stale_cached_deltas),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
        }
        self.last_meta.update(self._request_scope_meta(cache_scope))
        self._trace_provider_event(layer, self.last_meta)
        return torch.zeros_like(output_flat)

    def _maybe_return_bounded_large_shape_miss(
        self,
        *,
        layer: Any,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
        adapter_identity: str,
        cache_scope: str,
        scheduler_prewarm_requested: bool,
    ) -> torch.Tensor | None:
        if (not self._bounded_large_shape_miss
                or not scheduler_prewarm_requested
                or not self._async_refresh_active()
                or not self._activation_cache_reuse_allowed(cache_scope)
                or not self._bucket_cache_missing(
                    output_flat, adapter_identity, cache_scope, wire_dtype)):
            return None
        cached = self._smaller_cached_delta_for(
            output_flat, adapter_identity, cache_scope, wire_dtype)
        if cached is None:
            return None
        started = self._maybe_start_bucket_prewarm(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            force=True,
            refresh_reason="bounded_large_shape_miss_completed",
            use_prewarm_port=False,
        )
        deferred = (
            not started and (adapter_identity, cache_scope, wire_dtype)
            in self._async_refresh_futures)
        bounded = torch.zeros_like(output_flat)
        covered_rows = min(cached.shape[0], output_flat.shape[0])
        bounded[:covered_rows].copy_(cached[:covered_rows])
        self._stale_residual_refresh_reason = (
            "bounded_large_shape_miss_started" if started else
            "bounded_large_shape_miss_deferred")
        self.last_meta = {
            "stale_residual_reused": True,
            "bounded_large_shape_miss": True,
            "bounded_large_shape_miss_cached_rows": int(cached.shape[0]),
            "bounded_large_shape_miss_covered_rows": int(covered_rows),
            "bounded_large_shape_miss_zero_rows":
            int(output_flat.shape[0] - covered_rows),
            "stale_residual_every_n": self._stale_residual_every_n,
            "stale_residual_call_index": self._stale_residual_call_index,
            "stale_residual_refresh_reason":
            self._stale_residual_refresh_reason,
            "async_refresh_enabled": self._async_refresh_enabled,
            "async_refresh_started": started,
            "async_refresh_pending": deferred,
            "async_refresh_deferred_by_existing_refresh": deferred,
            "scheduler_prewarm_requested": scheduler_prewarm_requested,
            "scheduler_prewarm_started": started,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_flat.shape),
            "bounded_source_shape": list(cached.shape),
            "cache_entries": len(self._stale_cached_deltas),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
        }
        self.last_meta.update(self._request_scope_meta(cache_scope))
        self._trace_provider_event(layer, self.last_meta)
        return bounded

    def close(self) -> None:
        try:
            self._finish_async_refresh(wait=True)
            if self._async_executor is not None:
                self._async_executor.shutdown(wait=True)
                self._async_executor = None
            if self._route_executor is not None:
                self._route_executor.shutdown(wait=True)
                self._route_executor = None
            for sock in (
                self._sock,
                self._prewarm_sock,
                *self._adapter_socks.values(),
            ):
                if sock is not None:
                    _send_frame(sock, 0, b"")
        finally:
            if self._sock is not None:
                self._sock.close()
                self._sock = None
            if self._prewarm_sock is not None:
                self._prewarm_sock.close()
                self._prewarm_sock = None
            for sock in self._adapter_socks.values():
                sock.close()
            self._adapter_socks.clear()
            self._adapter_socket_locks.clear()

    def _update_adapter_ports_from_metadata(
        self,
        metadata: dict[str, dict[str, Any]],
    ) -> None:
        for decision in metadata.values():
            if not isinstance(decision, dict):
                continue
            adapter_identity = decision.get(
                "edge_lora_physical_adapter_identity",
                decision.get("edge_lora_adapter_identity",
                             decision.get("adapter_identity")))
            ports = decision.get("edge_lora_provider_port_by_adapter")
            has_mapped_port = False
            if isinstance(ports, dict):
                self._adapter_ports.update({
                    str(adapter_identity): int(port)
                    for adapter_identity, port in ports.items()
                })
                has_mapped_port = (
                    adapter_identity is not None
                    and str(adapter_identity) in self._adapter_ports)
            adapter_port = decision.get("edge_lora_provider_port")
            if (adapter_identity is not None and adapter_port is not None
                    and not has_mapped_port):
                self._adapter_ports[str(adapter_identity)] = int(adapter_port)

    def _adapter_socket_lock(self, adapter_identity: str) -> threading.Lock:
        with self._adapter_socket_locks_guard:
            lock = self._adapter_socket_locks.get(adapter_identity)
            if lock is None:
                lock = threading.Lock()
                self._adapter_socket_locks[adapter_identity] = lock
            return lock

    def _socket(
        self,
        *,
        prewarm: bool = False,
        adapter_identity: str | None = None,
    ) -> socket.socket:
        if prewarm and self._prewarm_port > 0:
            if self._prewarm_sock is None:
                sock = socket.create_connection(
                    (self.host, self._prewarm_port), timeout=self.timeout_s)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._prewarm_sock = sock
            return self._prewarm_sock
        if adapter_identity is not None:
            sock = self._adapter_socks.get(adapter_identity)
            if sock is None:
                port = self._adapter_ports.get(adapter_identity, self.port)
                sock = socket.create_connection(
                    (self.host, port), timeout=self.timeout_s)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._adapter_socks[adapter_identity] = sock
            return sock
        if self._sock is None:
            sock = socket.create_connection(
                (self.host, self.port), timeout=self.timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
        return self._sock

    def _drop_socket(
        self,
        *,
        prewarm: bool = False,
        adapter_identity: str | None = None,
    ) -> None:
        if prewarm and self._prewarm_port > 0:
            if self._prewarm_sock is not None:
                self._prewarm_sock.close()
                self._prewarm_sock = None
            return
        if adapter_identity is not None:
            sock = self._adapter_socks.pop(adapter_identity, None)
            if sock is not None:
                sock.close()
            return
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _remote_fallback_meta(
        self,
        *,
        adapter_identity: str | None,
        wire_dtype: str,
        reason: str,
        exc: BaseException,
    ) -> dict[str, Any]:
        return {
            "provider_fallback": True,
            "provider_fallback_reason": reason,
            "provider_error_type": type(exc).__name__,
            "provider_error": str(exc),
            "provider_roundtrip_ms": 0.0,
            "request_payload_bytes": 0,
            "response_payload_bytes": 0,
            "request_wire_dtype": wire_dtype,
            "adapter_identity": adapter_identity,
        }

    def _request_remote_delta(
        self,
        *,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        output: torch.Tensor,
        wire_dtype: str,
        use_prewarm_port: bool = False,
        adapter_identity: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        request = self._build_remote_delta_request(
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
        )
        payload = request["payload"]

        socket_lock = (
            self._prewarm_socket_lock
            if use_prewarm_port and self._prewarm_port > 0 else
            self._adapter_socket_lock(adapter_identity)
            if adapter_identity is not None else self._socket_lock)
        with self._request_id_lock:
            request_id = self.request_id
            self.request_id += 1
        with socket_lock:
            sock = self._socket(
                prewarm=use_prewarm_port,
                adapter_identity=adapter_identity,
            )
            rpc_start = time.perf_counter()
            try:
                _send_frame(sock, request_id, payload)
                response_id, response = _recv_frame(sock)
            except (OSError, TimeoutError, ConnectionError):
                self._drop_socket(
                    prewarm=use_prewarm_port,
                    adapter_identity=adapter_identity,
                )
                raise
            roundtrip_ms = (time.perf_counter() - rpc_start) * 1000.0
        if response_id != request_id:
            raise RuntimeError(
                f"response id mismatch: got {response_id}, expected {request_id}")

        provider_port = (
            self._prewarm_port
            if use_prewarm_port and self._prewarm_port > 0 else
            self._adapter_ports.get(adapter_identity, self.port)
            if adapter_identity is not None else self.port)
        delta, meta = self._decode_remote_delta_response(
            response=response,
            output_flat=output_flat,
            output=output,
            wire_dtype=wire_dtype,
            dtype_id=int(request["dtype_id"]),
            activation_payload_bytes=int(request["activation_payload_bytes"]),
            activation_codec_backend=str(request["activation_codec_backend"]),
            roundtrip_ms=roundtrip_ms,
            request_payload_bytes=len(payload),
            provider_request_port=provider_port,
            provider_prewarm_port=self._prewarm_port
            if use_prewarm_port and self._prewarm_port > 0 else None,
        )
        return delta, meta

    def _build_remote_delta_request(
        self,
        *,
        x_flat: torch.Tensor,
        output_flat: torch.Tensor,
        wire_dtype: str,
    ) -> dict[str, Any]:
        rows = x_flat.shape[0]
        in_features = x_flat.shape[-1]
        out_features = output_flat.shape[-1]
        if rows % self.block_size != 0:
            raise ValueError(
                f"rows ({rows}) must be divisible by block_size "
                f"({self.block_size})")
        batch = rows // self.block_size
        dtype_id, activation, encode_backend = _encode_activation(
            x_flat, wire_dtype, self.codec_backend)
        payload = (
            struct.pack(
                "!QQQQQQ",
                in_features,
                self.rank,
                batch,
                self.block_size,
                dtype_id,
                out_features,
            )
            + activation
        )
        return {
            "payload": payload,
            "dtype_id": dtype_id,
            "activation_payload_bytes": len(activation),
            "activation_codec_backend": encode_backend,
            "in_features": int(in_features),
            "out_features": int(out_features),
            "rank": int(self.rank),
            "block_size": int(self.block_size),
            "batch": int(batch),
        }

    def _decode_remote_delta_response(
        self,
        *,
        response: bytes,
        output_flat: torch.Tensor,
        output: torch.Tensor,
        wire_dtype: str,
        dtype_id: int,
        activation_payload_bytes: int,
        activation_codec_backend: str,
        roundtrip_ms: float,
        request_payload_bytes: int,
        provider_request_port: int | None,
        provider_prewarm_port: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        meta, delta_payload = _parse_worker_delta_response(response)
        meta.update({
            "request_wire_dtype": wire_dtype,
            "request_dtype_id": dtype_id,
            "activation_payload_bytes": activation_payload_bytes,
        })
        delta, decode_backend = _decode_delta(delta_payload, output_flat.shape,
                                             output, wire_dtype,
                                             self.codec_backend)
        meta.update({
            "provider_codec_backend": self.codec_backend,
            "activation_codec_backend": activation_codec_backend,
            "delta_codec_backend": decode_backend,
            "provider_roundtrip_ms": roundtrip_ms,
            "provider_request_port": provider_request_port,
            "provider_prewarm_port": provider_prewarm_port,
            "request_payload_bytes": request_payload_bytes,
            "response_payload_bytes": len(response),
        })
        return delta, meta

    def submit_batch_plan(
        self,
        plan: EdgeLoRABatchPlan,
    ) -> EdgeLoRABatchFuture:
        """Submit one exact ready-group batch as a single remote request.

        The plan may contain multiple requests, but residuals are not cached
        across those requests; the concatenated remote result is split back to
        the original per-item order.
        """
        plan.validate()
        if not plan.items:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan requires at least one item")
        provider_start_s = time.perf_counter()
        layer0 = plan.items[0]["layer"]
        metadata0 = plan.items[0]["metadata"]
        wire_dtype = self._wire_dtype(layer0, metadata0)
        adapter_identity = self._adapter_identity(layer0, metadata0)
        input_width = int(plan.items[0]["x"].shape[-1])
        output_width = int(plan.items[0]["output"].shape[-1])
        x_parts: list[torch.Tensor] = []
        output_parts: list[torch.Tensor] = []
        row_counts: list[int] = []
        for item in plan.items:
            x_flat = item["x"].reshape(-1, item["x"].shape[-1])
            output_flat = item["output"].reshape(-1, item["output"].shape[-1])
            if int(x_flat.shape[-1]) != input_width:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA batch plan has mismatched input width")
            if int(output_flat.shape[-1]) != output_width:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA batch plan has mismatched output width")
            item_wire_dtype = self._wire_dtype(item["layer"], item["metadata"])
            if item_wire_dtype != wire_dtype:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA batch plan has mismatched wire dtype")
            item_adapter = self._adapter_identity(item["layer"],
                                                  item["metadata"])
            if item_adapter != adapter_identity:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA batch plan has mismatched adapter identity")
            x_parts.append(x_flat)
            output_parts.append(output_flat)
            row_counts.append(int(output_flat.shape[0]))
        x_request = torch.cat(x_parts, dim=0)
        output_request = torch.cat(output_parts, dim=0)
        try:
            delta, meta = self._request_remote_delta(
                x_flat=x_request,
                output_flat=output_request,
                output=output_request,
                wire_dtype=wire_dtype,
                adapter_identity=adapter_identity,
            )
        except (OSError, TimeoutError, ConnectionError, RuntimeError) as exc:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan remote request failed") from exc
        residuals: list[torch.Tensor | None] = []
        row_start = 0
        delta_flat = delta.reshape(-1, output_width)
        for item, row_count in zip(plan.items, row_counts):
            row_end = row_start + row_count
            residual = delta_flat[row_start:row_end].reshape_as(item["output"])
            residuals.append(residual)
            row_start = row_end
        flattened_request_ids = [
            request_id
            for request_ids in plan.request_ids
            for request_id in request_ids
        ]
        meta.update({
            "request_scope_batch_plan": True,
            "batch_plan_item_count": len(plan.items),
            "batch_plan_cross_request": plan.is_cross_request,
            "request_scope_batch_plan_cache_policy":
            "execute_only_no_activation_cache",
            "batch_plan_activation_cache_read": False,
            "batch_plan_activation_cache_write": False,
            "batch_plan_request_ids": [
                list(request_ids) for request_ids in plan.request_ids
            ],
            "batch_plan_row_counts": row_counts,
            "batch_plan_total_rows": sum(row_counts),
            "batch_plan_unique_request_count": len(set(flattened_request_ids)),
        })
        self.last_meta = meta
        self._trace_provider_meta(meta, "__edge_lora_residual_batch_plan__")
        return EdgeLoRABatchFuture(
            plan=plan,
            futures=(),
            provider_start_s=provider_start_s,
            residuals=tuple(residuals),
            provider_meta=meta,
        )

    def finish_batch_plan(
        self,
        batch_future: EdgeLoRABatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        if batch_future.residuals is None:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch future has no residuals")
        self.last_meta = batch_future.provider_meta
        return batch_future.residuals

    def __call__(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
    ) -> torch.Tensor | None:
        if x.numel() == 0:
            return None

        self._update_adapter_ports_from_metadata(metadata)
        x_flat = x.reshape(-1, x.shape[-1])
        output_flat = output.reshape(-1, output.shape[-1])
        row_adapter_identities = self._adapter_identities_by_row(
            layer, metadata, token_adapter_identities, output_flat.shape[0])
        routed_rows_present = any(
            identity is not None for identity in row_adapter_identities)
        plain_rows_present = any(
            identity is None for identity in row_adapter_identities)
        if not routed_rows_present:
            return None
        unique_adapters = {
            identity
            for identity in row_adapter_identities
            if identity is not None
        }
        if len(unique_adapters) == 1 and not plain_rows_present:
            adapter_identity = next(iter(unique_adapters))
            return self._call_single_adapter(
                layer=layer,
                x=x,
                output=output,
                metadata=metadata,
                adapter_identity=adapter_identity,
            )
        prefix = self._single_adapter_prefix(row_adapter_identities)
        if prefix is not None:
            adapter_identity, prefix_rows = prefix
            prefix_delta = self._call_single_adapter(
                layer=layer,
                x=x_flat[:prefix_rows].reshape(
                    1, prefix_rows, x_flat.shape[-1]),
                output=output_flat[:prefix_rows].reshape(
                    1, prefix_rows, output_flat.shape[-1]),
                metadata=metadata,
                adapter_identity=adapter_identity,
            )
            if self.last_meta is not None:
                self.last_meta["adapter_routed_prefix_fast_path"] = True
                self.last_meta["adapter_route_count"] = 1
                self.last_meta["adapter_route_plain_rows"] = True
                self.last_meta["adapter_route_prefix_rows"] = prefix_rows
                self.last_meta["actual_output_shape"] = list(output_flat.shape)
            if prefix_delta is None:
                return None
            residual_flat = torch.zeros_like(output_flat)
            residual_flat[:prefix_rows].copy_(
                prefix_delta.reshape(prefix_rows, output_flat.shape[-1]))
            return residual_flat.reshape_as(output)

        residual_flat = torch.zeros_like(output_flat)
        any_residual = False
        route_meta: list[dict[str, Any] | None] = []
        route_groups = self._row_groups_by_adapter(
            row_adapter_identities, output_flat.device)
        if len(route_groups) > 1 and self._route_parallelism > 1:
            executor = self._get_route_executor()
            futures = [
                executor.submit(
                    self._call_routed_adapter_group,
                    layer=layer,
                    metadata=metadata,
                    adapter_identity=adapter_identity,
                    row_indices=row_indices,
                    x_flat=x_flat,
                    output_flat=output_flat,
                )
                for adapter_identity, row_indices in route_groups
            ]
            route_results = [future.result() for future in futures]
        else:
            route_results = [
                self._call_routed_adapter_group(
                    layer=layer,
                    metadata=metadata,
                    adapter_identity=adapter_identity,
                    row_indices=row_indices,
                    x_flat=x_flat,
                    output_flat=output_flat,
                )
                for adapter_identity, row_indices in route_groups
            ]
        for _, row_indices, actual_rows, routed_delta, meta in route_results:
            route_meta.append(meta)
            if routed_delta is None:
                continue
            any_residual = True
            routed_delta_flat = routed_delta.reshape(
                -1, output_flat.shape[-1])[:actual_rows]
            residual_flat.index_copy_(0, row_indices, routed_delta_flat)
        self.last_meta = {
            "adapter_routed": True,
            "adapter_route_count": len(unique_adapters),
            "adapter_route_identities": sorted(unique_adapters),
            "adapter_route_plain_rows": plain_rows_present,
            "adapter_route_metas": route_meta,
            "actual_output_shape": list(output_flat.shape),
            "provider_roundtrip_ms": sum(
                float(meta.get("provider_roundtrip_ms", 0.0))
                for meta in route_meta
                if meta is not None),
            "request_payload_bytes": sum(
                int(meta.get("request_payload_bytes", 0))
                for meta in route_meta
                if meta is not None),
            "response_payload_bytes": sum(
                int(meta.get("response_payload_bytes", 0))
                for meta in route_meta
                if meta is not None),
        }
        self._trace_provider_event(layer, self.last_meta)
        if not any_residual:
            return None
        return residual_flat.reshape_as(output)

    def _call_single_adapter(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        adapter_identity: str,
    ) -> torch.Tensor | None:
        wire_dtype = self._wire_dtype(layer, metadata)
        cache_scope = self._cache_scope(layer, metadata, adapter_identity)
        cache_reuse_allowed = self._activation_cache_reuse_allowed(cache_scope)
        scheduler_prewarm_requested = self._metadata_requests_prewarm(
            layer, metadata)
        x_flat = x.reshape(-1, x.shape[-1])
        output_flat = output.reshape(-1, output.shape[-1])
        with self._stale_state_lock:
            stale_delta = self._maybe_reuse_stale_delta(
                layer=layer,
                x_flat=x_flat,
                output_flat=output_flat,
                wire_dtype=wire_dtype,
                adapter_identity=adapter_identity,
                cache_scope=cache_scope,
                metadata=metadata,
            )
        if stale_delta is not None:
            return stale_delta.reshape_as(output)

        pending_async = (
            cache_reuse_allowed and self._pending_async_matches(
                output_flat, adapter_identity, cache_scope, wire_dtype))
        pending_future = self._async_refresh_futures.get(
            (adapter_identity, cache_scope, wire_dtype))
        skip_prewarm_wait = (
            scheduler_prewarm_requested
            and pending_future is not None
            and not pending_future.done()
        )
        if pending_async and not skip_prewarm_wait:
            wait_start = time.perf_counter()
            self._finish_async_refresh(
                wait=True,
                adapter_identity=adapter_identity,
                cache_scope=cache_scope,
                wire_dtype=wire_dtype,
            )
            wait_ms = (time.perf_counter() - wait_start) * 1000.0
            stale_delta = self._reuse_cached_delta_after_async_wait(
                layer=layer,
                output_flat=output_flat,
                adapter_identity=adapter_identity,
                cache_scope=cache_scope,
                wire_dtype=wire_dtype,
                wait_ms=wait_ms,
            )
            if stale_delta is not None:
                return stale_delta.reshape_as(output)
        stale_delta = self._maybe_return_bounded_large_shape_miss(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            scheduler_prewarm_requested=scheduler_prewarm_requested,
        )
        if stale_delta is not None:
            return stale_delta.reshape_as(output)
        stale_delta = self._maybe_return_cold_miss_stale_first(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            scheduler_prewarm_requested=scheduler_prewarm_requested,
        )
        if stale_delta is not None:
            return stale_delta.reshape_as(output)
        x_request, output_request = self._bucketed_request_tensors(
            x_flat,
            output_flat,
            use_bucket=cache_reuse_allowed
            and (scheduler_prewarm_requested
                 or not self._cache_row_bucket_prewarm),
        )
        try:
            delta, meta = self._request_remote_delta(
                x_flat=x_request,
                output_flat=output_request,
                output=output_request,
                wire_dtype=wire_dtype,
                adapter_identity=adapter_identity,
            )
        except (OSError, TimeoutError, ConnectionError, RuntimeError) as exc:
            self.last_meta = self._remote_fallback_meta(
                adapter_identity=adapter_identity,
                wire_dtype=wire_dtype,
                reason="remote_delta_failed",
                exc=exc,
            )
            self.last_meta.update({
                "stale_residual_reused": False,
                "stale_residual_every_n": self._stale_residual_every_n,
                "stale_residual_call_index": self._stale_residual_call_index,
                "stale_residual_refresh_reason": "remote_delta_failed",
                "async_refresh_enabled": self._async_refresh_enabled,
                "async_refresh_background": False,
                "cache_key": list(self._cache_key(
                    output_flat, adapter_identity, cache_scope, wire_dtype)),
                "exact_cache_key": list(self._exact_cache_key(
                    output_flat, adapter_identity, cache_scope, wire_dtype)),
                "actual_output_shape": list(output_flat.shape),
                "request_output_shape": list(output_request.shape),
                "cache_entries": len(self._stale_cached_deltas),
                "cache_row_bucket_size": self._cache_row_bucket_size,
                "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
                "scheduler_prewarm_requested": scheduler_prewarm_requested,
            })
            self.last_meta.update(self._request_scope_meta(cache_scope))
            self._trace_provider_event(layer, self.last_meta)
            return None
        self.last_meta = meta
        self.last_meta.update({
            "stale_residual_reused": False,
            "stale_residual_every_n": self._stale_residual_every_n,
            "stale_residual_call_index": self._stale_residual_call_index,
            "stale_residual_refresh_reason":
            self._stale_residual_refresh_reason,
            "async_refresh_enabled": self._async_refresh_enabled,
            "async_refresh_background": False,
            "adapter_identity": adapter_identity,
            "cache_scope": cache_scope,
            "cache_key": list(self._cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "exact_cache_key": list(self._exact_cache_key(
                output_flat, adapter_identity, cache_scope, wire_dtype)),
            "actual_output_shape": list(output_flat.shape),
            "request_output_shape": list(output_request.shape),
            "cache_entries": len(self._stale_cached_deltas),
            "cache_row_bucket_size": self._cache_row_bucket_size,
            "cache_row_bucket_prewarm": self._cache_row_bucket_prewarm,
            "scheduler_prewarm_requested": scheduler_prewarm_requested,
        })
        self.last_meta.update(self._request_scope_meta(cache_scope))
        if self._stale_residual_every_n > 1 and cache_reuse_allowed:
            with self._stale_state_lock:
                self._store_cached_delta(
                    delta, adapter_identity, cache_scope, wire_dtype)
        bucket_prewarm_started = self._maybe_start_bucket_prewarm(
            layer=layer,
            x_flat=x_flat,
            output_flat=output_flat,
            wire_dtype=wire_dtype,
            adapter_identity=adapter_identity,
            cache_scope=cache_scope,
            force=scheduler_prewarm_requested,
            refresh_reason="scheduler_prewarm_completed",
        )
        self.last_meta["bucket_prewarm_started"] = bucket_prewarm_started
        self.last_meta["scheduler_prewarm_started"] = bucket_prewarm_started
        self.last_meta["cache_entries"] = len(self._stale_cached_deltas)
        self._trace_provider_event(layer, self.last_meta)
        return delta[:output_flat.shape[0]].reshape_as(output)

    def submit_request_scope_residual(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
    ) -> EdgeLoRAResidualFuture | None:
        """Start a same-request residual future for overlap experiments."""
        layer_name = self._layer_name(layer)
        executor = self._get_async_executor()
        x_snapshot = x.detach().clone()
        output_template = torch.empty_like(output)
        provider_start_s = time.perf_counter()
        trace_meta_overlay = self._current_trace_meta_overlay()
        future = executor.submit(
            self._call_with_trace_meta_overlay,
            trace_meta_overlay,
            layer=layer,
            x=x_snapshot,
            output=output_template,
            metadata=metadata,
            token_adapter_identities=token_adapter_identities,
        )
        return EdgeLoRAResidualFuture(
            provider=self,
            future=future,
            layer_name=layer_name,
            provider_start_s=provider_start_s,
            trace_meta_overlay=trace_meta_overlay,
        )

    def _call_with_trace_meta_overlay(
        self,
        trace_meta_overlay: dict[str, Any] | None,
        **kwargs: Any,
    ) -> torch.Tensor | None:
        with self._trace_meta_overlay_context(trace_meta_overlay):
            return self(**kwargs)

    def finish_request_scope_residual(
        self,
        residual_future: EdgeLoRAResidualFuture,
    ) -> torch.Tensor | None:
        """Wait for a same-request residual future and annotate wait time."""
        wait_start_s = time.perf_counter()
        residual = residual_future.future.result()
        provider_ready_s = time.perf_counter()
        provider_wait_ms = (provider_ready_s - wait_start_s) * 1000.0
        provider_total_ms = (
            provider_ready_s - residual_future.provider_start_s) * 1000.0
        if isinstance(self.last_meta, dict):
            self.last_meta.update({
                "request_scope_overlap_future": True,
                "provider_start_ms": 0.0,
                "provider_ready_ms": provider_total_ms,
                "provider_wait_ms": provider_wait_ms,
                "provider_hidden_ms": max(0.0,
                                           provider_total_ms - provider_wait_ms),
                "provider_hidden_fraction": (
                    max(0.0, provider_total_ms - provider_wait_ms)
                    / provider_total_ms if provider_total_ms > 0.0 else 0.0),
            })
            with self._trace_meta_overlay_context(
                    residual_future.trace_meta_overlay):
                self._trace_provider_meta(self.last_meta,
                                          residual_future.layer_name)
        return residual


@dataclass
class LayerRoutedEdgeLoRAResidualProvider:
    """Route remote residual calls to per-layer socket providers."""

    providers: dict[str, EdgeLoRAResidualProvider]
    provider_groups: dict[str, dict[str, Any]] | None = None
    group_by_layer: dict[str, str] | None = None
    last_meta: dict[str, Any] | None = None
    _stage_sockets: dict[tuple[str, str, int], socket.socket] = field(
        default_factory=dict)
    _stage_socket_locks: dict[tuple[str, str, int], threading.Lock] = field(
        default_factory=dict)
    _stage_socket_guard: threading.Lock = field(default_factory=threading.Lock)

    @property
    def config_key(self) -> tuple[Any, ...]:
        return (
            "layer_routed",
            tuple(
                sorted(
                    (layer_name, provider.config_key)
                    for layer_name, provider in self.providers.items()
                )
            ),
            tuple(
                sorted((self.group_by_layer or {}).items())
            ),
        )

    def close(self) -> None:
        for _, sock in list(self._stage_sockets.items()):
            try:
                _send_frame(sock, 0, b"")
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self._stage_sockets.clear()
        self._stage_socket_locks.clear()
        for provider in self.providers.values():
            provider.close()

    def _stage_socket_key(
        self,
        kind: str,
        host: str,
        port: int,
    ) -> tuple[str, str, int]:
        return kind, host, int(port)

    def _stage_socket_lock(
        self,
        key: tuple[str, str, int],
    ) -> threading.Lock:
        with self._stage_socket_guard:
            lock = self._stage_socket_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._stage_socket_locks[key] = lock
            return lock

    def _stage_socket(
        self,
        *,
        kind: str,
        host: str,
        port: int,
        timeout_s: float,
    ) -> socket.socket:
        key = self._stage_socket_key(kind, host, port)
        sock = self._stage_sockets.get(key)
        if sock is None:
            sock = socket.create_connection((host, port), timeout=timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._stage_sockets[key] = sock
        return sock

    def _drop_stage_socket(
        self,
        *,
        kind: str,
        host: str,
        port: int,
    ) -> None:
        key = self._stage_socket_key(kind, host, port)
        sock = self._stage_sockets.pop(key, None)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def __call__(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
    ) -> torch.Tensor | None:
        base_layer = getattr(layer, "base_layer", None)
        layer_name = str(getattr(base_layer, "prefix", ""))
        provider = self.providers.get(layer_name)
        if provider is None:
            self.last_meta = None
            return None
        with self._provider_trace_overlay_context(provider, layer_name):
            residual = provider(
                layer=layer,
                x=x,
                output=output,
                metadata=metadata,
                token_adapter_identities=token_adapter_identities,
            )
        self.last_meta = provider.last_meta
        self._annotate_group_meta(layer_name)
        return residual

    def _provider_for_layer(self, layer: Any) -> EdgeLoRAResidualProvider | None:
        base_layer = getattr(layer, "base_layer", None)
        layer_name = str(getattr(base_layer, "prefix", ""))
        return self.providers.get(layer_name)

    @staticmethod
    def _request_ids(
        metadata: dict[str, dict[str, Any]],
    ) -> tuple[str, ...]:
        return tuple(sorted(str(request_id) for request_id in metadata))

    def submit_request_scope_residual(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        token_adapter_identities: tuple[str | None, ...] | None = None,
    ) -> EdgeLoRAResidualFuture | None:
        provider = self._provider_for_layer(layer)
        if provider is None:
            return None
        layer_name = self._layer_name_from_item({"layer": layer})
        with self._provider_trace_overlay_context(provider, layer_name):
            return provider.submit_request_scope_residual(
                layer=layer,
                x=x,
                output=output,
                metadata=metadata,
                token_adapter_identities=token_adapter_identities,
            )

    def ready_group_key(
        self,
        *,
        layer: Any,
        x: torch.Tensor,
        output: torch.Tensor,
        metadata: dict[str, dict[str, Any]],
        group_id: str | None = None,
    ) -> EdgeLoRAReadyGroupKey | None:
        provider = self._provider_for_layer(layer)
        if provider is None:
            return None
        if not hasattr(provider, "ready_group_key"):
            layer_name = self._layer_name_from_item({"layer": layer})
            request_ids = tuple(sorted(str(req_id) for req_id in metadata))
            stage = self._dependency_stage_by_layer([{
                "layer": layer,
                "metadata": metadata,
            }]).get(layer_name)
            return EdgeLoRAReadyGroupKey(
                group_id=str(group_id) if group_id is not None else None,
                layer_name=layer_name,
                request_ids=request_ids,
                adapter_identity="__edge_lora_unknown_adapter__",
                wire_dtype="unknown",
                request_shape=tuple(int(dim) for dim in output.shape),
                dependency_stage=stage,
            )
        return provider.ready_group_key(
            layer=layer,
            x=x,
            output=output,
            metadata=metadata,
            group_id=group_id,
        )

    def submit_grouped_request_scope_residuals(
        self,
        items: list[dict[str, Any]],
        *,
        group_id: str | None = None,
    ) -> EdgeLoRAGroupedResidualFuture | None:
        """Submit multiple same-request residual futures as one group.

        This is a scheduler-facing contract: all items must belong to the same
        request set so grouped overlap cannot become a cross-request activation
        residual cache.
        """
        if not items:
            return None
        request_id_sets = [self._request_ids(item["metadata"])
                           for item in items]
        request_ids = request_id_sets[0]
        if any(item_request_ids != request_ids
               for item_request_ids in request_id_sets[1:]):
            raise ValueError(
                "grouped edge LoRA residuals must share the same "
                "request ids")
        normalized_group_id = str(group_id) if group_id is not None else None
        ready_keys = [
            self.ready_group_key(
                layer=item["layer"],
                x=item["x"],
                output=item["output"],
                metadata=item["metadata"],
                group_id=normalized_group_id,
            ) for item in items
        ]
        if normalized_group_id is not None:
            group = (self.provider_groups or {}).get(normalized_group_id)
            allow_cross_dependency = isinstance(group, dict) and bool(
                group.get("allow_cross_dependency", False))
            expected_layers = set(group.get("layer_names", ())
                                  if isinstance(group, dict) else ())
            if expected_layers:
                item_layers = {
                    self._layer_name_from_item(item)
                    for item in items
                }
                unexpected_layers = sorted(item_layers - expected_layers)
                if unexpected_layers:
                    raise ValueError(
                        "grouped edge LoRA residual contains layers outside "
                        f"group {normalized_group_id}: {unexpected_layers}")
            if isinstance(group, dict) and not allow_cross_dependency:
                stage_by_layer = self._dependency_stage_by_layer(items)
                item_stages = {
                    stage_by_layer.get(self._layer_name_from_item(item))
                    for item in items
                }
                item_stages.discard(None)
                if len(item_stages) > 1:
                    raise ValueError(
                        "grouped edge LoRA residual crosses dependency "
                        f"stages in group {normalized_group_id}: "
                        f"{sorted(item_stages)}")
            ready_stages = {
                key.dependency_stage for key in ready_keys
                if key is not None and key.dependency_stage is not None
            }
            if len(ready_stages) > 1 and not allow_cross_dependency:
                raise ValueError(
                    "grouped edge LoRA residual crosses ready dependency "
                    f"stages in group {normalized_group_id}: "
                    f"{sorted(ready_stages)}")
        futures: list[EdgeLoRAResidualFuture] = []
        provider_start_s = time.perf_counter()
        for item in items:
            metadata = item["metadata"]
            future = self.submit_request_scope_residual(
                layer=item["layer"],
                x=item["x"],
                output=item["output"],
                metadata=metadata,
                token_adapter_identities=item.get(
                    "token_adapter_identities"),
            )
            if future is not None:
                futures.append(future)
        if not futures:
            return None
        return EdgeLoRAGroupedResidualFuture(
            futures=tuple(futures),
            request_ids=request_ids,
            provider_start_s=provider_start_s,
            group_id=normalized_group_id,
        )

    def submit_batch_plan(
        self,
        plan: EdgeLoRABatchPlan | EdgeLoRAStageBatchPlan,
    ) -> EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture:
        """Submit a ready-group batch plan when it is request-scope safe.

        Same-layer plans can be forwarded to the child provider's exact
        batch-plan implementation. Otherwise, same-request plans keep the older
        grouped fallback and cross-request plans fail closed.
        """
        plan.validate()
        if isinstance(plan, EdgeLoRAStageBatchPlan):
            return self.submit_stage_batch_plan(plan)
        layer_name = plan.batch_key.layer_name
        item_layers = {self._layer_name_from_item(item) for item in plan.items}
        if item_layers != {layer_name}:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA routed batch plan spans multiple layers")
        provider = self.providers.get(layer_name)
        if provider is None:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA routed batch plan has no child provider")
        if hasattr(provider, "submit_batch_plan"):
            with self._provider_trace_overlay_context(provider, layer_name):
                return provider.submit_batch_plan(plan)
        if plan.is_cross_request:
            raise EdgeLoRABatchPlanUnsupportedError(
                "cross-request edge LoRA batch plans require a fused provider")
        grouped_future = self.submit_grouped_request_scope_residuals(
            list(plan.items),
            group_id=plan.batch_key.group_id,
        )
        if grouped_future is None:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA batch plan did not produce residual futures")
        return grouped_future

    def submit_stage_batch_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
    ) -> EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture:
        """Submit one request-scope dependency-stage plan.

        Future fused providers can override this method to consume the entire
        stage plan as one remote operation. The routed fallback preserves exact
        request-scope semantics by submitting child futures under one stage-plan
        marker.
        """
        allow_cross_request = _cross_request_stage_batch_enabled()
        plan.validate(allow_cross_request=allow_cross_request)
        if len(plan.unique_request_ids) != 1 and not allow_cross_request:
            raise EdgeLoRABatchPlanUnsupportedError(
                "cross-request edge LoRA stage batch plans require a "
                "fused provider")
        stage_worker_future = self._try_submit_stage_batch_worker_plan(plan)
        if stage_worker_future is not None:
            return stage_worker_future
        coalesced_future = self._try_submit_coalesced_stage_batch_plan(plan)
        if coalesced_future is not None:
            return coalesced_future
        if len(plan.unique_request_ids) != 1:
            raise EdgeLoRABatchPlanUnsupportedError(
                "cross-request edge LoRA stage batch plans require a "
                "single external stage worker")
        grouped_future = self.submit_grouped_request_scope_residuals(
            list(plan.items),
            group_id=plan.group_id,
        )
        if grouped_future is None:
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA stage batch plan did not produce residual futures")
        grouped_future.item_ids = plan.item_ids
        grouped_future.stage_batch_plan = True
        grouped_future.dependency_stage = plan.dependency_stage
        grouped_future.stage_batch_plan_layer_names = plan.layer_names
        grouped_future.stage_batch_plan_request_ids = plan.unique_request_ids
        grouped_future.stage_batch_plan_execution = "routed_child_futures"
        return grouped_future

    def _try_submit_stage_batch_worker_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
    ) -> EdgeLoRABatchFuture | None:
        if plan.group_id is None:
            return None
        group = (self.provider_groups or {}).get(plan.group_id)
        if not isinstance(group, dict):
            return None
        stage_batch_port = group.get("stage_batch_port")
        if stage_batch_port is None:
            return None
        host = str(group.get("stage_batch_host")
                   or self._default_coalesced_host(plan))
        port = int(stage_batch_port)
        timeout_s = float(group.get("stage_batch_timeout_s", 60.0))
        codec_backend = str(group.get("stage_batch_codec_backend", "python"))
        max_rows = self._stage_batch_max_rows(group)
        max_activation_bytes = self._stage_batch_max_activation_bytes(group)
        parallel_subframes = self._stage_batch_parallel_subframes(group)
        executor = self._stage_batch_executor(plan)
        provider_start_s = time.perf_counter()
        result_future = executor.submit(
            self._run_stage_batch_worker_plan,
            plan,
            host,
            port,
            timeout_s,
            codec_backend,
            max_rows,
            max_activation_bytes,
            parallel_subframes,
        )
        return EdgeLoRABatchFuture(
            plan=plan,
            futures=(),
            provider_start_s=provider_start_s,
            result_future=result_future,
        )

    def _stage_batch_max_rows(self, group: dict[str, Any]) -> int:
        value = group.get("stage_batch_max_rows")
        if value is not None:
            return max(0, int(value))
        return _positive_int_env(STAGE_BATCH_MAX_ROWS_ENV)

    def _stage_batch_max_activation_bytes(self, group: dict[str, Any]) -> int:
        value = group.get("stage_batch_max_activation_bytes")
        if value is not None:
            return max(0, int(value))
        return _positive_int_env(STAGE_BATCH_MAX_ACTIVATION_BYTES_ENV)

    def _stage_batch_parallel_subframes(self, group: dict[str, Any]) -> bool:
        value = group.get("stage_batch_parallel_subframes")
        if value is not None:
            return bool(value)
        return _truthy_env(STAGE_BATCH_PARALLEL_SUBFRAMES_ENV)

    def _stage_batch_executor(
        self,
        plan: EdgeLoRAStageBatchPlan,
    ) -> concurrent.futures.ThreadPoolExecutor:
        for item in plan.items:
            provider = self._provider_for_layer(item["layer"])
            if isinstance(provider, EdgeLoRAResidualProvider):
                return provider._get_async_executor()
        return next(iter(self.providers.values()))._get_async_executor()

    def _run_stage_batch_worker_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
        host: str,
        port: int,
        timeout_s: float,
        codec_backend: str,
        max_rows: int = 0,
        max_activation_bytes: int = 0,
        parallel_subframes: bool = False,
    ) -> tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]:
        if max_rows > 0 or max_activation_bytes > 0:
            return self._run_capped_stage_batch_worker_plan(
                plan,
                host,
                port,
                timeout_s,
                codec_backend,
                max_rows,
                max_activation_bytes,
                parallel_subframes,
            )
        return self._run_stage_batch_worker_frame(
            plan,
            host,
            port,
            timeout_s,
            codec_backend,
        )

    def _run_stage_batch_worker_frame(
        self,
        plan: EdgeLoRAStageBatchPlan,
        host: str,
        port: int,
        timeout_s: float,
        codec_backend: str,
        *,
        single_use_socket: bool = False,
    ) -> tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]:
        payload_build_start_s = time.perf_counter()
        payload = build_stage_batch_payload(
            plan,
            codec_backend=codec_backend,
        )
        enriched_segments: list[dict[str, Any]] = []
        for segment, item in zip(payload.segments, plan.items):
            provider = self._provider_for_layer(item["layer"])
            if not isinstance(provider, EdgeLoRAResidualProvider):
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA stage-batch worker requires socket child "
                    "providers")
            metadata = item["metadata"]
            provider._update_adapter_ports_from_metadata(metadata)
            adapter_identity = provider._adapter_identity(item["layer"],
                                                          metadata)
            enriched_segment = dict(segment)
            enriched_segment["rank"] = int(provider.rank)
            enriched_segment["block_size"] = int(provider.block_size)
            enriched_segment["worker_host"] = provider.host
            enriched_segment["worker_port"] = int(
                provider._adapter_ports.get(adapter_identity, provider.port))
            enriched_segments.append(enriched_segment)
        payload = EdgeLoRAStageBatchPayload(
            plan=payload.plan,
            segments=tuple(enriched_segments),
            total_activation_payload_bytes=payload.total_activation_payload_bytes,
            codec_backend=payload.codec_backend,
        )
        payload_build_ms = (
            time.perf_counter() - payload_build_start_s) * 1000.0
        request_encode_start_s = time.perf_counter()
        request_frame = encode_stage_batch_worker_request(payload)
        request_encode_ms = (
            time.perf_counter() - request_encode_start_s) * 1000.0
        if single_use_socket:
            rpc_start = time.perf_counter()
            connect_start_s = time.perf_counter()
            sock = socket.create_connection((host, port), timeout=timeout_s)
            socket_connect_ms = (
                time.perf_counter() - connect_start_s) * 1000.0
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                send_start_s = time.perf_counter()
                _send_frame(sock, 1, request_frame)
                socket_send_ms = (
                    time.perf_counter() - send_start_s) * 1000.0
                recv_start_s = time.perf_counter()
                response_id, response_frame, socket_recv_header_ms, (
                    socket_recv_payload_ms) = _recv_frame_timed(sock)
                socket_recv_ms = (
                    time.perf_counter() - recv_start_s) * 1000.0
            finally:
                sock.close()
            roundtrip_ms = (time.perf_counter() - rpc_start) * 1000.0
            if response_id != 1:
                raise RuntimeError(
                    "stage-batch edge LoRA response id mismatch: "
                    f"{response_id} != 1")
            response_decode_start_s = time.perf_counter()
            response_meta, response_segments = (
                parse_stage_batch_worker_response(response_frame))
            residuals, decode_meta = decode_stage_batch_worker_response_segments(
                plan,
                response_meta,
                response_segments,
                codec_backend=codec_backend,
            )
            response_parse_decode_ms = (
                time.perf_counter() - response_decode_start_s) * 1000.0
            response_worker_meta = response_meta.get("worker_meta", {})
            if not isinstance(response_worker_meta, dict):
                response_worker_meta = {}
            meta = self._stage_batch_worker_meta(
                plan=plan,
                payload=payload,
                response_meta=response_meta,
                response_worker_meta=response_worker_meta,
                decode_meta=decode_meta,
                host=host,
                port=port,
                payload_build_ms=payload_build_ms,
                request_encode_ms=request_encode_ms,
                roundtrip_ms=roundtrip_ms,
                socket_connect_ms=socket_connect_ms,
                socket_send_ms=socket_send_ms,
                socket_recv_ms=socket_recv_ms,
                socket_recv_header_ms=socket_recv_header_ms,
                socket_recv_payload_ms=socket_recv_payload_ms,
                response_parse_decode_ms=response_parse_decode_ms,
                request_frame=request_frame,
                response_frame=response_frame,
                persistent_socket=False,
            )
            return residuals, meta
        socket_key = self._stage_socket_key("stage_batch_worker", host, port)
        socket_lock = self._stage_socket_lock(socket_key)
        with socket_lock:
            sock = self._stage_socket(
                kind="stage_batch_worker",
                host=host,
                port=port,
                timeout_s=timeout_s,
            )
            rpc_start = time.perf_counter()
            try:
                send_start_s = time.perf_counter()
                _send_frame(sock, 1, request_frame)
                socket_send_ms = (
                    time.perf_counter() - send_start_s) * 1000.0
                recv_start_s = time.perf_counter()
                response_id, response_frame, socket_recv_header_ms, (
                    socket_recv_payload_ms) = _recv_frame_timed(sock)
                socket_recv_ms = (
                    time.perf_counter() - recv_start_s) * 1000.0
            except (OSError, TimeoutError, ConnectionError):
                self._drop_stage_socket(
                    kind="stage_batch_worker",
                    host=host,
                    port=port,
                )
                raise
            roundtrip_ms = (time.perf_counter() - rpc_start) * 1000.0
            if response_id != 1:
                self._drop_stage_socket(
                    kind="stage_batch_worker",
                    host=host,
                    port=port,
                )
                raise RuntimeError(
                    "stage-batch edge LoRA response id mismatch: "
                    f"{response_id} != 1")
        response_decode_start_s = time.perf_counter()
        response_meta, response_segments = parse_stage_batch_worker_response(
            response_frame)
        residuals, decode_meta = decode_stage_batch_worker_response_segments(
            plan,
            response_meta,
            response_segments,
            codec_backend=codec_backend,
        )
        response_parse_decode_ms = (
            time.perf_counter() - response_decode_start_s) * 1000.0
        response_worker_meta = response_meta.get("worker_meta", {})
        if not isinstance(response_worker_meta, dict):
            response_worker_meta = {}
        meta = self._stage_batch_worker_meta(
            plan=plan,
            payload=payload,
            response_meta=response_meta,
            response_worker_meta=response_worker_meta,
            decode_meta=decode_meta,
            host=host,
            port=port,
            payload_build_ms=payload_build_ms,
            request_encode_ms=request_encode_ms,
            roundtrip_ms=roundtrip_ms,
            socket_connect_ms=0.0,
            socket_send_ms=socket_send_ms,
            socket_recv_ms=socket_recv_ms,
            socket_recv_header_ms=socket_recv_header_ms,
            socket_recv_payload_ms=socket_recv_payload_ms,
            response_parse_decode_ms=response_parse_decode_ms,
            request_frame=request_frame,
            response_frame=response_frame,
            persistent_socket=True,
        )
        return residuals, meta

    def _stage_batch_worker_meta(
        self,
        *,
        plan: EdgeLoRAStageBatchPlan,
        payload: EdgeLoRAStageBatchPayload,
        response_meta: dict[str, Any],
        response_worker_meta: dict[str, Any],
        decode_meta: dict[str, Any],
        host: str,
        port: int,
        payload_build_ms: float,
        request_encode_ms: float,
        roundtrip_ms: float,
        socket_connect_ms: float,
        socket_send_ms: float,
        socket_recv_ms: float,
        socket_recv_header_ms: float,
        socket_recv_payload_ms: float,
        response_parse_decode_ms: float,
        request_frame: bytes,
        response_frame: bytes,
        persistent_socket: bool,
    ) -> dict[str, Any]:
        return {
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution":
            "stage_batch_worker",
            "request_scope_stage_batch_plan_fused": True,
            "request_scope_stage_batch_plan_single_external_frame": True,
            "request_scope_stage_batch_plan_proxy_coalesced": False,
            "request_scope_stage_batch_plan_cuda_fused": bool(
                response_worker_meta.get("cuda_fused", False)),
            "request_scope_stage_batch_plan_execution_kind":
            "stage_batch_worker",
            "request_scope_stage_batch_plan_module_count":
            len(set(plan.layer_names)),
            "request_scope_stage_batch_plan_layer_names":
            list(plan.layer_names),
            "request_scope_stage_batch_plan_request_ids":
            list(plan.unique_request_ids),
            "request_scope_stage_batch_plan_cross_request":
            len(plan.unique_request_ids) > 1,
            "request_scope_stage_batch_cross_request_batch_only":
            len(plan.unique_request_ids) > 1,
            "request_scope_stage_batch_activation_cache_read": False,
            "request_scope_stage_batch_activation_cache_write": False,
            "stage_batch_worker_host": host,
            "stage_batch_worker_port": port,
            "stage_batch_worker_persistent_socket": persistent_socket,
            "stage_batch_worker_segment_count": len(payload.segments),
            "stage_batch_worker_request_meta": {
                "request_type": "edge_lora_stage_batch_v1",
                "group_id": plan.group_id,
                "dependency_stage": plan.dependency_stage,
                "segment_count": len(payload.segments),
                "total_activation_payload_bytes":
                payload.total_activation_payload_bytes,
                "cache_policy": "execute_only_no_activation_cache",
            },
            "stage_batch_worker_response_meta": response_meta,
            "stage_batch_worker_payload_build_ms": payload_build_ms,
            "stage_batch_worker_request_encode_ms": request_encode_ms,
            "stage_batch_worker_socket_connect_ms": socket_connect_ms,
            "stage_batch_worker_socket_send_ms": socket_send_ms,
            "stage_batch_worker_socket_recv_ms": socket_recv_ms,
            "stage_batch_worker_socket_recv_header_ms":
            socket_recv_header_ms,
            "stage_batch_worker_socket_recv_payload_ms":
            socket_recv_payload_ms,
            "stage_batch_worker_response_parse_decode_ms":
            response_parse_decode_ms,
            "provider_roundtrip_ms": roundtrip_ms,
            "request_payload_bytes": len(request_frame),
            "response_payload_bytes": len(response_frame),
            **decode_meta,
        }

    def _run_capped_stage_batch_worker_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
        host: str,
        port: int,
        timeout_s: float,
        codec_backend: str,
        max_rows: int,
        max_activation_bytes: int,
        parallel_subframes: bool,
    ) -> tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]:
        chunks = self._stage_batch_plan_chunks(
            plan,
            max_rows=max_rows,
            max_activation_bytes=max_activation_bytes,
        )
        if len(chunks) == 1 and chunks[0]["start"] == 0:
            residuals, meta = self._run_stage_batch_worker_frame(
                chunks[0]["plan"],
                host,
                port,
                timeout_s,
                codec_backend,
            )
            meta.update({
                "stage_batch_worker_capped": False,
                "stage_batch_worker_cap_max_rows": max_rows,
                "stage_batch_worker_cap_max_activation_bytes":
                max_activation_bytes,
                "stage_batch_worker_subframe_count": 1,
                "stage_batch_worker_parallel_subframes": False,
            })
            return residuals, meta

        original_items = list(plan.items)
        outputs = [item["output"] for item in original_items]
        residual_buffers: list[torch.Tensor | None] = [
            torch.empty_like(output.reshape(-1, output.shape[-1]))
            for output in outputs
        ]
        metas: list[dict[str, Any]] = []
        if parallel_subframes:
            max_workers = min(len(chunks), 8)
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_workers) as executor:
                future_items = [
                    executor.submit(
                        self._run_stage_batch_worker_frame,
                        chunk["plan"],
                        host,
                        port,
                        timeout_s,
                        codec_backend,
                        single_use_socket=True,
                    )
                    for chunk in chunks
                ]
                chunk_results = [future.result() for future in future_items]
        else:
            chunk_results = [
                self._run_stage_batch_worker_frame(
                    chunk["plan"],
                    host,
                    port,
                    timeout_s,
                    codec_backend,
                )
                for chunk in chunks
            ]
        for chunk, (chunk_residuals, chunk_meta) in zip(chunks, chunk_results):
            metas.append(chunk_meta)
            residual = chunk_residuals[0] if chunk_residuals else None
            if residual is None:
                residual_buffers[int(chunk["item_index"])] = None
                continue
            flat = residual.reshape(-1, residual.shape[-1])
            buffer = residual_buffers[int(chunk["item_index"])]
            if buffer is not None:
                buffer[int(chunk["start"]):int(chunk["end"])] = flat

        residuals: list[torch.Tensor | None] = []
        for output, buffer in zip(outputs, residual_buffers):
            residuals.append(None if buffer is None else buffer.reshape_as(output))

        base_meta = dict(metas[-1]) if metas else {}
        roundtrips = [
            float(meta.get("provider_roundtrip_ms", 0.0)) for meta in metas
        ]
        request_bytes = [
            int(meta.get("request_payload_bytes", 0)) for meta in metas
        ]
        response_bytes = [
            int(meta.get("response_payload_bytes", 0)) for meta in metas
        ]
        row_counts = [int(chunk["end"]) - int(chunk["start"])
                      for chunk in chunks]
        base_meta.update({
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution": "stage_batch_worker",
            "request_scope_stage_batch_plan_execution_kind":
            "stage_batch_worker_capped",
            "stage_batch_worker_capped": True,
            "stage_batch_worker_parallel_subframes": parallel_subframes,
            "stage_batch_worker_cap_max_rows": max_rows,
            "stage_batch_worker_cap_max_activation_bytes":
            max_activation_bytes,
            "stage_batch_worker_subframe_count": len(chunks),
            "stage_batch_worker_subframe_row_counts": row_counts,
            "stage_batch_worker_subframe_roundtrip_ms": roundtrips,
            "stage_batch_worker_subframe_request_payload_bytes":
            request_bytes,
            "stage_batch_worker_subframe_response_payload_bytes":
            response_bytes,
            "stage_batch_worker_subframe_max_roundtrip_ms":
            max(roundtrips) if roundtrips else 0.0,
            "stage_batch_worker_subframe_max_request_payload_bytes":
            max(request_bytes) if request_bytes else 0,
            "stage_batch_worker_subframe_max_response_payload_bytes":
            max(response_bytes) if response_bytes else 0,
            "provider_roundtrip_ms": sum(roundtrips),
            "request_payload_bytes": sum(request_bytes),
            "response_payload_bytes": sum(response_bytes),
            "stage_batch_worker_segment_count": len(chunks),
            "request_scope_stage_batch_plan_layer_names":
            list(plan.layer_names),
            "request_scope_stage_batch_plan_request_ids":
            list(plan.unique_request_ids),
            "request_scope_stage_batch_plan_module_count":
            len(set(plan.layer_names)),
            "request_scope_stage_batch_plan_cross_request":
            len(plan.unique_request_ids) > 1,
            "request_scope_stage_batch_cross_request_batch_only":
            len(plan.unique_request_ids) > 1,
        })
        return tuple(residuals), base_meta

    def _stage_batch_plan_chunks(
        self,
        plan: EdgeLoRAStageBatchPlan,
        *,
        max_rows: int,
        max_activation_bytes: int,
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        item_index = 0
        for child_plan in plan.plans:
            for local_index, item in enumerate(child_plan.items):
                rows = int(item["output"].reshape(
                    -1, item["output"].shape[-1]).shape[0])
                chunk_rows = self._stage_batch_chunk_rows(
                    item,
                    child_plan.batch_key.wire_dtype,
                    max_rows=max_rows,
                    max_activation_bytes=max_activation_bytes,
                )
                start = 0
                while start < rows:
                    end = min(rows, start + chunk_rows)
                    chunks.append({
                        "plan": self._slice_stage_batch_item(
                            plan,
                            child_plan,
                            local_index,
                            start,
                            end,
                        ),
                        "item_index": item_index,
                        "start": start,
                        "end": end,
                    })
                    start = end
                item_index += 1
        return chunks

    def _stage_batch_chunk_rows(
        self,
        item: dict[str, Any],
        wire_dtype: str,
        *,
        max_rows: int,
        max_activation_bytes: int,
    ) -> int:
        rows = int(item["output"].reshape(
            -1, item["output"].shape[-1]).shape[0])
        limit = rows if max_rows <= 0 else min(rows, max_rows)
        if max_activation_bytes > 0:
            x_width = int(item["x"].shape[-1])
            bytes_per_row = self._activation_bytes_per_row(x_width, wire_dtype)
            if bytes_per_row > 0:
                byte_rows = max(1, max_activation_bytes // bytes_per_row)
                limit = min(limit, byte_rows)
        return max(1, limit)

    def _activation_bytes_per_row(self, width: int, wire_dtype: str) -> int:
        if wire_dtype == "fp16":
            return width * 2
        if wire_dtype == "int8":
            return width
        if wire_dtype == "int4":
            return (width + 1) // 2
        return width * 2

    def _slice_stage_batch_item(
        self,
        plan: EdgeLoRAStageBatchPlan,
        child_plan: EdgeLoRABatchPlan,
        item_index: int,
        start: int,
        end: int,
    ) -> EdgeLoRAStageBatchPlan:
        item = child_plan.items[item_index]
        x_flat = item["x"].reshape(-1, item["x"].shape[-1])
        output_flat = item["output"].reshape(-1, item["output"].shape[-1])
        sliced_item = dict(item)
        sliced_item["x"] = x_flat[start:end].contiguous()
        sliced_item["output"] = output_flat[start:end].contiguous()
        token_adapter_identities = item.get("token_adapter_identities")
        if token_adapter_identities is not None:
            sliced_item["token_adapter_identities"] = tuple(
                token_adapter_identities[start:end])
        ready_key = child_plan.ready_keys[item_index]
        sliced_ready_key = EdgeLoRAReadyGroupKey(
            group_id=ready_key.group_id,
            layer_name=ready_key.layer_name,
            request_ids=ready_key.request_ids,
            adapter_identity=ready_key.adapter_identity,
            wire_dtype=ready_key.wire_dtype,
            request_shape=tuple(int(dim) for dim in sliced_item["output"].shape),
            dependency_stage=ready_key.dependency_stage,
            response_wire_dtype=ready_key.response_wire_dtype,
            response_slice_dtypes=ready_key.response_slice_dtypes,
        )
        item_id = (
            child_plan.item_ids[item_index]
            if child_plan.item_ids and item_index < len(child_plan.item_ids)
            else item_index)
        sliced_child_plan = EdgeLoRABatchPlan(
            batch_key=EdgeLoRABatchGroupKey(
                group_id=child_plan.batch_key.group_id,
                layer_name=child_plan.batch_key.layer_name,
                adapter_identity=child_plan.batch_key.adapter_identity,
                wire_dtype=child_plan.batch_key.wire_dtype,
                request_shape=tuple(
                    int(dim) for dim in sliced_item["output"].shape),
                dependency_stage=child_plan.batch_key.dependency_stage,
                response_wire_dtype=(
                    child_plan.batch_key.response_wire_dtype),
                response_slice_dtypes=(
                    child_plan.batch_key.response_slice_dtypes),
            ),
            items=(sliced_item, ),
            ready_keys=(sliced_ready_key, ),
            item_ids=(item_id, ),
        )
        return EdgeLoRAStageBatchPlan(
            group_id=plan.group_id,
            dependency_stage=plan.dependency_stage,
            plans=(sliced_child_plan, ),
        )

    def _try_submit_coalesced_stage_batch_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
    ) -> EdgeLoRABatchFuture | None:
        if plan.group_id is None:
            return None
        group = (self.provider_groups or {}).get(plan.group_id)
        if not isinstance(group, dict):
            return None
        coalesced_host = group.get("coalesced_host")
        coalesced_port = group.get("coalesced_port")
        if coalesced_port is None:
            return None
        host = str(coalesced_host or self._default_coalesced_host(plan))
        port = int(coalesced_port)
        timeout_s = float(group.get("coalesced_timeout_s", 60.0))
        provider_start_s = time.perf_counter()
        segments: list[dict[str, Any]] = []
        segment_outputs: list[torch.Tensor] = []
        segment_wire_dtypes: list[str] = []
        segment_requests: list[dict[str, Any]] = []
        for item in plan.items:
            provider = self._provider_for_layer(item["layer"])
            if provider is None:
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA coalesced stage plan has no child provider")
            if not isinstance(provider, EdgeLoRAResidualProvider):
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA coalesced stage plan requires socket child "
                    "providers")
            metadata = item["metadata"]
            provider._update_adapter_ports_from_metadata(metadata)
            wire_dtype = provider._wire_dtype(item["layer"], metadata)
            adapter_identity = provider._adapter_identity(item["layer"], metadata)
            output_flat = item["output"].reshape(-1,
                                                 item["output"].shape[-1])
            x_flat = item["x"].reshape(-1, item["x"].shape[-1])
            request = provider._build_remote_delta_request(
                x_flat=x_flat,
                output_flat=output_flat,
                wire_dtype=wire_dtype,
            )
            worker_port = provider._adapter_ports.get(adapter_identity,
                                                      provider.port)
            segments.append({
                "port": worker_port,
                "payload": request["payload"],
            })
            segment_outputs.append(output_flat)
            segment_wire_dtypes.append(wire_dtype)
            segment_requests.append({
                "provider": provider,
                "request": request,
                "item": item,
                "worker_port": worker_port,
            })

        payload = _encode_coalesced_worker_request(segments)
        executor = self._stage_batch_executor(plan)
        result_future = executor.submit(
            self._run_coalesced_stage_batch_plan,
            plan,
            payload,
            segment_outputs,
            segment_wire_dtypes,
            segment_requests,
            host,
            port,
            timeout_s,
        )
        return EdgeLoRABatchFuture(
            plan=plan,
            futures=(),
            provider_start_s=provider_start_s,
            result_future=result_future,
        )

    def _run_coalesced_stage_batch_plan(
        self,
        plan: EdgeLoRAStageBatchPlan,
        payload: bytes,
        segment_outputs: list[torch.Tensor],
        segment_wire_dtypes: list[str],
        segment_requests: list[dict[str, Any]],
        host: str,
        port: int,
        timeout_s: float,
    ) -> tuple[tuple[torch.Tensor | None, ...], dict[str, Any]]:
        socket_key = self._stage_socket_key("coalesced_proxy", host, port)
        socket_lock = self._stage_socket_lock(socket_key)
        with socket_lock:
            sock = self._stage_socket(
                kind="coalesced_proxy",
                host=host,
                port=port,
                timeout_s=timeout_s,
            )
            rpc_start = time.perf_counter()
            try:
                _send_frame(sock, 1, payload)
                response_id, response = _recv_frame(sock)
            except (OSError, TimeoutError, ConnectionError):
                self._drop_stage_socket(
                    kind="coalesced_proxy",
                    host=host,
                    port=port,
                )
                raise
            roundtrip_ms = (time.perf_counter() - rpc_start) * 1000.0
            if response_id != 1:
                self._drop_stage_socket(
                    kind="coalesced_proxy",
                    host=host,
                    port=port,
                )
                raise RuntimeError(
                    "coalesced edge LoRA response id mismatch: "
                    f"{response_id} != 1")

        proxy_meta, response_segments = _parse_coalesced_worker_response(response)
        if len(response_segments) != len(segment_requests):
            raise EdgeLoRABatchPlanUnsupportedError(
                "edge LoRA coalesced response segment count mismatch")
        residuals: list[torch.Tensor | None] = []
        worker_metas: list[dict[str, Any]] = []
        for index, response_segment in enumerate(response_segments):
            request_info = segment_requests[index]
            if int(response_segment["port"]) != int(request_info["worker_port"]):
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA coalesced response port mismatch")
            provider = request_info["provider"]
            request = request_info["request"]
            item = request_info["item"]
            output_flat = segment_outputs[index]
            wire_dtype = segment_wire_dtypes[index]
            meta_bytes = json.dumps(
                response_segment["worker_meta"]).encode("utf-8")
            worker_response = (
                HEADER.pack(len(meta_bytes),
                            len(response_segment["delta_payload"]))
                + meta_bytes
                + response_segment["delta_payload"]
            )
            delta, worker_meta = provider._decode_remote_delta_response(
                response=worker_response,
                output_flat=output_flat,
                output=output_flat,
                wire_dtype=wire_dtype,
                dtype_id=int(request["dtype_id"]),
                activation_payload_bytes=int(
                    request["activation_payload_bytes"]),
                activation_codec_backend=str(
                    request["activation_codec_backend"]),
                roundtrip_ms=roundtrip_ms,
                request_payload_bytes=len(request["payload"]),
                provider_request_port=int(request_info["worker_port"]),
            )
            worker_meta.update({
                "coalesced_stage_segment_index": index,
                "coalesced_stage_proxy_port": port,
            })
            provider.last_meta = worker_meta
            worker_metas.append(worker_meta)
            residuals.append(delta.reshape_as(item["output"]))

        meta = {
            "request_scope_stage_batch_plan": True,
            "request_scope_stage_batch_plan_execution":
            "coalesced_proxy_provider",
            "request_scope_stage_batch_plan_fused": True,
            "request_scope_stage_batch_plan_single_external_frame": True,
            "request_scope_stage_batch_plan_proxy_coalesced": True,
            "request_scope_stage_batch_plan_cuda_fused": False,
            "request_scope_stage_batch_plan_execution_kind":
            "single_frame_proxy",
            "request_scope_stage_batch_plan_module_count":
            len(set(plan.layer_names)),
            "request_scope_stage_batch_plan_layer_names":
            list(plan.layer_names),
            "request_scope_stage_batch_plan_request_ids":
            list(plan.unique_request_ids),
            "request_scope_stage_batch_plan_cross_request":
            len(plan.unique_request_ids) > 1,
            "request_scope_stage_batch_cross_request_batch_only":
            len(plan.unique_request_ids) > 1,
            "request_scope_stage_batch_activation_cache_read": False,
            "request_scope_stage_batch_activation_cache_write": False,
            "coalesced_stage_proxy_host": host,
            "coalesced_stage_proxy_port": port,
            "coalesced_stage_persistent_socket": True,
            "coalesced_stage_segment_count": len(segment_requests),
            "coalesced_stage_proxy_meta": proxy_meta,
            "coalesced_stage_worker_metas": worker_metas,
            "provider_roundtrip_ms": roundtrip_ms,
            "request_payload_bytes": len(payload),
            "response_payload_bytes": len(response),
        }
        return tuple(residuals), meta

    def _default_coalesced_host(self, plan: EdgeLoRAStageBatchPlan) -> str:
        for item in plan.items:
            provider = self._provider_for_layer(item["layer"])
            if isinstance(provider, EdgeLoRAResidualProvider):
                return provider.host
        return "127.0.0.1"

    def finish_batch_plan(
        self,
        batch_future: EdgeLoRAGroupedResidualFuture | EdgeLoRABatchFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        if isinstance(batch_future, EdgeLoRABatchFuture):
            if isinstance(batch_future.plan, EdgeLoRAStageBatchPlan):
                if batch_future.result_future is not None:
                    wait_start_s = time.perf_counter()
                    try:
                        residuals, meta = batch_future.result_future.result()
                    except (OSError, TimeoutError, ConnectionError,
                            RuntimeError) as exc:
                        ready_s = time.perf_counter()
                        provider_total_ms = (
                            ready_s - batch_future.provider_start_s) * 1000.0
                        provider_wait_ms = (ready_s - wait_start_s) * 1000.0
                        provider_hidden_ms = max(
                            0.0, provider_total_ms - provider_wait_ms)
                        plan = batch_future.plan
                        meta = {
                            "provider_fallback": True,
                            "provider_fallback_reason":
                            "stage_batch_remote_failed",
                            "provider_error_type": type(exc).__name__,
                            "provider_error": str(exc),
                            "request_scope_stage_batch_plan": True,
                            "request_scope_stage_batch_plan_execution":
                            "stage_batch_failed",
                            "request_scope_stage_batch_plan_fused": False,
                            "request_scope_stage_batch_plan_single_external_frame":
                            False,
                            "request_scope_stage_batch_plan_proxy_coalesced":
                            False,
                            "request_scope_stage_batch_plan_cuda_fused": False,
                            "request_scope_stage_batch_plan_execution_kind":
                            "fallback_skip_residual",
                            "request_scope_stage_batch_plan_module_count":
                            len(set(plan.layer_names)),
                            "request_scope_stage_batch_plan_layer_names":
                            list(plan.layer_names),
                            "request_scope_stage_batch_plan_request_ids":
                            list(plan.unique_request_ids),
                            "request_scope_stage_batch_overlap_future": True,
                            "request_scope_stage_batch_fallback_skip_residual":
                            True,
                            "request_scope_stage_batch_fallback_result_count":
                            len(plan.items),
                            "provider_ready_ms": provider_total_ms,
                            "provider_wait_ms": provider_wait_ms,
                            "provider_hidden_ms": provider_hidden_ms,
                            "provider_hidden_fraction": (
                                provider_hidden_ms / provider_total_ms
                                if provider_total_ms > 0.0 else 0.0),
                            "provider_roundtrip_ms": 0.0,
                            "request_payload_bytes": 0,
                            "response_payload_bytes": 0,
                        }
                        residuals = tuple(None for _ in plan.items)
                        batch_future.residuals = residuals
                        batch_future.provider_meta = meta
                        self.last_meta = meta
                        self._annotate_group_meta_for_group_id(plan.group_id)
                        self._trace_grouped_provider_meta(meta)
                        return residuals
                    ready_s = time.perf_counter()
                    provider_total_ms = (
                        ready_s - batch_future.provider_start_s) * 1000.0
                    provider_wait_ms = (ready_s - wait_start_s) * 1000.0
                    provider_hidden_ms = max(
                        0.0, provider_total_ms - provider_wait_ms)
                    meta.update({
                        "request_scope_stage_batch_overlap_future": True,
                        "provider_ready_ms": provider_total_ms,
                        "provider_wait_ms": provider_wait_ms,
                        "provider_hidden_ms": provider_hidden_ms,
                        "provider_hidden_fraction": (
                            provider_hidden_ms / provider_total_ms
                            if provider_total_ms > 0.0 else 0.0),
                    })
                    batch_future.residuals = residuals
                    batch_future.provider_meta = meta
                    self.last_meta = meta
                    self._annotate_group_meta_for_group_id(
                        batch_future.plan.group_id)
                    self._trace_grouped_provider_meta(meta)
                    return residuals
                if batch_future.residuals is None:
                    raise EdgeLoRABatchPlanUnsupportedError(
                        "edge LoRA stage batch future has no residuals")
                self.last_meta = batch_future.provider_meta
                self._annotate_group_meta_for_group_id(
                    batch_future.plan.group_id)
                return batch_future.residuals
            layer_name = batch_future.plan.batch_key.layer_name
            provider = self.providers.get(layer_name)
            if provider is None or not hasattr(provider, "finish_batch_plan"):
                raise EdgeLoRABatchPlanUnsupportedError(
                    "edge LoRA routed batch future has no child finisher")
            residuals = provider.finish_batch_plan(batch_future)
            self.last_meta = provider.last_meta
            self._annotate_group_meta(layer_name)
            return residuals
        return self.finish_grouped_request_scope_residuals(batch_future)

    def finish_request_scope_residual(
        self,
        residual_future: EdgeLoRAResidualFuture,
    ) -> torch.Tensor | None:
        residual = residual_future.provider.finish_request_scope_residual(
            residual_future)
        self.last_meta = residual_future.provider.last_meta
        self._annotate_group_meta(residual_future.layer_name)
        return residual

    def _provider_trace_overlay_context(
        self,
        provider: Any,
        layer_name: str,
    ):
        overlay = self._group_trace_meta(layer_name)
        if overlay is None or not hasattr(provider,
                                          "_trace_meta_overlay_context"):
            return contextlib.nullcontext()
        return provider._trace_meta_overlay_context(overlay)

    def _group_trace_meta(self, layer_name: str) -> dict[str, Any] | None:
        group_id = (self.group_by_layer or {}).get(layer_name)
        if group_id is None:
            return None
        return self._group_trace_meta_for_group_id(group_id)

    def _group_trace_meta_for_group_id(
        self,
        group_id: str | None,
    ) -> dict[str, Any] | None:
        if group_id is None:
            return None
        meta: dict[str, Any] = {"edge_lora_provider_group_id": group_id}
        group = (self.provider_groups or {}).get(group_id)
        if isinstance(group, dict):
            meta["edge_lora_provider_group_layers"] = list(
                group.get("layer_names", ()))
            meta["edge_lora_provider_group_modules"] = list(
                group.get("module_names", ()))
            meta["edge_lora_provider_group_dependency_stages"] = list(
                group.get("dependency_stages", ()))
            meta["edge_lora_provider_group_dependency_stage_count"] = int(
                group.get("dependency_stage_count",
                          len(group.get("dependency_stages", ()))) or 0)
            meta["edge_lora_provider_group_stage_batch_safe"] = bool(
                group.get("stage_batch_safe", False))
            meta["edge_lora_provider_group_request_scope_only"] = bool(
                group.get("request_scope_only", True))
        return meta

    def _annotate_group_meta_for_group_id(
        self,
        group_id: str | None,
    ) -> None:
        if not isinstance(self.last_meta, dict):
            return
        group_meta = self._group_trace_meta_for_group_id(group_id)
        if group_meta is not None:
            self.last_meta.update(group_meta)

    def _annotate_group_meta(self, layer_name: str) -> None:
        if not isinstance(self.last_meta, dict):
            return
        group_meta = self._group_trace_meta(layer_name)
        if group_meta is not None:
            self.last_meta.update(group_meta)

    @staticmethod
    def _layer_name_from_item(item: dict[str, Any]) -> str:
        base_layer = getattr(item["layer"], "base_layer", None)
        return str(getattr(base_layer, "prefix", ""))

    @staticmethod
    def _dependency_stage_by_layer(
        items: list[dict[str, Any]],
    ) -> dict[str, str]:
        stage_by_layer: dict[str, str] = {}
        for item in items:
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            for decision in metadata.values():
                if not isinstance(decision, dict):
                    continue
                raw_stages = decision.get(
                    "edge_lora_dependency_stage_by_layer")
                if not isinstance(raw_stages, dict):
                    continue
                for layer_name, stage in raw_stages.items():
                    stage_by_layer[str(layer_name)] = str(stage)
        return stage_by_layer

    def finish_grouped_request_scope_residuals(
        self,
        grouped_future: EdgeLoRAGroupedResidualFuture,
    ) -> tuple[torch.Tensor | None, ...]:
        wait_start_s = time.perf_counter()
        residuals = tuple(
            self.finish_request_scope_residual(future)
            for future in grouped_future.futures)
        ready_s = time.perf_counter()
        provider_total_ms = (
            ready_s - grouped_future.provider_start_s) * 1000.0
        provider_wait_ms = (ready_s - wait_start_s) * 1000.0
        provider_hidden_ms = max(0.0, provider_total_ms - provider_wait_ms)
        child_provider_ready_ms: list[float] = []
        child_provider_wait_ms: list[float] = []
        for future in grouped_future.futures:
            meta = getattr(future.provider, "last_meta", None)
            if not isinstance(meta, dict):
                continue
            child_provider_ready_ms.append(
                float(meta.get("provider_ready_ms",
                               meta.get("provider_roundtrip_ms", 0.0))))
            child_provider_wait_ms.append(
                float(meta.get("provider_wait_ms", 0.0)))
        child_provider_sum_ready_ms = sum(child_provider_ready_ms)
        child_provider_max_ready_ms = (
            max(child_provider_ready_ms) if child_provider_ready_ms else 0.0)
        self.last_meta = {
            "request_scope_grouped_future": True,
            "request_scope_stage_batch_plan": grouped_future.stage_batch_plan,
            "request_scope_stage_batch_plan_module_count": (
                len(set(grouped_future.stage_batch_plan_layer_names))
                if grouped_future.stage_batch_plan else 0),
            "request_scope_stage_batch_plan_layer_names": list(
                grouped_future.stage_batch_plan_layer_names),
            "request_scope_stage_batch_plan_request_ids": list(
                grouped_future.stage_batch_plan_request_ids),
            "request_scope_stage_batch_plan_execution": (
                grouped_future.stage_batch_plan_execution),
            "request_scope_stage_batch_plan_fused": (
                grouped_future.stage_batch_plan_execution == "fused_provider"),
            "request_scope_stage_batch_plan_single_external_frame": False,
            "request_scope_stage_batch_plan_proxy_coalesced": False,
            "request_scope_stage_batch_plan_cuda_fused": False,
            "request_scope_stage_batch_plan_execution_kind":
            "child_futures",
            "request_ids": list(grouped_future.request_ids),
            "grouped_future_count": len(grouped_future.futures),
            "edge_lora_provider_group_id": grouped_future.group_id,
            "dependency_stage": grouped_future.dependency_stage,
            "provider_ready_ms": provider_total_ms,
            "provider_wait_ms": provider_wait_ms,
            "provider_hidden_ms": provider_hidden_ms,
            "provider_hidden_fraction": (
                provider_hidden_ms / provider_total_ms
                if provider_total_ms > 0.0 else 0.0),
            "grouped_child_provider_ready_ms": child_provider_ready_ms,
            "grouped_child_provider_wait_ms": child_provider_wait_ms,
            "grouped_child_provider_sum_ready_ms":
            child_provider_sum_ready_ms,
            "grouped_child_provider_max_ready_ms":
            child_provider_max_ready_ms,
            "grouped_child_provider_parallelism_ratio": (
                child_provider_sum_ready_ms / provider_total_ms
                if provider_total_ms > 0.0 else 0.0),
            "grouped_layer_names": [
                future.layer_name for future in grouped_future.futures
            ],
            "grouped_provider_metas": [
                getattr(future.provider, "last_meta", None)
                for future in grouped_future.futures
            ],
        }
        group_ids = {
            (self.group_by_layer or {}).get(future.layer_name)
            for future in grouped_future.futures
        }
        group_ids.discard(None)
        if len(group_ids) == 1:
            group_id = next(iter(group_ids))
            self.last_meta["edge_lora_provider_group_id"] = group_id
            group = (self.provider_groups or {}).get(group_id)
            if isinstance(group, dict):
                self.last_meta["edge_lora_provider_group_layers"] = list(
                    group.get("layer_names", ()))
                self.last_meta["edge_lora_provider_group_modules"] = list(
                    group.get("module_names", ()))
                self.last_meta[
                    "edge_lora_provider_group_dependency_stages"] = list(
                        group.get("dependency_stages", ()))
                self.last_meta[
                    "edge_lora_provider_group_dependency_stage_count"] = int(
                        group.get("dependency_stage_count",
                                  len(group.get("dependency_stages", ()))) or 0)
                self.last_meta[
                    "edge_lora_provider_group_stage_batch_safe"] = bool(
                        group.get("stage_batch_safe", False))
                self.last_meta[
                    "edge_lora_provider_group_request_scope_only"] = bool(
                        group.get("request_scope_only", True))
        elif grouped_future.group_id is not None:
            group = (self.provider_groups or {}).get(grouped_future.group_id)
            if isinstance(group, dict):
                self.last_meta["edge_lora_provider_group_layers"] = list(
                    group.get("layer_names", ()))
                self.last_meta["edge_lora_provider_group_modules"] = list(
                    group.get("module_names", ()))
                self.last_meta[
                    "edge_lora_provider_group_dependency_stages"] = list(
                        group.get("dependency_stages", ()))
                self.last_meta[
                    "edge_lora_provider_group_dependency_stage_count"] = int(
                        group.get("dependency_stage_count",
                                  len(group.get("dependency_stages", ()))) or 0)
                self.last_meta[
                    "edge_lora_provider_group_stage_batch_safe"] = bool(
                        group.get("stage_batch_safe", False))
                self.last_meta[
                    "edge_lora_provider_group_request_scope_only"] = bool(
                        group.get("request_scope_only", True))
        self._trace_grouped_provider_meta(self.last_meta)
        return residuals

    def _trace_grouped_provider_meta(self, meta: dict[str, Any]) -> None:
        trace_path = os.environ.get("VLLM_EDGE_LORA_PROVIDER_TRACE_JSONL")
        if not trace_path:
            return
        trace_meta = {
            **meta,
            "layer_name": "__edge_lora_grouped_request_scope__",
            "provider_port": None,
        }
        with open(trace_path, "a", encoding="utf-8") as trace_file:
            trace_file.write(json.dumps(trace_meta) + "\n")


def _normalize_provider_config(
    decision: dict[str, Any],
) -> dict[str, Any] | None:
    config = decision.get("edge_lora_provider") or decision.get(
        "remote_provider")
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("edge_lora_provider must be a dict")
        provider_type = config.get("type", "socket")
        if provider_type not in {"socket", "tcp", "jetson_cuda"}:
            return None
        source = {**decision, **config}
    elif all(
            key in decision
            for key in ("edge_worker_host", "edge_worker_port", "rank")):
        source = decision
    else:
        return None

    host = source.get("host", source.get("edge_worker_host"))
    port = source.get("port", source.get("edge_worker_port"))
    rank = source.get("rank")
    if host is None or port is None or rank is None:
        raise ValueError(
            "edge LoRA provider metadata requires host, port, and rank")

    return {
        "host": str(host),
        "port": int(port),
        "rank": int(rank),
        "block_size": int(source.get("block_size", 1)),
        "dtype": str(source.get("dtype", "fp16")),
        "codec_backend": str(source.get("codec_backend", "python")),
        "timeout_s": float(source.get("timeout_s", 60.0)),
    }


def _normalize_routed_provider_configs(
    metadata: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    routed: dict[str, dict[str, Any]] = {}
    for decision in metadata.values():
        raw_configs = decision.get("edge_lora_providers")
        if raw_configs is None:
            continue
        if not isinstance(raw_configs, dict):
            raise ValueError("edge_lora_providers must be a dict")
        for layer_name, raw_config in raw_configs.items():
            if not isinstance(raw_config, dict):
                raise ValueError(
                    "edge_lora_providers entries must be provider config dicts")
            config = _normalize_provider_config({
                **decision,
                "edge_lora_provider": raw_config,
            })
            if config is None:
                continue
            key = str(layer_name)
            if key in routed and routed[key] != config:
                raise ValueError(
                    f"conflicting provider config for edge LoRA layer {key}")
            routed[key] = config
    return routed


def _normalize_provider_groups(
    metadata: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    groups: dict[str, dict[str, Any]] = {}
    group_by_layer: dict[str, str] = {}
    for decision in metadata.values():
        raw_groups = decision.get("edge_lora_provider_groups")
        if raw_groups is not None:
            if not isinstance(raw_groups, dict):
                raise ValueError("edge_lora_provider_groups must be a dict")
            for group_id, raw_group in raw_groups.items():
                if not isinstance(raw_group, dict):
                    raise ValueError(
                        "edge_lora_provider_groups entries must be dicts")
                group_key = str(group_id)
                group = dict(raw_group)
                group.setdefault("request_scope_only", True)
                if group_key in groups and groups[group_key] != group:
                    raise ValueError(
                        f"conflicting edge LoRA provider group {group_key}")
                groups[group_key] = group
        raw_group_by_layer = decision.get("edge_lora_provider_group_by_layer")
        if raw_group_by_layer is not None:
            if not isinstance(raw_group_by_layer, dict):
                raise ValueError(
                    "edge_lora_provider_group_by_layer must be a dict")
            for layer_name, group_id in raw_group_by_layer.items():
                layer_key = str(layer_name)
                group_key = str(group_id)
                if (layer_key in group_by_layer
                        and group_by_layer[layer_key] != group_key):
                    raise ValueError(
                        "conflicting edge LoRA provider group for layer "
                        f"{layer_key}")
                group_by_layer[layer_key] = group_key
    return groups, group_by_layer


def resolve_edge_lora_residual_provider(
    metadata: dict[str, dict[str, Any]] | None,
    existing_provider: EdgeLoRAResidualProvider
    | LayerRoutedEdgeLoRAResidualProvider
    | None = None,
) -> EdgeLoRAResidualProvider | LayerRoutedEdgeLoRAResidualProvider | None:
    """Create or reuse a socket residual provider declared by metadata.

    The metadata comes from scheduler decisions and is keyed by request id.
    This helper intentionally activates only when a request explicitly carries
    provider configuration. Batches with multiple distinct provider endpoints
    must be grouped before reaching this single-provider hook.
    """
    if not metadata:
        return existing_provider

    routed_configs = _normalize_routed_provider_configs(metadata)
    provider_groups, group_by_layer = _normalize_provider_groups(metadata)
    if routed_configs:
        providers: dict[str, EdgeLoRAResidualProvider] = {}
        existing_by_layer = (
            existing_provider.providers
            if isinstance(existing_provider, LayerRoutedEdgeLoRAResidualProvider)
            else {}
        )
        for layer_name, config in routed_configs.items():
            current = existing_by_layer.get(layer_name)
            provider = EdgeLoRAResidualProvider(**config)
            if current is not None and current.config_key == provider.config_key:
                provider = current
            elif current is not None:
                current.close()
            providers[layer_name] = provider
        for layer_name, current in existing_by_layer.items():
            if layer_name not in providers:
                current.close()
        if existing_provider is not None and not isinstance(
                existing_provider, LayerRoutedEdgeLoRAResidualProvider):
            existing_provider.close()
        return LayerRoutedEdgeLoRAResidualProvider(
            providers,
            provider_groups=provider_groups or None,
            group_by_layer=group_by_layer or None,
        )

    configs = [
        config for config in (
            _normalize_provider_config(decision)
            for decision in metadata.values()
        ) if config is not None
    ]
    if not configs:
        return existing_provider

    first = configs[0]
    if any(config != first for config in configs[1:]):
        raise ValueError(
            "edge LoRA metadata contains multiple provider configurations; "
            "group requests by endpoint/rank/block before invoking the hook")

    key = (
        first["host"],
        first["port"],
        first["rank"],
        first["block_size"],
        first["dtype"],
        first["codec_backend"],
        first["timeout_s"],
        _positive_int_from_env(STALE_RESIDUAL_EVERY_N_ENV, 1),
        _bool_from_env(ASYNC_REFRESH_ENV, False),
        _nonnegative_int_from_env(CACHE_ROW_BUCKET_ENV, 0),
        _bool_from_env(CACHE_ROW_BUCKET_PREWARM_ENV, False),
        _nonnegative_int_from_env(PREWARM_PORT_ENV, 0),
        _nonnegative_int_from_env(ASYNC_REFRESH_MIN_GAP_CALLS_ENV, 0),
        _positive_int_from_env(ROUTE_PARALLELISM_ENV, 1),
        _bool_from_env(COLD_MISS_STALE_FIRST_ENV, False),
        _nonnegative_float_from_env(COLD_MISS_WAIT_MS_ENV, 0.0),
        _bool_from_env(BOUNDED_LARGE_SHAPE_MISS_ENV, False),
    )
    if existing_provider is not None and existing_provider.config_key == key:
        return existing_provider
    if existing_provider is not None:
        existing_provider.close()
    return EdgeLoRAResidualProvider(**first)
