#!/usr/bin/env python3
"""OpenAI-compatible multi-adapter request-rate benchmark.

This is the real-serving counterpart of cloud_weakness_vs_ours_scheduler_sim.py.
It sends streaming /v1/completions requests with Zipf or hot/cold adapter
distributions and Poisson arrivals, then reports TTFT, TPOT, throughput, SLO,
p95/p99 latency, adapter load/unload cost, cloud adapter memory estimate, and
privacy boundary.

The script can emulate a cache-limited all-cloud baseline without modifying
vLLM: it maintains a client-side LoRA LRU and calls vLLM's dynamic
/v1/load_lora_adapter and /v1/unload_lora_adapter endpoints before requests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any


@dataclass(frozen=True)
class Adapter:
    name: str
    path: str | None
    source_name: str | None = None


EDGE_LORA_DEFAULT_MODULE_PATHS = {
    "qkv_proj": "self_attn.qkv_proj",
    "o_proj": "self_attn.o_proj",
    "gate_up_proj": "mlp.gate_up_proj",
    "down_proj": "mlp.down_proj",
}

EDGE_LORA_DEFAULT_MODULE_RANKS = {
    "qkv_proj": 24,
    "o_proj": 8,
    "gate_up_proj": 16,
    "down_proj": 8,
}


def import_aiohttp():
    try:
        import aiohttp  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "multi_adapter_request_rate_benchmark.py requires aiohttp. "
            "Install the repo serving/benchmark dependencies in .venv with uv, "
            "or run it in the 5090 vLLM environment where aiohttp is available."
        ) from exc
    return aiohttp


def import_tokenizer(tokenizer_name: str):
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "tokenizer metrics require transformers. Install the repo "
            "dependencies in .venv with uv, or pass --disable-tokenizer-metrics."
        ) from exc
    return AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_extra_body(args: argparse.Namespace) -> dict[str, Any]:
    if args.extra_body_json_file:
        data = load_json(Path(args.extra_body_json_file))
    else:
        data = json.loads(args.extra_body_json)
    if not isinstance(data, dict):
        raise ValueError("extra request body must be a JSON object")
    return data


def normalize_edge_lora_scheduler_policy(
    policy: dict[str, Any],
    *,
    prewarm_bucket_rows: int = 0,
) -> dict[str, Any]:
    """Translate benchmark aliases into runtime metadata materializer fields."""
    normalized = dict(policy)
    if prewarm_bucket_rows > 0:
        normalized["edge_lora_prewarm_bucket_rows"] = prewarm_bucket_rows
    if "edge_lora_break_layers" in normalized and "layer_ids" not in normalized:
        normalized["layer_ids"] = normalized["edge_lora_break_layers"]
    if "edge_lora_modules" in normalized and "module_names" not in normalized:
        normalized["module_names"] = normalized["edge_lora_modules"]
    modules = normalized.get("module_names")
    if modules is not None and "module_paths" not in normalized:
        normalized["module_paths"] = {
            module: EDGE_LORA_DEFAULT_MODULE_PATHS[module]
            for module in modules
            if module in EDGE_LORA_DEFAULT_MODULE_PATHS
        }
    if "wire_dtypes_by_module" not in normalized:
        wire_dtype = normalized.get("edge_lora_wire_dtype")
        if wire_dtype is not None and modules is not None:
            normalized["wire_dtypes_by_module"] = {
                str(module): str(wire_dtype)
                for module in modules
            }
    if "provider_configs_by_module" not in normalized:
        host = normalized.get("edge_lora_provider_host")
        port = normalized.get("edge_lora_provider_port")
        if host is not None and port is not None and modules is not None:
            normalized["provider_configs_by_module"] = {
                str(module): {
                    "host": str(host),
                    "port": int(port),
                    "rank": EDGE_LORA_DEFAULT_MODULE_RANKS.get(str(module), 8),
                    "codec_backend": str(
                        normalized.get("edge_lora_codec_backend", "torch_cuda")),
                }
                for module in modules
            }
    return normalized


def inject_edge_lora_adapter_identity(
    extra_body: dict[str, Any],
    adapter_name: str,
    source_adapter_name: str | None = None,
    provider_port_by_adapter: dict[str, int] | None = None,
    prewarm_bucket_rows: int = 0,
) -> dict[str, Any]:
    """Attach the logical edge-owned adapter name to scheduler metadata."""
    vllm_xargs = extra_body.get("vllm_xargs")
    if not isinstance(vllm_xargs, dict):
        return extra_body
    policy = vllm_xargs.get("edge_lora_scheduler_policy")
    if policy is None:
        return extra_body
    if isinstance(policy, str):
        decoded = json.loads(policy)
        if isinstance(decoded, dict):
            decoded = normalize_edge_lora_scheduler_policy(
                decoded,
                prewarm_bucket_rows=prewarm_bucket_rows,
            )
            decoded.setdefault("edge_lora_adapter_identity", adapter_name)
            decoded.setdefault("adapter_identity", adapter_name)
            if source_adapter_name:
                decoded.setdefault("edge_lora_logical_adapter_identity",
                                   adapter_name)
                decoded.setdefault("edge_lora_physical_adapter_identity",
                                   source_adapter_name)
            if provider_port_by_adapter:
                decoded["edge_lora_provider_port_by_adapter"] = (
                    provider_port_by_adapter)
            vllm_xargs["edge_lora_scheduler_policy"] = json.dumps(decoded)
    elif isinstance(policy, dict):
        policy = normalize_edge_lora_scheduler_policy(
            policy,
            prewarm_bucket_rows=prewarm_bucket_rows,
        )
        policy.setdefault("edge_lora_adapter_identity", adapter_name)
        policy.setdefault("adapter_identity", adapter_name)
        if source_adapter_name:
            policy.setdefault("edge_lora_logical_adapter_identity",
                              adapter_name)
            policy.setdefault("edge_lora_physical_adapter_identity",
                              source_adapter_name)
        if provider_port_by_adapter:
            policy["edge_lora_provider_port_by_adapter"] = (
                provider_port_by_adapter)
        vllm_xargs["edge_lora_scheduler_policy"] = json.dumps(policy)
    return extra_body


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def zipf_sampler(adapters: int, alpha: float, rng: random.Random):
    weights = [1.0 / ((idx + 1) ** alpha) for idx in range(adapters)]
    total = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for weight in weights:
        acc += weight / total
        cdf.append(acc)

    def sample() -> int:
        x = rng.random()
        lo, hi = 0, adapters - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return sample


def hot_cold_sampler(
    *,
    adapters: int,
    hot_adapter_fraction: float,
    hot_request_fraction: float,
    switch_every_requests: int,
    rng: random.Random,
):
    hot_count = max(1, min(adapters, round(adapters * hot_adapter_fraction)))
    if hot_count >= adapters:
        cold_ids = list(range(adapters))
    else:
        cold_ids = list(range(hot_count, adapters))
    hot_window_count = max(1, math.ceil(adapters / hot_count))

    def sample(request_id: int) -> int:
        window = request_id // max(1, switch_every_requests)
        hot_start = (window % hot_window_count) * hot_count
        hot_ids = [idx % adapters for idx in range(hot_start, hot_start + hot_count)]
        if rng.random() < hot_request_fraction or not cold_ids:
            return rng.choice(hot_ids)
        return rng.choice(cold_ids)

    return sample


def load_prompts(
    path: Path | None,
    *,
    include_system_prompt: bool = False,
) -> list[str]:
    if path is None:
        return [
            "Solve the arithmetic problem step by step: 17 + 25 =",
            "Correct the Chinese sentence and only output the corrected text: 我明天去北京了。",
            "Answer briefly: why does batching help GPU utilization?",
            "Give a concise explanation of LoRA adapters.",
        ]
    prompts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if path.suffix == ".jsonl":
            row = json.loads(line)
            prompt = row.get("prompt") or row.get("text") or row.get("question")
            if prompt is None:
                raise ValueError(f"cannot find prompt field in {path}: {row}")
            if include_system_prompt and row.get("system"):
                prompt = f"{row['system']}\n\n{prompt}"
            prompts.append(str(prompt))
        else:
            prompts.append(line)
    if not prompts:
        raise ValueError(f"no prompts loaded from {path}")
    return prompts


def load_adapters(
    *,
    manifest: Path | None,
    adapter_count: int,
    alias_adapters: bool,
) -> list[Adapter]:
    adapters: list[Adapter] = []
    if manifest is not None:
        data = load_json(manifest)
        rows = data["adapters"] if isinstance(data, dict) else data
        for row in rows:
            name = str(row["name"])
            adapters.append(Adapter(name=name, path=row.get("path"),
                                    source_name=name))
    if not adapters:
        adapters = [Adapter(name=f"adapter_{idx}", path=None)
                    for idx in range(adapter_count)]
    if len(adapters) >= adapter_count:
        return adapters[:adapter_count]
    if not alias_adapters:
        raise ValueError(
            f"manifest has {len(adapters)} adapters, but adapter_count="
            f"{adapter_count}; pass --alias-adapters to reuse paths as aliases"
        )
    expanded: list[Adapter] = []
    for idx in range(adapter_count):
        source = adapters[idx % len(adapters)]
        expanded.append(Adapter(
            name=f"{source.name}_alias_{idx}",
            path=source.path,
            source_name=source.source_name or source.name,
        ))
    return expanded


def generate_trace(
    *,
    adapter_count: int,
    requests: int,
    request_rate: float,
    workload: str,
    zipf_alpha: float,
    hot_adapter_fraction: float,
    hot_request_fraction: float,
    switch_every_requests: int,
    prompts: list[str],
    seed: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if workload == "zipf":
        zipf_sample = zipf_sampler(adapter_count, zipf_alpha, rng)

        def sample_adapter(request_id: int) -> int:
            return zipf_sample()
    elif workload == "hot_cold":
        sample_adapter = hot_cold_sampler(
            adapters=adapter_count,
            hot_adapter_fraction=hot_adapter_fraction,
            hot_request_fraction=hot_request_fraction,
            switch_every_requests=switch_every_requests,
            rng=rng,
        )
    else:
        raise ValueError(f"unknown workload: {workload}")
    now_s = 0.0
    trace: list[dict[str, Any]] = []
    for request_id in range(requests):
        if request_rate == float("inf"):
            now_s = 0.0
        else:
            now_s += rng.expovariate(request_rate)
        trace.append({
            "request_id": request_id,
            "arrival_s": now_s,
            "adapter_id": sample_adapter(request_id),
            "prompt": prompts[request_id % len(prompts)],
            "max_tokens": max_tokens,
        })
    return trace


def edge_cost_ms(args: argparse.Namespace) -> tuple[float, float]:
    if args.mode != "ours_edge_owned":
        return 0.0, 0.0
    return max(0.0, args.edge_residual_ttft_ms), max(0.0,
                                                     args.edge_residual_tpot_ms)


def overlapped_edge_cost_ms(args: argparse.Namespace) -> dict[str, float]:
    raw_ttft_ms, raw_tpot_ms = edge_cost_ms(args)
    ttft_lead_ms = max(0.0, args.edge_overlap_ttft_lead_ms)
    tpot_lead_ms = max(0.0, args.edge_overlap_tpot_lead_ms)
    visible_ttft_ms = max(0.0, raw_ttft_ms - ttft_lead_ms)
    visible_tpot_ms = max(0.0, raw_tpot_ms - tpot_lead_ms)
    hidden_ttft_ms = raw_ttft_ms - visible_ttft_ms
    hidden_tpot_ms = raw_tpot_ms - visible_tpot_ms
    return {
        "raw_ttft_ms": raw_ttft_ms,
        "raw_tpot_ms": raw_tpot_ms,
        "visible_ttft_ms": visible_ttft_ms,
        "visible_tpot_ms": visible_tpot_ms,
        "hidden_ttft_ms": hidden_ttft_ms,
        "hidden_tpot_ms": hidden_tpot_ms,
        "hidden_ttft_fraction": (
            hidden_ttft_ms / raw_ttft_ms if raw_ttft_ms > 0.0 else 0.0
        ),
        "hidden_tpot_fraction": (
            hidden_tpot_ms / raw_tpot_ms if raw_tpot_ms > 0.0 else 0.0
        ),
    }


def tpot_remote_multiplier(args: argparse.Namespace, chunks: int) -> float:
    if args.mode != "ours_edge_owned":
        return 0.0
    if chunks <= 1:
        return 0.0
    every_n = max(1, args.edge_tpot_remote_every_n_tokens)
    return math.ceil((chunks - 1) / every_n) / (chunks - 1)


def generated_token_count(tokenizer: Any | None, text: str) -> int:
    if tokenizer is None or not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def token_tpot_remote_multiplier(
    args: argparse.Namespace,
    generated_tokens: int,
) -> float:
    if args.mode != "ours_edge_owned":
        return 0.0
    if generated_tokens <= 1:
        return 0.0
    every_n = max(1, args.edge_tpot_remote_every_n_tokens)
    return math.ceil((generated_tokens - 1) / every_n) / (generated_tokens - 1)


class AdapterCacheController:
    def __init__(
        self,
        *,
        base_url: str,
        mode: str,
        cache_slots: int,
        session: Any,
        skip_dynamic_lora_api: bool,
        simulate_edge_cache: bool,
        edge_adapter_load_ms: float,
        edge_prefetch_all: bool,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self.cache_slots = cache_slots
        self.session = session
        self.skip_dynamic_lora_api = skip_dynamic_lora_api
        self.simulate_edge_cache = simulate_edge_cache
        self.edge_adapter_load_ms = edge_adapter_load_ms
        self.edge_prefetch_all = edge_prefetch_all
        self.condition = asyncio.Condition()
        self.lru: OrderedDict[str, None] = OrderedDict()
        self.inflight: Counter[str] = Counter()

    async def preload(self, adapters: list[Adapter]) -> list[dict[str, Any]]:
        if (self.mode == "ours_edge_owned" and self.simulate_edge_cache
                and self.edge_prefetch_all):
            for adapter in adapters:
                self.lru[adapter.name] = None
            return [{
                "adapter": adapter.name,
                "status": "edge_prefetched",
                "elapsed_ms": 0.0,
            } for adapter in adapters]
        if self.mode == "all_cloud_cache_limited":
            if self.cache_slots < 1:
                raise ValueError("--cloud-cache-slots must be >= 1")
            records = []
            for adapter in adapters[:self.cache_slots]:
                records.append(await self._load(adapter))
                self.lru[adapter.name] = None
            return records
        if self.mode != "all_cloud_hot" or self.skip_dynamic_lora_api:
            return []
        records = []
        for adapter in adapters:
            records.append(await self._load(adapter))
            self.lru[adapter.name] = None
        return records

    async def prepare(self, adapter: Adapter) -> dict[str, Any]:
        if self.mode == "ours_edge_owned" and self.simulate_edge_cache:
            if self.cache_slots < 1:
                raise ValueError("--edge-cache-slots must be >= 1")
            return await self._prepare_lru(
                adapter=adapter,
                load_elapsed_ms=self.edge_adapter_load_ms,
                load_status="edge_loaded",
                unload_status="edge_evicted",
            )
        if self.mode in {"all_cloud_hot", "ours_edge_owned"}:
            return {
                "cache_hit": True,
                "load_ms": 0.0,
                "unload_ms": 0.0,
                "load_status": None,
                "unload_statuses": [],
            }
        if self.cache_slots < 1:
            raise ValueError("--cloud-cache-slots must be >= 1")
        return await self._prepare_lru(
            adapter=adapter,
            load_elapsed_ms=None,
            load_status="loaded",
            unload_status="unloaded",
        )

    async def _prepare_lru(
        self,
        *,
        adapter: Adapter,
        load_elapsed_ms: float | None,
        load_status: str,
        unload_status: str,
    ) -> dict[str, Any]:
        async with self.condition:
            if adapter.name in self.lru:
                self.lru.move_to_end(adapter.name)
                self.inflight[adapter.name] += 1
                return {
                    "cache_hit": True,
                    "load_ms": 0.0,
                    "unload_ms": 0.0,
                    "load_status": None,
                    "unload_statuses": [],
                }

            unload_statuses: list[dict[str, Any]] = []
            unload_ms = 0.0
            while len(self.lru) >= self.cache_slots:
                old_name = self._first_evictable_locked()
                if old_name is None:
                    await self.condition.wait()
                    continue
                self.lru.pop(old_name)
                if load_elapsed_ms is None:
                    record = await self._unload(old_name)
                else:
                    record = {
                        "adapter": old_name,
                        "status": unload_status,
                        "elapsed_ms": 0.0,
                    }
                unload_statuses.append(record)
                unload_ms += float(record["elapsed_ms"])

            if load_elapsed_ms is None:
                load_record = await self._load(adapter)
            else:
                load_record = {
                    "adapter": adapter.name,
                    "status": load_status,
                    "elapsed_ms": load_elapsed_ms,
                }
            self.lru[adapter.name] = None
            self.inflight[adapter.name] += 1
            return {
                "cache_hit": False,
                "load_ms": float(load_record["elapsed_ms"]),
                "unload_ms": unload_ms,
                "load_status": load_record,
                "unload_statuses": unload_statuses,
            }

    async def release(self, adapter: Adapter) -> None:
        if self.mode not in {"all_cloud_cache_limited", "ours_edge_owned"}:
            return
        if self.mode == "ours_edge_owned" and not self.simulate_edge_cache:
            return
        async with self.condition:
            if self.inflight[adapter.name] > 0:
                self.inflight[adapter.name] -= 1
            self.condition.notify_all()

    def _first_evictable_locked(self) -> str | None:
        for name in self.lru:
            if self.inflight[name] <= 0:
                return name
        return None

    async def _load(self, adapter: Adapter) -> dict[str, Any]:
        if self.skip_dynamic_lora_api:
            return {"status": "skipped", "elapsed_ms": 0.0}
        if adapter.path is None:
            raise ValueError(f"adapter {adapter.name} has no path for dynamic load")
        started = time.perf_counter()
        async with self.session.post(
            f"{self.base_url}/v1/load_lora_adapter",
            json={"lora_name": adapter.name, "lora_path": adapter.path},
        ) as response:
            text = await response.text()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status >= 400:
                if response.status == 400 and "already been loaded" in text:
                    return {
                        "adapter": adapter.name,
                        "status": "already_loaded",
                        "elapsed_ms": elapsed_ms,
                        "body": text[:512],
                    }
                raise RuntimeError(
                    f"load_lora_adapter failed for {adapter.name}: "
                    f"{response.status} {text}"
                )
            return {
                "adapter": adapter.name,
                "status": response.status,
                "elapsed_ms": elapsed_ms,
                "body": text[:512],
            }

    async def _unload(self, adapter_name: str) -> dict[str, Any]:
        if self.skip_dynamic_lora_api:
            return {"adapter": adapter_name, "status": "skipped", "elapsed_ms": 0.0}
        started = time.perf_counter()
        async with self.session.post(
            f"{self.base_url}/v1/unload_lora_adapter",
            json={"lora_name": adapter_name},
        ) as response:
            text = await response.text()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if response.status >= 400:
                if response.status == 400 and "has not been loaded" in text:
                    return {
                        "adapter": adapter_name,
                        "status": "already_unloaded",
                        "elapsed_ms": elapsed_ms,
                        "body": text[:512],
                    }
                raise RuntimeError(
                    f"unload_lora_adapter failed for {adapter_name}: "
                    f"{response.status} {text}"
                )
            return {
                "adapter": adapter_name,
                "status": response.status,
                "elapsed_ms": elapsed_ms,
                "body": text[:512],
            }


async def stream_completion(
    *,
    session: Any,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    extra_body: dict[str, Any],
    request_id: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    payload.update(extra_body)
    started = time.perf_counter()
    first_token_s = 0.0
    last_chunk_s = started
    chunk_count = 0
    text_parts: list[str] = []
    headers = {"x-request-id": request_id}
    async with session.post(
        f"{base_url.rstrip('/')}/v1/completions",
        json=payload,
        headers=headers,
    ) as response:
        if response.status >= 400:
            body = await response.text()
            return {
                "success": False,
                "status": response.status,
                "error": body[:2048],
                "ttft_ms": 0.0,
                "tpot_ms": 0.0,
                "e2e_ms": (time.perf_counter() - started) * 1000.0,
                "chunks": 0,
            }
        async for raw in response.content:
            chunk = raw.decode("utf-8").strip()
            if not chunk:
                continue
            for line in chunk.splitlines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    continue
                now = time.perf_counter()
                if first_token_s == 0.0:
                    first_token_s = now
                last_chunk_s = now
                chunk_count += 1
                try:
                    decoded = json.loads(data)
                    choices = decoded.get("choices") or []
                    if choices:
                        text_parts.append(str(choices[0].get("text", "")))
                except json.JSONDecodeError:
                    pass
    e2e_ms = (last_chunk_s - started) * 1000.0
    ttft_ms = (first_token_s - started) * 1000.0 if first_token_s else e2e_ms
    tpot_ms = 0.0
    if chunk_count > 1:
        tpot_ms = max(0.0, e2e_ms - ttft_ms) / (chunk_count - 1)
    return {
        "success": True,
        "status": 200,
        "generated_text": "".join(text_parts),
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "chunks": chunk_count,
    }


def select_model_for_adapter(
    *,
    args: argparse.Namespace,
    adapter: Adapter,
    adapter_id: int,
) -> str:
    model = args.base_model if args.mode == "ours_edge_owned" else adapter.name
    if args.model_field == "adapter_name":
        model = adapter.name
    elif args.model_field == "base_model":
        model = args.base_model
    elif args.model_field == "template":
        model = args.model_template.format(
            adapter_name=adapter.name,
            adapter_id=adapter_id,
            base_model=args.base_model,
        )
    return model


def build_extra_body_for_adapter(
    *,
    args: argparse.Namespace,
    adapter: Adapter,
) -> dict[str, Any]:
    extra_body = load_extra_body(args)
    provider_port_by_adapter = (
        json.loads(args.edge_provider_port_by_adapter_json)
        if args.edge_provider_port_by_adapter_json else None)
    return inject_edge_lora_adapter_identity(
        extra_body,
        adapter.name,
        adapter.source_name,
        provider_port_by_adapter,
        prewarm_bucket_rows=max(0, args.prewarm_bucket_rows),
    )


async def prewarm_one_adapter(
    *,
    adapter: Adapter,
    adapter_id: int,
    repeat_id: int,
    controller: AdapterCacheController,
    session: Any,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    queued_s = time.perf_counter()
    async with semaphore:
        admitted_s = time.perf_counter()
        prepare_started_s = time.perf_counter()
        cache_record = await controller.prepare(adapter)
        request_started_s = time.perf_counter()
        try:
            prompt = args.prewarm_prompt_template.format(
                adapter_name=adapter.name,
                adapter_id=adapter_id,
                repeat_id=repeat_id,
            )
            result = await stream_completion(
                session=session,
                base_url=args.base_url,
                model=select_model_for_adapter(
                    args=args,
                    adapter=adapter,
                    adapter_id=adapter_id,
                ),
                prompt=prompt,
                max_tokens=args.prewarm_max_tokens,
                extra_body=build_extra_body_for_adapter(
                    args=args,
                    adapter=adapter,
                ),
                request_id=(
                    f"{args.label}-prewarm-{adapter_id}-{repeat_id}"
                ),
            )
        finally:
            await controller.release(adapter)
        return {
            "adapter_id": adapter_id,
            "adapter_name": adapter.name,
            "repeat_id": repeat_id,
            "success": bool(result["success"]),
            "status": result["status"],
            "error": result.get("error", ""),
            "queue_wait_ms": (admitted_s - queued_s) * 1000.0,
            "prepare_delay_ms": (
                request_started_s - prepare_started_s
            ) * 1000.0,
            "admission_elapsed_ms": (
                admitted_s - queued_s
            ) * 1000.0 + (
                request_started_s - prepare_started_s
            ) * 1000.0 + float(result["e2e_ms"]),
            "cache_hit": bool(cache_record["cache_hit"]),
            "adapter_load_ms": float(cache_record["load_ms"]),
            "adapter_unload_ms": float(cache_record["unload_ms"]),
            "ttft_ms": float(result["ttft_ms"]),
            "tpot_ms": float(result["tpot_ms"]),
            "e2e_ms": float(result["e2e_ms"]),
            "chunks": int(result["chunks"]),
        }


async def prewarm_adapters_before_measure(
    *,
    adapters: list[Adapter],
    controller: AdapterCacheController,
    session: Any,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    if not args.prewarm_adapters_before_measure:
        return []
    if args.prewarm_requests_per_adapter < 1:
        return []
    semaphore = asyncio.Semaphore(max(1, args.prewarm_concurrency))
    tasks = []
    for adapter_id, adapter in enumerate(adapters):
        for repeat_id in range(args.prewarm_requests_per_adapter):
            tasks.append(
                asyncio.create_task(
                    prewarm_one_adapter(
                        adapter=adapter,
                        adapter_id=adapter_id,
                        repeat_id=repeat_id,
                        controller=controller,
                        session=session,
                        args=args,
                        semaphore=semaphore,
                    )
                )
            )
    return await asyncio.gather(*tasks)


def summarize_prewarm(
    rows: list[dict[str, Any]],
    *,
    elapsed_ms: float = 0.0,
) -> dict[str, Any]:
    if not rows:
        return {
            "enabled": False,
            "requests": 0,
            "completed": 0,
            "failed": 0,
            "elapsed_ms": elapsed_ms,
        }
    successes = [row for row in rows if row["success"]]
    e2e = [float(row["e2e_ms"]) for row in successes]
    ttft = [float(row["ttft_ms"]) for row in successes]
    queue_wait = [float(row.get("queue_wait_ms", 0.0)) for row in rows]
    admission_elapsed = [
        float(row.get("admission_elapsed_ms", row.get("e2e_ms", 0.0)))
        for row in rows
    ]
    elapsed_s = elapsed_ms / 1000.0
    return {
        "enabled": True,
        "requests": len(rows),
        "completed": len(successes),
        "failed": len(rows) - len(successes),
        "elapsed_ms": elapsed_ms,
        "throughput_req_s": len(successes) / elapsed_s if elapsed_s > 0 else 0.0,
        "mean_queue_wait_ms": mean(queue_wait) if queue_wait else 0.0,
        "p95_queue_wait_ms": percentile(queue_wait, 95),
        "max_queue_wait_ms": max(queue_wait) if queue_wait else 0.0,
        "mean_admission_elapsed_ms": (
            mean(admission_elapsed) if admission_elapsed else 0.0
        ),
        "p95_admission_elapsed_ms": percentile(admission_elapsed, 95),
        "max_admission_elapsed_ms": (
            max(admission_elapsed) if admission_elapsed else 0.0
        ),
        "mean_ttft_ms": mean(ttft) if ttft else 0.0,
        "p95_ttft_ms": percentile(ttft, 95),
        "max_ttft_ms": max(ttft) if ttft else 0.0,
        "mean_e2e_ms": mean(e2e) if e2e else 0.0,
        "p95_e2e_ms": percentile(e2e, 95),
        "max_e2e_ms": max(e2e) if e2e else 0.0,
    }


def provider_trace_offset(path: str) -> int:
    if not path:
        return 0
    trace_path = Path(path)
    if not trace_path.exists():
        return 0
    return trace_path.stat().st_size


def load_provider_trace_rows(path: str, *, offset: int = 0) -> list[dict[str, Any]]:
    if not path:
        return []
    trace_path = Path(path)
    if not trace_path.exists():
        return []
    rows = []
    with trace_path.open("r", encoding="utf-8") as trace_file:
        trace_file.seek(offset)
        for line in trace_file:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def flatten_provider_trace_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for row in rows:
        flattened.append(row)
        route_metas = row.get("adapter_route_metas")
        if isinstance(route_metas, list):
            for meta in route_metas:
                if isinstance(meta, dict):
                    flattened.append(meta)
    return flattened


def summarize_provider_trace_rows(
    rows: list[dict[str, Any]],
    *,
    path: str,
) -> dict[str, Any]:
    events = flatten_provider_trace_rows(rows)
    roundtrips = [
        float(row.get("provider_roundtrip_ms", 0.0))
        for row in events
        if "provider_roundtrip_ms" in row
    ]
    fallback_events = [
        row for row in events if bool(row.get("provider_fallback", False))
    ]
    cache_entries = [
        int(row.get("cache_entries", 0))
        for row in events
        if "cache_entries" in row
    ]
    adapter_identities = sorted({
        str(row["adapter_identity"])
        for row in events
        if row.get("adapter_identity") is not None
    })
    refresh_reasons = Counter(
        str(row.get("stale_residual_refresh_reason", ""))
        for row in events
        if row.get("stale_residual_refresh_reason") is not None
    )
    provider_ready = [
        float(row.get("provider_ready_ms", 0.0))
        for row in events
        if "provider_ready_ms" in row
    ]
    provider_wait = [
        float(row.get("provider_wait_ms", 0.0))
        for row in events
        if "provider_wait_ms" in row
    ]
    provider_hidden = [
        float(row.get("provider_hidden_ms", 0.0))
        for row in events
        if "provider_hidden_ms" in row
    ]
    residual_applied_events = [
        row for row in events if bool(row.get("residual_applied", False))
    ]
    module_counts = Counter(
        str(row.get("layer_name"))
        for row in events
        if row.get("layer_name") is not None
    )
    port_counts = Counter(
        str(row.get("provider_request_port", row.get("provider_port")))
        for row in events
        if row.get("provider_request_port", row.get("provider_port")) is not None
    )
    stage_batch_events = [
        row for row in events
        if bool(row.get("request_scope_stage_batch_plan", False))
    ]
    overlap_future_events = [
        row for row in events
        if (bool(row.get("request_scope_overlap_future", False))
            or bool(row.get("request_scope_stage_batch_overlap_future", False))
            or bool(row.get("request_scope_grouped_future", False)))
    ]
    return {
        "enabled": bool(path),
        "path": path,
        "rows": len(rows),
        "events": len(events),
        "fallback_events": len(fallback_events),
        "adapter_identities": adapter_identities,
        "adapter_identity_count": len(adapter_identities),
        "mean_provider_roundtrip_ms": (
            mean(roundtrips) if roundtrips else 0.0
        ),
        "p95_provider_roundtrip_ms": percentile(roundtrips, 95),
        "max_provider_roundtrip_ms": max(roundtrips) if roundtrips else 0.0,
        "mean_provider_ready_ms": (
            mean(provider_ready) if provider_ready else 0.0
        ),
        "p95_provider_ready_ms": percentile(provider_ready, 95),
        "mean_provider_wait_ms": (
            mean(provider_wait) if provider_wait else 0.0
        ),
        "p95_provider_wait_ms": percentile(provider_wait, 95),
        "mean_provider_hidden_ms": (
            mean(provider_hidden) if provider_hidden else 0.0
        ),
        "p95_provider_hidden_ms": percentile(provider_hidden, 95),
        "mean_provider_hidden_fraction": (
            mean([
                hidden / ready
                for hidden, ready in zip(provider_hidden, provider_ready)
                if ready > 0.0
            ])
            if provider_hidden and provider_ready else 0.0
        ),
        "max_cache_entries": max(cache_entries) if cache_entries else 0,
        "reuse_events": sum(
            1 for row in events if bool(row.get("stale_residual_reused"))
        ),
        "residual_applied_events": len(residual_applied_events),
        "stage_batch_events": len(stage_batch_events),
        "overlap_future_events": len(overlap_future_events),
        "module_counts": dict(module_counts),
        "provider_port_counts": dict(port_counts),
        "refresh_reasons": dict(refresh_reasons),
        "fallback_error_types": dict(Counter(
            str(row.get("provider_error_type", "unknown"))
            for row in fallback_events
        )),
    }


def provider_trace_summary_fields(
    provider_trace_summary: dict[str, Any],
) -> dict[str, Any]:
    """Expose measured provider trace evidence in the top-level summary."""
    prefix = "provider_trace_"
    passthrough_keys = [
        "enabled",
        "rows",
        "events",
        "fallback_events",
        "reuse_events",
        "residual_applied_events",
        "stage_batch_events",
        "overlap_future_events",
        "mean_provider_roundtrip_ms",
        "p95_provider_roundtrip_ms",
        "max_provider_roundtrip_ms",
        "mean_provider_ready_ms",
        "p95_provider_ready_ms",
        "mean_provider_wait_ms",
        "p95_provider_wait_ms",
        "mean_provider_hidden_ms",
        "p95_provider_hidden_ms",
        "mean_provider_hidden_fraction",
    ]
    return {
        f"{prefix}{key}": provider_trace_summary.get(key, 0)
        for key in passthrough_keys
    }


def prewarm_gate_result(
    *,
    adapters: list[Adapter],
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    provider_trace_summary: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    expected = (
        len(adapters) * args.prewarm_requests_per_adapter
        if args.prewarm_adapters_before_measure
        else 0
    )
    expected_provider_adapter_count = len({
        adapter.source_name or adapter.name
        for adapter in adapters
    })
    reasons: list[str] = []
    if not args.require_prewarm_success:
        return {
            "required": False,
            "passed": True,
            "expected_requests": expected,
            "expected_provider_adapter_count": expected_provider_adapter_count,
            "reasons": reasons,
        }
    if not args.prewarm_adapters_before_measure:
        reasons.append("prewarm_disabled")
    if int(summary.get("requests", 0)) != expected:
        reasons.append("prewarm_request_count_mismatch")
    if int(summary.get("completed", 0)) != expected:
        reasons.append("prewarm_not_all_completed")
    if int(summary.get("failed", 0)) > 0:
        reasons.append("prewarm_request_failed")
    failed_rows = [row for row in rows if not row.get("success", False)]
    if failed_rows:
        reasons.append("prewarm_rows_failed")
    max_ttft = float(summary.get("max_ttft_ms", summary.get("p95_ttft_ms", 0.0)))
    max_e2e = float(summary.get("max_e2e_ms", 0.0))
    if args.prewarm_max_ttft_ms > 0 and max_ttft > args.prewarm_max_ttft_ms:
        reasons.append("prewarm_ttft_exceeded")
    if args.prewarm_max_e2e_ms > 0 and max_e2e > args.prewarm_max_e2e_ms:
        reasons.append("prewarm_e2e_exceeded")
    if args.require_prewarm_provider_ready:
        if not args.prewarm_provider_trace_jsonl:
            reasons.append("provider_trace_not_configured")
        elif int(provider_trace_summary.get("events", 0)) <= 0:
            reasons.append("provider_trace_empty")
        if int(provider_trace_summary.get("fallback_events", 0)) > 0:
            reasons.append("provider_fallback_during_prewarm")
        observed_adapter_count = int(
            provider_trace_summary.get("adapter_identity_count", 0))
        if observed_adapter_count < expected_provider_adapter_count:
            reasons.append("provider_adapter_readiness_incomplete")
        if int(provider_trace_summary.get("max_cache_entries", 0)) <= 0:
            reasons.append("provider_cache_not_ready")
        max_provider_roundtrip = float(
            provider_trace_summary.get("max_provider_roundtrip_ms", 0.0))
        if (args.prewarm_max_provider_roundtrip_ms > 0
                and max_provider_roundtrip
                > args.prewarm_max_provider_roundtrip_ms):
            reasons.append("provider_roundtrip_exceeded")
    return {
        "required": True,
        "passed": not reasons,
        "expected_requests": expected,
        "expected_provider_adapter_count": expected_provider_adapter_count,
        "reasons": reasons,
        "max_ttft_ms": max_ttft,
        "max_e2e_ms": max_e2e,
        "provider_trace_summary": provider_trace_summary,
    }


async def run_one_request(
    *,
    req: dict[str, Any],
    adapters: list[Adapter],
    controller: AdapterCacheController,
    session: aiohttp.ClientSession,
    args: argparse.Namespace,
    tokenizer: Any | None,
    start_s: float,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    delay = max(0.0, start_s + float(req["arrival_s"]) - time.perf_counter())
    if delay:
        await asyncio.sleep(delay)
    async with semaphore:
        adapter = adapters[int(req["adapter_id"])]
        request_id = f"{args.label}-{req['request_id']}"
        prepare_started_s = time.perf_counter()
        cache_record = await controller.prepare(adapter)
        request_started_s = time.perf_counter()
        try:
            model = select_model_for_adapter(
                args=args,
                adapter=adapter,
                adapter_id=int(req["adapter_id"]),
            )
            extra_body = build_extra_body_for_adapter(
                args=args,
                adapter=adapter,
            )
            result = await stream_completion(
                session=session,
                base_url=args.base_url,
                model=model,
                prompt=str(req["prompt"]),
                max_tokens=int(req["max_tokens"]),
                extra_body=extra_body,
                request_id=request_id,
            )
        finally:
            await controller.release(adapter)
        load_ms = float(cache_record["load_ms"]) + float(cache_record["unload_ms"])
        edge_cost = overlapped_edge_cost_ms(args)
        raw_edge_ttft_ms = edge_cost["raw_ttft_ms"]
        raw_edge_tpot_ms = edge_cost["raw_tpot_ms"]
        edge_ttft_ms = edge_cost["visible_ttft_ms"]
        edge_tpot_ms = edge_cost["visible_tpot_ms"]
        chunks = int(result["chunks"])
        generated_tokens = generated_token_count(
            tokenizer,
            str(result.get("generated_text", "")),
        )
        tpot_multiplier = tpot_remote_multiplier(args, chunks)
        token_tpot_multiplier = token_tpot_remote_multiplier(
            args,
            generated_tokens,
        )
        per_token_edge_tpot_ms = edge_tpot_ms * tpot_multiplier
        raw_per_token_edge_tpot_ms = raw_edge_tpot_ms * tpot_multiplier
        token_edge_tpot_ms = edge_tpot_ms * token_tpot_multiplier
        raw_token_edge_tpot_ms = raw_edge_tpot_ms * token_tpot_multiplier
        effective_tpot_ms = float(result["tpot_ms"]) + per_token_edge_tpot_ms
        effective_tpot_ms_token_based = float(result["tpot_ms"]) + (
            token_edge_tpot_ms
        )
        effective_e2e_ms = float(result["e2e_ms"]) + edge_ttft_ms
        effective_e2e_ms_token_based = float(result["e2e_ms"]) + edge_ttft_ms
        if chunks > 1:
            effective_e2e_ms += edge_tpot_ms * tpot_multiplier * (chunks - 1)
        if generated_tokens > 1:
            effective_e2e_ms_token_based += (
                edge_tpot_ms
                * token_tpot_multiplier
                * (generated_tokens - 1)
            )
        return {
            "request_id": int(req["request_id"]),
            "adapter_id": int(req["adapter_id"]),
            "adapter_name": adapter.name,
            "model": model,
            "scheduled_arrival_s": float(req["arrival_s"]),
            "prepare_delay_ms": (request_started_s - prepare_started_s) * 1000.0,
            "cache_hit": bool(cache_record["cache_hit"]),
            "adapter_load_ms": float(cache_record["load_ms"]),
            "adapter_unload_ms": float(cache_record["unload_ms"]),
            "adapter_load_path_ms": load_ms,
            "load_status": cache_record["load_status"],
            "unload_statuses": cache_record["unload_statuses"],
            "raw_edge_residual_ttft_ms": raw_edge_ttft_ms,
            "raw_edge_residual_tpot_ms": raw_edge_tpot_ms,
            "raw_edge_residual_tpot_per_token_ms": raw_per_token_edge_tpot_ms,
            "edge_residual_ttft_ms": edge_ttft_ms,
            "edge_residual_tpot_ms": edge_tpot_ms,
            "edge_residual_tpot_per_token_ms": per_token_edge_tpot_ms,
            "edge_tpot_remote_multiplier": tpot_multiplier,
            "generated_token_count": generated_tokens,
            "raw_edge_residual_tpot_per_generated_token_ms": (
                raw_token_edge_tpot_ms
            ),
            "edge_residual_tpot_per_generated_token_ms": token_edge_tpot_ms,
            "edge_tpot_remote_multiplier_token_based": token_tpot_multiplier,
            "edge_tpot_remote_every_n_tokens": max(
                1,
                args.edge_tpot_remote_every_n_tokens,
            ),
            "edge_overlap_ttft_hidden_ms": edge_cost["hidden_ttft_ms"],
            "edge_overlap_tpot_hidden_ms": edge_cost["hidden_tpot_ms"],
            "edge_overlap_ttft_hidden_fraction": edge_cost[
                "hidden_ttft_fraction"
            ],
            "edge_overlap_tpot_hidden_fraction": edge_cost[
                "hidden_tpot_fraction"
            ],
            "success": bool(result["success"]),
            "status": result["status"],
            "error": result.get("error", ""),
            "generated_text": result.get("generated_text", ""),
            "ttft_ms": float(result["ttft_ms"]),
            "tpot_ms": float(result["tpot_ms"]),
            "e2e_ms": float(result["e2e_ms"]),
            "effective_tpot_ms": effective_tpot_ms,
            "effective_tpot_ms_token_based": effective_tpot_ms_token_based,
            "effective_e2e_ms": effective_e2e_ms,
            "effective_e2e_ms_token_based": effective_e2e_ms_token_based,
            "total_ttft_ms": load_ms + edge_ttft_ms + float(result["ttft_ms"]),
            "total_e2e_ms": load_ms + effective_e2e_ms,
            "total_e2e_ms_token_based": load_ms + effective_e2e_ms_token_based,
            "chunks": chunks,
        }


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace,
              adapters: list[Adapter]) -> dict[str, Any]:
    if not rows:
        resident_loras = (
            len(adapters) if args.mode == "all_cloud_hot"
            else min(args.cloud_cache_slots, len(adapters))
            if args.mode == "all_cloud_cache_limited"
            else 0
        )
        edge_resident_loras = (
            len(adapters)
            if args.edge_prefetch_all
            else min(args.edge_cache_slots, len(adapters))
            if args.mode == "ours_edge_owned" and args.simulate_edge_cache
            else 0
        )
        return {
            "requests": 0,
            "completed": 0,
            "failed": 0,
            "request_rate_configured": args.request_rate,
            "throughput_req_s": 0.0,
            "slo_attainment": 0.0,
            "mean_ttft_ms": 0.0,
            "p50_ttft_ms": 0.0,
            "p95_ttft_ms": 0.0,
            "p99_ttft_ms": 0.0,
            "mean_tpot_ms": 0.0,
            "p95_tpot_ms": 0.0,
            "p99_tpot_ms": 0.0,
            "mean_tpot_ms_token_based": 0.0,
            "p95_tpot_ms_token_based": 0.0,
            "p99_tpot_ms_token_based": 0.0,
            "mean_e2e_ms": 0.0,
            "p95_e2e_ms": 0.0,
            "p99_e2e_ms": 0.0,
            "mean_e2e_ms_token_based": 0.0,
            "p95_e2e_ms_token_based": 0.0,
            "p99_e2e_ms_token_based": 0.0,
            "cache_hit_rate": 0.0,
            "adapter_load_events": 0,
            "edge_adapter_load_events": 0,
            "mean_adapter_load_path_ms": 0.0,
            "p95_adapter_load_path_ms": 0.0,
            "cloud_resident_loras": resident_loras,
            "edge_resident_loras": edge_resident_loras,
            "estimated_cloud_adapter_memory_gib": (
                resident_loras * args.adapter_mb / 1024.0
            ),
            "estimated_cloud_total_memory_gib": (
                args.base_cloud_memory_gib
                + resident_loras * args.adapter_mb / 1024.0
            ),
            "estimated_edge_adapter_memory_gib": (
                edge_resident_loras * args.adapter_mb / 1024.0
            ),
            "privacy_exposure": 0.0 if args.mode == "ours_edge_owned" else 1.0,
        }
    successes = [row for row in rows if row["success"]]
    total_ttft = [float(row["total_ttft_ms"]) for row in successes]
    request_ttft = [float(row["ttft_ms"]) for row in successes]
    tpot = [float(row.get("effective_tpot_ms", row["tpot_ms"]))
            for row in successes]
    tpot_token_based = [
        float(row.get(
            "effective_tpot_ms_token_based",
            row.get("effective_tpot_ms", row["tpot_ms"]),
        ))
        for row in successes
    ]
    request_tpot = [float(row["tpot_ms"]) for row in successes]
    e2e = [float(row["total_e2e_ms"]) for row in successes]
    e2e_token_based = [
        float(row.get("total_e2e_ms_token_based", row["total_e2e_ms"]))
        for row in successes
    ]
    loads = [float(row["adapter_load_path_ms"]) for row in rows]
    raw_edge_ttft = [
        float(row.get(
            "raw_edge_residual_ttft_ms",
            row.get("edge_residual_ttft_ms", 0.0),
        ))
        for row in rows
    ]
    raw_edge_tpot = [
        float(row.get(
            "raw_edge_residual_tpot_ms",
            row.get("edge_residual_tpot_ms", 0.0),
        ))
        for row in rows
    ]
    raw_edge_tpot_per_token = [
        float(row.get(
            "raw_edge_residual_tpot_per_token_ms",
            row.get("raw_edge_residual_tpot_ms", 0.0),
        ))
        for row in rows
    ]
    edge_ttft = [float(row.get("edge_residual_ttft_ms", 0.0)) for row in rows]
    edge_tpot = [float(row.get("edge_residual_tpot_ms", 0.0)) for row in rows]
    edge_tpot_per_token = [
        float(row.get(
            "edge_residual_tpot_per_token_ms",
            row.get("edge_residual_tpot_ms", 0.0),
        ))
        for row in rows
    ]
    generated_token_counts = [
        float(row.get("generated_token_count", 0.0)) for row in rows
    ]
    raw_edge_tpot_per_generated_token = [
        float(row.get(
            "raw_edge_residual_tpot_per_generated_token_ms",
            row.get("raw_edge_residual_tpot_per_token_ms", 0.0),
        ))
        for row in rows
    ]
    edge_tpot_per_generated_token = [
        float(row.get(
            "edge_residual_tpot_per_generated_token_ms",
            row.get("edge_residual_tpot_per_token_ms", 0.0),
        ))
        for row in rows
    ]
    tpot_remote_multipliers = [
        float(row.get("edge_tpot_remote_multiplier", 0.0)) for row in rows
    ]
    token_tpot_remote_multipliers = [
        float(row.get(
            "edge_tpot_remote_multiplier_token_based",
            row.get("edge_tpot_remote_multiplier", 0.0),
        ))
        for row in rows
    ]
    hidden_ttft = [
        float(row.get("edge_overlap_ttft_hidden_ms", 0.0)) for row in rows
    ]
    hidden_tpot = [
        float(row.get("edge_overlap_tpot_hidden_ms", 0.0)) for row in rows
    ]
    hidden_ttft_fraction = [
        float(row.get("edge_overlap_ttft_hidden_fraction", 0.0)) for row in rows
    ]
    hidden_tpot_fraction = [
        float(row.get("edge_overlap_tpot_hidden_fraction", 0.0)) for row in rows
    ]
    first_arrival = min(float(row["scheduled_arrival_s"]) for row in rows)
    last_finish = max(
        float(row["scheduled_arrival_s"]) + float(row["total_e2e_ms"]) / 1000.0
        for row in rows
    )
    duration_s = max(last_finish - first_arrival, 1e-9)
    slo_hits = [
        row for row in successes
        if float(row["total_ttft_ms"]) <= args.ttft_slo_ms
        and float(row.get("effective_tpot_ms", row["tpot_ms"])) <= args.tpot_slo_ms
    ]
    resident_loras = (
        len(adapters) if args.mode == "all_cloud_hot"
        else min(args.cloud_cache_slots, len(adapters))
        if args.mode == "all_cloud_cache_limited"
        else 0
    )
    edge_resident_loras = (
        len(adapters)
        if args.edge_prefetch_all
        else min(args.edge_cache_slots, len(adapters))
        if args.mode == "ours_edge_owned" and args.simulate_edge_cache
        else 0
    )
    privacy_exposure = 0.0 if args.mode == "ours_edge_owned" else 1.0
    load_statuses = [
        row.get("load_status") if isinstance(row.get("load_status"), dict) else {}
        for row in rows
    ]
    cloud_load_events = sum(
        1 for row, status in zip(rows, load_statuses)
        if status.get("status") != "edge_loaded" and row["adapter_load_ms"] > 0
    )
    edge_load_events = sum(
        1 for status in load_statuses
        if status.get("status") == "edge_loaded"
    )
    return {
        "requests": len(rows),
        "completed": len(successes),
        "failed": len(rows) - len(successes),
        "request_rate_configured": args.request_rate,
        "throughput_req_s": len(successes) / duration_s,
        "slo_attainment": len(slo_hits) / max(len(successes), 1),
        "mean_ttft_ms": mean(total_ttft) if total_ttft else 0.0,
        "mean_request_only_ttft_ms": mean(request_ttft) if request_ttft else 0.0,
        "mean_request_only_tpot_ms": mean(request_tpot) if request_tpot else 0.0,
        "p50_ttft_ms": percentile(total_ttft, 50),
        "p95_ttft_ms": percentile(total_ttft, 95),
        "p99_ttft_ms": percentile(total_ttft, 99),
        "mean_tpot_ms": mean(tpot) if tpot else 0.0,
        "p95_tpot_ms": percentile(tpot, 95),
        "p99_tpot_ms": percentile(tpot, 99),
        "mean_tpot_ms_token_based": mean(tpot_token_based)
        if tpot_token_based else 0.0,
        "p95_tpot_ms_token_based": percentile(tpot_token_based, 95),
        "p99_tpot_ms_token_based": percentile(tpot_token_based, 99),
        "mean_e2e_ms": mean(e2e) if e2e else 0.0,
        "p95_e2e_ms": percentile(e2e, 95),
        "p99_e2e_ms": percentile(e2e, 99),
        "mean_e2e_ms_token_based": mean(e2e_token_based)
        if e2e_token_based else 0.0,
        "p95_e2e_ms_token_based": percentile(e2e_token_based, 95),
        "p99_e2e_ms_token_based": percentile(e2e_token_based, 99),
        "cache_hit_rate": (
            sum(1 for row in rows if row["cache_hit"]) / max(len(rows), 1)
        ),
        "adapter_load_events": cloud_load_events,
        "edge_adapter_load_events": edge_load_events,
        "mean_adapter_load_path_ms": mean(loads) if loads else 0.0,
        "p95_adapter_load_path_ms": percentile(loads, 95),
        "mean_raw_edge_residual_ttft_ms": mean(raw_edge_ttft)
        if raw_edge_ttft else 0.0,
        "p95_raw_edge_residual_ttft_ms": percentile(raw_edge_ttft, 95),
        "mean_raw_edge_residual_tpot_ms": mean(raw_edge_tpot)
        if raw_edge_tpot else 0.0,
        "p95_raw_edge_residual_tpot_ms": percentile(raw_edge_tpot, 95),
        "mean_raw_edge_residual_tpot_per_token_ms": (
            mean(raw_edge_tpot_per_token) if raw_edge_tpot_per_token else 0.0
        ),
        "p95_raw_edge_residual_tpot_per_token_ms": percentile(
            raw_edge_tpot_per_token,
            95,
        ),
        "mean_edge_residual_ttft_ms": mean(edge_ttft) if edge_ttft else 0.0,
        "p95_edge_residual_ttft_ms": percentile(edge_ttft, 95),
        "mean_edge_residual_tpot_ms": mean(edge_tpot) if edge_tpot else 0.0,
        "p95_edge_residual_tpot_ms": percentile(edge_tpot, 95),
        "mean_edge_residual_tpot_per_token_ms": (
            mean(edge_tpot_per_token) if edge_tpot_per_token else 0.0
        ),
        "p95_edge_residual_tpot_per_token_ms": percentile(
            edge_tpot_per_token,
            95,
        ),
        "mean_generated_token_count": mean(generated_token_counts)
        if generated_token_counts else 0.0,
        "p95_generated_token_count": percentile(generated_token_counts, 95),
        "mean_raw_edge_residual_tpot_per_generated_token_ms": (
            mean(raw_edge_tpot_per_generated_token)
            if raw_edge_tpot_per_generated_token else 0.0
        ),
        "p95_raw_edge_residual_tpot_per_generated_token_ms": percentile(
            raw_edge_tpot_per_generated_token,
            95,
        ),
        "mean_edge_residual_tpot_per_generated_token_ms": (
            mean(edge_tpot_per_generated_token)
            if edge_tpot_per_generated_token else 0.0
        ),
        "p95_edge_residual_tpot_per_generated_token_ms": percentile(
            edge_tpot_per_generated_token,
            95,
        ),
        "mean_edge_tpot_remote_multiplier": (
            mean(tpot_remote_multipliers) if tpot_remote_multipliers else 0.0
        ),
        "p95_edge_tpot_remote_multiplier": percentile(
            tpot_remote_multipliers,
            95,
        ),
        "mean_edge_tpot_remote_multiplier_token_based": (
            mean(token_tpot_remote_multipliers)
            if token_tpot_remote_multipliers else 0.0
        ),
        "p95_edge_tpot_remote_multiplier_token_based": percentile(
            token_tpot_remote_multipliers,
            95,
        ),
        "mean_edge_overlap_ttft_hidden_ms": mean(hidden_ttft)
        if hidden_ttft else 0.0,
        "p95_edge_overlap_ttft_hidden_ms": percentile(hidden_ttft, 95),
        "mean_edge_overlap_tpot_hidden_ms": mean(hidden_tpot)
        if hidden_tpot else 0.0,
        "p95_edge_overlap_tpot_hidden_ms": percentile(hidden_tpot, 95),
        "mean_edge_overlap_ttft_hidden_fraction": mean(hidden_ttft_fraction)
        if hidden_ttft_fraction else 0.0,
        "mean_edge_overlap_tpot_hidden_fraction": mean(hidden_tpot_fraction)
        if hidden_tpot_fraction else 0.0,
        "cloud_resident_loras": resident_loras,
        "edge_resident_loras": edge_resident_loras,
        "estimated_cloud_adapter_memory_gib": (
            resident_loras * args.adapter_mb / 1024.0
        ),
        "estimated_cloud_total_memory_gib": (
            args.base_cloud_memory_gib + resident_loras * args.adapter_mb / 1024.0
        ),
        "estimated_edge_adapter_memory_gib": (
            edge_resident_loras * args.adapter_mb / 1024.0
        ),
        "privacy_exposure": privacy_exposure,
    }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    aiohttp = import_aiohttp()
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    prompts = load_prompts(
        Path(args.prompts) if args.prompts else None,
        include_system_prompt=args.include_system_prompt,
    )
    tokenizer_name = args.tokenizer or args.base_model
    tokenizer = (
        None
        if args.disable_tokenizer_metrics
        else import_tokenizer(tokenizer_name)
    )
    adapters = load_adapters(
        manifest=Path(args.adapter_manifest) if args.adapter_manifest else None,
        adapter_count=args.adapter_count,
        alias_adapters=args.alias_adapters,
    )
    trace = generate_trace(
        adapter_count=len(adapters),
        requests=args.requests,
        request_rate=args.request_rate,
        workload=args.workload,
        zipf_alpha=args.zipf_alpha,
        hot_adapter_fraction=args.hot_adapter_fraction,
        hot_request_fraction=args.hot_request_fraction,
        switch_every_requests=args.switch_every_requests,
        prompts=prompts,
        seed=args.seed,
        max_tokens=args.max_tokens,
    )
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
        controller = AdapterCacheController(
            base_url=args.base_url,
            mode=args.mode,
            cache_slots=(
                len(adapters)
                if args.edge_prefetch_all
                else args.edge_cache_slots
                if args.mode == "ours_edge_owned" and args.simulate_edge_cache
                else args.cloud_cache_slots
            ),
            session=session,
            skip_dynamic_lora_api=args.skip_dynamic_lora_api,
            simulate_edge_cache=args.simulate_edge_cache,
            edge_adapter_load_ms=args.edge_adapter_load_ms,
            edge_prefetch_all=args.edge_prefetch_all,
        )
        preload_records = await controller.preload(adapters)
        prewarm_trace_offset = provider_trace_offset(
            args.prewarm_provider_trace_jsonl)
        prewarm_started_s = time.perf_counter()
        prewarm_rows = await prewarm_adapters_before_measure(
            adapters=adapters,
            controller=controller,
            session=session,
            args=args,
        )
        prewarm_elapsed_ms = (time.perf_counter() - prewarm_started_s) * 1000.0
        prewarm_summary = summarize_prewarm(
            prewarm_rows,
            elapsed_ms=prewarm_elapsed_ms,
        )
        prewarm_provider_trace_rows = load_provider_trace_rows(
            args.prewarm_provider_trace_jsonl,
            offset=prewarm_trace_offset,
        )
        prewarm_provider_trace_summary = summarize_provider_trace_rows(
            prewarm_provider_trace_rows,
            path=args.prewarm_provider_trace_jsonl,
        )
        prewarm_gate = prewarm_gate_result(
            adapters=adapters,
            rows=prewarm_rows,
            summary=prewarm_summary,
            provider_trace_summary=prewarm_provider_trace_summary,
            args=args,
        )
        measure_provider_trace_offset = provider_trace_offset(
            args.provider_trace_jsonl)
        if prewarm_gate["passed"]:
            semaphore = asyncio.Semaphore(args.max_concurrency)
            start_s = time.perf_counter() + args.start_delay_s
            tasks = [
                asyncio.create_task(
                    run_one_request(
                        req=req,
                        adapters=adapters,
                        controller=controller,
                        session=session,
                        args=args,
                        tokenizer=tokenizer,
                        start_s=start_s,
                        semaphore=semaphore,
                    )
                )
                for req in trace
            ]
            rows = await asyncio.gather(*tasks)
            provider_trace_rows = load_provider_trace_rows(
                args.provider_trace_jsonl,
                offset=measure_provider_trace_offset,
            )
        else:
            rows = []
            trace = []
            provider_trace_rows = []
            print(
                json.dumps({
                    "measured_skipped": True,
                    "prewarm_gate": prewarm_gate,
                }),
                flush=True,
            )
    provider_trace_summary = summarize_provider_trace_rows(
        provider_trace_rows,
        path=args.provider_trace_jsonl,
    )
    summary = summarize(rows, args, adapters)
    summary.update(provider_trace_summary_fields(provider_trace_summary))
    return {
        "benchmark": "multi_adapter_request_rate_benchmark",
        "label": args.label,
        "mode": args.mode,
        "base_url": args.base_url,
        "base_model": args.base_model,
        "scenario": {
            "adapter_count": len(adapters),
            "workload": args.workload,
            "request_rate": args.request_rate,
            "requests": args.requests,
            "zipf_alpha": args.zipf_alpha,
            "hot_adapter_fraction": args.hot_adapter_fraction,
            "hot_request_fraction": args.hot_request_fraction,
            "switch_every_requests": args.switch_every_requests,
            "max_tokens": args.max_tokens,
            "cloud_cache_slots": args.cloud_cache_slots,
            "edge_cache_slots": args.edge_cache_slots,
            "simulate_edge_cache": args.simulate_edge_cache,
            "edge_prefetch_all": args.edge_prefetch_all,
            "edge_adapter_load_ms": args.edge_adapter_load_ms,
            "edge_residual_ttft_ms": args.edge_residual_ttft_ms,
            "edge_residual_tpot_ms": args.edge_residual_tpot_ms,
            "edge_overlap_ttft_lead_ms": args.edge_overlap_ttft_lead_ms,
            "edge_overlap_tpot_lead_ms": args.edge_overlap_tpot_lead_ms,
            "edge_overlap_source": args.edge_overlap_source,
            "edge_tpot_remote_every_n_tokens": (
                args.edge_tpot_remote_every_n_tokens
            ),
            "prewarm_adapters_before_measure": (
                args.prewarm_adapters_before_measure
            ),
            "prewarm_requests_per_adapter": args.prewarm_requests_per_adapter,
            "prewarm_concurrency": args.prewarm_concurrency,
            "prewarm_max_tokens": args.prewarm_max_tokens,
            "prewarm_bucket_rows": args.prewarm_bucket_rows,
            "require_prewarm_success": args.require_prewarm_success,
            "require_prewarm_provider_ready": (
                args.require_prewarm_provider_ready
            ),
            "prewarm_max_ttft_ms": args.prewarm_max_ttft_ms,
            "prewarm_max_e2e_ms": args.prewarm_max_e2e_ms,
            "prewarm_max_provider_roundtrip_ms": (
                args.prewarm_max_provider_roundtrip_ms
            ),
            "prewarm_provider_trace_jsonl": args.prewarm_provider_trace_jsonl,
            "provider_trace_jsonl": args.provider_trace_jsonl,
            "include_system_prompt": args.include_system_prompt,
            "tokenizer": "" if args.disable_tokenizer_metrics else tokenizer_name,
            "tokenizer_metrics_enabled": not args.disable_tokenizer_metrics,
            "edge_cost_source": args.edge_cost_source,
            "max_concurrency": args.max_concurrency,
            "ttft_slo_ms": args.ttft_slo_ms,
            "tpot_slo_ms": args.tpot_slo_ms,
        },
        "preload_records": preload_records,
        "prewarm_summary": prewarm_summary,
        "prewarm_provider_trace_summary": prewarm_provider_trace_summary,
        "prewarm_gate": prewarm_gate,
        "provider_trace_summary": provider_trace_summary,
        "measured_skipped": not prewarm_gate["passed"],
        "prewarm_rows": prewarm_rows if args.include_prewarm_rows else [],
        "summary": summary,
        "sample_rows": rows[:64],
        "rows": rows if args.include_rows else [],
        "caveat": (
            "p95_tpot_ms still uses streaming chunks for continuity with prior "
            "runs. Tokenizer-side generated-token counters are included for "
            "auditing every-N policy accuracy."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--disable-tokenizer-metrics", action="store_true")
    parser.add_argument("--mode",
                        choices=[
                            "all_cloud_hot",
                            "all_cloud_cache_limited",
                            "ours_edge_owned",
                        ],
                        required=True)
    parser.add_argument("--label", default="run")
    parser.add_argument("--adapter-manifest")
    parser.add_argument("--adapter-count", type=int, default=10)
    parser.add_argument("--alias-adapters", action="store_true")
    parser.add_argument("--prompts")
    parser.add_argument("--include-system-prompt", action="store_true")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--request-rate", type=float, default=4.0)
    parser.add_argument("--workload",
                        choices=["zipf", "hot_cold"],
                        default="zipf")
    parser.add_argument("--zipf-alpha", type=float, default=1.2)
    parser.add_argument("--hot-adapter-fraction", type=float, default=0.2)
    parser.add_argument("--hot-request-fraction", type=float, default=0.8)
    parser.add_argument("--switch-every-requests", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--cloud-cache-slots", type=int, default=8)
    parser.add_argument("--edge-cache-slots", type=int, default=128)
    parser.add_argument("--simulate-edge-cache", action="store_true")
    parser.add_argument("--edge-prefetch-all", action="store_true")
    parser.add_argument("--edge-adapter-load-ms", type=float, default=0.0)
    parser.add_argument("--edge-residual-ttft-ms", type=float, default=0.0)
    parser.add_argument("--edge-residual-tpot-ms", type=float, default=0.0)
    parser.add_argument("--edge-overlap-ttft-lead-ms", type=float, default=0.0)
    parser.add_argument("--edge-overlap-tpot-lead-ms", type=float, default=0.0)
    parser.add_argument("--edge-overlap-source", default="")
    parser.add_argument("--edge-tpot-remote-every-n-tokens",
                        type=int,
                        default=1)
    parser.add_argument("--edge-cost-source", default="")
    parser.add_argument("--prewarm-adapters-before-measure",
                        action="store_true")
    parser.add_argument("--prewarm-requests-per-adapter",
                        type=int,
                        default=1)
    parser.add_argument("--prewarm-concurrency", type=int, default=1)
    parser.add_argument("--prewarm-max-tokens", type=int, default=4)
    parser.add_argument("--prewarm-bucket-rows", type=int, default=0)
    parser.add_argument("--require-prewarm-success", action="store_true")
    parser.add_argument("--require-prewarm-provider-ready",
                        action="store_true")
    parser.add_argument("--prewarm-max-ttft-ms", type=float, default=0.0)
    parser.add_argument("--prewarm-max-e2e-ms", type=float, default=0.0)
    parser.add_argument("--prewarm-max-provider-roundtrip-ms",
                        type=float,
                        default=0.0)
    parser.add_argument("--prewarm-provider-trace-jsonl", default="")
    parser.add_argument("--provider-trace-jsonl", default="")
    parser.add_argument(
        "--prewarm-prompt-template",
        default=(
            "Admission prewarm for adapter {adapter_name} "
            "({adapter_id}) repeat {repeat_id}."
        ),
    )
    parser.add_argument("--adapter-mb", type=float, default=512.0)
    parser.add_argument("--base-cloud-memory-gib", type=float, default=0.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=200.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=120.0)
    parser.add_argument("--max-concurrency", type=int, default=1024)
    parser.add_argument("--start-delay-s", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-dynamic-lora-api", action="store_true")
    parser.add_argument("--model-field",
                        choices=["default", "adapter_name", "base_model", "template"],
                        default="default")
    parser.add_argument("--model-template", default="{adapter_name}")
    parser.add_argument("--extra-body-json", default="{}")
    parser.add_argument("--extra-body-json-file")
    parser.add_argument("--edge-provider-port-by-adapter-json", default="")
    parser.add_argument("--include-prewarm-rows", action="store_true")
    parser.add_argument("--include-rows", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(run_benchmark(args))
    output = Path(args.output)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output),
        "summary": result["summary"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
