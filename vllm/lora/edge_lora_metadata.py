# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for experimental edge-owned LoRA execution metadata."""

from __future__ import annotations

import json
import os
from typing import Any

import torch

DEFAULT_EDGE_LORA_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_EDGE_LORA_MODULE_PATHS = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}

DEFAULT_EDGE_LORA_DEPENDENCY_STAGES = {
    "q_proj": "attention_input",
    "k_proj": "attention_input",
    "v_proj": "attention_input",
    "qkv_proj": "attention_input",
    "o_proj": "attention_output",
    "gate_proj": "mlp_input",
    "up_proj": "mlp_input",
    "gate_up_proj": "mlp_input",
    "down_proj": "mlp_output",
}

SCHEDULER_PREWARM_ENV = "VLLM_EDGE_LORA_SCHEDULER_PREWARM"


def trace_edge_lora_debug_event(event: str, payload: dict[str, Any]) -> None:
    trace_path = os.environ.get("VLLM_EDGE_LORA_DEBUG_JSONL")
    if not trace_path:
        return
    if torch.compiler.is_compiling():
        return
    row = {"event": event, **payload}
    with open(trace_path, "a", encoding="utf-8") as trace_file:
        trace_file.write(json.dumps(row, sort_keys=True) + "\n")


def edge_lora_layer_index(layer_name: str) -> int | None:
    parts = layer_name.split(".")
    for index, part in enumerate(parts):
        if part == "layers" and index + 1 < len(parts):
            try:
                return int(parts[index + 1])
            except ValueError:
                return None
    return None


def _as_str_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return {str(item) for item in value}


def _as_int_set(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    return {int(item) for item in value}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _provider_group_stage_suffix(stage: str) -> str:
    suffix = "".join(char if char.isalnum() else "_" for char in stage)
    return suffix or "stage"


def decision_matches_edge_lora_layer(
    decision: dict[str, Any],
    layer_name: str,
) -> bool:
    if decision.get("apply_all_layers") or decision.get(
            "edge_lora_apply_all_layers"):
        return True

    module_name = layer_name.rsplit(".", 1)[-1]
    layer_index = edge_lora_layer_index(layer_name)

    layer_targets = set()
    for key in ("layer_name", "layer_names", "target_layer", "target_layers"):
        if key in decision:
            layer_targets |= _as_str_set(decision[key])
    if layer_targets:
        return layer_name in layer_targets

    layer_constraint_present = False
    layer_ok = False
    layer_id_targets = set()
    for key in ("layer", "layers", "layer_ids", "active_layer_ids"):
        if key in decision:
            layer_constraint_present = True
            layer_id_targets |= _as_int_set(decision[key])
    if layer_index is not None and layer_index in layer_id_targets:
        layer_ok = True

    if "layer_start" in decision or "layer_end" in decision:
        layer_constraint_present = True
        if layer_index is not None:
            start = int(decision.get("layer_start", 0))
            end = int(decision.get("layer_end", layer_index + 1))
            if start <= layer_index < end:
                layer_ok = True

    module_targets = set()
    for key in ("module_name", "module_names", "modules", "target_module",
                "target_modules"):
        if key in decision:
            module_targets |= _as_str_set(decision[key])
    module_ok = bool(module_targets and module_name in module_targets)
    if module_targets and layer_constraint_present:
        return module_ok and layer_ok
    if module_ok:
        return True

    if "module_suffixes" in decision:
        suffixes = _as_str_set(decision["module_suffixes"])
        suffix_ok = any(layer_name.endswith(suffix) for suffix in suffixes)
        if layer_constraint_present:
            return suffix_ok and layer_ok
        if suffix_ok:
            return True

    if layer_constraint_present:
        return layer_ok

    return False


def should_apply_edge_lora_remote_residual(
    layer_name: str,
    metadata: dict[str, dict[str, Any]],
) -> bool:
    return any(
        decision_matches_edge_lora_layer(decision, layer_name)
        for decision in metadata.values()
    )


def active_layers_from_decision(
    decision: dict[str, Any],
    total_layers: int,
) -> list[int]:
    explicit_layers = (
        decision.get("active_layer_ids")
        or decision.get("layer_ids")
        or decision.get("layers")
    )
    if explicit_layers is not None:
        return sorted(_as_int_set(explicit_layers))

    active_layers = int(float(decision.get("active_layers", total_layers)))
    placement = str(decision.get("chosen_placement", decision.get("placement", "")))
    if active_layers >= total_layers or placement == "full":
        return list(range(total_layers))
    if "balanced" in placement:
        early = active_layers // 2
        late = active_layers - early
        return list(range(early)) + list(range(total_layers - late, total_layers))
    return list(range(total_layers - active_layers, total_layers))


def module_path(module_name: str,
                module_paths: dict[str, str] | None = None) -> str:
    paths = DEFAULT_EDGE_LORA_MODULE_PATHS if module_paths is None else module_paths
    return paths.get(module_name, module_name)


def module_dependency_stage(
    module_name: str,
    dependency_stages: dict[str, str] | None = None,
) -> str:
    stages = (DEFAULT_EDGE_LORA_DEPENDENCY_STAGES
              if dependency_stages is None else dependency_stages)
    return str(stages.get(module_name, module_name))


def choose_edge_lora_scheduler_policy(
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Choose one candidate policy from a scheduler-side policy envelope."""
    candidates = policy.get("auto_candidates")
    if not candidates:
        return dict(policy)
    if not isinstance(candidates, list):
        raise ValueError("edge LoRA auto_candidates must be a list")

    base_latency_ms = float(policy.get("base_latency_ms", 0.0))
    latency_budget_ms = policy.get("latency_budget_ms")
    min_quality = float(policy.get("min_quality_retention", 0.0))
    candidates_by_name: dict[str, dict[str, Any]] = {}
    feasible: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    for raw_candidate in candidates:
        if not isinstance(raw_candidate, dict):
            raise ValueError("edge LoRA auto candidate must be a dict")
        candidate = dict(raw_candidate)
        name = str(candidate.get("name", candidate.get("chosen_policy", "")))
        if not name:
            raise ValueError("edge LoRA auto candidate requires name")
        candidate["name"] = name
        candidate_latency = float(candidate.get("remote_ms",
                                                candidate.get("latency_ms", 0.0)))
        predicted_ms = base_latency_ms + candidate_latency
        candidate["predicted_latency_ms"] = predicted_ms
        quality = float(candidate.get("quality_retention", 1.0))
        candidates_by_name[name] = candidate
        fallback.append(candidate)
        if latency_budget_ms is None or predicted_ms <= float(latency_budget_ms):
            if quality >= min_quality:
                feasible.append(candidate)

    if feasible:
        selected = max(
            feasible,
            key=lambda item: (
                float(item.get("quality_retention", 1.0)),
                -float(item.get("predicted_latency_ms", 0.0)),
                -float(item.get("wire_bytes", 0.0)),
            ),
        )
    else:
        selected = min(
            fallback,
            key=lambda item: (
                float(item.get("predicted_latency_ms", 0.0)),
                float(item.get("wire_bytes", 0.0)),
                -float(item.get("quality_retention", 1.0)),
            ),
        )
    selected_name = str(selected["name"])
    decision = {
        key: value
        for key, value in policy.items()
        if key not in {
            "auto_candidates",
            "base_latency_ms",
            "latency_budget_ms",
            "min_quality_retention",
        }
    }
    decision.update(selected)
    decision["chosen_policy"] = str(
        selected.get("chosen_policy", selected_name))
    if "dtype" in selected and "chosen_precision" not in decision:
        decision["chosen_precision"] = str(selected["dtype"])
    if "placement" in selected and "chosen_placement" not in decision:
        decision["chosen_placement"] = str(selected["placement"])
    decision["auto_policy_selected"] = selected_name
    decision["auto_policy_feasible"] = bool(feasible)
    decision["auto_policy_input"] = {
        "base_latency_ms": base_latency_ms,
        "latency_budget_ms": latency_budget_ms,
        "min_quality_retention": min_quality,
        "candidate_names": list(candidates_by_name),
    }
    return decision


def _provider_group_transport_overrides(
    decision: dict[str, Any],
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    aliases = (
        ("coalesced_host", "coalesced_host"),
        ("edge_lora_coalesced_host", "coalesced_host"),
        ("coalesced_port", "coalesced_port"),
        ("edge_lora_coalesced_port", "coalesced_port"),
        ("coalesced_timeout_s", "coalesced_timeout_s"),
        ("edge_lora_coalesced_timeout_s", "coalesced_timeout_s"),
        ("stage_batch_host", "stage_batch_host"),
        ("edge_lora_stage_batch_host", "stage_batch_host"),
        ("stage_batch_port", "stage_batch_port"),
        ("edge_lora_stage_batch_port", "stage_batch_port"),
        ("stage_batch_timeout_s", "stage_batch_timeout_s"),
        ("edge_lora_stage_batch_timeout_s", "stage_batch_timeout_s"),
        ("stage_batch_codec_backend", "stage_batch_codec_backend"),
        ("edge_lora_stage_batch_codec_backend", "stage_batch_codec_backend"),
    )
    for source_key, target_key in aliases:
        if source_key not in decision:
            continue
        value = decision[source_key]
        if target_key in {"coalesced_port", "stage_batch_port"}:
            value = int(value)
        elif target_key in {"coalesced_timeout_s", "stage_batch_timeout_s"}:
            value = float(value)
        else:
            value = str(value)
        overrides[target_key] = value
    return overrides


def materialize_edge_lora_runtime_metadata(
    decisions: dict[str, dict[str, Any]],
    *,
    total_layers: int,
    modules: tuple[str, ...] = DEFAULT_EDGE_LORA_MODULES,
    provider_config: dict[str, Any] | None = None,
    provider_configs_by_module: dict[str, dict[str, Any]] | None = None,
    provider_configs_by_layer: dict[str, dict[str, Any]] | None = None,
    model_prefix: str = "model",
    module_paths: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Expand scheduler block decisions into hook-consumable metadata.

    Runtime scheduler decisions usually describe a policy, e.g.
    ``partial_int4_k8_b12``. The layer hook needs explicit target modules and
    layer names so it can avoid firing for every LoRA linear in the model.
    """
    materialized: dict[str, dict[str, Any]] = {}
    for req_id, decision in decisions.items():
        decision = choose_edge_lora_scheduler_policy(decision)
        decision_total_layers = int(decision.get("total_layers", total_layers))
        decision_modules = decision.get("modules", modules)
        decision_provider_config = decision.get("provider_config",
                                                provider_config)
        decision_providers_by_module = decision.get(
            "provider_configs_by_module", provider_configs_by_module)
        decision_providers_by_layer = decision.get(
            "provider_configs_by_layer", provider_configs_by_layer)
        decision_model_prefix = str(decision.get("model_prefix", model_prefix))
        decision_module_paths = decision.get("module_paths", module_paths)
        decision_dependency_stages = decision.get("module_dependency_stages")
        decision_wire_dtypes_by_module = decision.get("wire_dtypes_by_module")
        decision_wire_dtypes_by_layer = dict(
            decision.get("wire_dtypes_by_layer", {}))
        decision_response_wire_dtypes_by_module = decision.get(
            "response_wire_dtypes_by_module")
        decision_response_wire_dtypes_by_layer = dict(
            decision.get("response_wire_dtypes_by_layer", {}))
        decision_response_slice_dtypes_by_module = decision.get(
            "response_slice_dtypes_by_module")
        decision_response_slice_dtypes_by_layer = dict(
            decision.get("response_slice_dtypes_by_layer", {}))
        decision_dependency_stage_by_layer = dict(
            decision.get("edge_lora_dependency_stage_by_layer", {}))
        decision_provider_groups = dict(
            decision.get("edge_lora_provider_groups", {}))
        decision_group_by_layer = dict(
            decision.get("edge_lora_provider_group_by_layer", {}))
        decision_provider_group_id = decision.get(
            "edge_lora_provider_group_id",
            decision.get("provider_group_id"),
        )
        split_provider_groups_by_stage = _as_bool(
            decision.get(
                "edge_lora_split_provider_groups_by_stage",
                decision.get("split_provider_groups_by_stage"),
            ))

        layers = active_layers_from_decision(decision, decision_total_layers)
        module_names = tuple(str(module) for module in decision.get(
            "module_names", decision_modules))
        layer_names: list[str] = []
        module_by_layer_name: dict[str, str] = {}
        routed_providers = dict(decision.get("edge_lora_providers", {}))
        for layer in layers:
            for module in module_names:
                layer_name = (
                    f"{decision_model_prefix}.layers.{layer}."
                    f"{module_path(module, decision_module_paths)}")
                layer_names.append(layer_name)
                module_by_layer_name[layer_name] = module
                config = None
                if decision_providers_by_layer is not None:
                    config = decision_providers_by_layer.get(layer_name)
                if config is None and decision_providers_by_module is not None:
                    config = decision_providers_by_module.get(module)
                if config is not None and layer_name not in routed_providers:
                    routed_providers[layer_name] = dict(config)
                if (decision_wire_dtypes_by_module is not None
                        and layer_name not in decision_wire_dtypes_by_layer
                        and module in decision_wire_dtypes_by_module):
                    decision_wire_dtypes_by_layer[layer_name] = (
                        decision_wire_dtypes_by_module[module])
                if (decision_response_wire_dtypes_by_module is not None
                        and layer_name
                        not in decision_response_wire_dtypes_by_layer
                        and module in decision_response_wire_dtypes_by_module):
                    decision_response_wire_dtypes_by_layer[layer_name] = (
                        decision_response_wire_dtypes_by_module[module])
                if (decision_response_slice_dtypes_by_module is not None
                        and layer_name
                        not in decision_response_slice_dtypes_by_layer
                        and module
                        in decision_response_slice_dtypes_by_module):
                    decision_response_slice_dtypes_by_layer[layer_name] = (
                        decision_response_slice_dtypes_by_module[module])
                decision_dependency_stage_by_layer.setdefault(
                    layer_name,
                    module_dependency_stage(module, decision_dependency_stages),
                )
        if decision_provider_group_id is not None:
            group_id = str(decision_provider_group_id)
            transport_overrides = _provider_group_transport_overrides(
                decision)
            if split_provider_groups_by_stage:
                layers_by_stage: dict[str, list[str]] = {}
                for layer_name in layer_names:
                    stage = decision_dependency_stage_by_layer[layer_name]
                    layers_by_stage.setdefault(stage, []).append(layer_name)
                for stage, stage_layer_names in sorted(
                        layers_by_stage.items()):
                    stage_group_id = (
                        f"{group_id}__{_provider_group_stage_suffix(stage)}")
                    stage_layers = sorted({
                        edge_lora_layer_index(layer_name)
                        for layer_name in stage_layer_names
                        if edge_lora_layer_index(layer_name) is not None
                    })
                    stage_modules = [
                        module_by_layer_name[layer_name]
                        for layer_name in stage_layer_names
                    ]
                    group = dict(
                        decision_provider_groups.get(stage_group_id, {}))
                    group.update({
                        "parent_group_id": group_id,
                        "layer_names": list(stage_layer_names),
                        "layers": stage_layers,
                        "module_names": stage_modules,
                        "dependency_stages": [stage],
                        "dependency_stage_count": 1,
                        "stage_batch_safe": True,
                        "allow_cross_dependency": False,
                        "request_scope_only": True,
                    })
                    group.update(transport_overrides)
                    decision_provider_groups[stage_group_id] = group
                    for layer_name in stage_layer_names:
                        decision_group_by_layer[layer_name] = stage_group_id
            else:
                group_stages = sorted({
                    decision_dependency_stage_by_layer[layer_name]
                    for layer_name in layer_names
                })
                group = dict(decision_provider_groups.get(group_id, {}))
                group.update({
                    "layer_names": list(layer_names),
                    "layers": list(layers),
                    "module_names": list(module_names),
                    "dependency_stages": group_stages,
                    "dependency_stage_count": len(group_stages),
                    "stage_batch_safe": len(group_stages) == 1,
                    "allow_cross_dependency": bool(
                        decision.get("allow_cross_dependency_group", False)),
                    "request_scope_only": True,
                })
                group.update(transport_overrides)
                decision_provider_groups[group_id] = group
                for layer_name in layer_names:
                    decision_group_by_layer[layer_name] = group_id
        row = {
            **decision,
            "layers": layers,
            "module_names": list(module_names),
            "layer_names": layer_names,
        }
        if (_as_bool(decision.get("edge_lora_prewarm"))
                or _as_bool(decision.get("edge_lora_scheduler_prewarm"))
                or _as_bool(os.environ.get(SCHEDULER_PREWARM_ENV))):
            row["edge_lora_prewarm"] = True
        if "edge_lora_prewarm_bucket_rows" in decision:
            row["edge_lora_prewarm_bucket_rows"] = int(
                decision["edge_lora_prewarm_bucket_rows"])
        if (decision_provider_config is not None
                and "edge_lora_provider" not in row):
            row["edge_lora_provider"] = dict(decision_provider_config)
        if routed_providers:
            row["edge_lora_providers"] = routed_providers
        if decision_wire_dtypes_by_layer:
            row["wire_dtypes_by_layer"] = decision_wire_dtypes_by_layer
        if decision_response_wire_dtypes_by_layer:
            row["response_wire_dtypes_by_layer"] = (
                decision_response_wire_dtypes_by_layer)
        if decision_response_slice_dtypes_by_layer:
            row["response_slice_dtypes_by_layer"] = (
                decision_response_slice_dtypes_by_layer)
        if decision_provider_groups:
            row["edge_lora_provider_groups"] = decision_provider_groups
        if decision_group_by_layer:
            row["edge_lora_provider_group_by_layer"] = decision_group_by_layer
        if decision_dependency_stage_by_layer:
            row["edge_lora_dependency_stage_by_layer"] = (
                decision_dependency_stage_by_layer)
        materialized[req_id] = row
    return materialized
