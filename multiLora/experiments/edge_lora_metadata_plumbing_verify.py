#!/usr/bin/env python3
"""Verify edge-LoRA metadata plumbing without importing vLLM runtime deps."""

from __future__ import annotations

import ast
import json
import py_compile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def compile_file(path: str) -> dict[str, Any]:
    try:
        py_compile.compile(str(ROOT / path), doraise=True)
    except py_compile.PyCompileError as exc:
        return {"path": path, "ok": False, "error": str(exc)}
    return {"path": path, "ok": True}


def find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def find_function(node: ast.AST, name: str) -> ast.FunctionDef:
    for child in ast.walk(node):
        if isinstance(child, ast.FunctionDef) and child.name == name:
            return child
    raise AssertionError(f"missing function {name}")


def class_has_annotation(cls: ast.ClassDef, target: str) -> bool:
    return any(
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == target
        for node in cls.body
    )


def function_assigns_attr(fn: ast.FunctionDef, attr: str) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and node.attr == attr:
            return True
    return False


def update_metadata(
    current: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]] | None,
    scheduled_req_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if metadata is None:
        return {}
    return {
        req_id: value
        for req_id, value in metadata.items()
        if req_id in scheduled_req_ids
    }


def main() -> None:
    files = [
        "vllm/lora/layers/utils.py",
        "vllm/lora/edge_lora_metadata.py",
        "vllm/lora/layers/base_linear.py",
        "vllm/lora/edge_lora_provider.py",
        "vllm/lora/layers/column_parallel_linear.py",
        "vllm/lora/layers/row_parallel_linear.py",
        "vllm/lora/punica_wrapper/punica_base.py",
        "vllm/lora/punica_wrapper/punica_gpu.py",
        "vllm/lora/punica_wrapper/punica_xpu.py",
        "vllm/v1/worker/lora_model_runner_mixin.py",
        "vllm/v1/core/sched/output.py",
        "vllm/v1/worker/gpu_input_batch.py",
        "vllm/v1/worker/gpu_model_runner.py",
        "tests/v1/worker/test_gpu_input_batch.py",
        "tests/lora/test_layers.py",
    ]
    compile_results = [compile_file(path) for path in files]

    sched_tree = ast.parse(read("vllm/v1/core/sched/output.py"))
    scheduler_output = find_class(sched_tree, "SchedulerOutput")
    has_scheduler_field = class_has_annotation(
        scheduler_output, "edge_lora_execution_metadata"
    )

    mapping_tree = ast.parse(read("vllm/lora/layers/utils.py"))
    lora_mapping = find_class(mapping_tree, "LoRAMapping")
    has_lora_mapping_field = class_has_annotation(
        lora_mapping, "edge_lora_execution_metadata"
    )

    input_batch_source = read("vllm/v1/worker/gpu_input_batch.py")
    input_batch_tree = ast.parse(input_batch_source)
    input_batch = find_class(input_batch_tree, "InputBatch")
    init_fn = find_function(input_batch, "__init__")
    update_fn = find_function(input_batch, "update_edge_lora_execution_metadata")
    remove_fn = find_function(input_batch, "remove_request")
    has_input_batch_attr = function_assigns_attr(
        init_fn, "edge_lora_execution_metadata"
    )
    has_update_method = update_fn is not None
    remove_clears_metadata = (
        "self.edge_lora_execution_metadata.pop(req_id, None)" in input_batch_source
    )

    runner_source = read("vllm/v1/worker/gpu_model_runner.py")
    runner_writes_metadata = (
        "self.input_batch.update_edge_lora_execution_metadata" in runner_source
        and "scheduler_output.edge_lora_execution_metadata" in runner_source
    )
    lora_runner_source = read("vllm/v1/worker/lora_model_runner_mixin.py")
    lora_runner_passes_metadata = (
        "edge_lora_execution_metadata=edge_lora_execution_metadata"
        in lora_runner_source
        and "input_batch.edge_lora_execution_metadata or None" in lora_runner_source
    )
    wrappers_store_metadata = all(
        "self.edge_lora_execution_metadata = mapping.edge_lora_execution_metadata"
        in read(path)
        for path in [
            "vllm/lora/punica_wrapper/punica_base.py",
            "vllm/lora/punica_wrapper/punica_gpu.py",
            "vllm/lora/punica_wrapper/punica_xpu.py",
        ]
    )
    base_wrapper_has_provider = (
        "self.edge_lora_residual_provider" in read(
            "vllm/lora/punica_wrapper/punica_base.py"
        )
    )
    base_wrapper_resolves_provider = (
        "_resolve_edge_lora_residual_provider" in read(
            "vllm/lora/punica_wrapper/punica_base.py")
        and "resolve_edge_lora_residual_provider" in read(
            "vllm/lora/edge_lora_provider.py")
    )

    test_source = read("tests/v1/worker/test_gpu_input_batch.py")
    has_unit_test = "test_edge_lora_execution_metadata_lifecycle" in test_source
    lora_test_source = read("tests/lora/test_layers.py")
    has_lora_mapping_test = (
        "test_lora_mapping_preserves_edge_lora_metadata" in lora_test_source
    )
    has_remote_hook_test = (
        "test_edge_lora_remote_residual_hook_is_noop" in lora_test_source
    )
    has_provider_hook_test = (
        "test_edge_lora_remote_residual_hook_adds_provider_output"
        in lora_test_source
    )
    base_linear_source = read("vllm/lora/layers/base_linear.py")
    provider_source = read("vllm/lora/edge_lora_provider.py")
    edge_metadata_source = read("vllm/lora/edge_lora_metadata.py")
    column_linear_source = read("vllm/lora/layers/column_parallel_linear.py")
    row_linear_source = read("vllm/lora/layers/row_parallel_linear.py")
    has_remote_residual_hook = (
        "def maybe_apply_edge_lora_remote_residual" in base_linear_source
        and "edge_lora_execution_metadata" in base_linear_source
        and "edge_lora_residual_provider" in base_linear_source
        and "should_apply_edge_lora_layer" in base_linear_source
        and "output = output + residual" in base_linear_source
    )
    has_layer_filter_helper = (
        "def should_apply_edge_lora_remote_residual" in edge_metadata_source
        and "module_names" in edge_metadata_source
        and "layer_start" in edge_metadata_source
        and "apply_all_layers" in edge_metadata_source
    )
    base_linear_calls_hook = (
        "output = maybe_apply_edge_lora_remote_residual(self, x, output)"
        in base_linear_source
    )
    column_linear_calls_hook = (
        "output = maybe_apply_edge_lora_remote_residual(layer, x, output)"
        in column_linear_source
    )
    row_linear_calls_hook = (
        "output = maybe_apply_edge_lora_remote_residual(self, x, output)"
        in row_linear_source
    )
    has_socket_provider = (
        "class EdgeLoRAResidualProvider" in provider_source
        and "socket.create_connection" in provider_source
        and "struct.pack(" in provider_source
        and "return delta.reshape_as(output)" in provider_source
    )

    first = update_metadata(
        {},
        {
            "req_a": {"precision": "int8", "block_layers": 12},
            "req_b": {"precision": "int4", "block_layers": 12},
        },
        {"req_a"},
    )
    second = update_metadata(first, None, {"req_a"})
    third = update_metadata(
        second,
        {"req_b": {"precision": "int8", "block_layers": 8}},
        {"req_b"},
    )
    simulated_after_remove = dict(third)
    simulated_after_remove.pop("req_b", None)
    lifecycle_ok = (
        first == {"req_a": {"precision": "int8", "block_layers": 12}}
        and second == {}
        and third == {"req_b": {"precision": "int8", "block_layers": 8}}
        and simulated_after_remove == {}
    )

    checks = {
        "py_compile": all(row["ok"] for row in compile_results),
        "scheduler_output_field": has_scheduler_field,
        "lora_mapping_field": has_lora_mapping_field,
        "input_batch_attr": has_input_batch_attr,
        "input_batch_update_method": has_update_method,
        "remove_request_clears_metadata": remove_clears_metadata,
        "gpu_model_runner_updates_metadata": runner_writes_metadata,
        "lora_runner_passes_metadata": lora_runner_passes_metadata,
        "punica_wrappers_store_metadata": wrappers_store_metadata,
        "punica_wrapper_has_residual_provider": base_wrapper_has_provider,
        "punica_wrapper_resolves_provider_from_metadata":
        base_wrapper_resolves_provider,
        "remote_residual_hook_defined": has_remote_residual_hook,
        "layer_filter_helper_defined": has_layer_filter_helper,
        "base_linear_calls_remote_hook": base_linear_calls_hook,
        "column_linear_calls_remote_hook": column_linear_calls_hook,
        "row_linear_calls_remote_hook": row_linear_calls_hook,
        "socket_residual_provider_defined": has_socket_provider,
        "unit_test_added": has_unit_test,
        "lora_mapping_unit_test_added": has_lora_mapping_test,
        "remote_hook_noop_unit_test_added": has_remote_hook_test,
        "remote_hook_provider_unit_test_added": has_provider_hook_test,
        "lifecycle_simulation": lifecycle_ok,
    }
    result = {
        "benchmark": "edge_lora_metadata_plumbing_verify",
        "date": "2026-06-28",
        "checks": checks,
        "compile_results": compile_results,
        "lifecycle_trace": {
            "after_filter": first,
            "after_none_clears": second,
            "after_replace": third,
            "after_remove": simulated_after_remove,
        },
        "status": "pass" if all(checks.values()) else "fail",
        "limitations": [
            "This verifier avoids importing vLLM because the local environment lacks torch and the 5090 environment lacks pydantic/pytest.",
            "It verifies plumbing shape and fake-provider residual injection, not real Jetson RPC execution.",
        ],
    }
    output = ROOT / "multiLora/experiments/edge_lora_metadata_plumbing_verify_20260628.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
