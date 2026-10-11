from __future__ import annotations

from tools.registry import ToolRegistry


def test_registry_returns_all_five_semantic_tools():
    registry = ToolRegistry()
    assert sorted(registry.names()) == [
        "data_inspection",
        "python_analysis",
        "sql_analysis",
        "statistical_analysis",
        "visualization",
    ]


def test_registry_specs_expose_metadata():
    registry = ToolRegistry()
    specs = {spec.name: spec for spec in registry.specs()}
    for name, spec in specs.items():
        assert spec.description
        assert 0.0 <= spec.estimated_cost <= 1.0
        assert 0.0 <= spec.expected_reliability <= 1.0
        assert isinstance(spec.capabilities, list) and spec.capabilities

    assert specs["python_analysis"].required_arguments == ["code"]


def test_registry_specs_as_dicts_is_json_serializable():
    import json

    registry = ToolRegistry()
    json.dumps(registry.specs_as_dicts())
