import json
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from data_analysis.api import (
    WorkflowRequest,
    describe_operations,
    execute_command,
    run_workflow,
    validate_workflow,
)
from data_analysis.workflows import expand_channel_range, register_workflow, Compilation
from data_analysis.model import Model


def test_python_and_json_requests_share_execution(make_catalog):
    catalog = make_catalog()
    request = {
        "selection": {"file_ids": ["001"]},
        "steps": [{"operation": "derivative", "x": "i16set", "y": "v23xfh", "result": "dvdi"}],
        "plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "dvdi"}]}],
    }
    first = run_workflow(catalog, WorkflowRequest.model_validate(request))
    second = run_workflow(catalog, json.dumps(request))
    np.testing.assert_allclose(first.data["001"]["dvdi"], second.data["001"]["dvdi"], equal_nan=True)
    np.testing.assert_allclose(
        first.plots[0].axes[0].lines[0].get_ydata(),
        second.plots[0].axes[0].lines[0].get_ydata(),
        equal_nan=True,
    )
    assert first.measurement_ids == ("001",)
    assert "dvdi" not in catalog.load("001").values
    assert "figure" not in first.model_dump_json()
    first.close()
    second.close()


def test_metadata_only_workflow_validation(make_catalog, tmp_path):
    cat = make_catalog()
    request = {
        "steps": [{"operation": "scale", "column": "v23xfh", "factor": 2, "result": "double"}],
        "plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "double"}]}],
        "export": {"directory": str(tmp_path / "not_created")},
    }
    with patch(
        "data_analysis.catalog.load_measurement",
        side_effect=AssertionError("Loaded arrays during validation"),
    ):
        result = validate_workflow(cat, request)
    assert result.valid
    assert not (tmp_path / "not_created").exists()


@pytest.mark.parametrize(
    "workflow,code",
    [
        ({"selection": {"file_ids": []}}, "empty_selection"),
        (
            {"steps": [{"operation": "scale", "column": "missing", "factor": 2, "result": "double"}]},
            "missing_column",
        ),
        (
            {"steps": [{"operation": "scale", "column": "v23xfh", "factor": 2, "result": "v23xfh"}]},
            "duplicate_column",
        ),
        (
            {
                "steps": [
                    {
                        "operation": "scale",
                        "column": "v23xfh",
                        "factor": 2,
                        "result": "double",
                        "file_ids": ["missing"],
                    }
                ]
            },
            "unknown_step_input",
        ),
        (
            {
                "steps": [
                    {
                        "operation": "resistance",
                        "voltage": "v23xfh",
                        "current": {"kind": "scalar", "value": 1, "unit": "K"},
                        "result": "r",
                    }
                ]
            },
            "invalid_step",
        ),
        ({"protocols": [{"name": "unknown"}]}, "unknown_workflow"),
        ({"steps": [{"operation": "execute_python", "code": "print(1)"}]}, "invalid_request"),
        (
            {"plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "v23xfh"}], "xunit": "K"}]},
            "invalid_plot",
        ),
    ],
)
def test_invalid_workflows_report_context(make_catalog, workflow, code):
    result = validate_workflow(make_catalog(), workflow)
    assert not result.valid
    assert result.diagnostics[0].code == code


@pytest.mark.parametrize("name", ["IV", "VI", "IVnn", "two_probe", "four_probe"])
def test_curve_and_probe_workflows(make_catalog, name):
    cat = make_catalog()
    params = {"base": "temperature"}
    if name == "IVnn":
        params["include_pairs"] = True
    result = run_workflow(cat, {"protocols": [{"name": name, "parameters": params}]})
    assert result.plots
    assert all(p.trace_count > 0 for p in result.plots)
    assert not result.artifacts
    result.close()


def test_mapping_protocol_unit_and_grid_values(make_catalog):
    cat = make_catalog()
    result = run_workflow(
        cat,
        {"protocols": [{"name": "mapping", "parameters": {"base": "temperature", "measures": ["v23xfh"]}}]},
    )
    np.testing.assert_allclose(result.data["001"]["i16set"], [-2, -1, 0, 1, 2, 3])
    np.testing.assert_allclose(result.data["001"]["d_v23xfh_d_i16set"], 2)
    assert result.data["001"].record.column("d_v23xfh_d_i16set").unit == "kOhm"
    np.testing.assert_allclose(
        result.plots[0].axes[0].collections[0].get_array(), np.column_stack([np.full(6, 2), np.full(6, 3)])
    )
    result.close()


def test_mapping_protocol_explicitly_deduplicates_before_derivative(make_catalog):
    cat = make_catalog(2, current=[0, 0, 1, 2, 1, 0, 0, -1, -2, 0])
    result = run_workflow(
        cat,
        {
            "protocols": [
                {
                    "name": "mapping",
                    "parameters": {"base": "temperature", "measures": ["v23xfh"], "deduplicate": "first"},
                }
            ]
        },
    )
    try:
        np.testing.assert_allclose(result.data["001"]["i16set"], [-2, -1, 0, 1, 2])
        np.testing.assert_allclose(result.data["001"]["d_v23xfh_d_i16set"], 2)
        assert len(cat.load("001")["i16set"]) == 10
    finally:
        result.close()


@pytest.mark.parametrize("name", ["RH", "second_harmonic", "little_parks"])
def test_resistance_workflows(make_catalog, name):
    result = run_workflow(
        make_catalog(),
        {
            "protocols": [
                {
                    "name": name,
                    "parameters": {
                        "base": "temperature",
                        "measures": ["v23xfh"],
                        "temperature_column": "tmeas",
                    },
                }
            ]
        },
    )
    assert len(result.plots[0].axes) == 2
    assert result.data["001"].record.column("res_v23xfh").unit == "kOhm"
    np.testing.assert_allclose(result.data["001"]["res_v23xfh"], result.data["001"]["v23xfh"])
    result.close()


def test_time_summary_and_errors(make_catalog):
    result = run_workflow(
        make_catalog(),
        {"protocols": [{"name": "time", "parameters": {"base": "temperature", "measures": ["v23xfh"]}}]},
    )
    assert len(result.plots) == 2
    summary = result.data["summary:time_v23xfh"]
    np.testing.assert_allclose(summary["temperature"], [2, 4])
    assert "error_plus" in summary.values
    assert len(result.plots[-1].axes[0].containers) == 1
    result.close()


def test_peak_protocol_and_markers(make_catalog):
    result = run_workflow(
        make_catalog(1),
        {"protocols": [{"name": "peaks", "parameters": {"x": "i16set", "y": "v23xfh", "prominence": 1}}]},
    )
    assert result.tables[0].rows[0]["index"] == 3
    assert result.plots[0].axes[0].lines[-1].get_marker() == "x"
    result.close()


def test_critical_pair_protocol_summary(make_catalog):
    cat = make_catalog(2, current=[3, -2])
    result = run_workflow(
        cat,
        {
            "protocols": [
                {"name": "critical_pairs", "parameters": {"column": "i16set", "base": "temperature"}}
            ]
        },
    )
    assert result.tables[0].rows[0]["efficiency"] == 20
    assert len(result.plots) == 5
    np.testing.assert_allclose(result.data["summary:critical_pair"]["efficiency"], [20, 20])
    result.close()


def test_custom_named_workflow(make_catalog):
    class Parameters(Model):
        name: str = "custom"

    register_workflow("test_custom_workflow", Parameters, lambda p, r: Compilation(), "Test extension")
    result = run_workflow(make_catalog(1), {"protocols": [{"name": "test_custom_workflow"}]})
    assert result.measurement_ids == ("001",)
    assert "test_custom_workflow" in describe_operations()["workflows"]


def test_operation_specific_schemas_and_probe_range(baseline):
    schemas = describe_operations("derivative")
    assert tuple(schemas["operations"]) == ("derivative",)
    assert "x" in schemas["operations"]["derivative"]["parameters"]["properties"]
    assert not schemas["workflows"]
    assert expand_channel_range("49") == tuple(baseline["probe_range"])


def test_exports_are_explicit_and_json_commands_cleanup(make_catalog, tmp_path):
    cat = make_catalog(1)
    request = {
        "protocols": [{"name": "time", "parameters": {"measures": ["v23xfh"]}}],
        "export": {"directory": str(tmp_path / "results"), "formats": ["png", "pdf"], "dpi": 72},
    }
    response = execute_command(cat, {"command": "run_workflow", "request": request})
    assert response["ok"], response
    assert {a["kind"] for a in response["result"]["artifacts"]} == {"plot", "table", "workflow"}
    assert (tmp_path / "results/workflow.json").is_file()
    assert not execute_command(cat, {"command": "shell"})["ok"]


def test_cli_workflow_and_schema(make_catalog, tmp_path):
    cat = make_catalog(1)
    inventory = cat.save(tmp_path / "inventory.json")
    command = [sys.executable, "-m", "data_analysis", "--inventory", str(inventory), "validate_workflow"]
    process = subprocess.run(
        command,
        input='{"steps":[{"operation":"scale","column":"v23xfh","factor":2,"result":"double"}]}',
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["result"]["valid"]
    process = subprocess.run(
        [sys.executable, "-m", "data_analysis", "describe_operations", "--name", "derivative"],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0
    assert "derivative" in json.loads(process.stdout)["result"]["operations"]


def test_curve_protocol_keeps_full_trace_when_mapping_selects_branches(make_catalog):
    cat = make_catalog()
    count = len(cat.load("001")["i16set"])
    result = run_workflow(
        cat,
        {
            "protocols": [
                {
                    "name": "IV",
                    "parameters": {
                        "base": "temperature",
                        "include_mapping": True,
                        "include_each": False,
                        "measures": ["v23xfh"],
                    },
                }
            ]
        },
    )
    assert len(result.plots[0].axes[0].lines[0].get_xdata()) == count
    assert len(result.data["001"]["i16set"]) == 6
    assert len(result.data["curves_curves:001"]["i16set"]) == count
    result.close()


def test_named_snapshot_can_be_plotted_with_current_data(make_catalog):
    cat = make_catalog(1)
    result = run_workflow(
        cat,
        {
            "steps": [
                {"operation": "snapshot", "name": "full"},
                {"operation": "extract_sweep", "column": "i16set", "direction": "down"},
            ],
            "plots": [
                {
                    "traces": [
                        {"measurement_id": "001", "data_key": "full", "x": "i16set", "y": "v23xfh"},
                        {"measurement_id": "001", "x": "i16set", "y": "v23xfh"},
                    ]
                }
            ],
        },
    )
    assert len(result.plots[0].axes[0].lines[0].get_xdata()) == 11
    assert len(result.plots[0].axes[0].lines[1].get_xdata()) == 6
    result.close()


def test_command_envelopes_reject_unknown_fields(make_catalog):
    cat = make_catalog(1)
    assert not execute_command(cat, {"command": "describe_data", "extra": "typo"})["ok"]
    assert not execute_command(cat, {"command": "describe_data", "parameters": {"limti": 3}})["ok"]
    assert not execute_command(cat, {"command": "run_workflow", "request": {"selection": {"file_ids": [1]}}})[
        "ok"
    ]


def test_compact_discovery_omits_source_paths_and_sidecar_payload(make_catalog):
    from data_analysis.api import describe_data, command_schema

    cat = make_catalog(1)
    cat.correct("001", "update_record", fields={"sidecar": {"large_payload": list(range(1000))}})
    summary = describe_data(cat)["measurements"][0]
    assert "sidecar" not in summary and "source" not in summary
    assert "large_payload" in describe_data(cat, detail="full")["measurements"][0]["sidecar"]
    assert command_schema()["discriminator"]["propertyName"] == "command"


def test_automatic_ac_operation_and_field_colorbar(make_catalog):
    cat = make_catalog(2)
    cat.set_condition("001", "field", "1T")
    cat.set_condition("002", "field", "300mT")
    result = run_workflow(
        cat,
        {
            "steps": [{"operation": "ac_polar_auto"}],
            "plots": [
                {
                    "traces": [{"measurement_id": i, "x": "i16set", "y": "v23fh_R"} for i in cat.ids],
                    "legend": "colorbar",
                    "colorby": "field",
                }
            ],
        },
    )
    assert result.plots[0].figure.axes[-1].get_ylabel() == "field (T)"
    assert np.isnan(result.data["001"]["v23fh_phase"][0])
    result.close()


def test_background_subtraction_json_and_selected_peak_properties(make_catalog):
    cat = make_catalog(1)
    result = run_workflow(
        cat,
        {
            "steps": [
                {
                    "operation": "calculate",
                    "left": {"kind": "column", "alias": "v23xfh"},
                    "operator": "add",
                    "right": {"kind": "number", "value": 2},
                    "result": "biased",
                },
                {
                    "operation": "subtract_linear_background",
                    "x": "i16set",
                    "y": "biased",
                    "result": "corrected",
                    "fit_indices": [1, 2, 3],
                },
            ]
        },
    )
    np.testing.assert_allclose(result.data["001"]["corrected"], 0, atol=1e-10)
    result.close()
    result = run_workflow(
        cat,
        {
            "protocols": [
                {"name": "peaks", "parameters": {"x": "i16set", "y": "v23xfh", "critical_pair": True}}
            ]
        },
    )
    assert "peak_prominences" in result.data["001"].values
    assert len(result.plots[0].axes[0].lines[0].get_xdata()) == 11
    assert result.tables[-1].rows[0]["positive"] is None
    result.close()
