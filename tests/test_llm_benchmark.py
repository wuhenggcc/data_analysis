import pytest
from pydantic import ValidationError

from benchmarks.ollama_plotting import Answer, Case, compare_results, evaluate_answer, make_cases
from data_analysis.api import run_workflow


def test_benchmark_distinguishes_valid_but_wrong_semantics(make_catalog):
    cat = make_catalog(1)
    workflow = {
        "selection": {"file_ids": ["001"]},
        "plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "v23xfh"}]}],
    }
    case = Case("test", "curve", "Plot X voltage", workflow)
    expected = run_workflow(cat, workflow)
    try:
        assert evaluate_answer(Answer(decision="plot", workflow=workflow), case, cat, expected)["passed"]
        wrong = {
            "selection": {"file_ids": ["001"]},
            "plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "v23yfh"}]}],
        }
        result = evaluate_answer(Answer(decision="plot", workflow=wrong), case, cat, expected)
        assert not result["passed"] and result["failure_stage"] == "semantics"
    finally:
        expected.close()


def test_benchmark_requires_requested_display_units(make_catalog):
    cat = make_catalog(1)
    expected_workflow = {
        "selection": {"file_ids": ["001"]},
        "plots": [
            {"xunit": "A", "yunit": "V", "traces": [{"measurement_id": "001", "x": "i16set", "y": "v23xfh"}]}
        ],
    }
    wrong = {
        "selection": {"file_ids": ["001"]},
        "plots": [{"traces": [{"measurement_id": "001", "x": "i16set", "y": "v23xfh"}]}],
    }
    expected = run_workflow(cat, expected_workflow)
    actual = run_workflow(cat, wrong)
    try:
        assert not compare_results(actual, expected, Case("units", "curve", "In A and V", expected_workflow))[
            0
        ]
        assert compare_results(
            actual, expected, Case("units", "curve", "Any units", expected_workflow, exact_units=False)
        )[0]
    finally:
        expected.close()
        actual.close()


def test_clarification_and_schema_coherence():
    case = Case("ambiguous", "clarification", "Extract Ic", None)
    assert evaluate_answer(Answer(decision="clarify", question="Which Ic criterion?"), case, None, None)[
        "passed"
    ]
    with pytest.raises(ValidationError):
        Answer(decision="clarify", workflow={})
    with pytest.raises(ValidationError):
        Answer(decision="plot", question="Which file?")


def test_benchmark_has_fixed_domain_cases():
    cases = make_cases({"iv": "098", "maps": ("003", "006", "069"), "rh": ("499", "501")})
    assert len(cases) == 16
    assert sum(c.reference is None for c in cases) == 4
    assert next(c for c in cases if c.id == "map_colorbar_followup").prior is not None


def test_compact_adapter_compiles_explicit_intent(make_catalog):
    from benchmarks.domain_adapter import Intent, compile_intent

    cat = make_catalog(1)
    intent = Intent(
        decision="plot", mode="absolute_iv", files=("001",), signals=("v23xfh",), xunit="uA", yunit="mV"
    )
    answer = Answer.model_validate(compile_intent(intent, cat))
    result = run_workflow(cat, answer.workflow)
    try:
        assert result.plots[0].spec.kind == "absolute_iv"
    finally:
        result.close()


def test_compact_adapter_does_not_invent_missing_aliases(make_catalog):
    from benchmarks.domain_adapter import Intent, compile_intent

    cat = make_catalog(1)
    with pytest.raises(ValueError):
        compile_intent(Intent(decision="plot", mode="iv", files=("001",), signals=("v99",)), cat)


@pytest.mark.parametrize(
    "change",
    [
        {"mapping": {"clim": [1, 4]}},
        {"mapping": {"base_unit": "mK"}},
        {"cmap": "plasma"},
    ],
)
def test_benchmark_detects_wrong_map_options(make_catalog, change):
    import copy

    cat = make_catalog(2, current=[-2, -1, 0, 1, 2])
    workflow = {
        "plots": [
            {
                "kind": "map",
                "cmap": "viridis",
                "mapping": {
                    "base": "temperature",
                    "base_unit": "K",
                    "source_unit": "uA",
                    "value_unit": "mV",
                    "clim": [0, 5],
                },
                "traces": [{"measurement_id": i, "x": "i16set", "y": "v23xfh"} for i in cat.ids],
            }
        ],
    }
    wrong = copy.deepcopy(workflow)
    if "mapping" in change:
        wrong["plots"][0]["mapping"].update(change["mapping"])
    else:
        wrong["plots"][0].update(change)
    expected = run_workflow(cat, workflow)
    actual = run_workflow(cat, wrong)
    try:
        assert compare_results(expected, expected, Case("map", "map", "Map", workflow))[0]
        assert not compare_results(actual, expected, Case("map", "map", "Map", workflow))[0]
    finally:
        expected.close()
        actual.close()


def test_compact_followup_preserves_previous_state(make_catalog):
    import copy
    from benchmarks.domain_adapter import Intent, compile_intent

    cat = make_catalog(1)
    previous = {
        "selection": {"file_ids": ["001"]},
        "steps": [{"operation": "derivative", "y": "v23xfh", "x": "i16set", "result": "r"}],
        "plots": [
            {
                "traces": [{"measurement_id": "001", "x": "i16set", "y": "r"}],
                "mapping": {"base_unit": "mT", "source_unit": "uA", "value_unit": "Ohm"},
            }
        ],
    }
    before = copy.deepcopy(previous)
    answer = compile_intent(Intent(decision="plot", clim=(0, 100), cmap="viridis"), cat, previous)
    assert answer["workflow"]["selection"]["file_ids"] == ("001",)
    assert answer["workflow"]["plots"][0]["mapping"]["clim"] == (0, 100)
    assert answer["workflow"]["steps"][-1]["y"] == "v23xfh"
    assert previous == before


def test_grounded_schema_excludes_currents_from_voltage_choices(make_catalog):
    from benchmarks.domain_adapter import grounded_prompt, grounded_schema

    cat = make_catalog(1)
    schema = grounded_schema(cat)
    assert schema["properties"]["files"]["items"]["enum"] == ["001"]
    assert "i16set" not in schema["properties"]["signals"]["items"]["enum"]
    assert "v23xfh" in schema["properties"]["signals"]["items"]["enum"]
    assert "current_source" in grounded_prompt(cat)
