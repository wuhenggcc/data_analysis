import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from data_analysis import Catalog, DomainError, Selection
from data_analysis.api import describe_data, find_measurements


def test_header_only_discovery_and_queries(make_catalog):
    with patch("data_analysis.catalog.load_measurement", side_effect=AssertionError("Not lazy")):
        catalog = make_catalog()
        assert catalog.ids == ("001", "002")
        assert find_measurements(
            catalog, {"filters": [{"field": "temperature", "op": "gt", "value": "3000mK"}]}
        ) == ("002",)
        assert find_measurements(catalog, {"filters": [{"field": "temperature", "value": "2000mK"}]}) == (
            "001",
        )
        assert (
            find_measurements(catalog, {"filters": [{"field": "alias", "op": "contains", "value": "v23xfh"}]})
            == catalog.ids
        )
        assert describe_data(catalog, limit=1)["next_offset"] == 1


def test_ids_order_and_invalid_selectors(make_catalog):
    cat = make_catalog(3)
    assert cat.select({"file_ids": ["003", "001"]}).ids == ("003", "001")
    assert cat.ids == ("001", "002", "003")
    with pytest.raises(ValidationError):
        Selection(file_ids=[0])
    with pytest.raises(ValidationError):
        Selection(file_ids=["001", "001"])
    with pytest.raises(DomainError):
        cat.record(0)
    with pytest.raises(DomainError):
        cat.select({"file_ids": ["999"]})


def test_metadata_and_arrays_are_independent_snapshots(make_catalog):
    cat = make_catalog(1)
    record = cat.record("001")
    record.conditions.clear()
    assert "temperature" in cat.record("001").conditions
    raw = cat.load("001")
    with pytest.raises(ValueError):
        raw["i16set"][0] = 10
    with pytest.raises(ValueError):
        raw["i16set"].flags.writeable = True
    raw.record.conditions.clear()
    assert "temperature" in cat.load("001").record.conditions


def test_corrections_save_reload_and_source_unchanged(make_catalog, tmp_path):
    cat = make_catalog(2)
    path = cat.record("001").source.path
    before = open(path, "rb").read()
    selected = cat.select({"file_ids": ["001"]})
    cat.set_condition("all", "field", "300mT", reason="correct field")
    cat.correct("001", "rename_alias", old="v23xfh", new="signal")
    cat.correct("001", "set_role", role="measures", aliases=["signal"])
    cat.correct("001", "update_column", alias="signal", fields={"component": "y"})
    cat.correct("001", "set_tags", tags=["checked"])
    cat.correct("001", "update_record", fields={"sample": "new"})
    assert selected.record("001").roles["measures"] == ("v23xfh", "v23yfh")
    destination = tmp_path / "inventory.json"
    assert not destination.exists()
    cat.save(destination)
    loaded = Catalog.open(destination)
    assert loaded.record("001").scalar("field").to("T") == pytest.approx(0.3)
    assert loaded.record("001").column("signal").component == "y"
    assert loaded.record("001").tags == ("checked",)
    assert loaded.record("001").sample == "new"
    assert loaded.load("001")["signal"].tolist() == cat.load("001")["signal"].tolist()
    assert open(path, "rb").read() == before
    count = len(loaded.history)
    loaded.save(destination)
    assert len(Catalog.open(destination).history) == count


def test_batch_correction_is_atomic(make_catalog):
    cat = make_catalog()
    with pytest.raises(DomainError):
        cat.set_condition(["001", "missing"], "field", "3T")
    assert "field" not in cat.record("001").conditions
    assert not cat.history


def test_filename_condition_all_token_regex(make_catalog):
    cat = make_catalog()
    cat.set_condition_from_filename("all", "bias", token=-1)
    assert [r.scalar("bias").to("A") for r in cat.records] == [1e-6, 1e-6]
    cat.set_condition_from_filename("all", "bath", pattern=r"_(?P<value>\d+)K_", unit="K")
    assert [r.scalar("bath").value for r in cat.records] == [2, 4]


def test_cache_refresh_new_ids_and_replay(make_catalog):
    cat = make_catalog(1)
    cat.set_condition("001", "field", "3T")
    path = cat.record("001").source.path
    root = __import__("pathlib").Path(path).parent
    with patch("data_analysis.catalog.read_record", side_effect=AssertionError("Cache not reused")):
        unchanged = Catalog.scan(root, previous=cat)
    assert unchanged.record("001").scalar("field").value == 3
    with open(path, "a") as stream:
        stream.write("200\t5\t10\t15\t5\t2\n")
    with pytest.raises(DomainError, match="refresh"):
        cat.load("001")
    refreshed = Catalog.scan(root, previous=cat)
    assert refreshed.record("001").scalar("field").value == 3
    new = root / "aaa_000_IVT_I16_V23_6K.dat"
    new.write_bytes(open(path, "rb").read())
    again = Catalog.scan(root, previous=refreshed)
    assert again.record("001").source.path == path
    assert again.ids == ("002", "001")


def test_combined_devices_and_history(make_catalog, tmp_path):
    cat = make_catalog(1)
    cat.set_condition("001", "field", "2T")
    combined = Catalog.combine({"A": cat, "B": cat})
    assert combined.ids == ("A:001", "B:001")
    assert combined.select({"filters": [{"field": "device", "value": "B"}]}).ids == ("B:001",)
    assert combined.record("A:001").local_id == "001"
    combined.save(tmp_path / "combined.json")
    assert Catalog.open(tmp_path / "combined.json").ids == combined.ids


def test_import_and_metadata_do_not_import_matplotlib():
    script = "import sys; import data_analysis; import data_analysis.api; assert not any(k.startswith('matplotlib') for k in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("unit,expected", [("s", [0, 20, 60]), ("ms", [0, 20, 60])])
def test_elapsed_time_preserves_units_and_origin(tmp_path, unit, expected):
    path = tmp_path / "dev_001_IVT_I16_V23_2K.dat"
    path.write_text(f"timestamp ({unit})\tmeas_volt_23 (V)\n250\t1\n270\t2\n310\t3\n")
    cat = Catalog.scan(tmp_path)
    raw = cat.load("001")
    assert raw["etime"].tolist() == expected
    assert raw.record.column("etime").unit == unit


def test_blank_sample_does_not_shift_columns_and_bad_rows_report(tmp_path):
    path = tmp_path / "dev_001_IVT_I16_V23_2K.dat"
    path.write_text("set_curr_16 (A)\tmeas_volt_23 (V)\n1\t\n")
    cat = Catalog.scan(tmp_path)
    assert np.isnan(cat.load("001")["v23"][0])
    path.write_text("set_curr_16 (A)\tmeas_volt_23 (V)\n1\t2\t3\n")
    with pytest.raises(DomainError, match="Line 2"):
        Catalog.scan(tmp_path).load("001")


@pytest.mark.parametrize(
    "updates",
    [
        {"id": 1},
        {"roles": {"source": ["missing"]}},
        {"conditions": {"bad": {"kind": "column", "alias": "missing", "unit": "V"}}},
    ],
)
def test_invalid_records_fail(make_catalog, updates):
    record = make_catalog(1).record("001")
    with pytest.raises(ValidationError):
        type(record).model_validate({**record.model_dump(), **updates})


def test_unknown_filter_and_incompatible_correction_fail(make_catalog):
    cat = make_catalog(1)
    with pytest.raises(DomainError):
        cat.select({"filters": [{"field": "temprature", "value": "2K"}]})
    with pytest.raises(ValueError):
        cat.set_condition("001", "temperature", "3A")
    with pytest.raises(ValueError):
        cat.set_condition("001", "subtype", 3)
    cat.set_condition("001", "temperature", 300)
    assert cat.record("001").scalar("temperature").to("K") == 300


def test_failed_save_keeps_previous_snapshot_and_pending_corrections(make_catalog, tmp_path, monkeypatch):
    cat = make_catalog(1)
    destination = cat.save(tmp_path / "inventory.json")
    old = destination.read_bytes()
    cat.set_condition("001", "field", "3T")
    import data_analysis.catalog as module

    original = module._atomic_text

    def fail_manifest(path, text):
        if path == destination:
            raise OSError("simulated failure")
        original(path, text)

    monkeypatch.setattr(module, "_atomic_text", fail_manifest)
    with pytest.raises(OSError):
        cat.save(destination)
    assert destination.read_bytes() == old
    assert "field" not in Catalog.open(destination).record("001").conditions
    assert cat.history
    monkeypatch.setattr(module, "_atomic_text", original)
    cat.save(destination)
    assert Catalog.open(destination).record("001").scalar("field").value == 3


def test_deleted_ids_are_not_reused_after_save(make_catalog, tmp_path):
    from pathlib import Path

    cat = make_catalog(1)
    original = Path(cat.record("001").source.path)
    root = original.parent
    original.unlink()
    missing = Catalog.scan(root, previous=cat)
    missing.save(tmp_path / "inventory.json")
    reopened = Catalog.open(tmp_path / "inventory.json")
    new = root / "dev_002_IVT_I16_V23_2K.dat"
    new.write_text("set_curr_16 (A)\tmeas_volt_23 (V)\n0\t0\n")
    assert Catalog.scan(root, previous=reopened).ids == ("002",)


def test_filename_correction_validates_entire_batch_before_mutation(make_catalog):
    cat = make_catalog(2)
    cat.set_condition("001", "bias", "1A")
    cat.set_condition("002", "bias", "1K")
    count = len(cat.history)
    with pytest.raises(ValueError):
        cat.set_condition_from_filename("all", "bias", token=-1)
    assert len(cat.history) == count
    assert cat.record("001").scalar("bias").to("A") == 1


def test_condition_correction_accepts_id_iterators(make_catalog):
    cat = make_catalog(2)
    cat.set_condition((i for i in cat.ids), "field", "3T")
    assert [r.scalar("field").to("T") for r in cat.records] == [3, 3]
