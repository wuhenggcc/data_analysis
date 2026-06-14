import json

import pytest

from data_analysis import DataInventory, DataSet


def _write_dat(path):
    path.write_text(
        "timestamp\tset_curr_16 (A)\tret_volt_76 (V)\tmeas_volt_X_23FH (V)\ttemperature (K)\tfield (T)\n"
        "0\t0\t0\t0\t4\t0\n",
        encoding="utf-8",
    )


def _inventory(tmp_path, filenames):
    raw = tmp_path / "raw_data"
    raw.mkdir(parents=True)
    for filename in filenames:
        _write_dat(raw / f"{filename}.dat")
    inventory_path = tmp_path / "data_inventory" / "data_inventory.json"
    di = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)
    di.analyze_filename()
    return di, raw, inventory_path


def test_strict_get_and_record_filters(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_RH_I16_V23_10uA",
        ],
    )

    assert len(di.get(subtype="IVgateT").inventory) == 1
    assert len(di.get(has="RH").inventory) == 1
    assert len(di.get(has_alias="v23xfh").inventory) == 2
    assert len(di.get(has_measure="v23xfh").inventory) == 2
    assert len(di.get(has_role=("gate_return", "v76ret")).inventory) == 1
    assert len(di.get(condition={"temperature": "40K"}).inventory) == 1

    with pytest.raises(KeyError):
        di.get(temperautre="40K")


def test_stable_file_ids_append_without_shifting(tmp_path):
    di, raw, inventory_path = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    first_ids = di.inventory["file_id"].tolist()
    assert first_ids == ["001", "002"]
    di.save_inventory(inventory_path.parent)

    _write_dat(raw / "dev_000_IVgateT_I16_V76(gate)_V23_30K.dat")
    reloaded = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)

    assert reloaded.inventory["file_id"].tolist() == ["001", "002", "003"]
    assert reloaded.inventory.loc[0, "filename"] == "dev_001_IVgateT_I16_V76(gate)_V23_40K"
    assert reloaded.inventory.loc[2, "filename"] == "dev_000_IVgateT_I16_V76(gate)_V23_30K"


def test_legacy_saved_file_ids_are_preserved(tmp_path):
    di, raw, inventory_path = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    di.save_inventory(inventory_path.parent)
    rows = [
        json.loads(line)
        for line in inventory_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["file_id"] = "legacyhash123"
    rows[0]["local_file_id"] = ""
    inventory_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    _write_dat(raw / "dev_002_IVgateT_I16_V76(gate)_V23_50K.dat")
    reloaded = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)

    assert reloaded.inventory["file_id"].tolist() == ["legacyhash123", "001"]


def test_record_edits_are_record_only_and_changeloged(tmp_path):
    di, raw, inventory_path = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    di.save_inventory(inventory_path.parent)
    file_id = di.inventory.loc[0, "file_id"]
    raw_before = (raw / "dev_001_IVgateT_I16_V76(gate)_V23_40K.dat").read_text(encoding="utf-8")

    di.set_condition(file_id, "field", "-8", unit="T", reason="missing header field")
    di.rename_alias(file_id, "v23xfh", "v23yfh", reason="raw header typo")
    di.add_role_alias(file_id, "measures", "v23yfh", reason="make measure explicit")
    di.remove_role_alias(file_id, "measures", "v23xfh", reason="alias renamed")
    di.set_column_field(file_id, "v23yfh", "component", "y", reason="alias renamed")
    di.set_record_tag(file_id, "checked", reason="manual review")

    record = di.record(file_id)
    assert record.conditions["field"].value == "-8"
    assert record.conditions["field"].unit == "T"
    assert "v23yfh" in record.columns
    assert "v23yfh" in record.roles["measures"]
    assert record.columns["v23yfh"]["component"] == "y"
    assert "checked" in record.tags
    assert (raw / "dev_001_IVgateT_I16_V76(gate)_V23_40K.dat").read_text(encoding="utf-8") == raw_before

    changelog = inventory_path.parent / "data_inventory_changelog.jsonl"
    events = [json.loads(line) for line in changelog.read_text(encoding="utf-8").splitlines()]
    assert {event["operation"] for event in events} >= {
        "set_condition",
        "rename_alias",
        "set_role",
        "set_column_field",
        "set_record_tag",
    }
    assert all(event["raw_unchanged"] is True for event in events)


@pytest.mark.parametrize(
    ("filename", "temperature", "field"),
    [
        ("dev_001_IVgateT_I16_V76(gate)_V23_t10_f10m", "10", "10m"),
        ("dev_002_IVgateT_I16_V76(gate)_V23_t10K_f-3", "10", "-3"),
        ("dev_003_IVgateT_I16_V76(gate)_V23_300K_f-3T", "300", "-3"),
        ("dev_004_IVgateT_I16_V76(gate)_V23_300K_1T", "300", "1"),
        ("dev_005_IVgateT_I16_V76(gate)_V23_t-5_1mT", "-5", "1m"),
    ],
)
def test_filename_conditions_are_separate_from_measured_header_columns(tmp_path, filename, temperature, field):
    di, _, _ = _inventory(tmp_path, [filename])
    file_id = di.inventory.loc[0, "file_id"]
    record = di.record(file_id)

    assert record.columns["tmeas"]["kind"] == "temperature_measured"
    assert record.columns["fmeas"]["kind"] == "field_measured"
    assert record.roles["temperature_measured"] == ["tmeas"]
    assert record.roles["field_measured"] == ["fmeas"]
    assert record.conditions["temperature"].kind == "scalar"
    assert record.conditions["temperature"].value == temperature
    assert record.conditions["temperature"].unit == "K"
    assert record.conditions["field"].kind == "scalar"
    assert record.conditions["field"].value == field
    assert record.conditions["field"].unit == "T"
    assert record.conditions["temperature_measured"].alias == "tmeas"
    assert record.conditions["field_measured"].alias == "fmeas"


def test_dataset_uses_filename_temperature_and_field_conditions(tmp_path):
    di, _, _ = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_t10_f10m"])

    ds = DataSet.from_inventory(di)

    assert ds.ds.loc[0, "temperature"].value == 10
    assert ds.ds.loc[0, "field"].value == 10
    assert str(ds.ds.loc[0, "field"].scale) == "m"
    assert ds.ds.loc[0, "idx_temperature"] == 4
    assert ds.ds.loc[0, "idx_field"] == 5


def test_record_helpers_accept_single_and_iterable_file_ids(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()

    di.set_condition(file_ids[0], "field", "-8", unit="T")
    di.set_condition(file_ids, "current", "10u", unit="A")
    di.set_role(file_ids, "extra_measure", ["v23xfh"])
    di.set_column_field(file_ids, "v23xfh", "component", "x")
    di.set_record_tag(file_ids, "checked")

    assert di.record(file_ids[0]).conditions["field"].value == "-8"
    for file_id in file_ids:
        record = di.record(file_id)
        assert record.conditions["current"].value == "10u"
        assert record.roles["extra_measure"] == ["v23xfh"]
        assert record.columns["v23xfh"]["component"] == "x"
        assert "checked" in record.tags


def test_analyze_filename_accepts_file_ids_not_positions(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_RH_I16_V23_10uA",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()
    di.inventory.loc[:, "type"] = ""

    di.analyze_filename(file_ids[1])
    assert di.inventory.loc[di.inventory["file_id"] == file_ids[0], "type"].item() == ""
    assert di.inventory.loc[di.inventory["file_id"] == file_ids[1], "type"].item() == "RH"

    di.analyze_filename(file_ids)
    assert di.inventory["type"].tolist() == ["IV", "RH"]


def test_dataset_from_inventory_derives_runtime_compatibility_columns(tmp_path):
    di, _, _ = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    file_id = di.inventory.loc[0, "file_id"]
    di.set_condition(file_id, "field", "-8", unit="T")

    ds = DataSet.from_inventory(di)

    assert ds.ds.loc[0, "source"] == "16"
    assert ds.ds.loc[0, "source_alias"] == "i16set"
    assert ds.ds.loc[0, "gate_alias"] == "v76ret"
    assert ds.ds.loc[0, "measure_1"] == "23"
    assert ds.ds.loc[0, "measure_1_alias"] == "v23xfh"
    assert ds.ds.loc[0, "idx_source"] == 1
    assert ds.ds.loc[0, "idx_measure_1"] == 3
    assert ds.ds.loc[0, "idx_temperature"] == 4
    assert ds.ds.loc[0, "idx_field"] == 5
    assert ds.ds.loc[0, "field"].rvalue == -8
    assert ds.meta["units"]["field"] == "T"


def test_dataset_from_inventory_applies_record_alias_edits_to_rawdata(tmp_path):
    di, _, _ = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    file_id = di.inventory.loc[0, "file_id"]
    di.rename_alias(file_id, "v23xfh", "v23yfh", reason="test correction")

    ds = DataSet.from_inventory(di)
    raw = ds.ds.loc[0, "data"]

    assert ds.ds.loc[0, "measure_1_alias"] == "v23yfh"
    assert "v23yfh" in raw.columns["alias"].values
    assert raw._resolve_col("v23yfh") == 3
    with pytest.raises(KeyError):
        raw._resolve_col("v23xfh")


def test_dataset_helpers_accept_single_and_iterable_file_ids(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    ds = DataSet.from_inventory(di)
    file_ids = ds.ds["file_id"].tolist()

    ds.set_labels(file_ids[0], ["first"])
    ds.set_colors(file_ids, ["red", "blue"])
    ds.create_tag(file_ids, ["a", "b"])
    ds.create_labels("field", file_ids=file_ids)

    assert ds.ds.loc[ds.ds["file_id"] == file_ids[0], "color"].item() == "red"
    assert ds.ds.loc[ds.ds["file_id"] == file_ids[1], "color"].item() == "blue"
    assert ds.ds.loc[ds.ds["file_id"] == file_ids[1], "tag"].item() == "b"
    assert len(ds.drop(file_ids[0]).ds) == 1


def test_multi_inventory_namespaces_file_ids_and_filters(tmp_path):
    device_a = tmp_path / "device_a"
    device_b = tmp_path / "device_b"
    di_a, _, path_a = _inventory(device_a, ["devA_001_IVgateT_I16_V76(gate)_V23_40K"])
    di_b, _, path_b = _inventory(device_b, ["devB_001_RH_I16_V23_10uA"])
    di_a.save_inventory(path_a.parent)
    di_b.save_inventory(path_b.parent)

    combined = DataInventory.from_jsons({"devA": path_a, "devB": path_b})

    assert combined.inventory["file_id"].tolist() == ["devA:001", "devB:001"]
    assert combined.inventory["local_file_id"].tolist() == ["001", "001"]
    assert combined.get(has_measure="v23xfh").inventory["file_id"].tolist() == ["devA:001", "devB:001"]
    assert combined.get(device="devA").inventory["file_id"].tolist() == ["devA:001"]
