import json

import pytest

from data_analysis import DataInventory


def _write_dat(path):
    path.write_text(
        "timestamp\tset_curr_16 (A)\tret_volt_76 (V)\tmeas_volt_X_23FH (V)\ttemperature (K)\n"
        "0\t0\t0\t0\t4\n",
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
    assert len(di.get(condition={"temperature": "temp"}).inventory) == 2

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
