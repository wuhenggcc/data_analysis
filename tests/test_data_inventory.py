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
    assert len(di.get(condition={"temperature": "40000mK"}).inventory) == 1

    with pytest.raises(KeyError):
        di.get(temperautre="40K")
    with pytest.raises(TypeError, match="incompatible units"):
        di.get(condition={"temperature": "40A"})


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


def test_new_files_remain_marked_after_auto_analysis(tmp_path):
    di, raw, inventory_path = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    di.save_inventory(inventory_path.parent)

    _write_dat(raw / "dev_003_RnnH_I16_V23_1T.dat")
    reloaded = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)

    assert reloaded.inventory["needs_analysis"].tolist() == ["False", "False", "True"]
    new_file_id = reloaded.inventory.loc[2, "file_id"]
    record = reloaded.record(new_file_id)
    assert reloaded.inventory.loc[2, "type"] == "RH"
    assert reloaded.inventory.loc[2, "subtype"] == "RnnH"
    assert record.curve_type == "RH"
    assert record.subtype == "RnnH"
    assert reloaded.inventory.loc[2, "record"] != ""
    assert reloaded.inventory.loc[2, "columns"] != ""

    reloaded.save_inventory(inventory_path.parent)
    unchanged = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)
    assert unchanged.inventory["needs_analysis"].tolist() == ["False", "False", "False"]


def test_modified_files_remain_marked_after_auto_analysis(tmp_path):
    di, raw, inventory_path = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    di.save_inventory(inventory_path.parent)

    (raw / "dev_002_IVgateT_I16_V76(gate)_V23_50K.dat").write_text(
        "timestamp\tset_curr_16 (A)\tret_volt_76 (V)\tmeas_volt_Y_23FH (V)\ttemperature (K)\tfield (T)\n"
        "0\t0\t0\t0\t4\t0\n"
        "1\t0\t0\t0\t4\t0\n",
        encoding="utf-8",
    )
    reloaded = DataInventory.init_from_filedir(raw, inventory_path=inventory_path)

    assert reloaded.inventory["needs_analysis"].tolist() == ["False", "True"]
    changed_file_id = reloaded.inventory.loc[1, "file_id"]
    record = reloaded.record(changed_file_id)
    assert "v23yfh" in record.columns
    assert reloaded.inventory.loc[1, "record"] != ""
    assert reloaded.inventory.loc[1, "columns"] != ""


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


@pytest.mark.parametrize("subtype", ["RnnH", "RnhH"])
def test_rh_like_subtypes_parse_as_rh_type(tmp_path, subtype):
    di, _, _ = _inventory(tmp_path, [f"dev_001_{subtype}_I16_V23_1T"])
    file_id = di.inventory.loc[0, "file_id"]
    record = di.record(file_id)

    assert di.inventory.loc[0, "type"] == "RH"
    assert di.inventory.loc[0, "subtype"] == subtype
    assert record.curve_type == "RH"
    assert record.subtype == subtype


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
    assert not changelog.exists()
    di.save_inventory(inventory_path.parent)
    events = [json.loads(line) for line in changelog.read_text(encoding="utf-8").splitlines()]
    assert {event["operation"] for event in events} >= {
        "set_condition",
        "rename_alias",
        "set_role",
        "set_column_field",
        "set_record_tag",
    }
    assert all(event["raw_unchanged"] is True for event in events)


def test_record_metadata_edits_update_inventory_and_record(tmp_path):
    di, _, inventory_path = _inventory(
        tmp_path,
        [
            "dev_001_IVgateT_I16_V76(gate)_V23_40K",
            "dev_002_IVgateT_I16_V76(gate)_V23_50K",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()

    di.set_record_field(file_ids, "subtype", "RnnH", reason="wrong type when recording data")
    di.set_record_field(file_ids[0], "type", "RH", reason="wrong type when recording data")

    assert di.inventory["subtype"].tolist() == ["RnnH", "RnnH"]
    for file_id in file_ids:
        assert di.record(file_id).subtype == "RnnH"
    assert di.inventory.loc[0, "type"] == "RH"
    assert di.record(file_ids[0]).curve_type == "RH"

    di.save_inventory(inventory_path.parent)
    reloaded = DataInventory.from_json(inventory_path)
    assert reloaded.inventory["subtype"].tolist() == ["RnnH", "RnnH"]
    assert reloaded.record(file_ids[0]).subtype == "RnnH"
    assert reloaded.inventory.loc[0, "type"] == "RH"
    assert reloaded.record(file_ids[0]).curve_type == "RH"


def test_set_condition_rejects_metadata_fields(tmp_path):
    di, _, _ = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    file_id = di.inventory.loc[0, "file_id"]

    with pytest.raises(KeyError, match="set_record_field"):
        di.set_condition(file_id, "subtype", "RnnH")


def test_changelog_is_deferred_until_save_and_not_duplicated(tmp_path):
    di, _, inventory_path = _inventory(tmp_path, ["dev_001_IVgateT_I16_V76(gate)_V23_40K"])
    file_id = di.inventory.loc[0, "file_id"]
    changelog = inventory_path.parent / "data_inventory_changelog.jsonl"

    di.set_record_field(file_id, "subtype", "RnnH", reason="wrong type when recording data")
    assert not changelog.exists()

    di.save_inventory(inventory_path.parent)
    first_events = changelog.read_text(encoding="utf-8").splitlines()
    assert len(first_events) == 1
    event = json.loads(first_events[0])
    assert event["operation"] == "set_record_field"
    assert event["path"] == "subtype"
    assert event["old_value"] == "IVgateT"
    assert event["new_value"] == "RnnH"

    di.save_inventory(inventory_path.parent)
    second_events = changelog.read_text(encoding="utf-8").splitlines()
    assert second_events == first_events


@pytest.mark.parametrize(
    ("filename", "temperature", "field"),
    [
        ("dev_001_IVgateT_I16_V76(gate)_V23_t10_f10m", "10", "10m"),
        ("dev_002_IVgateT_I16_V76(gate)_V23_t10K_f-3", "10", "-3"),
        ("dev_003_IVgateT_I16_V76(gate)_V23_300K_f-3T", "300", "-3"),
        ("dev_004_IVgateT_I16_V76(gate)_V23_300K_1T", "300", "1"),
        ("dev_005_IVgateT_I16_V76(gate)_V23_t-5_1mT", "-5", "1m"),
        ("dev_006_IVgateT_I16_V76(gate)_V23_t300m_f200m", "300m", "200m"),
        ("dev_007_IVgateT_I16_V76(gate)_V23_t300mK_f20uT", "300m", "20u"),
        ("dev_008_IVgateT_I16_V76(gate)_V23_300mK_f-2.5m", "300m", "-2.5m"),
        ("dev_009_IVgateT_I16_V76(gate)_V23_t-2.5u_20uT", "-2.5u", "20u"),
        ("dev_010_IVgateT_I16_V76(gate)_V23_2kK_f20u", "2k", "20u"),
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


@pytest.mark.parametrize("prefix", ["m", "u", "n", "p", "k", "a"])
def test_si_prefixed_filename_conditions_load_and_filter(tmp_path, prefix):
    from data_analysis.quantity import PhysNum

    temperature = f"t300{prefix}" + ("K" if prefix == "k" else "")
    filename = f"dev_001_IVgateT_I16_V76(gate)_V23_{temperature}_f20{prefix}"
    di, _, _ = _inventory(tmp_path, [filename])
    record = di.record("001")

    assert record.conditions["temperature"].value == f"300{prefix}"
    assert record.conditions["field"].value == f"20{prefix}"
    assert record.conditions["temperature"].unit == "K"
    assert record.conditions["field"].unit == "T"
    assert record.conditions["temperature_measured"].alias == "tmeas"
    assert record.conditions["field_measured"].alias == "fmeas"

    ds = DataSet.from_inventory(di)
    assert str(ds.ds.loc[0, "temperature"].scale) == prefix
    assert str(ds.ds.loc[0, "field"].scale) == prefix
    for key, value, unit in (("temperature", "300", "K"), ("field", "20", "T")):
        numeric_value = PhysNum.from_str(value + prefix).rvalue
        query = f"{numeric_value:.20f}{unit}"
        assert di.get(condition={key: query}).inventory["file_id"].tolist() == ["001"]
        assert ds.get(**{key: query}).ds["file_id"].tolist() == ["001"]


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


def test_set_condition_from_filename_token_and_regex_persist(tmp_path):
    di, _, inventory_path = _inventory(
        tmp_path,
        [
            "NANE35_064_IVnhG_V76_I16_V23_V35_10K_10u",
            "NANE35_065_IVnhG_V76_I16_V23_V35_10K_-10_f-12",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()

    di.set_condition(file_ids[0], "bottom_gate", "-3", unit="V", reason="manual correction")
    di.set_condition_from_filename(file_ids[0], "current", token=-1, unit="A", reason="current token")
    di.set_condition_from_filename(file_ids[1], "gate", token=-2, unit="V", reason="gate token")
    di.set_condition_from_filename(
        file_ids[1],
        "bottom_gate",
        pattern=r"_(?P<value>-?\d+)_f-12$",
        unit="V",
        reason="bottom gate token",
    )

    assert di.record(file_ids[0]).conditions["current"].value == "10u"
    assert di.record(file_ids[0]).conditions["bottom_gate"].value == "-3"
    assert di.record(file_ids[1]).conditions["gate"].value == "-10"
    assert di.record(file_ids[1]).conditions["bottom_gate"].value == "-10"
    assert len(di.get(condition={"bottom_gate": {"value": "-10", "unit": "V"}}).inventory) == 1

    di.save_inventory(inventory_path.parent)
    reloaded = DataInventory.from_json(inventory_path)
    assert reloaded.record(file_ids[0]).conditions["current"].value == "10u"
    assert reloaded.record(file_ids[1]).conditions["bottom_gate"].unit == "V"


def test_set_condition_from_filename_parses_unit_suffixed_tokens(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "NANE35_045_IVnnH_I89_V23_V35_V76_5K_ac1mA",
            "NANE35_046_IVnnH_I89_V23_V35_V76_5K_dc-2uA",
            "NANE35_047_IVnnH_I89_V23_V35_V76_5K_17.77Hz",
            "NANE35_048_IVnnH_I89_V23_V35_V76_5K_1.5kHz",
            "NANE35_049_IVnnH_I89_V23_V35_V76_5K_10u",
            "NANE35_050_IVnnH_I89_V23_V35_V76_5K_freq17Hz",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()

    di.set_condition_from_filename(file_ids[0], "current", token=-1)
    di.set_condition_from_filename(file_ids[1], "current", token=-1)
    di.set_condition_from_filename(file_ids[2], "frequency", token=-1)
    di.set_condition_from_filename(file_ids[3], "frequency", token=-1)
    di.set_condition_from_filename(file_ids[4], "current", token=-1, unit="A")
    di.set_condition_from_filename(
        file_ids[5],
        "frequency",
        pattern=r"freq(?P<value>\d+)(?P<unit>Hz)$",
    )

    assert di.record(file_ids[0]).conditions["current"].value == "1m"
    assert di.record(file_ids[0]).conditions["current"].unit == "A"
    assert di.record(file_ids[1]).conditions["current"].value == "-2u"
    assert di.record(file_ids[1]).conditions["current"].unit == "A"
    assert di.record(file_ids[2]).conditions["frequency"].value == "17.77"
    assert di.record(file_ids[2]).conditions["frequency"].unit == "Hz"
    assert di.record(file_ids[3]).conditions["frequency"].value == "1.5k"
    assert di.record(file_ids[3]).conditions["frequency"].unit == "Hz"
    assert di.record(file_ids[4]).conditions["current"].value == "10u"
    assert di.record(file_ids[4]).conditions["current"].unit == "A"
    assert di.record(file_ids[5]).conditions["frequency"].value == "17"
    assert di.record(file_ids[5]).conditions["frequency"].unit == "Hz"


def test_set_condition_from_filename_validates_extraction(tmp_path):
    di, _, _ = _inventory(tmp_path, ["NANE35_064_IVnhG_V76_I16_V23_V35_10K_10u"])
    file_id = di.inventory.loc[0, "file_id"]

    with pytest.raises(ValueError, match="exactly one"):
        di.set_condition_from_filename(file_id, "current")
    with pytest.raises(ValueError, match="named value group"):
        di.set_condition_from_filename(file_id, "current", pattern=r"_(10u)$")
    with pytest.raises(ValueError, match="did not match"):
        di.set_condition_from_filename(file_id, "current", pattern=r"(?P<value>missing)")
    with pytest.raises(IndexError, match="token"):
        di.set_condition_from_filename(file_id, "current", token=99)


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


def test_dataset_from_inventory_exports_custom_scalar_conditions(tmp_path):
    di, _, _ = _inventory(tmp_path, ["NANE35_064_IVnhG_V76_I16_V23_V35_10K_-10_f-12"])
    file_id = di.inventory.loc[0, "file_id"]
    di.set_condition_from_filename(file_id, "bottom_gate", token=-2, unit="V")
    di.set_condition(file_id, "gate", "-2.5", unit="V")

    ds = DataSet.from_inventory(di)

    assert "bottom_gate" in ds.ds.columns
    assert "gate" in ds.ds.columns
    assert ds.ds.loc[0, "bottom_gate"].value == -10
    assert ds.ds.loc[0, "gate"].value == -2.5
    assert ds.meta["units"]["bottom_gate"] == "V"
    assert ds.meta["units"]["gate"] == "V"
    assert ds.meta["units"]["temperature"] == "K"
    assert ds.meta["units"]["field"] == "T"


def test_dataset_from_inventory_exports_unit_suffixed_filename_conditions(tmp_path):
    di, _, _ = _inventory(
        tmp_path,
        [
            "NANE35_045_IVnnH_I89_V23_V35_V76_5K_ac1mA",
            "NANE35_047_IVnnH_I89_V23_V35_V76_5K_17.77Hz",
        ],
    )
    file_ids = di.inventory["file_id"].tolist()
    di.set_condition_from_filename(file_ids[0], "current", token=-1)
    di.set_condition_from_filename(file_ids[1], "frequency", token=-1)

    ds = DataSet.from_inventory(di)

    assert ds.ds.loc[0, "current"].value == 1
    assert str(ds.ds.loc[0, "current"].scale) == "m"
    assert ds.ds.loc[1, "frequency"].value == 17.77
    assert ds.meta["units"]["current"] == "A"
    assert ds.meta["units"]["frequency"] == "Hz"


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
