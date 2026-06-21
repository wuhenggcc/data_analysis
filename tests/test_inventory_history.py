import json

import pytest

from data_analysis import DataInventory


def _write_dat(path, measure="X"):
    path.write_text(
        "timestamp\tset_curr_16 (A)\tret_volt_76 (V)\t"
        f"meas_volt_{measure}_23FH (V)\ttemperature (K)\tfield (T)\n"
        "0\t0\t0\t0\t4\t0\n",
        encoding="utf-8",
    )


def _inventory(tmp_path, count=1):
    raw = tmp_path / "raw_data"
    raw.mkdir(parents=True)
    for number in range(1, count + 1):
        _write_dat(raw / f"dev_{number:03d}_IVnnT_I16_V76_V23_10K.dat")
    path = tmp_path / "data_inventory" / "data_inventory.json"
    di = DataInventory.init_from_filedir(raw, inventory_path=path)
    di.analyze_filename(load_history=False)
    di.save_inventory(path.parent)
    return di, raw, path


def test_analyze_filename_replays_all_edit_operations(tmp_path):
    di, _, path = _inventory(tmp_path)
    file_id = "001"
    di.rename_alias(file_id, "v23xfh", "signal", reason="alias")
    di.set_condition(file_id, "bottom_gate", "-10", unit="V", reason="condition")
    di.set_role(file_id, "measures", ["signal"], reason="replace role")
    di.add_role_alias(file_id, "comparison", "signal", reason="add role")
    di.remove_role_alias(file_id, "comparison", "signal", reason="remove role")
    di.set_column_field(file_id, "signal", "channel", "99", reason="column")
    di.set_record_field(file_id, "sample", "corrected", reason="sample")
    di.set_record_field(file_id, "order", "777", reason="order")
    di.set_record_field(file_id, "type", "RH", reason="type")
    di.set_record_field(file_id, "subtype", "RnnH", reason="subtype")
    di.set_record_tag(file_id, "reviewed", reason="tag")
    di.save_inventory(path.parent)
    event_count = len(path.with_name("data_inventory_changelog.jsonl").read_text(encoding="utf-8").splitlines())

    di.analyze_filename()
    record = di.record(file_id)

    assert "signal" in record.columns and "v23xfh" not in record.columns
    assert record.columns["signal"]["channel"] == "99"
    assert record.conditions["bottom_gate"].value == "-10"
    assert record.roles["measures"] == ["signal"]
    assert record.roles["comparison"] == []
    assert (record.sample, record.order, record.curve_type, record.subtype) == (
        "corrected", "777", "RH", "RnnH",
    )
    assert record.tags == ["10K", "reviewed"]
    assert di.inventory.loc[0, ["order", "type", "subtype", "tag"]].tolist() == [
        "777", "RH", "RnnH", "reviewed",
    ]
    assert di._pending_changelog == []
    di.save_inventory(path.parent)
    assert len(path.with_name("data_inventory_changelog.jsonl").read_text(encoding="utf-8").splitlines()) == event_count


def test_analyze_filename_can_skip_history_and_replays_only_selected_files(tmp_path):
    di, _, path = _inventory(tmp_path, count=2)
    di.set_condition(["001", "002"], "gate", "-10", unit="V")
    di.save_inventory(path.parent)

    di.analyze_filename("001", load_history=False)
    assert "gate" not in di.record("001").conditions
    assert di.record("002").conditions["gate"].value == "-10"

    di.analyze_filename("001")
    assert di.record("001").conditions["gate"].value == "-10"


def test_saved_then_pending_history_replays_in_order_without_duplication(tmp_path):
    di, _, path = _inventory(tmp_path)
    di.set_condition("001", "gate", "-5", unit="V")
    di.save_inventory(path.parent)
    di.set_condition("001", "gate", "-10", unit="V")
    pending = list(di._pending_changelog)

    di.analyze_filename()

    assert di.record("001").conditions["gate"].value == "-10"
    assert di._pending_changelog == pending


def test_history_prefers_relpath_and_reports_bad_events(tmp_path):
    di, _, path = _inventory(tmp_path)
    di.set_condition("001", "gate", "-8", unit="V")
    di.save_inventory(path.parent)
    history = path.with_name("data_inventory_changelog.jsonl")
    events = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
    events[0]["file_id"] = "999"
    history.write_text(
        "{bad json\n"
        + json.dumps({"operation": "unknown", "file_id": "001", "relpath": "", "path": "x"})
        + "\n"
        + "\n".join(json.dumps(event) for event in events)
        + "\n",
        encoding="utf-8",
    )

    with pytest.warns(RuntimeWarning):
        di.analyze_filename()

    assert di.record("001").conditions["gate"].value == "-8"
    assert len(di.history_replay_errors) == 2


def test_analyze_changed_replays_saved_corrections(tmp_path):
    di, raw, path = _inventory(tmp_path)
    di.rename_alias("001", "v23xfh", "signal")
    di.save_inventory(path.parent)
    target = raw / "dev_001_IVnnT_I16_V76_V23_10K.dat"
    _write_dat(target)
    target.write_text(target.read_text(encoding="utf-8") + "1\t0\t0\t0\t4\t0\n", encoding="utf-8")

    reloaded = DataInventory.init_from_filedir(raw, inventory_path=path)

    record = reloaded.record("001")
    assert "signal" in record.columns
    assert "v23xfh" not in record.columns
