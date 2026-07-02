from types import SimpleNamespace

import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _raw(*channels, record=None):
    columns = {
        f"meas_volt_{channel} (mV)": [1, 2]
        for channel in channels
    }
    return RawData(pd.DataFrame(columns), record=record)


def test_rawdata_measures_prefers_inventory_roles_and_returns_a_copy():
    record = SimpleNamespace(
        roles={"measures": ["v35y", "v23x", "v35y", ""]},
        columns={},
    )
    raw = _raw("23", "35", record=record)

    measures = raw.measures
    measures.append("changed")

    assert raw.measures == ["v35y", "v23x"]


def test_rawdata_measures_infers_voltage_measure_aliases_without_record():
    raw = RawData(pd.DataFrame({
        "meas_volt_23 (mV)": [1, 2],
        "set_current_16 (uA)": [1, 1],
        "meas_volt_x_35sh (mV)": [3, 4],
    }))

    assert raw.measures == ["v23", "v35xsh"]


def test_dataset_measure_properties_support_heterogeneous_rows():
    data_set = DataSet(pd.DataFrame({
        "file_id": ["001", "002"],
        "measure_10_alias": ["v35x", ""],
        "measure_2_alias": ["v23y", "v23y"],
        "measure_1_alias": ["v23x", "v76x"],
        "source_alias": ["i16set", "i16set"],
        "gate_alias": ["v35ret", "v35ret"],
    }))

    assert data_set.measures_for("001") == ["v23x", "v23y", "v35x"]
    assert data_set.measures_for("002") == ["v76x", "v23y"]
    assert data_set.measures == ["v23x", "v23y", "v35x", "v76x"]
    assert data_set.common_measures == ["v23y"]


def test_dataset_measures_falls_back_to_row_rawdata():
    data_set = DataSet(pd.DataFrame({
        "file_id": ["001", "002"],
        "data": [_raw("23", "35"), _raw("35", "76")],
    }))

    assert data_set.measures_for("001") == ["v23", "v35"]
    assert data_set.measures == ["v23", "v35", "v76"]
    assert data_set.common_measures == ["v35"]


def test_empty_dataset_has_no_measures():
    data_set = DataSet(pd.DataFrame(columns=["file_id", "data"]))

    assert data_set.measures == []
    assert data_set.common_measures == []
