import pandas as pd
import pytest

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData
from data_analysis.quantity import PhysNum


def _dataset():
    metadata = DataSet._init_meta()
    raw_a = RawData(pd.DataFrame({"meas_volt_23 (V)": [1, 2]}))
    raw_b = RawData(pd.DataFrame({"meas_volt_23 (V)": [3, 4]}))
    data = pd.DataFrame({
        "file_id": ["001", "002"],
        "filename": ["NANE35_001_IVnnT_[raw]_10K", "NANE35_002_IVnnT_20K"],
        "subtype": ["IVnnT", "IVnnT"],
        "temperature": [PhysNum.from_str("10"), PhysNum.from_str("20")],
        "current": [PhysNum.from_str("1m"), PhysNum.from_str("2m")],
        "data": [raw_a, raw_b],
    })
    return DataSet(data, metadata)


def test_get_returns_dataset_and_matches_physical_values():
    ds = _dataset()

    assert ds.get(temperature="10K").ds["file_id"].tolist() == ["001"]
    assert ds.get(temperature="10000mK").ds["file_id"].tolist() == ["001"]
    assert ds.get(temperature=10).ds["file_id"].tolist() == ["001"]
    assert ds.get(temperature=PhysNum.from_str("10")).ds["file_id"].tolist() == ["001"]
    assert ds.get(current="1mA").ds["file_id"].tolist() == ["001"]
    assert ds.get(current="0A").ds.empty


def test_get_combines_filters_and_returns_empty_dataset():
    ds = _dataset()

    selected = ds.get(temperature="10K", subtype="IVnnT")
    empty = ds.get(temperature="10K", subtype="RH")

    assert selected.ds["file_id"].tolist() == ["001"]
    assert empty.ds.empty
    assert isinstance(empty, DataSet)


def test_get_has_matches_literal_filename_substring_and_combines_filters():
    ds = _dataset()

    literal = ds.get(has="[raw]")
    combined = ds.get(has="001_IVnnT", temperature="10K")

    assert literal.ds["file_id"].tolist() == ["001"]
    assert combined.ds["file_id"].tolist() == ["001"]
    assert ds.get(has="ivnnt").ds.empty


def test_get_has_ignores_missing_filenames():
    ds = _dataset()
    ds.ds.loc[0, "filename"] = None

    assert ds.get(has="IVnnT").ds["file_id"].tolist() == ["002"]


def test_get_has_requires_filename_column():
    ds = DataSet(pd.DataFrame({"file_id": ["001"]}))

    with pytest.raises(KeyError, match="requires a 'filename' column"):
        ds.get(has="IV")


def test_get_uses_current_dataset_values_after_edit():
    ds = _dataset()
    ds.set_info("temperature", "002", "10")

    assert ds.get(temperature="10K").ds["file_id"].tolist() == ["001", "002"]


def test_get_is_strict_and_rejects_incompatible_units():
    ds = _dataset()

    with pytest.raises(KeyError, match="temperautre"):
        ds.get(temperautre="10K")
    with pytest.raises(TypeError, match="incompatible units"):
        ds.get(temperature="10A")


def test_get_copies_metadata_and_rawdata():
    ds = _dataset()

    selected = ds.get(file_id="001")
    selected.meta["units"]["temperature"] = "mK"
    selected.ds.loc[0, "subtype"] = "changed"

    assert ds.meta["units"]["temperature"] == "K"
    assert ds.ds.loc[0, "subtype"] == "IVnnT"
    assert selected.ds.loc[0, "data"] is not ds.ds.loc[0, "data"]
    pd.testing.assert_frame_equal(selected.ds.loc[0, "data"].data, ds.ds.loc[0, "data"].data)


def test_get_works_for_filepath_dataset_without_inventory(tmp_path):
    (tmp_path / "sample.dat").write_text(
        "meas_volt_23 (V)\n1\n2\n",
        encoding="utf-8",
    )
    ds = DataSet.from_filepath(tmp_path)

    selected = ds.get(filename="sample")

    assert selected.ds["filename"].tolist() == ["sample"]


def test_select_preserves_requested_order_and_copies_rawdata():
    ds = _dataset()

    selected = ds.select(["002", "001"])

    assert selected.ds.index.tolist() == [0, 1]
    assert selected.ds["file_id"].tolist() == ["002", "001"]
    assert selected.ds.loc[0, "data"] is not ds.ds.loc[1, "data"]
    pd.testing.assert_frame_equal(selected.ds.loc[0, "data"].data, ds.ds.loc[1, "data"].data)
    selected.meta["units"]["temperature"] = "mK"
    assert ds.meta["units"]["temperature"] == "K"


def test_drop_preserves_dataset_order_and_supports_all():
    ds = _dataset()

    assert ds.drop("001").ds["file_id"].tolist() == ["002"]
    assert ds.drop("all").ds.empty
    assert ds.select("all").ds["file_id"].tolist() == ["001", "002"]


def test_select_and_drop_reject_missing_ids_and_del_row_delegates():
    ds = _dataset()

    with pytest.raises(KeyError, match="003"):
        ds.select("003")
    with pytest.raises(KeyError, match="003"):
        ds.drop("003")
    assert ds.del_row("001").ds["file_id"].tolist() == ["002"]
    assert ds.del_row("002", inverse=True).ds["file_id"].tolist() == ["002"]
