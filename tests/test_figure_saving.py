import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _raw():
    return RawData(pd.DataFrame({
        "current (A)": [0, 1],
        "voltage (V)": [0, 1],
    }))


def test_dataset_save_fig_closes_and_releases_figure(tmp_path):
    ds = DataSet(pd.DataFrame({"file_id": ["001"], "data": [_raw()]}))
    fig, _ = ds.show("001", "current", "voltage")
    figure_number = fig.number

    ds.save_fig(tmp_path, "curve", dpi=50)

    assert (tmp_path / "curve.png").exists()
    assert figure_number not in plt.get_fignums()
    assert ds.fig is None


def test_dataset_save_fig_closes_after_saving_multiple_formats(tmp_path):
    ds = DataSet(pd.DataFrame({"file_id": ["001"], "data": [_raw()]}))
    fig, _ = ds.show("001", "current", "voltage")

    ds.save_fig(tmp_path, "curve", fig_type=[0, 1], dpi=50)

    assert (tmp_path / "curve.png").exists()
    assert (tmp_path / "curve.pdf").exists()
    assert fig.number not in plt.get_fignums()


def test_dataset_save_fig_can_keep_figure_open(tmp_path):
    ds = DataSet(pd.DataFrame({"file_id": ["001"], "data": [_raw()]}))
    fig, _ = ds.show("001", "current", "voltage")

    ds.save_fig(tmp_path, "curve", dpi=50, close=False)

    assert fig.number in plt.get_fignums()
    assert ds.fig is fig
    plt.close(fig)


def test_dataset_save_fig_closes_when_export_fails(tmp_path):
    ds = DataSet(pd.DataFrame({"file_id": ["001"], "data": [_raw()]}))
    fig, _ = ds.show("001", "current", "voltage")

    with pytest.raises(IndexError):
        ds.save_fig(tmp_path, "curve", fig_type=99, dpi=50)

    assert fig.number not in plt.get_fignums()
    assert ds.fig is None


def test_rawdata_save_fig_uses_same_lifecycle(tmp_path):
    raw = _raw()
    fig, _ = raw.show("current", "voltage")

    raw.save_fig(tmp_path, "raw_curve", dpi=50)

    assert (tmp_path / "raw_curve.png").exists()
    assert fig.number not in plt.get_fignums()
    assert raw.fig is None
