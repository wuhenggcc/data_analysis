from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData
from data_analysis.general import (
    NATURE_AXIS_LABEL_SIZE, NATURE_DOUBLE_COLUMN_FIGSIZE, NATURE_DPI,
    NATURE_INSET_TEXT_SIZE, NATURE_LEGEND_SIZE, NATURE_LINE_WIDTH,
    NATURE_PANEL_LABEL_SIZE, NATURE_SINGLE_COLUMN_FIGSIZE,
    NATURE_SPINE_WIDTH, NATURE_TICK_LABEL_SIZE, axes_default,
    publication_subplots, save_figure,
)


def _raw():
    return RawData(pd.DataFrame({
        "current (A)": [0, 1],
        "voltage (V)": [0, 1],
    }))


def test_nature_constants_match_single_and_double_column_dimensions():
    assert np.allclose(NATURE_SINGLE_COLUMN_FIGSIZE, [89 / 25.4, 89 / 25.4])
    assert np.allclose(NATURE_DOUBLE_COLUMN_FIGSIZE, [183 / 25.4, 89 / 25.4])
    assert NATURE_DPI == 300
    assert NATURE_PANEL_LABEL_SIZE == 8


def test_package_created_figures_use_single_column_canvas():
    raw = _raw()
    raw_fig, _ = raw.show("current", "voltage")
    ds = DataSet(pd.DataFrame({"file_id": ["001"], "data": [_raw()]}))
    ds_fig, _ = ds.show("001", "current", "voltage")

    assert np.allclose(raw_fig.get_size_inches(), NATURE_SINGLE_COLUMN_FIGSIZE)
    assert np.allclose(ds_fig.get_size_inches(), NATURE_SINGLE_COLUMN_FIGSIZE)
    plt.close(raw_fig)
    plt.close(ds_fig)


def test_double_column_helper_uses_nature_width():
    fig, _ = publication_subplots(double_column=True)

    assert np.allclose(fig.get_size_inches(), NATURE_DOUBLE_COLUMN_FIGSIZE)
    plt.close(fig)


def test_plot_typography_and_strokes_use_nature_defaults():
    raw = _raw()
    fig, ax = raw.show("current", "voltage", label="curve")

    assert ax.xaxis.label.get_fontsize() == NATURE_AXIS_LABEL_SIZE
    assert ax.yaxis.label.get_fontsize() == NATURE_AXIS_LABEL_SIZE
    assert all(label.get_fontsize() == NATURE_TICK_LABEL_SIZE for label in ax.get_xticklabels())
    assert ax.get_legend().get_texts()[0].get_fontsize() == NATURE_LEGEND_SIZE
    assert all(spine.get_linewidth() == NATURE_SPINE_WIDTH for spine in ax.spines.values())
    assert ax.lines[0].get_linewidth() == NATURE_LINE_WIDTH
    plt.close(fig)


def test_inset_tick_text_uses_nature_minimum_size():
    fig, ax = publication_subplots()

    axes_default(ax, inset=True)

    assert all(label.get_fontsize() == NATURE_INSET_TEXT_SIZE for label in ax.get_xticklabels())
    plt.close(fig)


def test_existing_axes_keep_their_size():
    raw = _raw()
    fig, ax = plt.subplots(figsize=(6, 4))

    raw.add_show(ax, "current", "voltage")

    assert np.allclose(fig.get_size_inches(), [6, 4])
    plt.close(fig)


def test_save_figure_defaults_to_300_dpi_and_accepts_override(tmp_path):
    fig, _ = publication_subplots()
    with patch.object(fig, "savefig") as savefig:
        save_figure(fig, tmp_path, "default", close=False)
        assert savefig.call_args.kwargs["dpi"] == NATURE_DPI
        save_figure(fig, tmp_path, "override", dpi=450)
        assert savefig.call_args.kwargs["dpi"] == 450


def test_dataset_colorbar_label_uses_nature_axis_size():
    ds = DataSet(pd.DataFrame({
        "file_id": ["001", "002"],
        "temperature": [1, 2],
        "data": [_raw(), _raw()],
    }))
    fig, _ = ds.shows(
        "all", "current", "voltage",
        legend="colorbar", colorby="temperature",
    )

    assert fig.axes[1].yaxis.label.get_fontsize() == NATURE_AXIS_LABEL_SIZE
    plt.close(fig)
