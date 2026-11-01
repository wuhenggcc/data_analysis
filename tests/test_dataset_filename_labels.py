import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from data_analysis.basic.data_set import DataSet
from data_analysis.basic.raw_data import RawData


def _dataset():
    raw = lambda: RawData(pd.DataFrame({
        'current (A)': [0, 1],
        'voltage (V)': [0, 2],
    }))
    return DataSet(pd.DataFrame({
        'file_id': ['a', 'b'],
        'filename': ['dev_001_IVT_I16_V23_40K', 'dev_002_IVT_I18_V35_50K'],
        'label': ['old-a', 'old-b'],
        'data': [raw(), raw()],
    }, index=[10, 20]))


@pytest.mark.parametrize('segments,separator,expected', [
    ((3, 5), '_', ['I16_40K', 'I18_50K']),
    ((3, -1), '_', ['I16_40K', 'I18_50K']),
    ((-1, -3), ' ', ['40K I16', '50K I18']),
    (slice(-3, None), '_', ['I16_V23_40K', 'I18_V35_50K']),
    (slice(-1, -4, -1), '_', ['40K_V23_I16', '50K_V35_I18']),
])
def test_create_labels_from_filename_selection(segments, separator, expected):
    ds = _dataset()

    ds.create_labels_from_filename(segments, separator=separator)

    assert ds.ds['label'].tolist() == expected
    assert 'label' in ds.columns['full'].values


def test_create_labels_from_filename_selected_file_ids_only():
    ds = _dataset()

    ds.create_labels_from_filename(segments=(-1, -3), file_ids='b')

    assert ds.ds['label'].tolist() == ['old-a', '50K_I18']


def test_create_labels_from_filename_reports_short_filename_without_partial_update():
    ds = _dataset()
    ds.ds.at[20, 'filename'] = 'short_name'

    with pytest.raises(IndexError, match="segment -3.*file_id 'b'.*short_name"):
        ds.create_labels_from_filename(segments=(-1, -3))

    assert ds.ds['label'].tolist() == ['old-a', 'old-b']


def test_create_labels_from_filename_rejects_empty_selection():
    ds = _dataset()

    with pytest.raises(ValueError, match="No filename segments selected.*file_id 'a'"):
        ds.create_labels_from_filename(segments=slice(0, 0))

    assert ds.ds['label'].tolist() == ['old-a', 'old-b']


def test_create_labels_from_filename_used_by_plot_legend():
    ds = _dataset()
    ds.create_labels_from_filename(segments=(3, -1))

    fig, ax = ds.shows('all', 'current', 'voltage')
    try:
        assert [item.get_text() for item in ax.get_legend().texts] == ['I16_40K', 'I18_50K']
    finally:
        plt.close(fig)
