import matplotlib.pyplot as plt
import pandas as pd
import pytest

from data_analysis import DataSet, RawData


def test_elapsed_time_uses_first_positional_timestamp_and_keeps_source():
    source = pd.DataFrame({
        'timestamp': [100.5, 101.5, 104.5],
        'meas_volt_23 (V)': [1, 2, 3],
    }, index=[10, 20, 30])

    raw = RawData(source)

    assert raw.data.columns.tolist() == [
        'timestamp', 'meas_volt_23 (V)', 'elapsed_time (s)',
    ]
    assert raw.data.index.tolist() == [10, 20, 30]
    assert raw.data['timestamp'].tolist() == [100.5, 101.5, 104.5]
    assert raw.data['elapsed_time (s)'].tolist() == [0, 1, 4]
    assert 'elapsed_time (s)' not in source.columns
    assert raw._resolve_col('etime') == 2
    assert raw.columns.loc[2, 'kind'] == 'time'
    assert str(raw.columns.loc[2, 'unit']) == 's'


def test_elapsed_time_keeps_explicit_timestamp_unit():
    raw = RawData(pd.DataFrame({
        'timestamp (ms)': [250, 270, 310],
        'meas_volt_23 (V)': [1, 2, 3],
    }))

    assert raw.data['elapsed_time (ms)'].tolist() == [0, 20, 60]
    assert str(raw.columns.loc[raw._resolve_col('etime'), 'unit']) == 'ms'


@pytest.mark.parametrize('existing', ['elapsed_time (ms)', 'etime (ms)'])
def test_existing_elapsed_time_or_alias_is_preserved(existing):
    raw = RawData(pd.DataFrame({
        'timestamp (ms)': [100, 120],
        existing: [7, 8],
    }))

    assert raw.data.columns.tolist() == ['timestamp (ms)', existing]
    assert raw.data[existing].tolist() == [7, 8]
    assert raw._resolve_col('etime') == 1


def test_take_rows_preserves_elapsed_time_origin():
    raw = RawData(pd.DataFrame({
        'timestamp': [100, 110, 120],
        'meas_volt_23 (V)': [1, 2, 3],
    }))

    selected = raw.take_rows([1, 2])

    assert selected.data['elapsed_time (s)'].tolist() == [10, 20]
    assert selected._resolve_col('etime') == raw._resolve_col('etime')


def test_missing_timestamp_is_unchanged_and_empty_timestamp_gets_empty_elapsed():
    no_time = RawData(pd.DataFrame({'meas_volt_23 (V)': [1, 2]}))
    generic_time = RawData(pd.DataFrame({'time (s)': [1, 2]}))
    empty = RawData(pd.DataFrame({'timestamp': pd.Series(dtype=float)}))

    assert no_time.data.columns.tolist() == ['meas_volt_23 (V)']
    assert generic_time.data.columns.tolist() == ['time (s)']
    assert empty.data.columns.tolist() == ['timestamp', 'elapsed_time (s)']
    assert empty.data['elapsed_time (s)'].empty


@pytest.mark.parametrize('timestamps', [['start', 'later'], [pd.Timestamp('2020-01-01')]])
def test_nonnumeric_timestamp_raises_clear_error(timestamps):
    with pytest.raises(ValueError, match='numeric values'):
        RawData(pd.DataFrame({'timestamp': timestamps}))


def test_elapsed_time_is_plot_ready_for_raw_and_dataset():
    raw = RawData(pd.DataFrame({
        'timestamp': [5, 7],
        'meas_volt_23 (V)': [1, 2],
    }))
    dataset = DataSet(pd.DataFrame({'file_id': ['001'], 'data': [raw]}))

    try:
        _, raw_ax = raw.show('etime', 'v23')
        _, dataset_ax = dataset.show('001', 'etime', 'v23')
        assert list(raw_ax.lines[0].get_xdata()) == [0, 2]
        assert list(dataset_ax.lines[0].get_xdata()) == [0, 2]
        assert 's' in dataset_ax.get_xlabel()
    finally:
        plt.close('all')


def test_filepath_dataset_loads_elapsed_time(tmp_path):
    (tmp_path / 'sample.dat').write_text(
        'timestamp\tmeas_volt_23 (V)\n10\t1\n12\t2\n', encoding='utf-8',
    )
    dataset = DataSet.from_filepath(tmp_path)

    try:
        _, ax = dataset.show(0, 'etime', 'v23')
        assert list(ax.lines[0].get_xdata()) == [0, 2]
    finally:
        plt.close('all')
