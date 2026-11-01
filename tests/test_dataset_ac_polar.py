from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from data_analysis.basic import DataSet, RawData


def _ac_raw(offset=0):
    return RawData(pd.DataFrame({
        'set_curr_56 (uA)': [0, 1, 2, 3, 4, 5],
        'meas_volt_X_23 (mV)': [3 + offset, 0, -3, 0, 0, np.nan],
        'meas_volt_Y_23 (V)': [0, 0.004, 0, -0.004, 0, 1],
        'meas_volt_X_35sh (mV)': [5, 5, 5, 5, 5, 5],
        'meas_volt_Y_35sh (mV)': [12, 12, 12, 12, 12, 12],
    }))


def _dataset():
    return DataSet(pd.DataFrame({
        'file_id': ['a', 'b'],
        'filename': ['ac_a', 'ac_b'],
        'data': [_ac_raw(), _ac_raw(1)],
    }, index=[10, 20]))


def test_auto_pairs_mixed_units_harmonics_and_phase_quadrants():
    ds = _dataset()
    original = ds.ds.at[10, 'data'].data.copy(deep=True)
    data_key = ds.data_key

    result = ds.calculate_ac_polar(file_ids=['a'])

    assert result.index.tolist() == [10]
    assert set(result.columns) == {
        'idx_v23_R', 'idx_v23_phase', 'idx_v35sh_R', 'idx_v35sh_phase',
    }
    assert ds.data_key == data_key
    raw = ds.ds.at[10, 'data']
    pd.testing.assert_frame_equal(raw.data.loc[:, original.columns], original)
    np.testing.assert_allclose(raw['v23_R'].series, [3, 4, 3, 4, 0, np.nan])
    np.testing.assert_allclose(raw['v23_phase'].series, [0, 90, 180, -90, np.nan, np.nan])
    np.testing.assert_allclose(raw['v35sh_R'].series, [13] * 6)
    assert str(raw.columns.at[raw._resolve_col('v23_R'), 'unit']) == 'mV'
    assert str(raw.columns.at[raw._resolve_col('v23_phase'), 'unit']) == 'deg'
    assert result.at[10, 'idx_v23_R'] == raw._resolve_col('v23_R')
    assert ds.ds.at[10, 'idx_v23_phase'] == raw._resolve_col('v23_phase')


def test_repeated_call_replaces_derived_columns():
    ds = _dataset()
    ds.calculate_ac_polar(file_ids=['a'])
    raw = ds.ds.at[10, 'data']
    column_count = len(raw.data.columns)
    first_positions = (ds.ds.at[10, 'idx_v23_R'], ds.ds.at[10, 'idx_v23_phase'])

    ds.calculate_ac_polar(file_ids=['a'])

    assert len(raw.data.columns) == column_count
    assert (ds.ds.at[10, 'idx_v23_R'], ds.ds.at[10, 'idx_v23_phase']) == first_positions


def test_unrelated_rows_are_skipped_and_results_plot():
    ds = _dataset()
    ds.ds.loc[30] = {
        'file_id': 'plain',
        'filename': 'plain',
        'data': RawData(pd.DataFrame({'set_curr_56 (uA)': [0, 1]})),
    }

    result = ds.calculate_ac_polar()

    assert result.index.tolist() == [10, 20]
    assert ds.ds.at[30, 'idx_v23_R'] == ''
    fig_r, ax_r = ds.shows(['a', 'b'], 'i56set', 'v23_R')
    fig_phase, ax_phase = ds.shows(['a', 'b'], 'i56set', 'v23_phase')
    try:
        np.testing.assert_allclose(ax_r.lines[0].get_ydata()[:2], [3, 4])
        np.testing.assert_allclose(ax_phase.lines[0].get_ydata()[:2], [0, 90])
        assert 'm V' in ax_r.get_ylabel()
        assert r'\deg' in ax_phase.get_ylabel()
    finally:
        plt.close(fig_r)
        plt.close(fig_phase)


def test_explicit_pairs_custom_aliases_and_data_key():
    raw = RawData(pd.DataFrame({
        'signal_x (uV)': [3, 0],
        'signal_y (uV)': [4, -2],
    }))
    ds = DataSet(pd.DataFrame({'file_id': ['a'], 'derived': [raw]}))
    original_key = ds.data_key

    result = ds.calculate_ac_polar(pairs={'signal': ('signal_x', 'signal_y')}, data_key='derived')

    assert result.at[0, 'idx_signal_R'] == raw._resolve_col('signal_R')
    np.testing.assert_allclose(raw['signal_R'].series, [5, 2])
    np.testing.assert_allclose(raw['signal_phase'].series, [np.degrees(np.arctan2(4, 3)), -90])
    assert str(raw.columns.at[raw._resolve_col('signal_R'), 'unit']) == 'uV'
    assert ds.data_key == original_key


def test_alias_fallback_uses_inventory_measure_roles():
    record = SimpleNamespace(roles={'measures': ['signal_x', 'signal_y']}, columns={})
    raw = RawData(pd.DataFrame({'signal_x (mV)': [3], 'signal_y (mV)': [4]}), record=record)
    ds = DataSet(pd.DataFrame({'data': [raw]}))

    ds.calculate_ac_polar()

    assert raw['signal_R'].series.tolist() == [5]


def test_incomplete_pair_identifies_file_and_does_not_modify_other_rows():
    ds = _dataset()
    ds.ds.at[20, 'data'] = RawData(pd.DataFrame({
        'meas_volt_X_23 (mV)': [1, 2],
    }))

    with pytest.raises(ValueError, match=r'row 20.*file_id=b.*Incomplete'):
        ds.calculate_ac_polar()

    assert 'idx_v23_R' not in ds.ds.columns
    assert 'v23_R' not in ds.ds.at[10, 'data'].columns['short'].values


def test_explicit_missing_alias_and_incompatible_units_identify_file():
    ds = _dataset()
    with pytest.raises(KeyError, match=r'row 10.*file_id=a.*missing'):
        ds.calculate_ac_polar(file_ids=['a'], pairs={'test': ('v23x', 'missing')})

    raw = RawData(pd.DataFrame({
        'meas_volt_X_23 (mV)': [1],
        'meas_volt_Y_23 (uA)': [2],
    }))
    ds = DataSet(pd.DataFrame({'file_id': ['bad'], 'data': [raw]}))
    with pytest.raises(TypeError, match=r'file_id=bad.*incompatible units'):
        ds.calculate_ac_polar()


def test_no_pairs_raises_clear_error():
    ds = DataSet(pd.DataFrame({
        'data': [RawData(pd.DataFrame({'set_curr_56 (uA)': [0, 1]}))],
    }))

    with pytest.raises(ValueError, match='No complete AC X/Y pairs'):
        ds.calculate_ac_polar()
