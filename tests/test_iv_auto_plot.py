import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_analysis.basic import DataSet, RawData
from data_analysis.curves import IVSeries, MappingData


SWEEP = [0, 1, 2, 1, 0, -1, -2, -1, 0]
CHANNELS = [
    ('v23x', '23', 'meas_volt_X_23'),
    ('v23y', '23', 'meas_volt_Y_23'),
    ('v35x', '35', 'meas_volt_X_35'),
    ('v35y', '35', 'meas_volt_Y_35'),
]


def iv_dataset(channel_sets=None, *, integer=False, mixed_units=False):
    channel_sets = channel_sets or [CHANNELS, CHANNELS]
    rows = []
    for row, channels in enumerate(channel_sets):
        source_scale = (1 if row else 0.001) if mixed_units else 1
        source_unit = 'mA' if mixed_units and row else 'A'
        voltage_scale = (1 if row else 0.001) if mixed_units else 1
        voltage_unit = 'mV' if mixed_units and row else 'V'
        data = {f'set_curr_16 ({source_unit})': [value * source_scale for value in SWEEP]}
        for count, (alias, channel, name) in enumerate(channels, start=1):
            data[f'{name} ({voltage_unit})'] = [
                value * count * voltage_scale for value in SWEEP
            ]
        if not integer:
            data = {name: [float(value) for value in values] for name, values in data.items()}
        raw = RawData(pd.DataFrame(data))
        entry = {
            'file_id': str(row),
            'filename': f'iv_{row}',
            'type': 'IV',
            'subtype': 'IVH',
            'field': float(row),
            'temperature': 5.0,
            'source': '16',
            'source_alias': 'i16set',
            'idx_source': 0,
            'data': raw,
        }
        for count, (alias, channel, _) in enumerate(channels, start=1):
            entry[f'measure_{count}'] = channel
            entry[f'measure_{count}_alias'] = alias
            entry[f'idx_measure_{count}'] = count
        rows.append(entry)
    return DataSet(pd.DataFrame(rows).fillna(''))


class TestIVAutoPlot(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    @staticmethod
    def _capture(dataset, filepath, filename, *args, **kwargs):
        lines = [line for line in dataset.fig.axes[0].lines if len(line.get_xdata()) == len(SWEEP)]
        return {
            'name': filename,
            'lines': [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in lines],
            'xlabel': dataset.fig.axes[0].get_xlabel(),
            'ylabel': dataset.fig.axes[0].get_ylabel(),
        }

    def test_dispatch_plots_each_alias_and_maps_once(self):
        ds = iv_dataset(integer=True)
        originals = [ds.ds.loc[row, 'data'].data.copy(deep=True) for row in ds.ds.index]
        units = [ds.ds.loc[row, 'data'].columns['unit'].map(str).tolist() for row in ds.ds.index]
        saved = []

        def capture(*args, **kwargs):
            saved.append(self._capture(*args, **kwargs))

        with patch.object(DataSet, 'save_fig', autospec=True, side_effect=capture), patch.object(
            MappingData, 'prepare', autospec=True, wraps=MappingData.prepare,
        ) as prepare:
            ds.auto_plot()

        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(prepare.call_args.kwargs['measures'], [alias for alias, _, _ in CHANNELS])
        names = [item['name'] for item in saved]
        self.assertEqual(len(names), 10)
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(any(name.endswith('_v23x') for name in names))
        self.assertTrue(any(name.endswith('_v23y') for name in names))
        self.assertTrue(any(name.endswith('_v35y') for name in names))
        self.assertEqual(ds.data_key, 'data')
        for row, original in enumerate(originals):
            pd.testing.assert_frame_equal(ds.ds.loc[row, 'data'].data, original)
            self.assertEqual(ds.ds.loc[row, 'data'].columns['unit'].map(str).tolist(), units[row])

    def test_single_row_integer_data_and_repeat_do_not_change_raw_values(self):
        ds = iv_dataset([CHANNELS[:2]], integer=True)
        raw = ds.ds.loc[0, 'data']
        original_data = raw.data.copy(deep=True)
        original_units = raw.columns['unit'].map(str).tolist()
        saved = []

        def capture(*args, **kwargs):
            saved.append(self._capture(*args, **kwargs))

        with patch.object(DataSet, 'save_fig', autospec=True, side_effect=capture):
            ds.auto_plot()
            ds.auto_plot()

        self.assertEqual(len(saved), 6)
        self.assertNotIn('mapping_data', ds.ds.columns)
        pd.testing.assert_frame_equal(raw.data, original_data)
        self.assertEqual(raw.columns['unit'].map(str).tolist(), original_units)
        self.assertEqual(ds.data_key, 'data')

    def test_mixed_units_are_display_only(self):
        ds = iv_dataset([CHANNELS[:1], CHANNELS[:1]], mixed_units=True)
        before = [ds.ds.loc[row, 'data'].data.copy(deep=True) for row in ds.ds.index]
        saved = []

        def capture(*args, **kwargs):
            saved.append(self._capture(*args, **kwargs))

        with patch.object(DataSet, 'save_fig', autospec=True, side_effect=capture):
            ds.auto_plot()

        aggregate = next(item for item in saved if item['name'] == 'IVH_I16_v23x')
        self.assertEqual(len(aggregate['lines']), 2)
        np.testing.assert_allclose(aggregate['lines'][0][0], aggregate['lines'][1][0])
        np.testing.assert_allclose(aggregate['lines'][0][1], aggregate['lines'][1][1])
        self.assertIn('A', aggregate['xlabel'])
        self.assertIn('V', aggregate['ylabel'])
        self.assertIn('m', aggregate['xlabel'])
        self.assertIn('m', aggregate['ylabel'])
        for row, expected in enumerate(before):
            pd.testing.assert_frame_equal(ds.ds.loc[row, 'data'].data, expected)

    def test_heterogeneous_rows_only_map_shared_aliases(self):
        ds = iv_dataset([CHANNELS[:2], [CHANNELS[0], CHANNELS[2]]])
        saved = []

        def capture(*args, **kwargs):
            saved.append(self._capture(*args, **kwargs))

        with patch.object(DataSet, 'save_fig', autospec=True, side_effect=capture):
            ds.auto_plot()

        names = [item['name'] for item in saved]
        self.assertEqual([name for name in names if name.startswith('IVmap_')], ['IVmap_I16_v23x'])
        self.assertEqual([name for name in names if name == 'IVH_I16_v23x'], ['IVH_I16_v23x'])
        row_plots = [item for item in saved if item['name'].startswith('IVH_I16_v23x_v23y_v35x_')]
        self.assertEqual(len(row_plots), 2)
        self.assertEqual([len(item['lines']) for item in row_plots], [2, 2])

    def test_same_alias_uses_each_rows_own_column_position(self):
        ds = iv_dataset([CHANNELS[:2], [CHANNELS[1], CHANNELS[0]]])
        series = IVSeries(ds, 'field')
        series.init_from_inventory()

        self.assertEqual(series._search_measure(0, 'v23x'), 1)
        self.assertEqual(series._search_measure(1, 'v23x'), 2)
        series.measure = 'v23x'
        _, ax = series.plot_all(rescale=False)
        curves = [line for line in ax.lines if len(line.get_xdata()) == len(SWEEP)]
        self.assertEqual(len(curves), 2)
        np.testing.assert_allclose(curves[0].get_ydata(), SWEEP)
        np.testing.assert_allclose(curves[1].get_ydata(), np.asarray(SWEEP) * 2)

    def test_repeated_multirow_plot_replaces_derived_mapping_columns(self):
        ds = iv_dataset([CHANNELS[:1], CHANNELS[:1]], integer=True)
        originals = [ds.ds.loc[row, 'data'].data.copy(deep=True) for row in ds.ds.index]

        with patch.object(DataSet, 'save_fig', return_value=None):
            ds.auto_plot()
            first_columns = [
                ds.ds.loc[row, 'mapping_data'].data.columns.tolist() for row in ds.ds.index
            ]
            ds.auto_plot()

        for row, original in enumerate(originals):
            pd.testing.assert_frame_equal(ds.ds.loc[row, 'data'].data, original)
            self.assertEqual(ds.ds.loc[row, 'mapping_data'].data.columns.tolist(), first_columns[row])
        self.assertEqual(ds.data_key, 'data')

    def test_rawdata_measure_fallback_without_inventory_slots(self):
        ds = iv_dataset([CHANNELS[:2]])
        ds.data_set = ds.data_set.drop(columns=[
            column for column in ds.ds.columns if column.startswith(('measure_', 'idx_measure_'))
        ])
        series = IVSeries(ds, 'field')
        series.init_from_inventory()

        self.assertEqual(series.measures, ['v23x', 'v23y'])
        self.assertEqual(series.get_measures(0), [1, 2])

    def test_inventory_alias_resolves_without_cached_index(self):
        ds = iv_dataset([CHANNELS[:2]])
        ds.ds['idx_measure_2'] = ''
        series = IVSeries(ds, 'field')
        series.init_from_inventory()

        self.assertEqual(series.measures, ['v23x', 'v23y'])
        self.assertEqual(series._search_measure(0, 'v23y'), 2)

    def test_invalid_multirow_sweep_still_raises(self):
        ds = iv_dataset([CHANNELS[:1], CHANNELS[:1]])
        raw = ds.ds.loc[1, 'data']
        raw.data = raw.data.iloc[:3].copy()

        with patch.object(DataSet, 'save_fig', return_value=None):
            with self.assertRaisesRegex(ValueError, 'positive and negative'):
                ds.auto_plot()

    def test_legacy_channel_must_be_unambiguous(self):
        series = IVSeries(iv_dataset([CHANNELS[:2]]), 'field')
        series.init_from_inventory()

        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            series._search_measure(0, '23')
        self.assertEqual(series._search_measure(0, 'v23y'), 2)

        unique = IVSeries(iv_dataset([CHANNELS[:1]]), 'field')
        unique.init_from_inventory()
        self.assertEqual(unique._search_measure(0, '23'), 1)


if __name__ == '__main__':
    unittest.main()
