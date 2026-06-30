import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np

from data_analysis.basic import AbDataSeries, DataSet, RawData
from data_analysis.curves.registry import register_series
from data_analysis.general import (
    NATURE_AXIS_LABEL_SIZE,
    NATURE_FONT_FAMILY,
    axes_default,
    check_iter,
    make_cmap,
    publication_subplots,
)
from data_analysis.quantity import PhysUnit
from .peak_finder import PeakFinder


@register_series(
    kind='Mapping',
    subtypes={'IVmapH': 'field', 'IVmapT': 'temperature'},
    default_base='field',
    aliases=('IVmap',),
)
class MappingData(AbDataSeries):
    """Prepare and plot mapping-ready data derived from a shared DataSet."""

    def __init__(self, data_set, base='field', metadata=None) -> None:
        AbDataSeries.__init__(self, data_set, base, metadata)
        self._clmap = plt.get_cmap('hot')
        self._cmax = None
        self._cmin = None
        self._legacy_dvdi = False
        self.source_data_key = 'data'
        self.mapping_data_key = 'mapping_data'
        self.quantity = 'dvdi'
        self._source_column = None
        self._colvs = None
        self.measures = []

    @property
    def clmap(self):
        return self._clmap

    @clmap.setter
    def clmap(self, new_clmap):
        self._clmap = plt.get_cmap(new_clmap) if isinstance(new_clmap, str) else new_clmap

    @property
    def cmax(self):
        return self._cmax

    @cmax.setter
    def cmax(self, new_cmax):
        self._cmax = new_cmax

    @property
    def cmin(self):
        return self._cmin

    @cmin.setter
    def cmin(self, new_cmin):
        self._cmin = new_cmin

    @property
    def dvdi(self):
        return self._legacy_dvdi

    @dvdi.setter
    def dvdi(self, value):
        if not isinstance(value, bool):
            raise TypeError("dvdi should be bool.")
        self._legacy_dvdi = value

    def init_from_inventory(self):
        return self.prepare()

    def extract_infos(self):
        match self.base:
            case 'temperature' | 'field':
                self.get_info(self.base, -1, start=1)
            case 'current' | 'frequency':
                self.get_info(self.base, -1)
        self._base_idx = self.ds.columns.get_loc(self.base)
        self.sort(self.base)

    def set_columns(self, col_current, col_voltages):
        self._source_column = col_current
        self._colvs = list(check_iter(col_voltages))

    def prepare(
        self,
        source_data_key='data',
        result_data_key='mapping_data',
        sweep='outward',
        tolerance=0,
        min_points=2,
        measures=None,
        derivative=True,
        allow_partial=False,
    ):
        if sweep != 'outward':
            raise ValueError("sweep currently supports only 'outward'.")
        if tolerance < 0:
            raise ValueError("tolerance should be non-negative.")
        if min_points < 2:
            raise ValueError("min_points should be at least 2.")
        if self.ds.empty:
            raise ValueError("Can't prepare mapping data from an empty DataSet.")
        if source_data_key not in self.ds.columns:
            raise KeyError(f"{source_data_key} is not a DataSet column.")
        if self.base not in self.ds.columns:
            raise KeyError(f"{self.base} is not a DataSet column.")

        self.sort(self.base)
        self._base_idx = self.ds.columns.get_loc(self.base)
        requested = None if measures is None else list(check_iter(measures))
        self.dataset._ensure_object_column(result_data_key)
        self._clear_derivative_indices()
        prepared_measures = []

        for position in self.ds.index:
            raw_data = self.ds.loc[position, source_data_key]
            if not isinstance(raw_data, RawData):
                raise TypeError(self._row_error(position, f"{source_data_key} is not RawData."))
            source_col = self._source_col(position, raw_data)
            prepared = self._extract_outward(
                raw_data,
                source_col,
                tolerance=tolerance,
                min_points=min_points,
                allow_partial=allow_partial,
                position=position,
            )
            slots = self._measure_slots(position, prepared)
            slots = self._filter_slots(slots, requested, position)
            if derivative:
                self._add_derivatives(position, prepared, source_col, slots)
            self.ds.at[position, result_data_key] = prepared
            for slot in slots:
                if slot['name'] not in prepared_measures:
                    prepared_measures.append(slot['name'])

        self.source_data_key = source_data_key
        self.mapping_data_key = result_data_key
        self.quantity = 'dvdi' if derivative else 'voltage'
        self.measures = prepared_measures
        if self.measures:
            self.measure = self.measures[0]
        self.source = self._source_name(0, self.ds.loc[0, result_data_key])
        self.dataset.meta.setdefault('data_keys', [])
        if result_data_key not in self.dataset.meta['data_keys']:
            self.dataset.meta['data_keys'].append(result_data_key)
        return self

    def plot_map(
        self,
        measure=None,
        quantity='dvdi',
        data_key=None,
        grid='auto',
        clim=None,
        cmap=None,
        base_unit=None,
        source_unit=None,
        value_unit=None,
        fig=None,
        ax=None,
        picname=None,
        **kwargs,
    ):
        if quantity not in ('dvdi', 'voltage'):
            raise ValueError("quantity should be 'dvdi' or 'voltage'.")
        if grid not in ('auto', 'aligned', 'strips'):
            raise ValueError("grid should be 'auto', 'aligned', or 'strips'.")
        data_key = self.mapping_data_key if data_key is None else data_key
        measure = self._default_measure(measure)
        rows = list(self.ds.index)
        if len(rows) < 2:
            raise ValueError("Mapping plots require at least two DataSet rows.")
        if data_key not in self.ds.columns:
            raise KeyError(f"{data_key} is not a DataSet column. Call prepare() first.")

        base_values, base_target_unit = self._base_plot_values(rows, base_unit)
        if len(np.unique(base_values)) != len(base_values):
            raise ValueError(f"Mapping base column {self.base} contains duplicate values.")
        base_edges = self._create_corners(base_values)
        plot_rows = self._plot_rows(
            rows, measure, quantity, data_key, source_unit, value_unit,
        )
        source_target_unit = plot_rows[0]['source_unit']
        value_target_unit = plot_rows[0]['value_unit']
        aligned = self._grids_aligned(plot_rows)
        if grid == 'aligned' and not aligned:
            raise ValueError("grid='aligned' requires identical source grids in every row.")
        use_aligned = aligned if grid == 'auto' else grid == 'aligned'

        if ax is None:
            if fig is not None:
                raise ValueError("ax is required when fig is provided.")
            fig, ax = publication_subplots()
        elif fig is None:
            fig = ax.figure
        elif ax.figure is not fig:
            raise ValueError("fig and ax must belong to the same Matplotlib figure.")
        self.fig = fig
        cmap = self._clmap if cmap is None else plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
        limits = self._finite_limits(plot_rows, clim)

        if use_aligned:
            mesh = self._plot_aligned(ax, base_edges, plot_rows, cmap, limits, kwargs)
        else:
            mesh = self._plot_strips(ax, base_edges, plot_rows, cmap, limits, kwargs)

        colorbar = fig.colorbar(mesh, ax=ax)
        colorbar.set_label(
            self._raw_axis_label(plot_rows[0]['raw'], plot_rows[0]['value_col'], value_target_unit),
            fontsize=NATURE_AXIS_LABEL_SIZE,
            fontfamily=NATURE_FONT_FAMILY,
        )
        ax.set_xlabel(
            self.column_axis_label(self.base, unit=str(base_target_unit)),
            fontsize=NATURE_AXIS_LABEL_SIZE,
        )
        ax.set_ylabel(
            self._raw_axis_label(plot_rows[0]['raw'], plot_rows[0]['source_col'], source_target_unit),
            fontsize=NATURE_AXIS_LABEL_SIZE,
        )
        axes_default(ax)
        self._cmin, self._cmax = limits
        if picname is not None:
            self.save_fig(self.picpath, picname)
        return fig, ax, colorbar

    def auto_plot(
        self,
        measures=None,
        quantity='dvdi',
        prepare=True,
        picpath=None,
        suffix=None,
        **kwargs,
    ):
        if prepare:
            self.prepare(measures=measures, derivative=quantity == 'dvdi')
        elif measures is None:
            measures = self.measures
        if measures is None:
            measures = self.measures
        measures = list(check_iter(measures))
        self.picpath = 'IVmap_pics' if picpath is None else picpath
        suffix = '' if suffix is None else f'_{suffix}'
        results = []
        for measure in measures:
            self.measure = measure
            name = f'IVmap_I{self.source}_V{measure}{self._get_extra_info()}{suffix}'
            results.append(self.plot_map(measure, quantity=quantity, picname=name, **kwargs))
        return results

    def create_cmap(self, colors, nodes):
        self._clmap = make_cmap(colors, nodes)

    def reset_cmap(self):
        self._clmap = plt.get_cmap('hot')

    def calculate_limits(self, measure=None, quantity='dvdi', data_key=None):
        data_key = self.mapping_data_key if data_key is None else data_key
        measure = self._default_measure(measure)
        rows = self._plot_rows(
            list(self.ds.index), measure, quantity, data_key, None, None,
        )
        self._cmin, self._cmax = self._finite_limits(rows, None)
        return self._cmin, self._cmax

    def create_mapping_data(self, **kwargs):
        self._deprecated('create_mapping_data()', 'prepare(derivative=False)')
        kwargs.setdefault('derivative', False)
        return self.prepare(**kwargs)

    def cal_diff(self, data_key=None, measures=None):
        self._deprecated('cal_diff()', 'prepare(derivative=True)')
        data_key = self.mapping_data_key if data_key is None else data_key
        if data_key not in self.ds.columns:
            raise KeyError(f"{data_key} is not a DataSet column. Call prepare() first.")
        requested = None if measures is None else list(check_iter(measures))
        self._clear_derivative_indices()
        resolved = []
        for position in self.ds.index:
            prepared = self.ds.loc[position, data_key]
            source_col = self._source_col(position, prepared)
            slots = self._filter_slots(self._measure_slots(position, prepared), requested, position)
            self._add_derivatives(position, prepared, source_col, slots)
            for slot in slots:
                if slot['name'] not in resolved:
                    resolved.append(slot['name'])
        self.measures = resolved
        self.mapping_data_key = data_key
        self.quantity = 'dvdi'
        return self

    def get_climit(self):
        self._deprecated('get_climit()', 'calculate_limits()')
        return self.calculate_limits(
            quantity='voltage' if self.dvdi else 'dvdi',
        )

    def init_mapping(self):
        self._deprecated('init_mapping()', 'calculate_limits()')
        return self.get_climit()

    def mapping(self, picname=None, **kwargs):
        self._deprecated('mapping()', 'plot_map(grid="strips")')
        return self.plot_map(
            self.measure,
            quantity='voltage' if self.dvdi else 'dvdi',
            grid='strips',
            picname=picname,
            **kwargs,
        )

    def mapping_alignedy(self, picname=None, **kwargs):
        self._deprecated('mapping_alignedy()', 'plot_map(grid="aligned")')
        return self.plot_map(
            self.measure,
            quantity='voltage' if self.dvdi else 'dvdi',
            grid='aligned',
            picname=picname,
            **kwargs,
        )

    def aligned_rescale(self, *args, **kwargs):
        self._deprecated('aligned_rescale()', 'plot_map(..., source_unit=, value_unit=)')
        return None

    def _search_measure(self, position, measure=None, data_key=None):
        data_key = self.mapping_data_key if data_key is None else data_key
        raw_data = self.ds.loc[position, data_key]
        measure = self._default_measure(measure)
        for slot in self._measure_slots(position, raw_data):
            if self._slot_matches(slot, measure):
                dvdi_col = self.ds.loc[position, f"idx_dvdi_{slot['count']}"] \
                    if f"idx_dvdi_{slot['count']}" in self.ds.columns else ''
                return slot['count'], slot['column'], dvdi_col
        raise KeyError(self._row_error(position, f"Can't find measure {measure}."))

    def _get_coldv(self, position):
        quantity = 'voltage' if self.dvdi else 'dvdi'
        count, voltage_col, dvdi_col = self._search_measure(position)
        if quantity == 'voltage':
            return voltage_col
        if dvdi_col == '':
            raise KeyError(self._row_error(position, f"Missing dV/dI for measure slot {count}."))
        return dvdi_col

    def plot_each(self, picpath, suffix=None, Ir=False):
        self._deprecated('plot_each()', 'DataSet.show(..., data_key="mapping_data")')
        if self.mapping_data_key not in self.ds.columns:
            self.prepare()
        data_key = self.source_data_key if Ir else self.mapping_data_key
        suffix = '' if suffix is None else f'_{suffix}'
        results = []
        for position in self.ds.index:
            raw_data = self.ds.loc[position, data_key]
            source_col = self._source_col(position, raw_data)
            measure_cols = [
                slot['column'] for slot in self._measure_slots(position, raw_data)
            ]
            fig, ax = self.dataset.show(
                position,
                [source_col] * len(measure_cols),
                measure_cols,
                'iv',
                data_key=data_key,
            )
            self.show_legend(ax)
            name = f"{position}_I{self.source}{self._get_extra_info()}_{self.ds.loc[position, self.base]}{suffix}"
            self.save_fig(picpath, name)
            results.append((fig, ax))
        return results

    def export_data(self, filepath, filename=None, data_key=None):
        data_key = self.mapping_data_key if data_key is None else data_key
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        for position in self.ds.index:
            target = filename or f"treated{self.ds.loc[position, 'filename']}"
            self.ds.loc[position, data_key].export_data(filepath, target)

    def init_peak_finder(self, dvdionly=False, data_key=None):
        self.peak_finder = PeakFinder(
            self,
            dvdionly,
            data_key=self.mapping_data_key if data_key is None else data_key,
        )
        return self.peak_finder

    def auto_peak(self, prominence=None, prefix=None, suffix=None):
        prefix = 'IVmap' if prefix is None else prefix
        suffix = '' if suffix is None else f'_{suffix}'
        self.prepare()
        if prominence is None:
            prominence = [1] * len(self.measures)
        elif isinstance(prominence, (int, float)):
            prominence = [prominence] * len(self.measures)
        else:
            prominence = list(check_iter(prominence))
        if len(prominence) != len(self.measures):
            raise ValueError("prominence should contain one value per measure.")
        for measure, measure_prominence in zip(self.measures, prominence):
            self.measure = measure
            self.init_peak_finder()
            self.peak_finder.set_prominence(measure_prominence)
            self.peak_finder.extract_peaks()
            self.peak_finder.examine_peaks()
            self.peak_finder.export_peaks(
                f'{prefix}_I{self.source}_V{measure}{self._get_extra_info()}{suffix}'
            )

    def show_guide(self):
        print("*mapping.prepare()\n*mapping.plot_map(measure='v23')")

    def __add__(self, other):
        if isinstance(other, MappingData):
            other = other.dataset
        if not isinstance(other, DataSet):
            raise TypeError(f"{other} is not DataSet or MappingData type!")
        return MappingData(self.dataset + other, self.base)

    def _extract_outward(
        self,
        raw_data,
        source_col,
        *,
        tolerance,
        min_points,
        allow_partial,
        position,
    ):
        runs = raw_data.sweep_runs(
            source_col,
            tolerance=tolerance,
            min_points=min_points,
        )
        if runs.empty:
            raise ValueError(self._row_error(position, "No source sweep runs found."))
        positive = self._select_outward_run(
            raw_data, source_col, runs, 1, tolerance, min_points,
        )
        negative = self._select_outward_run(
            raw_data, source_col, runs, -1, tolerance, min_points,
        )
        if not allow_partial and (positive is None or negative is None):
            raise ValueError(self._row_error(
                position,
                "Outward mapping requires positive and negative source branches.",
            ))

        positions = []
        if negative is not None:
            positions.extend(range(int(negative['end']), int(negative['start']) - 1, -1))
        if positive is not None:
            positive_positions = list(range(int(positive['start']), int(positive['end']) + 1))
            if positions and positive_positions:
                source_position = raw_data._resolve_col(source_col)
                source_key = raw_data.columns.loc[source_position, 'full']
                left = raw_data.data.iloc[positions[-1]][source_key]
                right = raw_data.data.iloc[positive_positions[0]][source_key]
                if np.isclose(left, right, atol=tolerance, rtol=0):
                    positive_positions = positive_positions[1:]
            positions.extend(positive_positions)
        if len(positions) < min_points:
            raise ValueError(self._row_error(position, "Prepared mapping has too few points."))
        return raw_data.take_rows(positions)

    @staticmethod
    def _select_outward_run(raw_data, source_col, runs, sign, tolerance, min_points):
        source_position = raw_data._resolve_col(source_col)
        source_key = raw_data.columns.loc[source_position, 'full']
        values = raw_data.data.loc[:, source_key].reset_index(drop=True)
        expected_direction = 'up' if sign > 0 else 'down'
        candidates = []
        for _, run in runs.iterrows():
            if run['direction'] != expected_direction:
                continue
            run_start = int(run['start'])
            run_end = int(run['end'])
            segment = values.iloc[run_start:run_end + 1]
            zero_position = run_start + int(np.argmin(np.abs(segment.to_numpy(dtype=float))))
            end = float(values.iloc[run_end])
            start = float(values.iloc[zero_position])
            if run_end - zero_position + 1 < min_points:
                continue
            if abs(end) <= abs(start) + tolerance:
                continue
            if sign > 0 and end <= tolerance:
                continue
            if sign < 0 and end >= -tolerance:
                continue
            candidates.append({
                'start': zero_position,
                'end': run_end,
                'n_points': run_end - zero_position + 1,
                'x_start': start,
                'x_end': end,
            })
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda run: (
                abs(float(run['x_end'])) - abs(float(run['x_start'])),
                int(run['n_points']),
            ),
        )

    def _measure_slots(self, position, raw_data):
        slots = []
        index_columns = []
        for column in self.ds.columns:
            match = re.fullmatch(r'idx_measure_(\d+)', str(column))
            if match:
                index_columns.append((int(match.group(1)), column))
        for count, index_column in sorted(index_columns):
            value = self.ds.loc[position, index_column]
            if value == '':
                continue
            try:
                column_position = raw_data._resolve_col(value)
            except (KeyError, TypeError):
                alias_column = f'measure_{count}_alias'
                alias = self.ds.loc[position, alias_column] if alias_column in self.ds.columns else ''
                try:
                    column_position = raw_data._resolve_col(alias)
                except (KeyError, TypeError) as exc:
                    raise KeyError(self._row_error(
                        position,
                        f"Can't resolve measure slot {count} ({value!r}, {alias!r}).",
                    )) from exc
            alias_column = f'measure_{count}_alias'
            alias = self.ds.loc[position, alias_column] if alias_column in self.ds.columns else ''
            short = raw_data.columns.loc[column_position, 'short']
            slots.append({
                'count': count,
                'column': column_position,
                'alias': alias,
                'short': short,
                'name': alias or short,
            })
        if slots:
            return slots

        for count, alias in enumerate(raw_data.measures, start=1):
            column_position = raw_data._resolve_col(alias)
            slots.append({
                'count': count,
                'column': column_position,
                'alias': alias,
                'short': raw_data.columns.loc[column_position, 'short'],
                'name': alias,
            })
        return slots

    def _filter_slots(self, slots, requested, position):
        if requested is None:
            return slots
        selected = [
            slot for slot in slots
            if any(self._slot_matches(slot, measure) for measure in requested)
        ]
        missing = [
            measure for measure in requested
            if not any(self._slot_matches(slot, measure) for slot in slots)
        ]
        if missing:
            raise KeyError(self._row_error(position, f"Missing measures: {missing}."))
        return selected

    @staticmethod
    def _slot_matches(slot, measure):
        target = str(measure).lower()
        return target in {
            str(slot['name']).lower(),
            str(slot['alias']).lower(),
            str(slot['short']).lower(),
            str(slot['count']),
        }

    def _add_derivatives(self, position, raw_data, source_col, slots):
        for slot in slots:
            safe_name = re.sub(r'\W+', '_', str(slot['name'])).strip('_')
            result_key = f'dvdi_{safe_name}'
            derivative_col = raw_data.derivative(
                slot['column'],
                source_col,
                result_key=result_key,
                label=f'dV/dI {slot["name"]}',
            )
            for prefix in ('idx_dvdi', 'idx_diff'):
                key = f'{prefix}_{slot["count"]}'
                self.dataset._ensure_object_column(key, info=True)
                self.ds.loc[position, key] = derivative_col

    def _clear_derivative_indices(self):
        for column in list(self.ds.columns):
            if re.fullmatch(r'idx_(?:dvdi|diff)_\d+', str(column)):
                self.ds[column] = ''

    def _source_col(self, position, raw_data):
        if self._source_column is not None:
            return raw_data._resolve_col(self._source_column)
        if 'idx_source' in self.ds.columns and self.ds.loc[position, 'idx_source'] != '':
            return raw_data._resolve_col(self.ds.loc[position, 'idx_source'])
        if 'source_alias' in self.ds.columns and self.ds.loc[position, 'source_alias'] != '':
            return raw_data._resolve_col(self.ds.loc[position, 'source_alias'])
        raise KeyError(self._row_error(position, "Can't resolve source column."))

    def _source_name(self, position, raw_data):
        source_col = self._source_col(position, raw_data)
        if 'source' in self.ds.columns and self.ds.loc[position, 'source'] != '':
            return self.ds.loc[position, 'source']
        return raw_data.columns.loc[source_col, 'short']

    def _default_measure(self, measure):
        if measure is not None:
            return measure
        if hasattr(self, '_measure'):
            return self.measure
        if self.measures:
            return self.measures[0]
        raise ValueError("No mapping measure selected.")

    def _plot_rows(self, rows, measure, quantity, data_key, source_unit, value_unit):
        raw_rows = []
        source_units = []
        value_units = []
        for position in rows:
            raw_data = self.ds.loc[position, data_key]
            if not isinstance(raw_data, RawData):
                raise TypeError(self._row_error(position, f"{data_key} is not RawData."))
            count, voltage_col, dvdi_col = self._search_measure(position, measure, data_key)
            value_col = voltage_col if quantity == 'voltage' else dvdi_col
            if value_col == '':
                raise KeyError(self._row_error(
                    position,
                    f"Missing dV/dI for measure slot {count}. Call prepare(derivative=True).",
                ))
            source_col = self._source_col(position, raw_data)
            source_units.append(raw_data.columns.loc[source_col, 'unit'])
            value_units.append(raw_data.columns.loc[value_col, 'unit'])
            raw_rows.append((position, raw_data, source_col, value_col))

        source_target = self._common_unit(source_units, source_unit, 'source')
        value_target = self._common_unit(value_units, value_unit, 'value')
        result = []
        for position, raw_data, source_col, value_col in raw_rows:
            source_values, value_values, _ = raw_data.get_plot_series(
                source_col,
                value_col,
                xunit=source_target,
                yunit=value_target,
            )
            result.append({
                'position': position,
                'raw': raw_data,
                'source_col': source_col,
                'value_col': value_col,
                'source': np.asarray(source_values, dtype=float),
                'value': np.asarray(value_values, dtype=float),
                'source_unit': source_target,
                'value_unit': value_target,
            })
        return result

    @staticmethod
    def _common_unit(units, requested, axis_name):
        target = units[0] if requested is None else requested
        if not isinstance(target, PhysUnit):
            target = PhysUnit.from_str(target)
        for unit in units:
            if unit.dimension != target.dimension:
                raise TypeError(
                    f"Can't plot {axis_name} data with incompatible units ({unit}, {target})."
                )
        return target

    def _base_plot_values(self, rows, requested_unit):
        target = self.dataset._physical_unit_for_scalar(self.base, requested_unit)
        values = []
        for position in rows:
            scalar = self.dataset._physical_scalar_at(position, self.base)
            if scalar.unit.dimension != target.dimension:
                raise TypeError(
                    f"Can't plot {self.base} data with incompatible units ({scalar.unit}, {target})."
                )
            values.append(scalar.rvalue / target.scale.ratio)
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Mapping base column {self.base} contains nonfinite values.")
        return values, target

    @staticmethod
    def _grids_aligned(plot_rows):
        reference = plot_rows[0]['source']
        return all(
            len(row['source']) == len(reference)
            and np.allclose(row['source'], reference, equal_nan=False)
            for row in plot_rows[1:]
        )

    def _plot_aligned(self, ax, base_edges, plot_rows, cmap, limits, kwargs):
        source_edges = self._create_corners(plot_rows[0]['source'])
        z_values = np.column_stack([row['value'] for row in plot_rows])
        mesh = ax.pcolormesh(
            base_edges,
            source_edges,
            z_values,
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
            **kwargs,
        )
        return mesh

    def _plot_strips(self, ax, base_edges, plot_rows, cmap, limits, kwargs):
        mesh = None
        for index, row in enumerate(plot_rows):
            source_edges = self._create_corners(row['source'])
            mesh = ax.pcolormesh(
                base_edges[index:index + 2],
                source_edges,
                row['value'][:, np.newaxis],
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
                **kwargs,
            )
        return mesh

    @staticmethod
    def _finite_limits(plot_rows, clim):
        if clim is not None:
            if len(clim) != 2 or clim[0] >= clim[1]:
                raise ValueError("clim should be a (min, max) pair with min < max.")
            return float(clim[0]), float(clim[1])
        finite = np.concatenate([
            row['value'][np.isfinite(row['value'])]
            for row in plot_rows
        ])
        if finite.size == 0:
            raise ValueError("Mapping values contain no finite data.")
        minimum = float(np.min(finite))
        maximum = float(np.max(finite))
        if minimum == maximum:
            padding = abs(minimum) * 0.01 or 1.0
            minimum -= padding
            maximum += padding
        return minimum, maximum

    @staticmethod
    def _create_corners(source):
        source = np.asarray(source, dtype=float)
        if source.size < 2:
            raise ValueError("At least two points are required to create mapping cell edges.")
        if not np.isfinite(source).all():
            raise ValueError("Mapping coordinates contain nonfinite values.")
        if np.any(np.diff(source) <= 0):
            raise ValueError("Mapping coordinates should be strictly increasing.")
        corner = np.empty(source.size + 1, dtype=float)
        corner[1:-1] = (source[:-1] + source[1:]) / 2
        corner[0] = source[0] - (source[1] - source[0]) / 2
        corner[-1] = source[-1] + (source[-1] - source[-2]) / 2
        return corner

    @staticmethod
    def _raw_axis_label(raw_data, column, unit):
        position = raw_data._resolve_col(column)
        variable = raw_data.columns.loc[position, 'variable']
        return r"$%s\ \mathrm{(%s)}$" % (variable.abvar, unit.latex)

    def _get_extra_info(self):
        if self.base == 'temperature' and 'field' in self.ds.columns:
            values = self.ds.loc[:, 'field'].unique()
            return f'_{values[0]}T' if len(values) == 1 else ''
        if self.base == 'field' and 'temperature' in self.ds.columns:
            values = self.ds.loc[:, 'temperature'].unique()
            return f'_{values[0]}K' if len(values) == 1 else ''
        return ''

    def _row_error(self, position, message):
        context = self.dataset._raw_expr_context(position)
        return f"Mapping row {position}{context}: {message}"

    @staticmethod
    def _deprecated(old, new):
        warnings.warn(
            f"{old} is deprecated; use {new}.",
            DeprecationWarning,
            stacklevel=3,
        )
