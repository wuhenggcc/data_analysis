import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from dataclasses import dataclass
from numbers import Real

from data_analysis.general import (
    NATURE_AXIS_LABEL_SIZE, NATURE_DPI, NATURE_FONT_FAMILY,
    NATURE_LEGEND_SIZE, axes_default, check_iter, combined_legend, linear_fit,
    publication_subplots, read_data, register_twin_axis, save_figure,
)
from data_analysis.general.column_alias import parse_header_column, parse_header_columns
from data_analysis.quantity import PhysNum, PhysScalar, PhysVar, PhysUnit, Scale


@dataclass(frozen=True)
class SweepSegment:
    direction: str
    run: int | str = 0
    start: Real | str | None = None
    end: Real | str | None = None

    BOUND_KEYWORDS = frozenset({'max', 'min', '-max', '-min'})

    def __post_init__(self):
        if self.direction not in ('up', 'down'):
            raise ValueError("direction should be 'up' or 'down'.")
        if not (
            isinstance(self.run, int) and not isinstance(self.run, bool)
            or self.run in ('first', 'last')
        ):
            raise ValueError("run should be 'first', 'last', or an integer index.")
        for name, value in (('start', self.start), ('end', self.end)):
            if isinstance(value, str):
                if value not in self.BOUND_KEYWORDS:
                    supported = ', '.join(sorted(self.BOUND_KEYWORDS))
                    raise ValueError(
                        f"Unsupported {name} keyword {value!r}; use one of {supported}."
                    )
            elif value is not None and not isinstance(value, Real):
                raise TypeError(f"{name} should be a real number, extrema keyword, or None.")
        if isinstance(self.start, Real) and isinstance(self.end, Real):
            if self.direction == 'up' and self.start > self.end:
                raise ValueError("An up segment requires start <= end.")
            if self.direction == 'down' and self.start < self.end:
                raise ValueError("A down segment requires start >= end.")


@dataclass
class RawDataColumn():
    series: pd.Series
    unit: PhysUnit
    name: str | None = None

    def __post_init__(self):
        self.variable = PhysVar.from_var(self.unit.var)

    def _check_dimension(self, other):
        if self.unit.dimension != other.unit.dimension:
            raise TypeError(f"Can't calculate between different units ({self.unit}, {other.unit})")

    def _other_as_self_scale(self, other):
        self._check_dimension(other)
        ratio = other.unit.scale.ratio / self.unit.scale.ratio
        return other.series * ratio

    def _scalar_as_self_scale(self, other):
        if self.unit.dimension != other.unit.dimension:
            raise TypeError(f"Can't calculate between different units ({self.unit}, {other.unit})")
        ratio = other.unit.scale.ratio / self.unit.scale.ratio
        return other.value * ratio

    def _binary_scalar(self, other, operator):
        if operator == 'add':
            return RawDataColumn(self.series + other, self.unit, self.name)
        if operator == 'sub':
            return RawDataColumn(self.series - other, self.unit, self.name)
        if operator == 'mul':
            return RawDataColumn(self.series * other, self.unit, self.name)
        if operator == 'truediv':
            return RawDataColumn(self.series / other, self.unit, self.name)
        return NotImplemented

    def __add__(self, other):
        if isinstance(other, RawDataColumn):
            return RawDataColumn(self.series + self._other_as_self_scale(other), self.unit)
        if isinstance(other, PhysScalar):
            return RawDataColumn(self.series + self._scalar_as_self_scale(other), self.unit, self.name)
        if isinstance(other, Real):
            return self._binary_scalar(other, 'add')
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, RawDataColumn):
            return RawDataColumn(self.series - self._other_as_self_scale(other), self.unit)
        if isinstance(other, PhysScalar):
            return RawDataColumn(self.series - self._scalar_as_self_scale(other), self.unit, self.name)
        if isinstance(other, Real):
            return self._binary_scalar(other, 'sub')
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, RawDataColumn):
            return RawDataColumn(self.series * other.series, self.unit * other.unit)
        if isinstance(other, PhysScalar):
            return RawDataColumn(self.series * other.value, self.unit * other.unit)
        if isinstance(other, Real):
            return self._binary_scalar(other, 'mul')
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, RawDataColumn):
            return RawDataColumn(self.series / other.series, self.unit / other.unit)
        if isinstance(other, PhysScalar):
            return RawDataColumn(self.series / other.value, self.unit / other.unit)
        if isinstance(other, Real):
            return self._binary_scalar(other, 'truediv')
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        if isinstance(other, PhysScalar):
            return RawDataColumn(self._scalar_as_self_scale(other) - self.series, self.unit, self.name)
        if isinstance(other, Real):
            return RawDataColumn(other - self.series, self.unit, self.name)
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

class RawData():
    def __init__(self, raw_data: pd.DataFrame, record=None) -> None:
        self.data = raw_data
        self._inventory_record = record
        self._dataset_owner = None
        self._dataset_file_id = None
        self._add_elapsed_time()
        self._trim_columns()
        self._create_columns()

    def _add_elapsed_time(self):
        columns = parse_header_columns(self.data.columns)
        if any(column.alias == 'etime' for column in columns):
            return
        timestamp = next((column for column in columns if column.kind == 'time' and column.alias == 'time'), None)
        if timestamp is None:
            return

        unit = timestamp.unit or 's'
        try:
            time_unit = PhysUnit.from_str(unit)
        except ValueError as exc:
            raise ValueError(f'Invalid timestamp unit {unit!r}.') from exc
        if time_unit.dimension != PhysUnit.from_str('s').dimension:
            raise ValueError(f'Timestamp unit {unit!r} must be a time unit.')

        values = self.data.iloc[:, timestamp.idx]
        if pd.api.types.is_datetime64_any_dtype(values.dtype):
            raise ValueError('Timestamp column must contain numeric values.')
        try:
            numeric = pd.to_numeric(values, errors='raise')
        except (TypeError, ValueError) as exc:
            raise ValueError('Timestamp column must contain numeric values.') from exc
        elapsed = numeric - numeric.iloc[0] if not numeric.empty else pd.Series(
            dtype=float, index=self.data.index,
        )
        self.data = self.data.copy()
        self.data[f'elapsed_time ({unit})'] = elapsed

    def set_condition(self, key, value, unit='', *, inventory=None, file_id=None,
                      source='manual', reason='', save=False):
        """Correct this file's scalar condition through its owning inventory."""
        owner = self._dataset_owner() if self._dataset_owner is not None else None
        if owner is not None:
            if file_id is not None and file_id != self._dataset_file_id:
                raise ValueError(
                    f'RawData belongs to file_id {self._dataset_file_id!r}, not {file_id!r}.'
                )
            owner.set_condition(
                self._dataset_file_id, key, value, unit=unit, inventory=inventory,
                source=source, reason=reason, save=save,
            )
            return self

        if inventory is None or file_id is None:
            raise ValueError('Detached RawData requires both inventory and file_id.')
        from data_analysis.initialization import DataInventory

        if not isinstance(inventory, DataInventory):
            raise TypeError('inventory must be a DataInventory instance.')
        inventory.set_condition(
            file_id, key, value, unit=unit, source=source, reason=reason,
            save=save,
        )
        self._inventory_record = inventory.record(file_id)
        return self

    @classmethod
    def from_file(cls, filepath, filename, title_line=0, data_line=1, dialect=None, record=None):
        data = read_data(filepath, filename, title_line, data_line, dialect)
        return cls(data, record=record)

    def take_rows(self, positions, *, reverse=False, reset_index=True):
        """Return selected positional rows while preserving column metadata."""
        positions = list(positions)
        data = self.data.iloc[positions, :].copy()
        if reverse:
            data = data.iloc[::-1, :]
        if reset_index:
            data = data.reset_index(drop=True)
        result = RawData(data, record=self._inventory_record)
        result._columns = self._columns.copy(deep=True)
        result.data.columns = result._columns['full'].tolist()
        return result

    def del_column(self, cols, inverse=False, key=False):
        tempcols = check_iter(cols)
        if inverse:
            if key:
                dropcol = self.data.columns.tolist()
                for dcol in tempcols:
                    dropcol.remove(dcol)
            else:
                cols = list(range(self.data.columns.size))
                for dcol in tempcols:
                    cols.remove(dcol)
                dropcol = [self.data.columns[col] for col in cols]
        else:
            if key:
                dropcol = tempcols
            else:
                dropcol = [self.data.columns[col] for col in cols]
        temp_data = self.data.drop(columns=dropcol)
        new_data = RawData(temp_data)
        return new_data
        #self.update_columns()
    
    def _trim_columns(self):
        #self._columns = list(self.data.columns)
        self.temp_column_keys = []
        for column_key in self.data.columns:
            self.temp_column_keys.append(column_key.split('(')[0].strip(' '))
        #self.data.columns = column_keys

    def _create_columns(self):
        parsed_columns = parse_header_columns(self.data.columns)
        units = [self._unit_from_parsed_column(column) for column in parsed_columns]
        variables = [PhysVar.from_var(unit.var) for unit in units]
        #print(units, variables)
        self._columns = {
            'full': list(self.data.columns),
            'short': self.temp_column_keys,
            'alias': [column.alias for column in parsed_columns],
            'kind': [column.kind for column in parsed_columns],
            'channel': [column.channel for column in parsed_columns],
            'role': [column.role for column in parsed_columns],
            'component': [column.component for column in parsed_columns],
            'harmonic': [column.harmonic for column in parsed_columns],
            'unit': units,
            'variable': variables,
            'label': [''*i for i in range(len(self.data.columns))],
            'color': [''*i for i in range(len(self.data.columns))],
        }
        #print(self._columns)
        self._columns = pd.DataFrame(self._columns)
        self._apply_inventory_record_columns()

    @staticmethod
    def _unit_from_parsed_column(column):
        unit = column.unit
        if unit == '' and column.kind == 'time':
            unit = 's'
        if unit == '':
            unit = 'a.u.'
        try:
            return PhysUnit.from_str(unit)
        except ValueError:
            return PhysUnit.from_str('a.u.')

    def _apply_inventory_record_columns(self):
        if self._inventory_record is None:
            return
        columns = getattr(self._inventory_record, 'columns', None)
        if not columns:
            return
        editable_fields = ['alias', 'kind', 'channel', 'role', 'component', 'harmonic']
        for column in columns.values():
            column_position = column.get('idx') if isinstance(column, dict) else getattr(column, 'idx', None)
            try:
                column_position = int(column_position)
            except (TypeError, ValueError):
                continue
            if column_position not in self._columns.index:
                continue
            for field in editable_fields:
                value = column.get(field) if isinstance(column, dict) else getattr(column, field, '')
                self._columns.loc[column_position, field] = value
            unit = column.get('unit') if isinstance(column, dict) else getattr(column, 'unit', '')
            if unit:
                try:
                    self._columns.loc[column_position, 'unit'] = PhysUnit.from_str(unit)
                    self._columns.loc[column_position, 'variable'] = PhysVar.from_var(self._columns.loc[column_position, 'unit'].var)
                except ValueError:
                    pass

    def set_label(self, col, new_label):
        self._columns.loc[col, 'label'] = new_label
    
    def set_unit(self, col, new_unit):
        self._columns.loc[col, 'unit'] = PhysUnit.from_str(new_unit)
        self._columns.loc[col, 'variable'] = PhysVar.from_var(self._columns.loc[col, 'unit'].var)
        self._verify_columns()

    def set_color(self, col, color):
        self.columns.loc[col, 'color'] = color

    def set_column(self, col, key, text):
        self._columns.loc[col, key] = text
    
    def set_variable(self, col, variable):
        self._columns.loc[col, 'variable'] = PhysVar.from_var(variable)

    def update_columns(self):
        drop_list = []
        for column_key in self.data.columns:
            if column_key not in self._columns['full'].values:
                self._set_or_add_column_metadata(column_key, self._unit_from_key(column_key), verify=False)
        for column_position in self._columns.index:
            if (self._columns.loc[column_position, 'full'] not in self.data.columns) and (self._columns.loc[column_position, 'short'] not in self.data.columns):
                drop_list.append(column_position)
        if len(drop_list):
            self._columns = self._columns.drop(drop_list)
            self._columns = self._columns.reset_index(drop=True)
            self._columns = self._columns.fillna('')
        self._verify_columns()
    
    def _verify_columns(self):
        for column_position in self._columns.index:
            full_key = self._columns.loc[column_position, 'full']
            short_key = self._columns.loc[column_position, 'short'] or full_key.split('(')[0].strip()
            unit_key = str(self._columns.loc[column_position, 'unit'])
            expected_key = f"{short_key} ({unit_key})"
            if full_key != expected_key:
                if full_key in self.data.columns:
                    self.data = self.data.rename(columns={full_key: expected_key})
                self._columns.loc[column_position, 'full'] = expected_key
        if len(self.data.columns) == len(self._columns):
            self.data.columns = self._columns['full'].tolist()

    @property
    def columns(self):
        return self._columns

    @property
    def measures(self):
        if self._inventory_record is not None:
            roles = getattr(self._inventory_record, 'roles', {}) or {}
            aliases = roles.get('measures', [])
        else:
            aliases = self._columns.loc[
                self._columns['kind'] == 'voltage_measure', 'alias'
            ].tolist()
        return list(dict.fromkeys(alias for alias in aliases if alias != ''))

    def __getitem__(self, col):
        if isinstance(col, (list, tuple, slice)):
            raise TypeError("RawData expression access only supports a single column.")
        column_position = self._resolve_col(col)
        column_key = self._columns.loc[column_position, 'full']
        return RawDataColumn(
            self.data.loc[:, column_key],
            self._columns.loc[column_position, 'unit'],
            column_key,
        )

    def __setitem__(self, key, value):
        key = str(key).strip()
        parsed_key = parse_header_column(len(self.data.columns), key)
        target_unit = PhysUnit.from_str(parsed_key.unit) if parsed_key.unit else None

        if isinstance(value, RawDataColumn):
            if target_unit is None:
                target_unit = value.unit
                new_values = value.series
            else:
                new_values = self._rescale_series_to_unit(value, target_unit)
        else:
            if target_unit is None:
                target_unit = PhysUnit.from_str('a.u.')
            new_values = self._assignment_series(value)

        if parsed_key.unit:
            full_key = key
        else:
            full_key = f"{key} ({target_unit})"
        self._assign_data_column(key, full_key, new_values)
        self._set_or_add_column_metadata(full_key, target_unit)

    def _assignment_series(self, value):
        if isinstance(value, pd.Series):
            return value
        if np.isscalar(value):
            return pd.Series([value] * len(self.data.index), index=self.data.index)
        return pd.Series(value, index=self.data.index)

    @staticmethod
    def _rescale_series_to_unit(column, target_unit):
        if column.unit.dimension != target_unit.dimension:
            raise TypeError(f"Can't assign {column.unit} values to {target_unit}.")
        ratio = column.unit.scale.ratio / target_unit.scale.ratio
        return column.series * ratio

    def _assign_data_column(self, key, full_key, values):
        try:
            column_position = self._resolve_col(key)
        except KeyError:
            column_position = None
        if column_position is not None:
            old_full_key = self._columns.loc[column_position, 'full']
            if old_full_key != full_key:
                self.data = self.data.rename(columns={old_full_key: full_key})
        self.data.loc[:, full_key] = values

    def _unit_from_key(self, full_key):
        parsed_column = parse_header_column(len(self._columns), full_key)
        return self._unit_from_parsed_column(parsed_column)

    def _column_metadata_row(self, full_key, unit, variable=None, label='', color=''):
        parsed_column = parse_header_column(len(self._columns), full_key)
        short_key = full_key.split('(')[0].strip()
        if variable is None:
            variable = PhysVar.from_var(unit.var)
        return {
            'full': full_key,
            'short': short_key,
            'alias': parsed_column.alias,
            'kind': parsed_column.kind,
            'channel': parsed_column.channel,
            'role': parsed_column.role,
            'component': parsed_column.component,
            'harmonic': parsed_column.harmonic,
            'unit': unit,
            'variable': variable,
            'label': label,
            'color': color,
        }

    def _set_or_add_column_metadata(self, full_key, unit, variable=None, label=None, color=None, verify=True):
        row = self._column_metadata_row(
            full_key,
            unit,
            variable,
            label='' if label is None else label,
            color='' if color is None else color,
        )
        short_key = row['short']
        if full_key in self._columns['full'].values:
            column_position = self._columns.loc[self._columns['full']==full_key].index[0]
            if label is None:
                row['label'] = self._columns.loc[column_position, 'label']
            if color is None:
                row['color'] = self._columns.loc[column_position, 'color']
            for column_key, column_value in row.items():
                self._columns.loc[column_position, column_key] = column_value
        elif short_key in self._columns['short'].values:
            column_position = self._columns.loc[self._columns['short']==short_key].index[0]
            if label is None:
                row['label'] = self._columns.loc[column_position, 'label']
            if color is None:
                row['color'] = self._columns.loc[column_position, 'color']
            for column_key, column_value in row.items():
                self._columns.loc[column_position, column_key] = column_value
        else:
            self._columns = pd.concat([self._columns, pd.DataFrame([row])], ignore_index=True)
        if verify:
            self._verify_columns()

    def _resolve_col(self, col):
        if isinstance(col, str):
            if col in self._columns['alias'].values:
                return self._columns.loc[self._columns['alias']==col].index[0]
            if col in self._columns['full'].values:
                return self._columns.loc[self._columns['full']==col].index[0]
            if col in self._columns['short'].values:
                return self._columns.loc[self._columns['short']==col].index[0]
            raise KeyError(f"Can't find column alias or name: {col}.")
        return col

    def _resolve_cols(self, cols):
        return [self._resolve_col(col) for col in check_iter(cols)]
    
    def auto_scale(self, cols: int|list, new_scale=None):
        #bug: the scale of different columns with same variables are not aligned
        #print("Please make not to plot two columns with different unit scales in a same plot! There's a bug here.")
        cols = self._resolve_cols(cols)
        #keys = self._get_keys(cols)
        new_scales = []
        for col in cols:
            temp_num = self.data.iloc[:,col].abs().max()
            temp_num = PhysNum.from_str(temp_num)
            prev_temp_num_scale = temp_num.scale
            temp_num.auto_scale()
            self.data.iloc[:,col] = self.data.iloc[:,col] / (temp_num.scale-prev_temp_num_scale).ratio
            new_unit_scale = temp_num.scale - prev_temp_num_scale + self._columns['unit'][col].scale
            self.set_unit(col, str(new_unit_scale.scale)+str(self._columns['unit'][col]._var.unit))
        self._verify_columns()
            
    def rescale(self, cols, new_scale):
        cols = self._resolve_cols(cols)
        #keys = self._get_keys(cols)
        new_scale = Scale.from_prefix(new_scale)
        for column_count, col in enumerate(cols):
            self.data.iloc[:,col] = self.data.iloc[:,col] / (new_scale-self._columns['unit'][col].scale).ratio
            #print(str(new_scale.scale)+str(self._columns['unit'][col]))
            self.set_unit(col, str(new_scale.scale)+self._columns['unit'][col]._var.unit)
        self._verify_columns()

    def plot(self, xcols, ycols, *, ax=None, fig=None, plottype='xy',
             colors=None, labels=None, legend='auto', **kwargs):
        """Plot one or more column pairs with consistent per-call styling."""
        xcols = self._resolve_cols(xcols)
        ycols = self._resolve_cols(ycols)
        if len(xcols) != len(ycols):
            raise ValueError(f"x ({len(xcols)}) have different shape with y ({len(ycols)}).")
        if not xcols:
            raise ValueError("At least one x/y column pair is required.")

        if ax is None:
            if fig is not None:
                raise ValueError("ax is required when fig is provided.")
            fig, ax = publication_subplots()
        elif fig is None:
            fig = ax.figure
        elif ax.figure is not fig:
            raise ValueError("fig and ax must belong to the same Matplotlib figure.")

        line_color = kwargs.pop('color', None)
        line_label = kwargs.pop('label', None)
        if colors is not None and line_color is not None:
            raise ValueError("Use either color= or colors=, not both.")
        if labels is not None and line_label is not None:
            raise ValueError("Use either label= or labels=, not both.")
        colors = self._plot_styles(
            colors if colors is not None else line_color,
            len(ycols), 'colors', self._column_styles(ycols, 'color'),
        )
        labels = self._plot_styles(
            labels if labels is not None else line_label,
            len(ycols), 'labels', self._column_styles(ycols, 'label'),
        )

        xlabel = kwargs.pop('xlabel', None)
        ylabel = kwargs.pop('ylabel', None)
        requested_xunit = kwargs.pop('xunit', None)
        requested_yunit = kwargs.pop('yunit', None)
        xunit = self._common_plot_unit(xcols, requested_xunit, 'x')
        yunit = self._common_plot_unit(ycols, requested_yunit, 'y')

        normalized_type = plottype.lower()
        if normalized_type not in ('xy', 'iv', 'ivflip'):
            raise ValueError(f"{plottype} is not supported!")
        if normalized_type == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')

        for index, (xcol, ycol) in enumerate(zip(xcols, ycols)):
            line_kwargs = dict(kwargs)
            if colors[index] not in (None, ''):
                line_kwargs['color'] = colors[index]
            if labels[index] not in (None, ''):
                line_kwargs['label'] = labels[index]
            if normalized_type == 'ivflip':
                self.plot_ivflip(ax, xcol, ycol, **line_kwargs)
            else:
                xdata, ydata, line_kwargs = self.get_plot_series(
                    xcol, ycol, xunit=xunit, yunit=yunit, **line_kwargs,
                )
                ax.plot(xdata, ydata, **line_kwargs)

        self.set_axis_labels(
            ax, xcols[0], ycols[0], xlabel, ylabel,
            xunit=xunit.latex, yunit=yunit.latex,
        )
        if legend in ('auto', 'normal') and (
            legend == 'normal' or any(label not in (None, '') for label in labels)
        ):
            self.show_legends(ax)
        elif legend not in ('auto', 'normal', None):
            raise ValueError("legend must be 'auto', 'normal', or None.")
        axes_default(ax)
        self.fig = fig
        return fig, ax

    def show(self, xcols, ycols, plottype='xy', **kwargs):
        return self.plot(xcols, ycols, plottype=plottype, **kwargs)

    def add_show(self, ax, xcols, ycols, **kwargs):
        _, ax = self.plot(xcols, ycols, ax=ax, **kwargs)
        return ax

    @staticmethod
    def _plot_styles(values, count, name, defaults):
        if values is None:
            return list(defaults)
        if isinstance(values, str) or not hasattr(values, '__iter__'):
            return [values] * count
        values = list(values)
        if len(values) != count:
            raise ValueError(f"{name} must contain {count} values, got {len(values)}.")
        return values

    def _column_styles(self, columns, key):
        return [self._columns.loc[column, key] for column in columns]

    def _common_plot_unit(self, columns, requested_unit, axis_name):
        units = [self._columns.loc[column, 'unit'] for column in columns]
        target = requested_unit
        if target is None:
            target = units[0]
        elif not isinstance(target, PhysUnit):
            target = PhysUnit.from_str(target)
        for unit in units:
            if unit.dimension != target.dimension:
                raise TypeError(
                    f"Can't plot {axis_name}-axis data with incompatible units "
                    f"({unit}, {target})."
                )
        return target

    def add_twin(self, ax, xcols, ycols, **kwargs):
        ax2 = ax.twinx()
        register_twin_axis(ax, ax2)
        self.plot(xcols, ycols, ax=ax2, **kwargs)
        return ax2
    
    def plot_simple(self, ax, xcol, ycol, **kwargs):
        xdata, ydata, kwargs = self.get_plot_series(xcol, ycol, **kwargs)
        ax.plot(xdata, ydata, **kwargs)

    def get_plot_series(self, xcol, ycol, xunit=None, yunit=None, **kwargs):
        xcol = self._resolve_col(xcol)
        ycol = self._resolve_col(ycol)
        supported_kwargs = ['mask_ol', 'ol_threshold','ignore', 'xmin', 'xmax', 'ymin', 'ymax']
        skeys = {}
        skeys['mask_ol'] = kwargs.get('mask_ol')
        skeys['ol_threshold'] = kwargs.get('ol_threshold')
        skeys['ignore'] = kwargs.get('ignore')
        skeys['xmin'] = kwargs.get('xmin')
        skeys['xmax'] = kwargs.get('xmax')
        skeys['ymin'] = kwargs.get('ymin')
        skeys['ymax'] = kwargs.get('ymax')
        data_positions = self.data.index
        if skeys['mask_ol'] is not None:
            if skeys['ol_threshold'] is None:
                skeys['ol_threshold'] = 1e20
                kwargs.pop('ol_threshold')
            data_positions = self._check_limit(ycol, skeys['ol_threshold'], '<', data_positions)
            data_positions = self._check_limit(xcol, skeys['ol_threshold'], '<', data_positions)
            kwargs.pop('mask_ol')
        if skeys['ignore'] is not None:
            skeys['ignore'] = check_iter(skeys['ignore'])
            for ign in skeys['ignore']:
                data_positions = data_positions.drop(ign)
            kwargs.pop('ignore')
        if skeys['xmin'] is not None:
            data_positions = self._check_limit(xcol, skeys['xmin'], '>', data_positions)
            kwargs.pop('xmin')
        if skeys['xmax'] is not None:
            data_positions = self._check_limit(xcol, skeys['xmax'], '<', data_positions)
            kwargs.pop('xmax')
        if skeys['ymin'] is not None:
            data_positions = self._check_limit(ycol, skeys['ymin'], '>', data_positions)
            kwargs.pop('ymin')
        if skeys['ymax'] is not None:
            data_positions = self._check_limit(ycol, skeys['ymax'], '<', data_positions)
            kwargs.pop('ymax')
        for skey in supported_kwargs:
            try:
                kwargs.pop(skey)
            except KeyError:
                continue
        xshift, yshift, kwargs = self._check_xyshift(**kwargs)
        xcol_title = self.columns.loc[xcol, 'full']
        ycol_title = self.columns.loc[ycol, 'full']
        xdata = self.data.loc[data_positions, xcol_title]
        ydata = self.data.loc[data_positions, ycol_title]
        if xunit is not None:
            xunit = PhysUnit.from_str(xunit) if not isinstance(xunit, PhysUnit) else xunit
            xdata = self._convert_plot_series(xdata, self.columns.loc[xcol, 'unit'], xunit)
        if yunit is not None:
            yunit = PhysUnit.from_str(yunit) if not isinstance(yunit, PhysUnit) else yunit
            ydata = self._convert_plot_series(ydata, self.columns.loc[ycol, 'unit'], yunit)
        return xdata + xshift, ydata + yshift, kwargs

    @staticmethod
    def _convert_plot_series(series, source_unit, target_unit):
        if source_unit.dimension != target_unit.dimension:
            raise TypeError(f"Can't plot {source_unit} data as {target_unit}.")
        ratio = source_unit.scale.ratio / target_unit.scale.ratio
        return series * ratio

    def plot_xy(self, ax, xcol, ycol, **kwargs):
        label = kwargs.get('label')
        if label is None:
            try:
                label = self._columns.loc[ycol, 'label']
            except KeyError:
                label = None
            kwargs['label']=label
        self.plot_simple(ax, xcol, ycol, **kwargs)
        xlabel=kwargs.get('xlabel')
        ylabel=kwargs.get('ylabel')
        self.set_axis_labels(ax, xcol, ycol, xlabel, ylabel)

    def plot_iv(self, ax, x, y, **kwargs):
        ax.axhline(y=0, color='grey', ls='--')
        ax.axvline(x=0, color='grey', ls='--')
        self.plot_xy(ax, x, y, **kwargs)

    def plot_error(self, ax, xcol, ycol, yerrcol, **kwargs):
        xcol = self._resolve_col(xcol)
        ycol = self._resolve_col(ycol)
        yerrcol = self._resolve_cols(yerrcol)
        mask_ol = kwargs.get('mask_ol')
        ol_threshold = kwargs.get('ol_threshold')
        if mask_ol:
            if ol_threshold is None:
                ol_threshold = 1e35
            xx = self.data.iloc[:,xcol].mask(abs(self.data.iloc[:,xcol])>ol_threshold)
            yy = self.data.iloc[:,ycol].mask(abs(self.data.iloc[:,ycol])>ol_threshold)
            yerr = [self.data.iloc[:,yerrcol[0]], self.data.iloc[:,yerrcol[1]]]
            try:
                kwargs.pop('mask_ol')
                kwargs.pop('ol_threshold')
            except KeyError:
                pass
        else:
            xx = self.data.iloc[:,xcol]
            yy = self.data.iloc[:,ycol]
            yerr = [self.data.iloc[:,yerrcol[0]], self.data.iloc[:,yerrcol[1]]]
        xlabel=kwargs.get('xlabel')
        ylabel=kwargs.get('ylabel')
        try:
            kwargs.pop('xlabel')
            kwargs.pop('ylabel')
        except KeyError:
            pass
        ax.errorbar(xx, yy, yerr, **kwargs)
        self.set_axis_labels(ax, xcol, ycol, xlabel, ylabel)
    
    def plot_ivflip(self, ax, xcol, ycol, **kwargs):
        xcol = self._resolve_col(xcol)
        ycol = self._resolve_col(ycol)
        ax.axhline(y=0, color='grey', ls='--')
        zero_positions = np.flatnonzero(self.data.iloc[:,xcol].to_numpy()==0)
        if len(zero_positions)==0:
            print("Can't find zero in the data!")
            return
        if len(zero_positions)==3:
            middle_zero = zero_positions[1]
        else:
            middle_zero = zero_positions[-2] if len(zero_positions) >= 2 else zero_positions[0]
        xxp = self.data.iloc[:middle_zero, xcol]
        yyp = self.data.iloc[:middle_zero, ycol]
        xxn = -self.data.iloc[middle_zero:, xcol]
        yyn = self.data.iloc[middle_zero:, ycol]
        ax.plot(xxp, yyp, label='positive', **kwargs)
        ax.plot(xxn, yyn, label='negative', **kwargs)
        ax.legend(frameon=False)
        self.set_axis_labels(ax, xcol, ycol)

    def set_axis_labels(self, ax, xcol=None, ycol=None, xlabel=None, ylabel=None, xunit=None, yunit=None):
        """need to be modified"""
        xcol = self._resolve_col(xcol)
        ycol = self._resolve_col(ycol)
        if xunit is None:
            tempxunit = self._columns.loc[xcol, 'unit'].latex
        else:
            tempxunit = xunit
        if yunit is None:
            tempyunit = self._columns.loc[ycol, 'unit'].latex
        else:
            tempyunit = yunit
        if xlabel is None:
            tempxlabel = self._columns.loc[xcol, 'variable'].abvar
        else:
            tempxlabel = xlabel
        if ylabel is None:
            tempylabel = self._columns.loc[ycol, 'variable'].abvar
        else:
            tempylabel = ylabel
        xxlabel = "$%s\\ \\mathrm{(%s)}$" % (tempxlabel, tempxunit)
        yylabel = "$%s\\ \\mathrm{(%s)}$" % (tempylabel, tempyunit)
        ax.set_xlabel(xxlabel, fontsize=NATURE_AXIS_LABEL_SIZE, fontfamily=NATURE_FONT_FAMILY)
        ax.set_ylabel(yylabel, fontsize=NATURE_AXIS_LABEL_SIZE, fontfamily=NATURE_FONT_FAMILY)
    
    def show_legends(self, ax, **kwargs):
        frameon = kwargs.get('frameon')
        fontsize = kwargs.get('fontsize')
        if frameon is None:
            kwargs['frameon'] = False
        else:
            kwargs['frameon'] = frameon
        if fontsize is None:
            kwargs['fontsize'] = NATURE_LEGEND_SIZE
        else:
            kwargs['fontsize'] = fontsize
        ft = fm.FontProperties(family=NATURE_FONT_FAMILY, size=kwargs['fontsize'])
        return combined_legend(ax, prop=ft, **kwargs)

    def save_fig(self, filepath, filename, fig_type=None, *, dpi=NATURE_DPI, close=True,
                 **savefig_kwargs):
        figure = getattr(self, 'fig', None)
        try:
            return save_figure(
                figure, filepath, filename, fig_type,
                dpi=dpi, close=close, **savefig_kwargs,
            )
        finally:
            if close:
                self.fig = None

    def set(self, func, col, item, **kwargs):
        match func:
            case 'set_label':
                fun = self.set_label
            case 'set_unit':
                fun = self.set_unit
            case 'rescale':
                fun = self.rescale
            case 'auto_scale':
                fun = self.auto_scale
            case 'del_column':
                fun = self.del_column
            case 'gen_label':
                fun = self.gen_label
            case 'set_color':
                fun = self.set_color
            case _:
                raise ValueError(f"Unsupported set function: {func}.")
        fun(col, item, **kwargs)
    
    def __repr__(self) -> str:
        return "RawData instance"
    
    def gen_label(self, cols, item=None, **kwargs):
        cols = check_iter(cols)
        prefix = kwargs.get('prefix')
        suffix = kwargs.get('suffix')
        labels = kwargs.get('labels')
        if labels is None:
            autolabel=True
        else:
            autolabel=False
            labels = check_iter(labels)
        if prefix is None:
            prefix = ''
        if suffix is None:
            suffix = ''
        for column_count, col in enumerate(cols):
            if autolabel:
                templabel = self._columns.loc[col,'short'].split('_')[-1]
                templabel = prefix+templabel+suffix
            else:
                templabel = prefix+labels[column_count]+suffix
            self.set_label(col, templabel)
    
    def cal_res(self, colv, current, key='res', unit='Ohm', label=None):
        colv = self._resolve_col(colv)
        try:
            newunit = self._columns['unit'][colv]/PhysUnit.from_str('A')
        except TypeError:
            newunit = PhysUnit.from_str('a.u.')
        values = pd.Series(self.data.iloc[:, colv]/current, index=self.data.index)
        self[key] = RawDataColumn(values, newunit, key)
        new_col = self._resolve_col(key)
        if label is not None:
            self.set_label(new_col,label)
    
    def cal_deri(self, xcol, ycol, key=None, unit='Ohm', label=None):
        return self.derivative(ycol, xcol, key, label)

    def derivative(self, ycol, xcol, result_key=None, label=None):
        x_position = self._resolve_col(xcol)
        y_position = self._resolve_col(ycol)
        x_key = self._columns.loc[x_position, 'full']
        y_key = self._columns.loc[y_position, 'full']
        x_short = self._columns.loc[x_position, 'short']
        y_short = self._columns.loc[y_position, 'short']
        if result_key is None:
            result_key = f'd{y_short}_d{x_short}'

        derivative_values = np.gradient(self.data.loc[:, y_key]) / np.gradient(self.data.loc[:, x_key])
        derivative_series = pd.Series(derivative_values, index=self.data.index)
        derivative_unit = self._columns.loc[y_position, 'unit'] / self._columns.loc[x_position, 'unit']
        self[result_key] = RawDataColumn(derivative_series, derivative_unit, result_key)
        result_col = self._resolve_col(str(result_key).split('(')[0].strip())
        if label is not None:
            self.set_label(result_col, label)
        return result_col

    def sweep_runs(self, col, direction="both", tolerance=0, min_points=2):
        if direction not in ("both", "up", "down"):
            raise ValueError("direction should be 'both', 'up', or 'down'.")
        column_position = self._resolve_col(col)
        column_key = self._columns.loc[column_position, 'full']
        values = self.data.loc[:, column_key].reset_index(drop=True)
        if len(values) < 2:
            return pd.DataFrame(columns=['start', 'end', 'direction', 'n_points', 'x_start', 'x_end'])

        signs = []
        for diff in values.diff().iloc[1:]:
            if diff > tolerance:
                signs.append(1)
            elif diff < -tolerance:
                signs.append(-1)
            else:
                signs.append(0)

        runs = []
        current_sign = None
        start = 0
        for transition_position, sign in enumerate(signs, start=1):
            if sign == 0:
                continue
            if current_sign is None:
                current_sign = sign
                start = transition_position - 1
                continue
            if sign != current_sign:
                self._append_sweep_run(runs, values, start, transition_position - 1, current_sign, min_points)
                start = transition_position - 1
                current_sign = sign
        if current_sign is not None:
            self._append_sweep_run(runs, values, start, len(values) - 1, current_sign, min_points)

        result = pd.DataFrame(runs, columns=['start', 'end', 'direction', 'n_points', 'x_start', 'x_end'])
        if direction != "both" and not result.empty:
            result = result.loc[result['direction']==direction].reset_index(drop=True)
        return result

    @staticmethod
    def _append_sweep_run(runs, values, start, end, sign, min_points):
        n_points = end - start + 1
        if n_points < min_points:
            return
        runs.append({
            'start': start,
            'end': end,
            'direction': 'up' if sign > 0 else 'down',
            'n_points': n_points,
            'x_start': values.iloc[start],
            'x_end': values.iloc[end],
        })

    def extract_sweep(self, col, direction, tolerance=0, min_points=2, run="all"):
        runs = self.sweep_runs(col, direction, tolerance, min_points)
        if runs.empty:
            return RawData(self.data.iloc[0:0].copy(), record=self._inventory_record)
        selected_runs = self._select_sweep_runs(runs, run)
        positions = []
        for _, sweep_run in selected_runs.iterrows():
            positions.extend(range(int(sweep_run['start']), int(sweep_run['end']) + 1))
        positions = list(dict.fromkeys(positions))
        return RawData(self.data.iloc[positions, :].copy(), record=self._inventory_record)

    def extract_sweep_segments(self, col, segments, tolerance=0, min_points=2):
        """Extract bounded sweep runs and concatenate them in recipe order."""
        if isinstance(segments, SweepSegment):
            segments = [segments]
        else:
            try:
                segments = list(segments)
            except TypeError as exc:
                raise TypeError("segments should be a SweepSegment or an iterable of them.") from exc
        if not segments:
            raise ValueError("At least one SweepSegment is required.")
        if min_points < 1:
            raise ValueError("min_points should be at least 1.")
        if tolerance < 0:
            raise ValueError("tolerance should be non-negative.")

        column_position = self._resolve_col(col)
        column_key = self._columns.loc[column_position, 'full']
        values = self.data.loc[:, column_key].reset_index(drop=True)
        positions = []
        seen_positions = set()

        for segment_index, segment in enumerate(segments):
            if not isinstance(segment, SweepSegment):
                raise TypeError(
                    f"Segment {segment_index} should be a SweepSegment, "
                    f"got {type(segment).__name__}."
                )
            runs = self.sweep_runs(
                col, direction=segment.direction,
                tolerance=tolerance, min_points=min_points,
            )
            if runs.empty:
                raise ValueError(
                    f"Segment {segment_index} has no {segment.direction} sweep runs."
                )
            try:
                selected_run = self._select_sweep_runs(runs, segment.run).iloc[0]
            except IndexError as exc:
                raise ValueError(
                    f"Segment {segment_index} cannot select {segment.direction} "
                    f"run {segment.run!r}; {len(runs)} run(s) are available."
                ) from exc

            run_start = int(selected_run['start'])
            run_end = int(selected_run['end'])
            run_values = values.iloc[run_start:run_end + 1]
            start = selected_run['x_start'] if segment.start is None else self._resolve_sweep_bound(
                segment.start, run_values, segment_index, segment.direction,
            )
            end = selected_run['x_end'] if segment.end is None else self._resolve_sweep_bound(
                segment.end, run_values, segment_index, segment.direction,
            )
            if segment.direction == 'up' and start > end:
                raise ValueError(f"Segment {segment_index} requires start <= end.")
            if segment.direction == 'down' and start < end:
                raise ValueError(f"Segment {segment_index} requires start >= end.")

            if segment.direction == 'up':
                mask = (run_values >= start - tolerance) & (run_values <= end + tolerance)
            else:
                mask = (run_values <= start + tolerance) & (run_values >= end - tolerance)
            selected_positions = run_values.index[mask].tolist()
            if len(selected_positions) < min_points:
                raise ValueError(
                    f"Segment {segment_index} contains {len(selected_positions)} point(s) "
                    f"after clipping; at least {min_points} are required."
                )
            for position in selected_positions:
                if position not in seen_positions:
                    seen_positions.add(position)
                    positions.append(position)

        result = RawData(
            self.data.iloc[positions, :].copy(),
            record=self._inventory_record,
        )
        result._columns = self._columns.copy(deep=True)
        result._verify_columns()
        return result

    @staticmethod
    def _resolve_sweep_bound(bound, run_values, segment_index, direction):
        if not isinstance(bound, str):
            return bound
        clean_values = run_values.dropna()
        if bound in ('max', 'min'):
            candidates = clean_values.loc[clean_values > 0]
            side = 'positive'
        else:
            candidates = clean_values.loc[clean_values < 0]
            side = 'negative'
        if candidates.empty:
            raise ValueError(
                f"Segment {segment_index} cannot resolve {bound!r}: selected "
                f"{direction} run has no nonzero {side} values."
            )
        if bound == 'max':
            return candidates.max()
        if bound == 'min':
            return candidates.min()
        if bound == '-max':
            return candidates.min()
        return candidates.max()

    @staticmethod
    def _select_sweep_runs(runs, run):
        if run == "all":
            return runs
        if run == "first":
            return runs.iloc[[0]]
        if run == "last":
            return runs.iloc[[-1]]
        if isinstance(run, int):
            return runs.iloc[[run]]
        raise ValueError("run should be 'all', 'first', 'last', or an integer index.")

    def export_data(self, filepath, filename):
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        title_df = self._columns
        titles = []
        for colidx in title_df.index:
            if title_df.loc[colidx,'short'] == '':
                title_prefix = title_df.loc[colidx,'full']
            else:
                title_prefix = title_df.loc[colidx, 'short']
            titles.append(' '.join([title_prefix, f"({str(title_df.loc[colidx,'unit'])})"]))
        title_line = '\t'.join(titles)
        #print(title_line)
        with open(os.path.join(filepath, filename), 'w') as wf:
            wf.write(title_line+'\n')
            for dataidx in self.data.index:
                line = '\t'.join(map(str, self.data.loc[dataidx,:]))
                wf.write(line+'\n')

    def factor_data(self, coly, factor=1.022):
        """
        divide the data of the coly by the factor.
        default factor value is 1.022, which is the factor of M2b2."""
        if factor is None:
            factor = 1.022
        self.data.iloc[:,coly]/=factor
    
    def norm_data(self, coly, normidx=None, normvalue=None):
        coly = self._resolve_col(coly)
        newkey = 'norm_'+self._columns.loc[coly, 'short'] + ' (%)'
        if normvalue is None:
            values = self.data.iloc[:,coly]/self.data.iloc[normidx, coly]
        else:
            values = self.data.iloc[:,coly]/normvalue
        self[newkey] = RawDataColumn(pd.Series(values, index=self.data.index), PhysUnit.from_str('%'), newkey)
        tempcol = self._resolve_col('norm_'+self._columns.loc[coly, 'short'])
        self._set_or_add_column_metadata(newkey, PhysUnit.from_str('%'), variable=PhysVar.from_var('Norm'))
        return tempcol
    
    def _check_xyshift(self, **kwargs):
        xshift = kwargs.get('xshift')
        yshift = kwargs.get('yshift')
        if xshift is None:
            xshift = 0
        if yshift is None:
            yshift = 0
        try:
            kwargs.pop('xshift')
        except KeyError:
            pass
        try:
            kwargs.pop('yshift')
        except KeyError:
            pass
        return xshift, yshift, kwargs

    def add_column(self, col, key, unit):
        target_unit = PhysUnit.from_str(unit) if not isinstance(unit, PhysUnit) else unit
        newkey = key if '(' in key and ')' in key else f'{key} ({target_unit})'
        self[newkey] = RawDataColumn(self._assignment_series(col), target_unit, key)
        return self._resolve_col(newkey.split('(')[0].strip())
    
    def dup_column(self, col, key=None):
        if key is None:
            key = 'dup_'+self.columns.loc[col,'full']
        self.data[key] = self.data.iloc[:,col]
        self.update_columns()
        return self._search_column_label('dup_'+self.columns.loc[col,'short'])
    
    def _search_column_label(self, label):
        result = self._columns.loc[self._columns['short']==label].index.tolist()
        if len(result)==1:
            return result[0]
        else:
            raise ValueError(f"Can't find {label} in the columns!")
    
    def _check_limit(self, col, limit, relation, data_positions=None):
        if data_positions is None:
            tempdata = self.data
        else:
            tempdata = self.data.loc[data_positions,:]
        if relation == '>':
            after_rows = tempdata.loc[tempdata.iloc[:,col]>limit].index
        elif relation == '<':
            after_rows = tempdata.loc[tempdata.iloc[:,col]<limit].index
        else:
            raise ValueError(f"Unsupported relation: {relation}!")
        #print(after_rows)
        return after_rows
        
