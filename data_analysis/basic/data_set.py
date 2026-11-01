import pandas as pd
import numpy as np
import os
import re
import inspect
import copy as copy_module
import weakref
from collections.abc import Mapping
from numbers import Real
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib as mpl

from .raw_data import RawData
from data_analysis.general import (axes_default, check_iter,
                                combined_legend, make_colors, save_figure,
                                NATURE_AXIS_LABEL_SIZE, NATURE_DPI,
                                NATURE_FONT_FAMILY, NATURE_LEGEND_SIZE,
                                publication_subplots)
from data_analysis.quantity import PhysNum, PhysScalar, PhysVar, PhysUnit, Scale, values_match
from data_analysis.initialization import DataInventory


class _DataSetRowContext:
    __slots__ = ('_dataset', '_position')

    def __init__(self, dataset, position):
        self._dataset = dataset
        self._position = position

    @property
    def position(self):
        return self._position

    @property
    def file_id(self):
        if 'file_id' not in self._dataset.data_set.columns:
            return None
        value = self._dataset.data_set.loc[self._position, 'file_id']
        return None if pd.isna(value) else value

    def __getitem__(self, key):
        if key not in self._dataset.data_set.columns:
            raise KeyError(f"Can't find DataSet column: {key}.")
        return self._dataset.data_set.loc[self._position, key]

    def scalar(self, key, unit=None):
        return self._dataset._physical_scalar_at(self._position, key, unit)


class DataSet():
    def __init__(self, data_set, metadata=None, *, inventory=None) -> None:
        #print('init ds')
        self.data_set = data_set
        self._inventory = inventory
        self._init_columns()
        """if 'default_color' not in self.data_set.columns:
            self.data_set.insert(len(self.data_set.columns), 'default_color', self.colors)"""
        if metadata is None:
            self._meta = self._init_meta()
        else:
            self._meta = metadata
        self._set_info_columns()
        self._create_column_metadata()
        self._bind_raw_data()

    def _bind_raw_data(self):
        if 'file_id' not in self.data_set.columns:
            return
        owner = weakref.ref(self)
        for position in self.data_set.index:
            file_id = self.data_set.at[position, 'file_id']
            if pd.isna(file_id):
                continue
            for column in self.data_set.columns:
                raw = self.data_set.at[position, column]
                if isinstance(raw, RawData):
                    previous_owner = (
                        raw._dataset_owner() if raw._dataset_owner is not None else None
                    )
                    if previous_owner is not None and (
                        previous_owner is not self or raw._dataset_file_id != file_id
                    ):
                        raw = copy_module.deepcopy(raw)
                        self.data_set.at[position, column] = raw
                    raw._dataset_owner = owner
                    raw._dataset_file_id = file_id

    @staticmethod
    def _copy_frame_with_raw_data(frame):
        copied = frame.copy(deep=True)
        for position in copied.index:
            for column in copied.columns:
                raw = copied.at[position, column]
                if isinstance(raw, RawData):
                    copied.at[position, column] = copy_module.deepcopy(raw)
        return copied

    def _set_info_columns(self):
        preferred = [
            'file_id', 'filename', 'tag', 'type', 'subtype',
            'temperature', 'current', 'field', 'voltage',
            'source_alias', 'gate_alias', 'label',
        ]
        self._info_columns = [column for column in preferred if column in self.data_set.columns]
        measure_columns = [
            column for column in self.data_set.columns
            if column.endswith('_alias')
        ]
        self._info_columns.extend(
            column for column in measure_columns
            if column not in self._info_columns
        )
    
    def _init_columns(self):
        colors = make_colors('rainbow', len(self.data_set.index))
        if 'color' not in self.data_set.columns:
            self.data_set.insert(len(self.data_set.columns), 'color', colors)
        for key in ['label']:
            if key not in self.data_set.columns:
                self.data_set.insert(len(self.data_set.columns), key, '')

    @classmethod
    def from_filepath(cls, filepath):
        data_set = {}
        data_set['filename'] = []
        data_set['data'] = []
        for filename in os.listdir(filepath):
            if filename.endswith('.dat'):
                data_set['filename'].append(filename[:-4])
                tempdata = RawData.from_file(filepath, filename)
                data_set['data'].append(tempdata)
        data_set = pd.DataFrame(data_set)
        return cls(data_set)
    
    @classmethod
    def from_inventory(cls, data_inventory):
        #print("from_inventory")
        inventory = data_inventory if isinstance(data_inventory, DataInventory) else None
        if isinstance(data_inventory, DataInventory):
            data_inventory = data_inventory.inventory
        data_inventory = data_inventory.astype(object)
        data_inventory = cls._with_inventory_record_columns(data_inventory)
        if 'data' not in data_inventory.columns:
            temp = ['' for position in data_inventory.index]
            data_inventory.insert(len(data_inventory.columns), 'data', temp)
        data_inventory['data'] = data_inventory['data'].astype(object)
        for position in data_inventory.index:
            record = cls._record_from_inventory_row(data_inventory.loc[position])
            data_inventory.loc[position, 'data'] = RawData.from_file(
                data_inventory.loc[position, 'filedir'],
                data_inventory.loc[position, 'filename']+'.dat',
                record=record,
            )
        meta = DataSet._init_meta()
        meta['units'].update(cls._condition_units_from_inventory(data_inventory))
        return cls(data_inventory.reset_index(drop=True), meta, inventory=inventory)

    def as_series(self, kind=None, base=None, copy=False, **kwargs):
        from data_analysis.curves.registry import resolve_series

        series_class, inferred_base = resolve_series(self, kind=kind, base=base)
        target = self
        if copy:
            target = DataSet(
                self._copy_frame_with_raw_data(self.data_set),
                copy_module.deepcopy(self.meta), inventory=self._inventory,
            )
        return series_class(target, base or inferred_base, **kwargs)

    def set_condition(self, file_ids, key, value, unit='', *, inventory=None,
                      source='manual', reason='', save=False):
        """Correct a scalar inventory condition and synchronize this dataset."""
        inventory = inventory if inventory is not None else self._inventory
        if inventory is None:
            raise ValueError('DataSet has no inventory context; pass inventory=DataInventory(...).')
        if not isinstance(inventory, DataInventory):
            raise TypeError('inventory must be a DataInventory instance.')
        inventory.set_condition(
            file_ids, key, value, unit=unit, source=source, reason=reason,
            dataset=self, save=save,
        )
        return self

    def auto_plot(self, kind=None, base=None, copy=False, **kwargs):
        series = self.as_series(kind=kind, base=base, copy=copy)
        return series.auto_plot(**kwargs)

    @staticmethod
    def _record_from_inventory_row(inventory_row):
        if 'record' not in inventory_row:
            return None
        return DataInventory._record_from_json(inventory_row['record'])

    @staticmethod
    def _record_column(record, alias):
        if record is None or alias == '':
            return {}
        return record.columns.get(alias, {})

    @staticmethod
    def _record_column_index(record, alias):
        column = DataSet._record_column(record, alias)
        if not column:
            return ''
        try:
            return int(column.get('idx', ''))
        except (TypeError, ValueError):
            return ''

    @staticmethod
    def _record_column_channel(record, alias):
        column = DataSet._record_column(record, alias)
        return column.get('channel', '') if column else ''

    @staticmethod
    def _first_role_alias(record, *roles):
        if record is None:
            return ''
        for role in roles:
            aliases = record.roles.get(role, [])
            if aliases:
                return aliases[0]
        return ''

    @staticmethod
    def _condition_to_row_value(condition):
        if condition is None or condition.kind != 'scalar':
            return ''
        value = str(condition.value)
        try:
            return PhysNum.from_str(value)
        except ValueError:
            return value

    @classmethod
    def _with_inventory_record_columns(cls, data_inventory):
        data_inventory = data_inventory.copy()
        records = {
            position: cls._record_from_inventory_row(data_inventory.loc[position])
            for position in data_inventory.index
        }
        scalar_condition_keys = cls._scalar_condition_keys(records.values())
        max_measure_count = max(
            [len(record.roles.get('measures', [])) for record in records.values() if record is not None] + [3]
        )
        derived_columns = [
            'source', 'source_alias', 'gate_alias',
            'idx_temperature', 'idx_field', 'idx_time', 'idx_source',
        ]
        derived_columns = list(dict.fromkeys(
            ['temperature', 'current', 'field', 'voltage'] + scalar_condition_keys + derived_columns
        ))
        for count in range(1, max_measure_count + 1):
            derived_columns.extend([
                f'measure_{count}',
                f'measure_{count}_alias',
                f'idx_measure_{count}',
            ])
        for column in derived_columns:
            if column not in data_inventory.columns:
                data_inventory[column] = pd.Series([''] * len(data_inventory.index), index=data_inventory.index, dtype=object)
            else:
                data_inventory[column] = data_inventory[column].astype(object)

        for position, record in records.items():
            if record is None:
                continue
            for key in scalar_condition_keys:
                data_inventory.loc[position, key] = cls._condition_to_row_value(record.conditions.get(key))

            source_alias = cls._first_role_alias(record, 'source', 'current_sources', 'voltage_sources')
            gate_alias = cls._first_role_alias(record, 'gate_return', 'gate')
            data_inventory.loc[position, 'source_alias'] = source_alias
            data_inventory.loc[position, 'gate_alias'] = gate_alias
            data_inventory.loc[position, 'source'] = cls._record_column_channel(record, source_alias) or source_alias
            data_inventory.loc[position, 'idx_source'] = cls._record_column_index(record, source_alias)
            data_inventory.loc[position, 'idx_temperature'] = cls._record_column_index(
                record,
                cls._first_role_alias(record, 'temperature_measured'),
            )
            data_inventory.loc[position, 'idx_field'] = cls._record_column_index(
                record,
                cls._first_role_alias(record, 'field_measured'),
            )
            data_inventory.loc[position, 'idx_time'] = cls._record_column_index(
                record,
                cls._first_role_alias(record, 'time'),
            )
            for count, alias in enumerate(record.roles.get('measures', []), start=1):
                data_inventory.loc[position, f'measure_{count}'] = cls._record_column_channel(record, alias) or alias
                data_inventory.loc[position, f'measure_{count}_alias'] = alias
                data_inventory.loc[position, f'idx_measure_{count}'] = cls._record_column_index(record, alias)
        return data_inventory

    @staticmethod
    def _scalar_condition_keys(records):
        preferred = ['temperature', 'field', 'current', 'voltage']
        keys = []
        for record in records:
            if record is None:
                continue
            for key, condition in record.conditions.items():
                if condition.kind != 'scalar':
                    continue
                if key not in keys:
                    keys.append(key)
        return [key for key in preferred if key in keys] + [
            key for key in keys if key not in preferred
        ]

    @classmethod
    def _condition_units_from_inventory(cls, data_inventory):
        units = {}
        for position in data_inventory.index:
            record = cls._record_from_inventory_row(data_inventory.loc[position])
            if record is None:
                continue
            for key, condition in record.conditions.items():
                if condition.kind == 'scalar' and condition.unit:
                    units[key] = condition.unit
        return units
    
    @classmethod
    def _init_meta(self):
        meta = {}
        meta['units'] = {}
        meta['units']['temperature'] = 'K'
        meta['units']['field'] = 'T'
        meta['units']['current'] = 'A'
        meta['units']['voltage'] = 'V'
        meta['colors'] = {}
        meta['datakey']='data'
        return meta

    @property
    def ds(self):
        return self.data_set
    
    @property
    def meta(self):
        """1. ['units']: store units information of some columns"""
        return self._meta

    @property
    def data_key(self):
        return self._meta['datakey']
    
    @data_key.setter
    def data_key(self, newkey):
        if newkey in self.data_set.columns:
            self._meta['datakey'] = newkey
        else:
            raise KeyError(f'{newkey} is not the columns of the dataset.')
    
    @property
    def info_columns(self):
        return self._info_columns

    @property
    def columns(self):
        return self._columns
    
    @property
    def info(self):
        return self.ds.reindex(columns=self._info_columns)

    @property
    def measures(self):
        aliases = []
        for position in self.data_set.index:
            for alias in self._measures_at_position(position):
                if alias not in aliases:
                    aliases.append(alias)
        return aliases

    def measures_for(self, file_id):
        return self._measures_at_position(self._position_from_file_id(file_id))

    @property
    def common_measures(self):
        if self.data_set.empty:
            return []
        measures_by_position = [
            self._measures_at_position(position)
            for position in self.data_set.index
        ]
        if any(not aliases for aliases in measures_by_position):
            return []
        common = set(measures_by_position[0])
        for aliases in measures_by_position[1:]:
            common.intersection_update(aliases)
        return [alias for alias in measures_by_position[0] if alias in common]

    @staticmethod
    def _measure_alias_columns(columns):
        numbered_columns = []
        for column in columns:
            match = re.fullmatch(r'measure_(\d+)_alias', str(column))
            if match:
                numbered_columns.append((int(match.group(1)), column))
        return [column for _, column in sorted(numbered_columns)]

    def _measures_at_position(self, position):
        aliases = []
        for column in self._measure_alias_columns(self.data_set.columns):
            alias = self.data_set.loc[position, column]
            if pd.notna(alias) and alias != '' and alias not in aliases:
                aliases.append(alias)
        if aliases:
            return aliases
        if self.data_key in self.data_set.columns:
            raw_data = self.data_set.loc[position, self.data_key]
            if isinstance(raw_data, RawData):
                return list(raw_data.measures)
        return []

    def _position_from_file_id(self, file_id):
        if 'file_id' in self.data_set.columns:
            matches = self.data_set.index[self.data_set['file_id'] == file_id].tolist()
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise KeyError(f"Can't find unique file_id: {file_id}.")
        if isinstance(file_id, (int, np.integer)) and file_id in self.data_set.index:
            return file_id
        raise KeyError(f"Can't find file_id: {file_id}.")

    def _positions_from_file_ids(self, file_ids=None):
        if file_ids is None or (isinstance(file_ids, str) and file_ids == 'all'):
            return list(self.data_set.index)
        return [self._position_from_file_id(file_id) for file_id in check_iter(file_ids)]

    def reg_unit(self, key, unit):
        unit = str(unit)
        self._meta['units'][key] = unit
        self._set_or_add_column_metadata(key, unit=unit)

    def _create_column_metadata(self):
        rows = [
            self._column_metadata_row(column)
            for column in self.data_set.columns
        ]
        self._columns = pd.DataFrame(rows)

    def _column_metadata_row(self, key, unit=None, variable=None, label='', color=''):
        key = str(key)
        unit = self._dataset_unit_for_column(key, unit)
        variable = self._dataset_variable_for_column(key, unit, variable)
        return {
            'full': key,
            'short': key,
            'unit': unit,
            'variable': variable,
            'label': label,
            'color': color,
        }

    def _dataset_unit_for_column(self, key, unit=None):
        if unit is not None:
            try:
                return PhysUnit.from_str(unit)
            except ValueError:
                return PhysUnit.from_str('a.u.')
        unit_map = self._meta.setdefault('units', {})
        if key in unit_map and unit_map[key] != '':
            try:
                return PhysUnit.from_str(unit_map[key])
            except ValueError:
                return PhysUnit.from_str('a.u.')
        try:
            return PhysUnit.from_str(PhysVar.from_var(key).unit)
        except ValueError:
            return PhysUnit.from_str('a.u.')

    def _dataset_variable_for_column(self, key, unit, variable=None):
        if variable is not None:
            if isinstance(variable, PhysVar):
                return variable
            return PhysVar.from_var(variable)
        try:
            return PhysVar.from_var(key)
        except ValueError:
            return PhysVar.from_var(unit.var)

    def _set_or_add_column_metadata(self, key, unit=None, variable=None, label=None, color=None):
        if not hasattr(self, '_columns'):
            return
        key = str(key)
        existing = self._columns.index[self._columns['full'] == key].tolist()
        if existing:
            column_position = existing[0]
            if label is None:
                label = self._columns.loc[column_position, 'label']
            if color is None:
                color = self._columns.loc[column_position, 'color']
        else:
            column_position = None
            label = '' if label is None else label
            color = '' if color is None else color
        row = self._column_metadata_row(key, unit, variable, label, color)
        if column_position is None:
            self._columns = pd.concat([self._columns, pd.DataFrame([row])], ignore_index=True)
        else:
            for column_key, column_value in row.items():
                self._columns.loc[column_position, column_key] = column_value

    def _drop_column_metadata(self, keys):
        if not hasattr(self, '_columns'):
            return
        keys = set(map(str, check_iter(keys)))
        self._columns = self._columns.loc[~self._columns['full'].isin(keys)].reset_index(drop=True)

    def column_axis_label(self, key, unit=None, label=None):
        if label is not None:
            return label
        if key not in self.data_set.columns and key not in self._columns['full'].values:
            return str(key)
        column_position = self._columns.index[self._columns['full'] == key].tolist()
        if not column_position:
            return str(key)
        column_position = column_position[0]
        if not self._has_physical_column_label(key):
            return str(key)
        variable = self._columns.loc[column_position, 'variable']
        target_unit = self._columns.loc[column_position, 'unit'] if unit is None else PhysUnit.from_str(unit)
        return "$%s\\ \\mathrm{(%s)}$" % (variable.abvar, target_unit.latex.strip())

    def _has_physical_column_label(self, key):
        if key in self._meta.get('units', {}):
            return True
        try:
            PhysVar.from_var(key)
            return True
        except ValueError:
            return False

    def del_row(self, file_ids, inverse=False):
        return self.select(file_ids) if inverse else self.drop(file_ids)

    def del_column(self, cols, inverse=False, replace=False):
        tempcols = check_iter(cols)
        if inverse:
            cols = list(range(self.ds.columns.size))
            for dcol in tempcols:
                cols.remove(dcol)
            dropcol = [self.ds.columns[col] for col in cols]
        else:
            dropcol = [self.ds.columns[col] for col in tempcols]
        temp_data_set = self.data_set.drop(columns=dropcol)
        if replace:
            self.data_set = temp_data_set
            self._drop_column_metadata(dropcol)
        return DataSet(temp_data_set, self._meta)

    def get_info(self, key, col, file_ids=None, start=0, end=None, string=False):
        """
        extra information from the filename column.
        -----------------------------------------------------------
        example:
            filename	                        data	        
        0	NbRing06_008_IVmap_I16_V23_3K_f-5	RawData instance

        get_info('field', 6, 1):
        
        the filename will be split by '_' to several segments,
        this method will take the 6th one, which is 'f-5' in this
        case, then 1 means it will extract info from the 1th character
        from this string, which is '-5' in this case. Parameter "end"
        can also be specified, which means the end index of the 
        extracted string
        
          | filename                          | data             | field
        0 | NbRing06_008_IVmap_I16_V23_3K_f-5 | RawData instance | -5.0
        """
        new_col = ['' for position in range(self.data_set.shape[0])]
        positions = self._positions_from_file_ids(file_ids)
        for position in positions:
            info = self.data_set['filename'][position].split('_')[col]
            if end is None:
                new_element = info[start:]
            else:
                new_element = info[start:end]
            #print(new_element)
            if string:
                new_col[position] = str(new_element)
                continue
            try:
                new_col[position] = PhysNum.from_str(new_element)
            except ValueError:
                new_col[position] = str(new_element)
        try:
            keyinfo = PhysVar.from_var(key)
            self.reg_unit(key, keyinfo.unit)
        except ValueError:
            pass
        self.data_set[key] = new_col
        self._set_or_add_column_metadata(key)
    
    def add_info(self, key, col, file_ids=None, start=0, end=None):
        if key not in self.data_set.columns:
            raise KeyError(r'can only add info to an exist key.')
        else:
            positions = self._positions_from_file_ids(file_ids)
            for position in positions:
                info = self.data_set['filename'][position].split('_')[col]
                if end is None:
                    new_element = info[start:]
                else:
                    new_element = info[start:end]
                self.data_set.loc[position, key] = PhysNum.from_str(new_element)
    
    def set_info(self, key, file_ids, info, string=False):
        if key not in self.data_set.columns:
            raise KeyError(r'can only add info to an exist key.')
        else:
            positions = self._positions_from_file_ids(file_ids)
            for position in positions:
                if string:
                    self.data_set.loc[position, key] = str(info)
                else:
                    self.data_set.loc[position, key] = PhysNum.from_str(info)

    def search_tags(self, labels):
        labels=check_iter(labels)
        droprows = []
        for position in self.ds.index:
            if not all(label in self.ds.loc[position,'filename'] for label in labels):
                droprows.append(position)
        temp_data_set = self.data_set.drop(droprows)
        temp_data_set = temp_data_set.reset_index(drop=True)
        if temp_data_set.empty:
            return None
        else:
            return DataSet(temp_data_set)

    def sort(self, cols, **kwargs):
        cols = check_iter(cols)
        keys = []
        for col in cols:
            if isinstance(col, int):
                keys.append(self.data_set.columns[col])
            else:
                keys.append(col)
        self.data_set = self.data_set.sort_values(by = keys, ignore_index=True, **kwargs)

    def show(self, file_id, xcol, ycol, plottype='xy', data_key=None, **kwargs):
        """
        plottype options:
            'iv': add zero lines at both x and y axis
            'ivflip': filp the -x to x while remaining the -y values
        supported keyword arguments:
            mask_ol: (default: False)
            ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        raw_data = self._raw_data_at(position, data_key)
        self.fig, ax = raw_data.show(xcol, ycol, plottype, **kwargs)
        return self.fig, ax

    def add_show(self, ax, file_id, xcol, ycol, data_key=None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        return self._raw_data_at(position, data_key).add_show(ax, xcol, ycol, **kwargs)
    
    def add_twin(self, ax, file_id, xcol, ycol, data_key=None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        ax2 = self._raw_data_at(position, data_key).add_twin(ax, xcol, ycol, **kwargs)
        return ax2

    def shows(self, file_ids, xcol, ycol, plottype=None, markers=None,
              data_key=None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        positions = self._positions_from_file_ids(file_ids)
        return self._plot_many(
            positions, [xcol] * len(positions), [ycol] * len(positions),
            plottype=plottype, markers=markers, data_key=data_key, **kwargs,
        )
    
    def add_shows(self, ax, file_ids, xcol, ycol, data_key=None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        positions = self._positions_from_file_ids(file_ids)
        _, ax = self._plot_many(
            positions, [xcol] * len(positions), [ycol] * len(positions),
            ax=ax, data_key=data_key, **kwargs,
        )
        return ax
    
    def shows_array(self, file_ids, xcols, ycols, plottype=None,
                    data_key=None, **kwargs):
        positions = self._positions_from_file_ids(file_ids)
        xcols = list(check_iter(xcols))
        ycols = list(check_iter(ycols))
        return self._plot_many(
            positions, xcols, ycols, plottype=plottype,
            data_key=data_key, **kwargs,
        )

    def _plot_many(self, positions, xcols, ycols, *, ax=None, fig=None,
                   plottype=None, markers=None, data_key=None, **kwargs):
        """Plot aligned ``(DataSet row, x column, y column)`` triples."""
        positions = list(positions)
        xcols = list(xcols)
        ycols = list(ycols)
        if not positions:
            raise ValueError("At least one DataSet row is required for plotting.")
        if not (len(positions) == len(xcols) == len(ycols)):
            raise ValueError(
                "positions, xcols, and ycols must have the same length "
                f"({len(positions)}, {len(xcols)}, {len(ycols)})."
            )
        if ax is None:
            if fig is not None:
                raise ValueError("ax is required when fig is provided.")
            fig, ax = publication_subplots()
        elif fig is None:
            fig = ax.figure
        elif ax.figure is not fig:
            raise ValueError("fig and ax must belong to the same Matplotlib figure.")
        self.fig = fig

        normalized_type = 'xy' if plottype is None else plottype.lower()
        if normalized_type not in ('xy', 'iv'):
            raise ValueError(f"{plottype} is not supported for multi-row plotting.")
        if normalized_type == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')

        xlabel = kwargs.pop('xlabel', None)
        ylabel = kwargs.pop('ylabel', None)
        plot_options, kwargs = self._pop_multi_plot_options(kwargs)
        xunits, yunits = self._resolve_plot_units(
            positions,
            xcols,
            ycols,
            plot_options['xunit'],
            plot_options['yunit'],
            plot_options['normalize_units'],
            data_key=data_key,
        )
        colors = kwargs.pop('colors', None)
        labels = kwargs.pop('labels', None)
        line_color = kwargs.pop('color', None)
        line_label = kwargs.pop('label', None)
        if colors is not None and line_color is not None:
            raise ValueError("Use either color= or colors=, not both.")
        if labels is not None and line_label is not None:
            raise ValueError("Use either label= or labels=, not both.")
        colors, labels, colorbar = self._prepare_multi_plot_style(
            positions, plot_options,
            colors if colors is not None else line_color,
            labels if labels is not None else line_label,
        )
        xshifts, yshifts, kwargs = self._check_xyshifts(positions, **kwargs)
        markers = RawData._plot_styles(markers, len(positions), 'markers', [None] * len(positions))
        for position_count, item in enumerate(zip(positions, xcols, ycols)):
            plot_kwargs = dict(kwargs)
            if colors[position_count] not in (None, ''):
                plot_kwargs['color'] = colors[position_count]
            if labels[position_count] not in (None, ''):
                plot_kwargs['label'] = labels[position_count]
            if markers[position_count] not in (None, ''):
                plot_kwargs['marker'] = markers[position_count]
                plot_kwargs.setdefault('fillstyle', 'none')
            plot_kwargs['xshift'] = xshifts[position_count]
            plot_kwargs['yshift'] = yshifts[position_count]
            self._plot_raw_curve(
                ax, item[0], item[1], item[2], xunits, yunits,
                plot_kwargs, data_key=data_key,
            )
        self._set_common_axis_labels(
            ax, positions[0], xcols[0], ycols[0], xunits, yunits,
            xlabel=xlabel, ylabel=ylabel, data_key=data_key,
        )
        self._apply_multi_plot_legend(ax, labels, plot_options, colorbar)
        axes_default(ax)
        return self.fig, ax

    def _pop_multi_plot_options(self, kwargs):
        options = {
            'legend': kwargs.pop('legend', 'auto'),
            'colorby': kwargs.pop('colorby', None),
            'cmap': kwargs.pop('cmap', 'rainbow'),
            'cbar_label': kwargs.pop('cbar_label', None),
            'cbar_ax': kwargs.pop('cbar_ax', None),
            'xunit': kwargs.pop('xunit', None),
            'yunit': kwargs.pop('yunit', None),
            'normalize_units': kwargs.pop('normalize_units', True),
        }
        if options['legend'] == 'colorbar' and options['colorby'] is None:
            options['colorby'] = 'temperature'
        return options, kwargs

    def _prepare_multi_plot_style(self, positions, plot_options, colors=None, labels=None):
        labels = RawData._plot_styles(
            labels, len(positions), 'labels', self._plot_labels(positions),
        )
        labels = ['' if pd.isna(label) else label for label in labels]
        if plot_options['legend'] == 'colorbar':
            colors, colorbar = self._colorbar_colors(positions, plot_options)
        else:
            colorbar = None
            if colors is None:
                if len(positions) <= 4:
                    colors = [None] * len(positions)
                else:
                    colors = make_colors(plot_options['cmap'], len(positions))
            else:
                colors = RawData._plot_styles(
                    colors, len(positions), 'colors', [None] * len(positions),
                )
        return list(colors), labels, colorbar

    def _plot_labels(self, positions, labels=None):
        if labels is None:
            labels = self.data_set.loc[positions, 'label'].tolist()
        return ['' if pd.isna(label) else label for label in labels]

    def _raw_data_at(self, position, data_key=None):
        key = self.data_key if data_key is None else data_key
        if key not in self.data_set.columns:
            raise KeyError(f"{key} is not a DataSet column.")
        raw_data = self.data_set.loc[position, key]
        if not isinstance(raw_data, RawData):
            raise TypeError(f"DataSet row {position} column {key} is not RawData.")
        return raw_data

    def _colorbar_colors(self, positions, plot_options):
        colorby = plot_options['colorby']
        if colorby not in self.data_set.columns:
            raise KeyError(f"Can't create colorbar: {colorby} is not a DataSet column.")
        values = [self._colorbar_value(value) for value in self.data_set.loc[positions, colorby]]
        norm = mpl.colors.Normalize(vmin=min(values), vmax=max(values))
        cmap = plt.get_cmap(plot_options['cmap'])
        scalar_map = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar_map.set_array(values)
        return [scalar_map.to_rgba(value) for value in values], scalar_map

    @staticmethod
    def _colorbar_value(value):
        if isinstance(value, PhysNum):
            return value.rvalue
        return float(value)

    def _apply_multi_plot_legend(self, ax, labels, plot_options, colorbar):
        legend = plot_options['legend']
        if legend == 'colorbar':
            cbar = self.fig.colorbar(colorbar, ax=ax, cax=plot_options['cbar_ax'])
            cbar.set_label(
                self._colorbar_label(plot_options),
                fontsize=NATURE_AXIS_LABEL_SIZE,
                fontfamily=NATURE_FONT_FAMILY,
            )
            return
        if legend in ('auto', 'normal') and any(label != '' for label in labels):
            self.show_legend(ax)
        elif legend == 'normal':
            self.show_legend(ax)

    def _colorbar_label(self, plot_options):
        if plot_options['cbar_label'] is not None:
            return plot_options['cbar_label']
        return self.column_axis_label(plot_options['colorby'])

    def _plot_raw_curve(self, ax, position, xcol, ycol, xunit, yunit, kwargs,
                        data_key=None):
        raw_data = self._raw_data_at(position, data_key)
        xdata, ydata, kwargs = raw_data.get_plot_series(xcol, ycol, xunit=xunit, yunit=yunit, **kwargs)
        ax.plot(xdata, ydata, **kwargs)

    def _resolve_plot_units(self, positions, xcols, ycols, xunit=None, yunit=None,
                            normalize_units=True, data_key=None):
        x_units = self._collect_raw_units(positions, xcols, data_key=data_key)
        y_units = self._collect_raw_units(positions, ycols, data_key=data_key)
        target_x = self._target_plot_unit(x_units, xunit, normalize_units, 'x')
        target_y = self._target_plot_unit(y_units, yunit, normalize_units, 'y')
        return target_x, target_y

    def _collect_raw_units(self, positions, cols, data_key=None):
        units = []
        for position, col in zip(positions, cols):
            raw_data = self._raw_data_at(position, data_key)
            column_position = raw_data._resolve_col(col)
            units.append(raw_data.columns.loc[column_position, 'unit'])
        return units

    def _target_plot_unit(self, units, requested_unit, normalize_units, axis_name):
        if requested_unit is not None:
            target_unit = PhysUnit.from_str(requested_unit) if not isinstance(requested_unit, PhysUnit) else requested_unit
        else:
            target_unit = units[0]
        for unit in units:
            if unit.dimension != target_unit.dimension:
                raise TypeError(f"Can't plot {axis_name}-axis data with incompatible units ({unit}, {target_unit}).")
        if normalize_units:
            return target_unit
        if any(unit != units[-1] for unit in units):
            return None
        return units[-1]

    def _set_common_axis_labels(self, ax, position, xcol, ycol, xunit, yunit,
                                xlabel=None, ylabel=None, data_key=None):
        xunit_label = xunit.latex if xunit is not None else None
        yunit_label = yunit.latex if yunit is not None else None
        self.set_axis_labels(
            ax, position, xcol, ycol, xlabel=xlabel, ylabel=ylabel,
            xunit=xunit_label, yunit=yunit_label, data_key=data_key,
        )

    def create_labels(self, infos, file_ids=None, prefix=None, suffix=None, new_scale=None, digits=None, infoprefix=None, infosuffix=None, rows=None):
        """too complicate"""
        if rows is not None:
            file_ids = rows
        if 'label' not in self.ds.columns:
            labels = ['' for position in self.ds.index]
            self.ds['label'] = labels    
        if prefix is None:
            prefix = ''
        else:
            prefix += '_'
        if suffix is None:
            suffix = ''
        else:
            suffix = suffix
        infos = check_iter(infos)
        if new_scale is None:
            new_scale = [None for i in range(len(infos))]
        else:
            new_scale = check_iter(new_scale)
        if infoprefix is None:
            infoprefix = [None for i in range(len(infos))]
        else:
            infoprefix = check_iter(infoprefix)
        if infosuffix is None:
            infosuffix = [None for i in range(len(infos))]
        else:
            infosuffix = check_iter(infosuffix)
        if digits is None:
            digits = [None for i in range(len(infos))]
        else:
            digits = check_iter(digits)
        positions = self._positions_from_file_ids(file_ids)
        for position in self.data_set.index:
            if position not in positions:
                continue
            label = prefix
            for info_idx, info in enumerate(infos):
                if isinstance(info, int):
                    item = self.data_set.loc[position, self.data_set.columns[info]]
                elif isinstance(info, str):
                    item = self.data_set.loc[position, info]
                if isinstance(item, PhysNum):
                    label = label + item.output(new_scale[info_idx], digits[info_idx], infoprefix[info_idx], infosuffix[info_idx]) +'_'
                elif isinstance(item, str):
                    if infoprefix[info_idx] is None:
                        label = label+item
                    else:
                        label = label+infoprefix[info_idx]+item
                    if infosuffix[info_idx] is None:
                        label = label+'_'
                    else:
                        label = label+infosuffix[info_idx]+'_'
            if suffix == '':
                label = label[:-1] + suffix
            else:
                label += suffix
            self.data_set.loc[position,'label'] = label
        self._set_or_add_column_metadata('label')

    def create_labels_from_filename(self, segments, separator='_', file_ids=None):
        """Build row labels from selected underscore-separated filename segments."""
        if 'filename' not in self.data_set.columns:
            raise KeyError("Can't create labels from filenames without a 'filename' column.")
        if not isinstance(segments, (slice, tuple, list, range)):
            raise TypeError('segments must be a sequence of indices or a slice.')

        positions = self._positions_from_file_ids(file_ids)
        labels = []
        for position in positions:
            filename = self.data_set.at[position, 'filename']
            file_id = self.data_set.at[position, 'file_id'] if 'file_id' in self.data_set.columns else position
            if not isinstance(filename, str):
                raise ValueError(f"Filename for file_id {file_id!r} must be a string; got {filename!r}.")
            parts = filename.split('_')
            if isinstance(segments, slice):
                selected = parts[segments]
            else:
                selected = []
                for index in segments:
                    try:
                        selected.append(parts[index])
                    except IndexError as exc:
                        raise IndexError(
                            f"Filename segment {index} is out of range for file_id {file_id!r}, "
                            f"filename {filename!r}."
                        ) from exc
            if not selected:
                raise ValueError(
                    f"No filename segments selected for file_id {file_id!r}, "
                    f"filename {filename!r}."
                )
            labels.append(separator.join(selected))

        for position, label in zip(positions, labels):
            self.data_set.at[position, 'label'] = label
        self._set_or_add_column_metadata('label')

    def _check_xyshifts(self, positions, **kwargs):
        count = len(positions)
        xshift = kwargs.pop('xshift', 0)
        yshift = kwargs.pop('yshift', 0)
        xshifts = RawData._plot_styles(
            kwargs.pop('xshifts', None), count, 'xshifts', [xshift] * count,
        )
        yshifts = RawData._plot_styles(
            kwargs.pop('yshifts', None), count, 'yshifts', [yshift] * count,
        )
        return xshifts, yshifts, kwargs
        
    def _create_shifts(positions, shift):
        shifts = [shift * position_count for position_count in range(len(positions))]
        return shifts

    def set_labels(self, file_ids, labels):
        positions = self._positions_from_file_ids(file_ids)
        labels = check_iter(labels)
        for position, label in zip(positions, labels):
            self.data_set.loc[position, 'label'] = label
        self._set_or_add_column_metadata('label')
    
    def set_colors(self, file_ids, colors):
        positions = self._positions_from_file_ids(file_ids)
        colors = check_iter(colors)
        for position, color in zip(positions, colors):
            self.data_set.at[position, 'color'] = color
        self._set_or_add_column_metadata('color')

    def set_axis_labels(self, ax, file_id, xcol=None, ycol=None, xlabel=None,
                        ylabel=None, xunit=None, yunit=None, data_key=None):
        position = self._position_from_file_id(file_id)
        self._raw_data_at(position, data_key).set_axis_labels(
            ax, xcol, ycol, xlabel, ylabel, xunit, yunit,
        )

    def create_colors(self, file_ids=None, colormap='rainbow', rows=None):
        if rows is not None:
            file_ids = rows
        positions = self._positions_from_file_ids(file_ids)
        nums = len(positions)
        colors = make_colors(colormap, nums)
        for position, color in zip(positions, colors):
            self.data_set.at[position, 'color'] = color
        self._set_or_add_column_metadata('color')
        return colors
    
    def clear_colors(self):
        self.data_set.loc[:,'color'] = ''
        self._set_or_add_column_metadata('color')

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

    def batch_set(self, file_ids, func, col, item=None, **kwargs):
        """
        supported func parameters:
        1. 'set_label':
        2. 'set_unit':
        3. 'rescale':
        4. 'auto_scale':
        5. 'del_column':
        6. 'gen_label':
            kwargs parameters: prefix, suffix, labels
        """
        positions = self._positions_from_file_ids(file_ids)
        for position in positions:
            self.data_set.loc[position, self.data_key].set(func, col, item, **kwargs)

    def apply_raw_expr(self, result_key, expr, file_ids=None, data_key=None, idx_key=None, label=None):
        """
        Apply a unit-aware RawData expression to selected dataset rows.

        Examples:
            ds.apply_raw_expr("r76-17", lambda rd: rd["v76"] / rd["i16set"])
            ds.apply_raw_expr(
                "resistance",
                lambda rd, row: rd["voltage"] / row.scalar("current"),
            )
        """
        if not callable(expr):
            raise TypeError("expr should be callable and accept RawData with optional row context.")
        expression_arity = self._raw_expr_arity(expr)
        result_short = str(result_key).split('(')[0].strip()
        if idx_key is None:
            idx_key = f"idx_{result_short}"
        self._ensure_object_column(idx_key, info=True)

        def operation(raw_data, position):
            if expression_arity == 1:
                value = expr(raw_data)
            else:
                value = expr(raw_data, _DataSetRowContext(self, position))
            raw_data[result_key] = value
            result_col = raw_data._resolve_col(result_short)
            if label is not None:
                raw_data.set_label(result_col, label)
            self.data_set.loc[position, idx_key] = result_col
            return result_col

        return self._apply_rawdata_operation(
            "apply raw expression",
            operation,
            file_ids=file_ids,
            data_key=data_key,
            result_name=idx_key,
            catches=(KeyError, TypeError, ValueError),
        )

    def calculate_ac_polar(self, file_ids=None, pairs=None, data_key=None):
        """Add AC magnitude and phase columns for X/Y measurement pairs."""
        if pairs is not None:
            if not isinstance(pairs, Mapping) or not pairs:
                raise ValueError('pairs must map result stems to (x, y) aliases.')
            seen_stems = set()
            for stem, columns in pairs.items():
                if not isinstance(stem, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', stem):
                    raise ValueError(f'Invalid AC result stem {stem!r}.')
                if stem.lower() in seen_stems:
                    raise ValueError(f'Duplicate AC result stem {stem!r}.')
                seen_stems.add(stem.lower())
                if not isinstance(columns, (tuple, list)) or len(columns) != 2:
                    raise ValueError(f'AC pair {stem!r} must contain exactly (x, y).')

        positions = self._positions_from_file_ids(file_ids)
        pending = []
        for position in positions:
            context = f'row {position}{self._raw_expr_context(position)}'
            try:
                raw = self._raw_data_at(position, data_key)
                row_pairs = dict(pairs) if pairs is not None else self._auto_ac_pairs(raw)
                for stem, (x_alias, y_alias) in row_pairs.items():
                    xcol = raw._resolve_col(x_alias)
                    ycol = raw._resolve_col(y_alias)
                    if xcol == ycol:
                        raise ValueError(f'AC pair {stem!r} uses the same column twice.')
                    xunit = raw.columns.loc[xcol, 'unit']
                    yunit = raw.columns.loc[ycol, 'unit']
                    if xunit.dimension != yunit.dimension:
                        raise TypeError(f'AC pair {stem!r} has incompatible units ({xunit}, {yunit}).')
                    x = raw.data.iloc[:, xcol].to_numpy(dtype=float)
                    y = raw.data.iloc[:, ycol].to_numpy(dtype=float) * (
                        yunit.scale.ratio / xunit.scale.ratio
                    )
                    magnitude = pd.Series(np.hypot(x, y), index=raw.data.index)
                    phase = np.degrees(np.arctan2(y, x))
                    phase[~np.isfinite(x) | ~np.isfinite(y) | ((x == 0) & (y == 0))] = np.nan
                    pending.append((position, raw, stem, xunit, magnitude,
                                    pd.Series(phase, index=raw.data.index)))
            except (KeyError, TypeError, ValueError) as exc:
                raise type(exc)(f'Cannot calculate AC polar for {context}: {exc}') from exc

        if not pending:
            raise ValueError('No complete AC X/Y pairs found in the selected DataSet rows.')

        index_keys = {
            key for _, _, stem, _, _, _ in pending
            for key in (f'idx_{stem}_R', f'idx_{stem}_phase')
        }
        for key in sorted(index_keys):
            self._ensure_object_column(key, info=True)

        results = {}
        for position, raw, stem, unit, magnitude, phase in pending:
            r_key = f'{stem}_R'
            phase_key = f'{stem}_phase'
            raw[f'{r_key} ({unit})'] = magnitude
            raw[f'{phase_key} (deg)'] = phase
            r_col = raw._resolve_col(r_key)
            phase_col = raw._resolve_col(phase_key)
            self.data_set.at[position, f'idx_{r_key}'] = r_col
            self.data_set.at[position, f'idx_{phase_key}'] = phase_col
            results.setdefault(position, {})[f'idx_{r_key}'] = r_col
            results[position][f'idx_{phase_key}'] = phase_col
        return pd.DataFrame.from_dict(results, orient='index')

    @staticmethod
    def _auto_ac_pairs(raw):
        from data_analysis.curves.plot_recipes import pair_measure_aliases

        grouped = {}
        used = set()
        for _, column in raw.columns.iterrows():
            if (column['kind'] != 'voltage_measure'
                    or column['component'] not in ('x', 'y')
                    or not column['channel']):
                continue
            group = (str(column['channel']), str(column['harmonic']))
            grouped.setdefault(group, {}).setdefault(column['component'], []).append(column['alias'])

        result = {}
        for (channel, harmonic), components in grouped.items():
            if len(components.get('x', [])) != 1 or len(components.get('y', [])) != 1:
                raise ValueError(f'Incomplete or ambiguous AC X/Y pair for channel {channel}{harmonic}.')
            stem = f'v{channel}{harmonic}'
            x_alias, y_alias = components['x'][0], components['y'][0]
            result[stem] = (x_alias, y_alias)
            used.update((x_alias, y_alias))

        fallback = {}
        for alias in raw.measures:
            if alias in used:
                continue
            lower = str(alias).lower()
            for suffix in ('xfoh', 'yfoh', 'xfh', 'yfh', 'xsh', 'ysh', 'xth', 'yth', 'x', 'y'):
                if lower.endswith(suffix):
                    harmonic = suffix[1:]
                    stem = (lower[:-len(suffix)] + harmonic).rstrip('_')
                    fallback.setdefault(stem, {}).setdefault(suffix[0], []).append(alias)
                    break

        known_pairs = set(pair_measure_aliases(raw.measures))
        for stem, components in fallback.items():
            if len(components.get('x', [])) != 1 or len(components.get('y', [])) != 1:
                raise ValueError(f'Incomplete or ambiguous AC X/Y pair for {stem}.')
            x_alias, y_alias = components['x'][0], components['y'][0]
            if (x_alias, y_alias) not in known_pairs and not (
                str(x_alias).lower().endswith(('xfh', 'xth'))
            ):
                raise ValueError(f'Cannot pair AC aliases {x_alias!r} and {y_alias!r}.')
            if stem in result:
                raise ValueError(f'Duplicate AC result stem {stem!r}.')
            result[stem] = (x_alias, y_alias)
        return result

    @staticmethod
    def _raw_expr_arity(expr):
        try:
            signature = inspect.signature(expr)
        except (TypeError, ValueError) as exc:
            raise TypeError("expr should expose a callable signature with one or two arguments.") from exc
        marker = object()
        try:
            signature.bind(marker, marker)
            return 2
        except TypeError:
            pass
        try:
            signature.bind(marker)
            return 1
        except TypeError as exc:
            raise TypeError("expr should accept one (rd) or two (rd, row) arguments.") from exc

    def _physical_scalar_at(self, position, key, unit=None):
        if key not in self.data_set.columns:
            raise KeyError(f"Can't find DataSet column: {key}.")
        value = self.data_set.loc[position, key]
        if isinstance(value, PhysScalar):
            return value
        if isinstance(value, str):
            value = value.strip()
            if value == '':
                raise ValueError(f"DataSet column {key!r} is empty.")
            try:
                value = PhysNum.from_str(value)
            except (TypeError, ValueError):
                try:
                    return PhysScalar.from_str(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"DataSet column {key!r} value {value!r} is not a physical number."
                    ) from exc
        elif not isinstance(value, PhysNum):
            try:
                missing = bool(pd.isna(value))
            except (TypeError, ValueError):
                missing = False
            if missing:
                raise ValueError(f"DataSet column {key!r} is empty.")
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"DataSet column {key!r} value should be numeric, PhysNum, or PhysScalar."
                )

        target_unit = self._physical_unit_for_scalar(key, unit)
        if isinstance(value, PhysNum):
            try:
                combined_scale = target_unit.scale * value.scale
                combined_unit = PhysUnit(combined_scale, PhysVar.from_var(target_unit.var))
                return PhysScalar(value.value, combined_unit)
            except ValueError:
                return PhysScalar(value.rvalue, target_unit)
        return PhysScalar(value, target_unit)

    def _physical_unit_for_scalar(self, key, unit=None):
        if unit is not None:
            return unit if isinstance(unit, PhysUnit) else PhysUnit.from_str(unit)
        metadata_rows = self._columns.index[self._columns['full'] == str(key)].tolist()
        if not metadata_rows:
            raise ValueError(f"DataSet column {key!r} has no unit metadata.")
        target_unit = self._columns.loc[metadata_rows[0], 'unit']
        if str(target_unit) == 'a.u.':
            raise ValueError(
                f"DataSet column {key!r} has no physical unit; pass unit= explicitly."
            )
        return target_unit

    def apply_raw_derivative(self, result_key, ycol, xcol, file_ids=None, data_key=None, idx_key=None, label=None):
        result_short = str(result_key).split('(')[0].strip()
        if idx_key is None:
            idx_key = f"idx_{result_short}"
        self._ensure_object_column(idx_key, info=True)

        def operation(raw_data, position):
            result_col = raw_data.derivative(ycol, xcol, result_key, label)
            self.data_set.loc[position, idx_key] = result_col
            return result_col

        return self._apply_rawdata_operation(
            "apply raw derivative",
            operation,
            file_ids=file_ids,
            data_key=data_key,
            result_name=idx_key,
            catches=(KeyError, TypeError),
        )

    def analyze_raw_sweeps(self, col, file_ids=None, data_key=None, tolerance=0, min_points=2, result_key=None):
        if result_key is None:
            result_key = f"sweeps_{col}"
        self._ensure_object_column(result_key)

        def operation(raw_data, position):
            sweeps = raw_data.sweep_runs(col, tolerance=tolerance, min_points=min_points)
            self.data_set.at[position, result_key] = sweeps
            return sweeps

        return self._apply_rawdata_operation(
            "analyze raw sweeps",
            operation,
            file_ids=file_ids,
            data_key=data_key,
            result_name=result_key,
            catches=(KeyError, ValueError),
        )

    def extract_raw_sweeps(self, col, direction, file_ids=None, data_key=None, result_data_key=None, tolerance=0, min_points=2, run="all"):
        if data_key is None:
            data_key = self.data_key
        if result_data_key is None:
            result_data_key = f"{data_key}_{direction}"
        self._ensure_object_column(result_data_key)
        self._meta.setdefault('data_keys', [])
        if result_data_key not in self._meta['data_keys']:
            self._meta['data_keys'].append(result_data_key)

        def operation(raw_data, position):
            extracted = raw_data.extract_sweep(col, direction, tolerance, min_points, run)
            self.data_set.at[position, result_data_key] = extracted
            return extracted

        return self._apply_rawdata_operation(
            "extract raw sweeps",
            operation,
            file_ids=file_ids,
            data_key=data_key,
            result_name=result_data_key,
            catches=(KeyError, ValueError),
        )

    def extract_raw_sweep_segments(self, col, segments, file_ids=None,
                                   data_key=None, result_data_key=None,
                                   tolerance=0, min_points=2):
        if data_key is None:
            data_key = self.data_key
        if result_data_key is None:
            result_data_key = f"{data_key}_segments"
        self._ensure_object_column(result_data_key)
        self._meta.setdefault('data_keys', [])
        if result_data_key not in self._meta['data_keys']:
            self._meta['data_keys'].append(result_data_key)

        def operation(raw_data, position):
            extracted = raw_data.extract_sweep_segments(
                col, segments, tolerance=tolerance, min_points=min_points,
            )
            self.data_set.at[position, result_data_key] = extracted
            return extracted

        return self._apply_rawdata_operation(
            "extract raw sweep segments",
            operation,
            file_ids=file_ids,
            data_key=data_key,
            result_name=result_data_key,
            catches=(KeyError, TypeError, ValueError),
        )

    def _apply_rawdata_operation(self, action, operation, file_ids=None, data_key=None, result_name=None, catches=(Exception,)):
        if data_key is None:
            data_key = self.data_key
        positions = self._positions_from_file_ids(file_ids)
        results = pd.Series(index=positions, dtype=object, name=result_name)
        for position in positions:
            raw_data = self.data_set.loc[position, data_key]
            context = self._raw_expr_context(position)
            if not isinstance(raw_data, RawData):
                raise TypeError(f"Can't {action} for row {position}{context}: {data_key} is not RawData.")
            try:
                results.at[position] = operation(raw_data, position)
            except catches as exc:
                raise type(exc)(f"Failed to {action} for row {position}{context}: {exc}") from exc
        return results

    def _ensure_object_column(self, key, info=False):
        if key not in self.data_set.columns:
            self.data_set[key] = pd.Series([''] * len(self.data_set.index), index=self.data_set.index, dtype=object)
        else:
            self.data_set[key] = self.data_set[key].astype(object)
        self._set_or_add_column_metadata(key)
        if info and key not in self._info_columns:
            self._info_columns.append(key)

    def _raw_expr_context(self, position):
        details = []
        for key in ('file_id', 'filename'):
            if key in self.data_set.columns:
                details.append(f"{key}={self.data_set.loc[position, key]}")
        if not details:
            return ''
        return " (" + ", ".join(details) + ")"
    
    def show_legend(self, ax, **kwargs):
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

    def auto_scale_info(self, datacol, new_scale=None, digits=None):
        if isinstance(datacol, int):
            key = self.data_set.columns[datacol]
        else:
            key = datacol
        current_unit = PhysUnit.from_str(self._meta['units'][key])
        if new_scale is None:
            temp_num = max(abs(self.data_set.loc[:,datacol].max().rvalue), abs(self.data_set.loc[:,datacol].min().rvalue))
            temp_num = PhysNum.from_str(temp_num)
            prev_temp_num_scale = temp_num.scale
            temp_num.auto_scale()
            self.data_set.loc[:,datacol] = self.data_set.loc[:,datacol] / (temp_num.scale-prev_temp_num_scale).ratio
            new_unit_scale = temp_num.scale - prev_temp_num_scale + current_unit.scale
        else:
            new_unit_scale = Scale.from_prefix(new_scale)
            self.data_set.loc[:,datacol] = self.data_set.loc[:,datacol] / (new_unit_scale-current_unit.scale).ratio
        if (digits is not None) and (digits > 0):
            for num in self.data_set.iloc[:,datacol]:
                num._value = round(num._value, digits)
        current_unit.scale = new_unit_scale
        self.reg_unit(key, current_unit.unit)
    
    def rescale_info(self, datacol, new_scale):
        for position in self.data_set.index:
            self.data_set.iloc[position, datacol].rescale(new_scale)

    def get_column(self, file_id=None, coly=None, verbose=False):
        position = self._positions_from_file_ids(file_id)[0]
        if coly is None:
            coly = self.data_key
            if verbose and 'filename' in self.data_set.columns:
                print(self.data_set.loc[position,'filename'])
            return self.data_set.loc[position, coly].columns
        else:
            if verbose and 'filename' in self.data_set.columns:
                print(self.data_set.loc[position,'filename'])
            return self.data_set.iloc[position, coly].columns
    
    def cal_res(self, file_ids, colv, current, key='res', unit='Ohm', label=None):
        positions = self._positions_from_file_ids(file_ids)
        for position in positions:
            self.data_set.loc[position, self.data_key].cal_res(colv, current, key, unit, label)
    
    def __add__(self, other):
        if not isinstance(other, DataSet):
            raise TypeError(f"{other} is not DataSet type!")
        else:
            new_data_set = pd.concat([self.data_set, other.data_set], ignore_index=True)
            return DataSet(new_data_set)

    def align_data(self, file_ids, ref_file_id, cols, inverse=False, data_key='data'):
        """
        have a potential bug: the columns can still be in different orders
        """
        raw_data_key = data_key
        aligned_data = []
        tempcols = check_iter(cols)
        positions = self._positions_from_file_ids(file_ids)
        ref_position = self._position_from_file_id(ref_file_id)
        tempkeys = []
        for col in tempcols:
            tempkeys.append(self.data_set.loc[ref_position, raw_data_key].data.columns[col])
        for position in self.data_set.index:
            if position in positions:
                aligned_data.append(self.data_set.loc[position, raw_data_key].del_column(tempkeys, inverse, True))
            else:
                aligned_data.append('')
        self.data_set['aligned_data'] = aligned_data
        self.data_key='aligned_data'

    def __repr__(self) -> str:
        return "DataSet instance"
    
    def _search_labels(self, labels, keys=None, file_ids=None, rows=None):
        if rows is not None:
            file_ids = rows
        if keys is None:
            if file_ids is None:
                df = self.data_set
            else:
                positions = self._positions_from_file_ids(file_ids)
                df = self.data_set.loc[positions,:]
        else:
            keys = check_iter(keys)
            if file_ids is None:
                df = self.data_set.loc[:,keys]
            else:
                positions = self._positions_from_file_ids(file_ids)
                df = self.data_set.loc[positions,keys]
        labels = check_iter(labels)
        results = []
        for label in labels:
            if (df.isin([label])).any().any():
                row_indices,_ = np.where(df.isin([label]))
                row_indices = df.index[row_indices]
                results += list(row_indices)
        return results
    
    def _search_measure(self, file_id):
        position = self._position_from_file_id(file_id)
        for count in range(1,4):
            if self.measure in self.ds.loc[position, f'measure_{count}']:
                colv = self.ds.loc[position, f'idx_measure_{count}']
                break
        else:
            raise KeyError(f"Can't find measure {self.measure} in file_id {file_id}.")
        return count, colv

    def factor_datas(self, file_ids=None, col=None, factor=None):
        """
        divide the data of the coly by the factor.
        default factor value is 1.022, which is the factor of M2b2."""
        positions = self._positions_from_file_ids(file_ids)
        for position in positions:
            if col is None:
                coly = self.data_set.loc[position, 'idx_measure_2']
                if coly == '':
                    print(f"skipped the file_id {self.data_set.loc[position, 'file_id']} due to missing idx_measure_2 column.")
                    continue
            else:
                if isinstance(col, str):
                    if col.startswith('measure'):
                        coly = self.data_set.loc[position, col]
                    else:
                        coly = self._search_measure(col)[1]
                elif isinstance(col, int):
                    coly = col
                else:
                    raise TypeError("cn't find target column! unsupported col type!")
            self.data_set.loc[position, self.data_key].factor_data(coly, factor)
    
    def norm_datas(self, file_ids, key, norm_position=None, normvalue=None, normidx=None):
        """
        key: e.g., 'idx_measure_1'
        """
        if normidx is not None:
            norm_position = normidx
        count = int(key.split('_')[-1])
        try:
            self.data_set.insert(len(self.data_set.columns), f'idx_norm_{count}', '')
        except ValueError:
            pass
        if f'idx_norm_{count}' not in self._info_columns:
            self._info_columns.append(f'idx_norm_{count}')
        positions = self._positions_from_file_ids(file_ids)
        for position in positions:
            tempcol = self.data_set.loc[position, self.data_key].norm_data(self.data_set.loc[position, key], norm_position, normvalue)
            self.data_set.loc[position, f'idx_norm_{count}']=tempcol

    def get(self, **kwargs):
        special_filters = {'has'}
        unknown = set(kwargs) - set(self.data_set.columns) - special_filters
        if unknown:
            raise KeyError(f"Unknown DataSet filter key(s): {', '.join(sorted(unknown))}.")
        if 'has' in kwargs and 'filename' not in self.data_set.columns:
            raise KeyError("DataSet filter 'has' requires a 'filename' column.")

        mask = pd.Series(True, index=self.data_set.index)
        for key, value in kwargs.items():
            if key == 'has':
                key_mask = self.data_set['filename'].str.contains(
                    str(value), regex=False, na=False,
                )
                mask &= key_mask.astype(bool)
                continue
            column = self.data_set[key]
            unit = self._meta.get('units', {}).get(key, '')
            has_physical_values = column.map(
                lambda item: isinstance(item, (PhysNum, PhysScalar))
            ).any()
            if unit or has_physical_values:
                key_mask = column.map(lambda item: values_match(item, value, unit))
            elif value is None:
                key_mask = column.isna()
            else:
                key_mask = column.eq(value).fillna(False)
            mask &= key_mask.astype(bool)

        return self._subset(self.data_set.index[mask])

    def _subset(self, positions):
        subset = self._copy_frame_with_raw_data(
            self.data_set.loc[list(positions)]
        ).reset_index(drop=True)
        return DataSet(subset, copy_module.deepcopy(self._meta), inventory=self._inventory)

    def select(self, file_ids):
        """Return rows for file IDs in caller-specified order."""
        return self._subset(self._positions_from_file_ids(file_ids))
    
    def aligned_rescale(self, file_ids, cols):
        positions = self._positions_from_file_ids(file_ids)
        cols = check_iter(cols)
        if len(positions)!= len(cols):
            raise ValueError(r"file_ids and cols should have the same length.")
        tempmax = []
        for position, col in zip(positions, cols):
            tempvalue = self.ds.loc[position, self.data_key].data.iloc[:,col].abs().max()
            tempunit = self.ds.loc[position, self.data_key].columns.loc[col,'unit']
            tempmax.append(PhysNum(tempvalue, tempunit.scale))
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        for position, col in zip(positions, cols):
            self.batch_set(position, 'rescale', col, new_scale)
    
    def drop(self, file_ids):
        dropped = set(self._positions_from_file_ids(file_ids))
        positions = [position for position in self.data_set.index if position not in dropped]
        return self._subset(positions)

    def create_tag(self, file_ids, tags):
        positions = self._positions_from_file_ids(file_ids)
        tags = check_iter(tags)
        for position, tag in zip(positions, tags):
            self.data_set.loc[position, 'tag'] = tag
