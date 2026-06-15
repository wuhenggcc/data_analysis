import pandas as pd
import numpy as np
import os
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from .raw_data import RawData
from data_analysis.general import (axes_default, check_iter,
                                make_colors, check_fig_ax,
                                check_colors_labels)
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale
from data_analysis.initialization import DataInventory

class DataSet():
    def __init__(self, data_set, metadata=None) -> None:
        #print('init ds')
        self.data_set = data_set
        self._init_columns()
        """if 'default_color' not in self.data_set.columns:
            self.data_set.insert(len(self.data_set.columns), 'default_color', self.colors)"""
        if metadata is None:
            self._meta = self._init_meta()
        else:
            self._meta = metadata
        self._set_info_columns()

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
        return cls(data_inventory.reset_index(drop=True), meta)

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
        max_measure_count = max(
            [len(record.roles.get('measures', [])) for record in records.values() if record is not None] + [3]
        )
        derived_columns = [
            'temperature', 'current', 'field', 'voltage',
            'source', 'source_alias', 'gate_alias',
            'idx_temperature', 'idx_field', 'idx_time', 'idx_source',
        ]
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
            for key in ['temperature', 'field', 'current', 'voltage']:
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
    
    @classmethod
    def _init_meta(self):
        meta = {}
        meta['units'] = {}
        meta['units']['temperature'] = 'K'
        meta['units']['field'] = 'T'
        meta['units']['current'] = 'A'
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
    def info(self):
        return self.ds.reindex(columns=self._info_columns)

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
        self._meta['units'][key] = unit

    def del_row(self, file_ids, inverse=False):
        positions = self._positions_from_file_ids(file_ids)
        if inverse:
            drop_positions = [position for position in self.ds.index if position not in positions]
        else:
            drop_positions = positions
        temp_data_set = self.data_set.drop(drop_positions)
        temp_data_set = temp_data_set.reset_index(drop=True)
        return DataSet(temp_data_set, self._meta)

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

    def show(self, file_id, xcol, ycol, plottype='xy', **kwargs):
        """
        plottype options:
            'iv': add zero lines at both x and y axis
            'ivflip': filp the -x to x while remaining the -y values
        supported keyword arguments:
            mask_ol: (default: False)
            ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        self.fig, ax = self.data_set.loc[position, self.data_key].show(xcol, ycol, plottype, **kwargs)
        return self.fig, ax

    def add_show(self, ax, file_id, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        self.data_set.loc[position, self.data_key].add_show(ax, xcol, ycol, **kwargs)
    
    def add_twin(self, ax, file_id, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        position = self._position_from_file_id(file_id)
        ax2 = self.data_set.loc[position, self.data_key].add_twin(ax, xcol, ycol, **kwargs)
        return ax2

    def shows(self, file_ids, xcol, ycol, plottype=None, markers = None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        self.fig, ax, kwargs = check_fig_ax(**kwargs)
        if plottype == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')
        positions = self._positions_from_file_ids(file_ids)
        kwargs = self._check_params(positions, **kwargs)
        if markers is not None:
            markers = check_iter(markers)
        for position_count, position in enumerate(positions):
            if self.data_set.loc[position, 'color'] != '':
                kwargs['color'] = self.data_set.loc[position, 'color']
            if self.data_set.loc[position, 'label'] != '':
                kwargs['label'] = self.data_set.loc[position, 'label']
            if markers is None:
                self.data_set[self.data_key][position].plot_simple(ax, xcol, ycol, **kwargs)
            else:
                self.data_set[self.data_key][position].plot_simple(ax, xcol, ycol, marker=markers[position_count], fillstyle='none', **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
            except KeyError:
                pass
        self.set_axis_labels(ax, positions[-1], xcol, ycol)
        axes_default(ax)
        return self.fig, ax
    
    def add_shows(self, ax, file_ids, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        positions = self._positions_from_file_ids(file_ids)
        kwargs = self._check_params(positions, **kwargs)
        for position in positions:
            if self.data_set.loc[position, 'color'] != '':
                kwargs['color'] = self.data_set.loc[position, 'color']
            if self.data_set.loc[position, 'label'] != '':
                kwargs['label'] = self.data_set.loc[position, 'label']
            self.data_set.loc[position, self.data_key].plot_simple(ax, xcol, ycol, **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
            except KeyError:
                pass
    
    def shows_array(self, file_ids, xcols, ycols, plottype=None, **kwargs):
        self.fig, ax, kwargs = check_fig_ax(**kwargs)
        if plottype == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')
        positions = self._positions_from_file_ids(file_ids)
        xcols = check_iter(xcols)
        ycols = check_iter(ycols)
        #kwargs = self._check_params(rows, **kwargs)
        colors, labels, kwargs = check_colors_labels(**kwargs)
        if colors is None:
            colors = self.data_set.loc[positions, 'color'].tolist()
        if labels is None:
            labels = self.data_set.loc[positions, 'label'].tolist()
        xshifts, yshifts, kwargs = self._check_xyshifts(positions, **kwargs)
        print(xshifts, yshifts)
        for position_count, item in enumerate(zip(positions, xcols, ycols)):
            kwargs['color'] = colors[position_count]
            if labels[position_count] != '':
                kwargs['label'] = labels[position_count]
            kwargs['xshift'] = xshifts[position_count]
            kwargs['yshift'] = yshifts[position_count]
            self.data_set[self.data_key][item[0]].plot_simple(ax, item[1], item[2], **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
                kwargs.pop('xshift')
                kwargs.pop('yshift')
            except KeyError:
                pass
        self.set_axis_labels(ax, positions[-1], xcols[-1], ycols[-1])
        axes_default(ax)
        return self.fig, ax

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

    def _check_params(self, positions, **kwargs):
        colors = kwargs.get('colors')
        labels = kwargs.get('labels')
        if colors is not None:
            self.set_colors(positions, colors)
            kwargs.pop('colors')
        if labels is not None:
            self.set_labels(positions, labels)
            kwargs.pop('labels')
        return kwargs

    def _check_xyshifts(self, positions, **kwargs):
        xshift = kwargs.get('xshift')
        yshift = kwargs.get('yshift')
        xshifts = kwargs.get('xshifts')
        yshifts = kwargs.get('yshifts')
        if xshift is None:
            temp_xshifts = [None for position in positions]
        else:
            temp_xshifts = [xshift for position in positions]
            kwargs.pop('xshift')
        if yshift is None:
            temp_yshifts = [None for position in positions]
        else:
            temp_yshifts = [yshift for position in positions]
            kwargs.pop('yshift')
        if xshifts is None:
            xshifts = temp_xshifts
        else:
            xshifts = check_iter(xshifts)
            kwargs.pop('xshifts')
        if yshifts is None:
            yshifts = temp_yshifts
        else:
            yshifts = check_iter(yshifts)
            kwargs.pop('yshifts')
        return xshifts, yshifts, kwargs
        
    def _create_shifts(positions, shift):
        shifts = [shift * position_count for position_count in range(len(positions))]
        return shifts

    def set_labels(self, file_ids, labels):
        positions = self._positions_from_file_ids(file_ids)
        labels = check_iter(labels)
        for position, label in zip(positions, labels):
            self.data_set.loc[position, 'label'] = label
    
    def set_colors(self, file_ids, colors):
        positions = self._positions_from_file_ids(file_ids)
        colors = check_iter(colors)
        for position, color in zip(positions, colors):
            self.data_set.at[position, 'color'] = color

    def set_axis_labels(self, ax, file_id, xcol=None, ycol=None, xlabel=None, ylabel=None, xunit=None, yunit=None):
        position = self._position_from_file_id(file_id)
        self.data_set.loc[position, self.data_key].set_axis_labels(ax, xcol, ycol, xlabel, ylabel, xunit, yunit)

    def create_colors(self, file_ids=None, colormap='rainbow', rows=None):
        if rows is not None:
            file_ids = rows
        positions = self._positions_from_file_ids(file_ids)
        nums = len(positions)
        colors = make_colors(colormap, nums)
        for position, color in zip(positions, colors):
            self.data_set.at[position, 'color'] = color
        return colors
    
    def clear_colors(self):
        self.data_set.loc[:,'color'] = ''

    def save_fig(self, filepath, filename, fig_type=None):
        if not os.path.exists(filepath):
            print("Created new folder: "+filepath)
            os.makedirs(filepath)
        if fig_type is None:
            fig_type = [0]
        elif isinstance(fig_type, int):
            fig_type = [fig_type]
        fig_type_list = ['.png', '.pdf', '.eps','.svg']
        for i in fig_type:
            targetname = os.path.join(filepath, filename+fig_type_list[i])
            self.fig.savefig(targetname, bbox_inches='tight', transparent=True, dpi=700)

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

        Example:
            ds.apply_raw_expr("r76-17", lambda rd: rd["v76"] / rd["i16set"])
        """
        if not callable(expr):
            raise TypeError("expr should be callable and accept one RawData instance.")
        if data_key is None:
            data_key = self.data_key
        result_short = str(result_key).split('(')[0].strip()
        if idx_key is None:
            idx_key = f"idx_{result_short}"
        self._ensure_object_column(idx_key, info=True)

        positions = self._positions_from_file_ids(file_ids)
        result_indices = pd.Series(index=positions, dtype=object, name=idx_key)
        for position in positions:
            raw_data = self.data_set.loc[position, data_key]
            context = self._raw_expr_context(position)
            if not isinstance(raw_data, RawData):
                raise TypeError(f"Can't apply raw expression to row {position}{context}: {data_key} is not RawData.")
            try:
                raw_data[result_key] = expr(raw_data)
                result_col = raw_data._resolve_col(result_short)
                if label is not None:
                    raw_data.set_label(result_col, label)
            except KeyError as exc:
                raise KeyError(f"Failed to apply raw expression to row {position}{context}: {exc}") from exc
            except TypeError as exc:
                raise TypeError(f"Failed to apply raw expression to row {position}{context}: {exc}") from exc
            self.data_set.loc[position, idx_key] = result_col
            result_indices.loc[position] = result_col
        return result_indices

    def apply_raw_derivative(self, result_key, ycol, xcol, file_ids=None, data_key=None, idx_key=None, label=None):
        if data_key is None:
            data_key = self.data_key
        result_short = str(result_key).split('(')[0].strip()
        if idx_key is None:
            idx_key = f"idx_{result_short}"
        self._ensure_object_column(idx_key, info=True)

        positions = self._positions_from_file_ids(file_ids)
        result_indices = pd.Series(index=positions, dtype=object, name=idx_key)
        for position in positions:
            raw_data = self.data_set.loc[position, data_key]
            context = self._raw_expr_context(position)
            if not isinstance(raw_data, RawData):
                raise TypeError(f"Can't apply raw derivative to row {position}{context}: {data_key} is not RawData.")
            try:
                result_col = raw_data.derivative(ycol, xcol, result_key, label)
            except KeyError as exc:
                raise KeyError(f"Failed to apply raw derivative to row {position}{context}: {exc}") from exc
            except TypeError as exc:
                raise TypeError(f"Failed to apply raw derivative to row {position}{context}: {exc}") from exc
            self.data_set.loc[position, idx_key] = result_col
            result_indices.loc[position] = result_col
        return result_indices

    def analyze_raw_sweeps(self, col, file_ids=None, data_key=None, tolerance=0, min_points=2, result_key=None):
        if data_key is None:
            data_key = self.data_key
        if result_key is None:
            result_key = f"sweeps_{col}"
        self._ensure_object_column(result_key)

        positions = self._positions_from_file_ids(file_ids)
        results = pd.Series(index=positions, dtype=object, name=result_key)
        for position in positions:
            raw_data = self.data_set.loc[position, data_key]
            context = self._raw_expr_context(position)
            if not isinstance(raw_data, RawData):
                raise TypeError(f"Can't analyze raw sweeps for row {position}{context}: {data_key} is not RawData.")
            try:
                sweeps = raw_data.sweep_runs(col, tolerance=tolerance, min_points=min_points)
            except KeyError as exc:
                raise KeyError(f"Failed to analyze raw sweeps for row {position}{context}: {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"Failed to analyze raw sweeps for row {position}{context}: {exc}") from exc
            self.data_set.at[position, result_key] = sweeps
            results.at[position] = sweeps
        return results

    def extract_raw_sweeps(self, col, direction, file_ids=None, data_key=None, result_data_key=None, tolerance=0, min_points=2, run="all"):
        if data_key is None:
            data_key = self.data_key
        if result_data_key is None:
            result_data_key = f"{data_key}_{direction}"
        self._ensure_object_column(result_data_key)
        self._meta.setdefault('data_keys', [])
        if result_data_key not in self._meta['data_keys']:
            self._meta['data_keys'].append(result_data_key)

        positions = self._positions_from_file_ids(file_ids)
        results = pd.Series(index=positions, dtype=object, name=result_data_key)
        for position in positions:
            raw_data = self.data_set.loc[position, data_key]
            context = self._raw_expr_context(position)
            if not isinstance(raw_data, RawData):
                raise TypeError(f"Can't extract raw sweeps for row {position}{context}: {data_key} is not RawData.")
            try:
                extracted = raw_data.extract_sweep(col, direction, tolerance, min_points, run)
            except KeyError as exc:
                raise KeyError(f"Failed to extract raw sweeps for row {position}{context}: {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"Failed to extract raw sweeps for row {position}{context}: {exc}") from exc
            self.data_set.at[position, result_data_key] = extracted
            results.at[position] = extracted
        return results

    def _ensure_object_column(self, key, info=False):
        if key not in self.data_set.columns:
            self.data_set[key] = pd.Series([''] * len(self.data_set.index), index=self.data_set.index, dtype=object)
        else:
            self.data_set[key] = self.data_set[key].astype(object)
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
            kwargs['fontsize'] = 11
        else:
            kwargs['fontsize'] = fontsize
        ft = fm.FontProperties(family='Arial',size=kwargs['fontsize'])
        ax.legend(prop=ft, **kwargs)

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
        self._meta['units'][key] = current_unit.unit
    
    def rescale_info(self, datacol, new_scale):
        for position in self.data_set.index:
            self.data_set.iloc[position, datacol].rescale(new_scale)

    def get_column(self, file_id=None, coly=None):
        position = self._positions_from_file_ids(file_id)[0]
        if coly is None:
            coly = self.data_key
            print(self.data_set.loc[position,'filename'])
            return self.data_set.loc[position, coly].columns
        else:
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
        tempds = self.data_set
        for key, value in kwargs.items():
            if key in self.data_set.columns:
                tempds = tempds.loc[tempds[key]==value]
        return tempds.index
    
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
        positions = self._positions_from_file_ids(file_ids)
        return DataSet(self.ds.drop(positions), self._meta)

    def create_tag(self, file_ids, tags):
        positions = self._positions_from_file_ids(file_ids)
        tags = check_iter(tags)
        for position, tag in zip(positions, tags):
            self.data_set.loc[position, 'tag'] = tag
