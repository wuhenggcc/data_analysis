import pandas as pd
import os
import re
import numpy as np
from data_analysis.basic import AbDataSeries
from data_analysis.curves.registry import register_series
from data_analysis.general import check_iter
from data_analysis.quantity import PhysNum, PhysUnit, Scale
from .mapping_data import MappingData


@register_series(kind='IV', subtypes={'IVH': 'field', 'IVT': 'temperature'}, default_base='field')
class IVSeries(AbDataSeries):
    def __init__(self, data_set, base='field', metadata=None) -> None:
        #print('init iv')
        AbDataSeries.__init__(self, data_set, base, metadata)
        #print(self.meta)

    @property
    def info(self):
        columns = ['filename', 'file_id', 'type', 'subtype', 'temperature', 'field', 'source',
                'measure_1', 'measure_2', 'measure_3', 'idx_temperature',
                'idx_field', 'idx_source', 'idx_measure_1', 'idx_measure_2', 'idx_measure_3']
        return self.data_set.loc[:,columns]

    def init_data(self):
        return super().init_data()

    def init_from_inventory(self):
        self.sort(self.base)
        self.create_labels(self.base, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        self.sources = self.ds.loc[:, 'source'].unique()
        self.source = self.sources[0]
        self._row_measure_slots = {
            idx: self._measure_slots(idx) for idx in self.ds.index
        }
        self.measures = list(dict.fromkeys(
            slot['alias']
            for slots in self._row_measure_slots.values()
            for slot in slots
        ))
        common = set(self.measures)
        for slots in self._row_measure_slots.values():
            common.intersection_update(slot['alias'] for slot in slots)
        self._common_measures = [alias for alias in self.measures if alias in common]
        if self.measures:
            self.measure = self.measures[0]
        for idx, slots in self._row_measure_slots.items():
            for slot in slots:
                self.batch_set(idx, 'gen_label', slot['column'], prefix=f'I{self.source}_V')

    def _measure_slots(self, idx):
        raw = self.ds.loc[idx, self.data_key]
        slots = []
        numbered = set()
        for key in self.ds.columns:
            match = re.fullmatch(r'(?:idx_measure_(\d+)|measure_(\d+)_alias)', str(key))
            if match:
                numbered.add(int(match.group(1) or match.group(2)))
        for count in sorted(numbered):
            index_key = f'idx_measure_{count}'
            alias_key = f'measure_{count}_alias'
            alias = self.ds.loc[idx, alias_key] if alias_key in self.ds.columns else ''
            column = self.ds.loc[idx, index_key] if index_key in self.ds.columns else ''
            alias = '' if pd.isna(alias) else alias
            column = '' if pd.isna(column) else column
            if alias == '' and column == '':
                continue
            column = raw._resolve_col(alias if alias != '' else column)
            if pd.isna(alias) or alias == '':
                alias = raw.columns.loc[column, 'alias'] or raw.columns.loc[column, 'short']
            channel_key = f'measure_{count}'
            channel = self.ds.loc[idx, channel_key] if channel_key in self.ds.columns else ''
            slots.append({'alias': alias, 'channel': channel, 'column': column})
        if not slots:
            for alias in raw.measures:
                slots.append({
                    'alias': alias,
                    'channel': '',
                    'column': raw._resolve_col(alias),
                })
        return list({slot['alias']: slot for slot in slots}.values())

    def extract_infos(self):
        match self._meta['base']:
            case 'temperature': 
                self.get_info(self._meta['base'],-1,start=1)
            case 'field':  
                self.get_info(self._meta['base'],-1,start=1)
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base_idx)
    
    def auto_miscs(self, gen_label=True, create_labels=True, rescale=True, **kwargs):
        if gen_label:
            self.batch_set(self.data_set.index, 'gen_label',self._colvs, prefix='V')
        if create_labels:
            self.create_labels(self.base, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        if rescale:
            self.batch_set(self.data_set.index, 'auto_scale', self._colx)
            unit=kwargs.get('unit')
            if unit is None:
                unit = 'm'
            self.batch_set(self.data_set.index, 'rescale', self._colvs, unit)
    
    def _search_measure(self, idx, measure=None):
        measure = self.measure if measure is None else measure
        slots = self._row_measure_slots[idx] if hasattr(self, '_row_measure_slots') else self._measure_slots(idx)
        matches = [slot for slot in slots if slot['alias'] == measure]
        if not matches:
            matches = [slot for slot in slots if slot['channel'] == measure]
        if len(matches) > 1:
            aliases = [slot['alias'] for slot in matches]
            raise ValueError(f"Measure {measure!r} is ambiguous in row {idx}; use an alias from {aliases}.")
        if not matches:
            raise KeyError(f"Can't find measure {measure!r} in row {idx}.")
        return matches[0]['column']

    def _display_unit(self, row_columns):
        """Choose a shared SI display unit without changing any RawData columns."""
        first_unit = None
        maximum = 0.0
        for row, column in row_columns:
            raw = self.ds.loc[row, self.data_key]
            unit = raw.columns.loc[column, 'unit']
            if first_unit is None:
                first_unit = unit
            elif unit.dimension != first_unit.dimension:
                raise TypeError(f"Can't plot columns with incompatible units ({first_unit}, {unit}).")
            values = pd.to_numeric(raw.data.iloc[:, column], errors='coerce').to_numpy(dtype=float)
            finite = np.abs(values[np.isfinite(values)])
            if finite.size:
                maximum = max(maximum, float(finite.max()) * unit.scale.ratio)
        if maximum == 0:
            return first_unit
        scaled = PhysNum(maximum, Scale.from_prefix(''))
        scaled.auto_scale()
        return PhysUnit(scaled.scale, first_unit._var)

    def plot_all(self, picname=None, rescale=True):
        """Plot the selected measure across rows; rescale affects display only."""
        rows = list(self.ds.index)
        xcols = [self.ds.loc[idx, 'idx_source'] for idx in rows]
        ycols = [self._search_measure(idx) for idx in rows]
        units = {}
        if rescale:
            units = {
                'xunit': self._display_unit(zip(rows, xcols)),
                'yunit': self._display_unit(zip(rows, ycols)),
            }
        self.create_colors()
        fig,ax = self.shows_array(rows, xcols, ycols, plottype='iv', **units)
        self.show_legend(ax)
        if picname is None:
            return fig,ax
        else:
            self.save_fig(self._picpath, picname)
    
    def plot_each(self, picname_prefix=None, rescale=True):
        """Plot all available measures per row using display-only SI scaling."""
        for idx in self.data_set.index:
            colys = self.get_measures(idx)
            if not colys:
                continue
            colxs = [self.ds.loc[idx, 'idx_source'] for i in range(len(colys))]
            units = {}
            if rescale:
                units = {
                    'xunit': self._display_unit([(idx, colxs[0])]),
                    'yunit': self._display_unit((idx, col) for col in colys),
                }
            fig,ax=self.show(idx, colxs, colys, 'iv', **units)
            ax.legend(frameon=False)
            if picname_prefix is not None:
                file_id = self.ds.loc[idx, 'file_id'] if 'file_id' in self.ds.columns else idx
                label = self.ds.loc[idx, 'label']
                picname = f'{picname_prefix}_{file_id}'
                if pd.notna(label) and label != '':
                    picname += f'_{label}'
                self.save_fig(self._picpath, picname)
    
    def aligned_rescale(self, rows, keys):
        rows = check_iter(rows)
        keys = check_iter(keys)
        tempmax = []
        for row in rows:
            for key in keys:
                if self.ds.loc[row, key] != '':
                    tempvalue = self.ds.loc[row, self.data_key].data.iloc[:,self.ds.loc[row, key]].abs().max()
                    tempunit = self.ds.loc[row, self.data_key].columns.loc[self.ds.loc[row, key],'unit']
                    tempmax.append(PhysNum(tempvalue, tempunit.scale))
        #print(tempmax)
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        #print(new_scale)
        for row in rows:
            for key in keys:
                if self.ds.loc[row, key] != '':
                    self.batch_set(row, 'rescale', self.ds.loc[row, key], new_scale)

    def get_measures(self, idx):
        slots = self._row_measure_slots[idx] if hasattr(self, '_row_measure_slots') else self._measure_slots(idx)
        return [slot['column'] for slot in slots]

    def init_mapping_data(self, measures=None):
        ### For using all the methods in PeakFInder class
        self.mapping_data = MappingData(self.dataset, self.base)
        if measures is None:
            self.mapping_data.prepare()
        else:
            self.mapping_data.prepare(measures=measures)

    def sync_parameters(self):
        self.mapping_data.source = self.source
        self.mapping_data.measure = self.measure
        self.mapping_data.picpath = self.picpath

    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")
    
    def auto_plot(self, picpath=None, suffix=None):
        old_data_key = self.data_key
        self.init_from_inventory()
        try:
            if self.base == 'temperature':
                subtype = 'IVT'
            elif self.base == 'field':
                subtype = 'IVH'
            if suffix is None:
                label_suffix = ''
            else:
                label_suffix = '_'+suffix
            temppicpath=os.getcwd()
            temppicpath = os.path.join(temppicpath, f'{subtype}_pics')
            if picpath is None:
                self.picpath = os.path.join(temppicpath, f'{subtype}_I{self.source}{label_suffix}')
            else:
                self.picpath = os.path.join(temppicpath, picpath)
            for measure in self._common_measures:
                self.measure = measure
                tempname = f'{subtype}_I{self.source}_{self.measure}'
                self.plot_all(tempname)
            tempmeasure = '_'.join(self.measures)
            tempname = f'{subtype}_I{self.source}_{tempmeasure}'
            self.plot_each(tempname)
            if len(self.ds.index) < 2 or not self._common_measures:
                return
            self.init_mapping_data(measures=self._common_measures)
            for measure in self._common_measures:
                self.measure = measure
                self.sync_parameters()
                self.mapping_data.plot_map(
                    self.measure,
                    quantity='dvdi',
                    picname=f'IVmap_I{self.source}_{self.measure}{label_suffix}',
                )
        finally:
            self.data_key = old_data_key

    def auto_peak(self, prominence=None, prefix=None, suffix=None):
        self.init_from_inventory()
        self.init_mapping_data()
        #self.mapping_data.init_peak_finder()
        if prefix is None:
            if self.base == 'temperature':
                prefix = 'IVT'
            elif self.base == 'field':
                prefix = 'IVH'
        self.mapping_data.auto_peak(prominence, prefix, suffix)
