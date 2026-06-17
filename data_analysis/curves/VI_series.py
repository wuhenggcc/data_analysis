import pandas as pd
import os
from data_analysis.basic import AbDataSeries
from data_analysis.curves.registry import register_series
from data_analysis.general import make_colors, check_iter, axes_default
from data_analysis.quantity import PhysNum
from .mapping_data import MappingData


@register_series(kind='VI', subtypes={'VIH': 'field', 'VIT': 'temperature'}, default_base='field')
class VISeries(AbDataSeries):
    """
    1. set_columns()
    2. extract_infos()
    3. auto_miscs()
    4. plot_all()
    5. plot_individuals()
    """
    def __init__(self, data_set, base='field', metadata=None) -> None:
        #print('init iv')
        AbDataSeries.__init__(self, data_set, base, metadata)
        #print(self.meta)

    @property
    def info(self):
        columns = ['filename', 'type', 'subtype', 'temperature', 'field', 'source',
                'measure_1', 'measure_2', 'measure_3', 'idx_temperature',
                'idx_field', 'idx_source', 'idx_measure_1', 'idx_measure_2', 'idx_measure_3']
        return self.data_set.loc[:,columns]

    def init_data(self):
        return super().init_data()

    def init_from_inventory(self):
        self.sort(self.base)
        self.create_labels(self.base, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        self._show_sources_measures()
        for idx in self.ds.index:
            for count in range(1,4):
                if self.ds.loc[idx, f'idx_measure_{count}'] != '':
                    self.batch_set(idx, 'gen_label', self.ds.loc[idx, f'idx_measure_{count}'], prefix=f'V{self.source}_I')

    def extract_infos(self):
        match self._meta['base']:
            case 'temperature': 
                self.get_info(self._meta['base'],-1,start=1)
            case 'field':  
                self.get_info(self._meta['base'],-1,start=1)
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self._base_idx)
    
    def auto_miscs(self, gen_label=True, create_labels=True, rescale=True, **kwargs):
        if gen_label:
            self.batch_set(self.data_set.index, 'gen_label',self._colvs, prefix='I')
        if create_labels:
            self.create_labels(self.base, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        if rescale:
            self.batch_set(self.data_set.index, 'auto_scale', self._colx)
            unit=kwargs.get('unit')
            if unit is None:
                unit = 'm'
            self.batch_set(self.data_set.index, 'rescale', self._colvs, unit)
    
    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colv = self.ds.loc[idx, f'idx_measure_{count}']
        return colv

    def plot_all(self, picname=None, rescale=True):
        ycols = []
        for idx in self.ds.index:
            ycols.append(self._search_measure(idx))
        if rescale:
            self.aligned_rescale(self.ds.index, 'idx_source')
            self.aligned_rescale(self.ds.index, [f'idx_measure_{count}' for count in range(1,4)])
        #print(self.ds.loc[:,'idx_source'])
        self.create_colors()
        fig,ax = self.shows_array(self.ds.index, self.ds.loc[:,'idx_source'], ycols, plottype='iv')
        self.show_legend(ax)
        if picname is None:
            return fig,ax
        else:
            picname = picname
            self.save_fig(self._picpath, picname)
    
    def plot_each(self, picname_prefix=None, rescale=True):
        #print(curs)
        count = 1
        length = len(self.ds.index)
        if length > 100:
            pad = 3
        elif length > 10:
            pad = 2
        else:
            pad = 1
        for idx in self.data_set.index:
            if rescale:
                self.aligned_rescale(self.ds.index, [f'idx_measure_{count}' for count in range(1,4)])
                self.batch_set(idx, 'auto_scale', self.ds.loc[idx, 'idx_source'])
            colys = self.get_measures(idx)
            colxs = [self.ds.loc[idx, 'idx_source'] for i in range(len(colys))]
            fig,ax=self.show(idx, colxs, colys, 'iv')
            ax.legend(frameon=False)
            if picname_prefix is not None:
                count_str = self.generate_count(count, pad)
                picname=count_str+'_'+picname_prefix+'_'+str(self.ds.loc[idx,'label'])
                self.save_fig(self._picpath, picname)
                count += 1
    
    def generate_count(self, count, pad):
        result = str(count)
        while len(result) < pad:
            result = '0' + result
        return result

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
        templist = [self.ds.loc[idx, f'idx_measure_{count}'] for count in range(1,4)]
        msr_list = [x for x in templist if x != '']
        return msr_list

    def init_mapping_data(self):
        ### For using all the methods in PeakFInder class
        self.mapping_data = MappingData(self.dataset, self.base)
        self.mapping_data.create_mapping_data()
        self.mapping_data.cal_diff()
        self.mapping_data._show_sources_measures()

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
                subtype = 'VIT'
            elif self.base == 'field':
                subtype = 'VIH'
            if suffix is None:
                label_suffix = ''
            else:
                label_suffix = '_'+suffix
            temppicpath=os.getcwd()
            temppicpath = os.path.join(temppicpath, f'{subtype}_pics')
            if picpath is None:
                self.picpath = os.path.join(temppicpath, f'{subtype}_V{self.source}{label_suffix}')
            else:
                self.picpath = os.path.join(temppicpath, picpath)
            for measure in self.measures:
                if measure == '':
                    continue
                self.measure = measure
                tempname = f'{subtype}_V{self.source}_I{self.measure}'
                self.plot_all(tempname)
            tempmeasure = '_'.join(list(filter(lambda x: x!='', self.measures)))
            tempname = f'{subtype}_V{self.source}_I{tempmeasure}'
            self.plot_each(tempname)
            self.init_mapping_data()
            for measure in self.measures:
                if measure == '':
                    continue
                self.measure = measure
                self.sync_parameters()
                self.mapping_data.init_mapping()
                self.mapping_data.mapping(f'IVmap_V{self.source}_I{self.measure}{label_suffix}')
        finally:
            self.data_key = old_data_key

    def auto_peak(self, prominence=None, prefix=None, suffix=None):
        self.init_from_inventory()
        self.init_mapping_data()
        #self.mapping_data.init_peak_finder()
        if prefix is None:
            if self.base == 'temperature':
                prefix = 'VIT'
            elif self.base == 'field':
                prefix = 'VIH'
        self.mapping_data.auto_peak(prominence, prefix, suffix)
