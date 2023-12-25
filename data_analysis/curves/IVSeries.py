import pandas as pd
import os
from data_analysis.basic import AbDataSeries
from data_analysis.curves import MappingData
from data_analysis.general import make_colors, check_iter, axes_default
from data_analysis.quantity import PhysNum

class IVSeries(AbDataSeries):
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
        ### check idx source:
        #self._check_idx('idx_source')
        ### check measure indices
        #self._check_idx_voltages()
        ### extract_infos
        #self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base)
        ### generate labels and rescale
        for idx in self.ds.index:
            #self.batch_set(idx, 'auto_scale', self.ds.loc[idx, 'idx_source'])
            for count in range(1,4):
                self.batch_set(idx, 'gen_label', self.ds.loc[idx, f'idx_measure_{count}'], prefix='V')
        self.create_labels(self.base, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        sources = self.ds.loc[:,'source'].unique()
        measures = [self.ds.loc[:,f'measure_{count}'].unique().item() for count in range(1,4)]
        print("The following sources and measures can be used to plot:\n"+
              f"sources: {sources}\n"+
              f"measures: {measures}")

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
    
    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colv = self.ds.loc[idx, f'idx_measure_{count}']
        return colv

    def plot_all(self, rescale=True, picname=None):
        ycols = []
        for idx in self.ds.index:
            ycols.append(self._search_measure(idx))
        if rescale:
            self.aligned_rescale(self.ds.index, 'idx_source')
            self.aligned_rescale(self.ds.index, [f'idx_measure_{count}' for count in range(1,4)])
        fig,ax = self.shows_array(self.ds.index, self.ds.loc[:,'idx_source'], ycols, plottype='iv')
        self.show_legend(ax)
        if picname is None:
            return fig,ax
        else:
            picname = picname
            self.save_fig(self._picpath, picname)
    
    def plot_each(self, rescale=True, picname_prefix=None):
        #print(curs)
        for idx in self.data_set.index:
            if rescale:
                self.aligned_rescale(self.ds.index, [f'idx_measure_{count}' for count in range(1,4)])
                self.batch_set(idx, 'auto_scale', self.ds.loc[idx, 'idx_source'])
            colys = self.get_measures(idx)
            colxs = [self.ds.loc[idx, 'idx_source'] for i in range(len(colys))]
            fig,ax=self.show(idx, colxs, colys, 'iv')
            ax.legend(frameon=False)
            if picname_prefix is not None:
                picname=picname_prefix+'_'+str(self.ds.loc[idx,'label'])
                self.save_fig(self._picpath, picname)
    
    def aligned_rescale(self, rows, keys):
        rows = check_iter(rows)
        keys = check_iter(keys)
        tempmax = []
        for idx in rows:
            for key in keys:
                tempvalue = self.ds.loc[idx, self.data_key].data.iloc[:,self.ds.loc[idx, key]].abs().max()
                tempunit = self.ds.loc[idx, self.data_key].columns.loc[self.ds.loc[idx, key],'unit']
                tempmax.append(PhysNum(tempvalue, tempunit.scale))
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        for key in keys:
            self.batch_set(rows,'rescale',self.ds.loc[idx, key], new_scale)

    def get_measures(self, idx):
        templist = [self.ds.loc[idx, f'idx_measure_{count}'] for count in range(1,4)]
        msr_list = [x for x in templist if x != '']
        return msr_list

    def init_mapping_data(self):
        ### For using all the methods in PeakFInder class
        self.mapping_data = MappingData(self.data_set, self.base, self.meta)
        self.mapping_data.create_mapping_data()
        self.mapping_data.cal_diff()
        self.mapping_data._show_sources_measures()

    def sync_parameters(self):
        self.mapping_data.source = self.source
        self.mapping_data.measure = self.measure
        self.mapping_data.picpath = self.picpath

    def __getattr__(self, attr):
        if hasattr(self.mapping_data, attr):
            return getattr(self.mapping_data, attr)
        else:
            raise AttributeError(f"'Car' object has no attribute '{attr}'")

    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")