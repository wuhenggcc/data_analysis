import pandas as pd
import os
from data_analysis.basic import AbDataSeries
from data_analysis.curves import MappingData
from data_analysis.general import make_colors, check_iter, axes_default

class IVSeries(AbDataSeries):
    """
    1. set_columns()
    2. extract_infos()
    3. auto_miscs()
    4. plot_all()
    5. plot_individuals()
    """
    def __init__(self, data_set, metadata=None, base='field') -> None:
        #print('init iv')
        super().__init__(data_set, metadata, base)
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
        a = self.data_set.loc[:,'idx_source'].to_numpy() # s.values (pandas<0.24)
        if (a[0] == a).all():
            self._colc = int(a[0])
        else:
            print("Can't get source index from the inventory, seems the data set has different current column index!")
        ### check measure indices
        tempv = []
        for idx in range(1,4,1):
            temp = self._check_unique(f'idx_measure_{idx}')
            if temp is None:
                print("Can't get measure index from the inventory, seems the data set has different voltage column index!")
            elif temp == '':
                continue
            else:
                tempv.append(int(temp))
        if len(tempv)!=0:
            self._colvs = check_iter(tempv)
        else:
            print("Can't get measure index from the inventory, please add it manually!")
        ### extract_infos
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base_idx)
        ###
        self.batch_set(self.data_set.index, 'gen_label',self._colvs, prefix='V')
        self.create_labels(self.base_idx, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        self.batch_set(self.data_set.index, 'auto_scale', self._colc)
    
    def _check_unique(self, key):
        a = self.data_set.loc[:,key].to_numpy()
        if (a[0] == a).all():
            return a[0]
        else:
            return None

    def set_columns(self, col_current, col_voltages: int|list):
        self._colc = col_current
        self._colvs = check_iter(col_voltages)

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
            self.create_labels(self.base_idx, infosuffix=AbDataSeries._base_map[self._meta['base']]['unit'])
        if rescale:
            self.batch_set(self.data_set.index, 'auto_scale', self._colc)
            unit=kwargs.get('unit')
            if unit is None:
                unit = 'm'
            self.batch_set(self.data_set.index, 'rescale', self._colvs, unit)
    
    def plot_all(self, voltage_column: int, picname=None):
        self.set_colors()
        fig,ax=self.shows(self.data_set.index, self._colc, voltage_column, 'iv')
        self.show_legend(ax)
        if picname is None:
            return fig,ax
        else:
            picname = picname
            self.save_fig(self._picpath, picname)
    
    def plot_individuals(self, picname_prefix):
        curs = [self._colc for idx in self._colvs]
        #print(curs)
        for idx in self.data_set.index:
            fig,ax=self.show(idx, curs, self._colvs, 'iv')
            ax.legend(frameon=False)
            picname=picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)
    
    def init_mapping_data(self):
        pass

    def init_peak_finder(self):
        pass

    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")