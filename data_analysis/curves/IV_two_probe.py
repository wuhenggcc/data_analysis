import pandas as pd
import numpy as np

from data_analysis.general import axes_default, check_iter, make_cmap, make_colors
from data_analysis.basic import RawData, DataSet
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale

class IV2p(DataSet):
    """
    This is a class mainly focusing on plotting and analyzing the 
    4-probe IV measurements.\n
    The source and measure indexes are gotten from the filename, so 
    if there exists inconsistence between the fileanme and the label of 
    the data, please correct them before using this class.\n
    -------------------------------------------------------------
    """

    def __init__(self, data_set, picpath):
        super().__init__(data_set)
        self._picpath = picpath
        self._create_maps()
        self._generate_labels()
    
    def _create_maps(self):
        indexes = []
        self._maps = {}
        self._maps['source'] = []
        self._maps['measure'] = []
        self._maps['idx_src'] = []
        self._maps['idx_msr'] = []
        for idx in self.data_set.index:
            indexes.append(idx)
            measure_count = 1
            filename = self.data_set.loc[idx, 'filename']
            fn_infos = filename.split('_')
            for fn_info in fn_infos:
                if len(fn_info) !=3:
                    continue
                if 'I' in fn_info:
                    self._maps['source'].append(fn_info[1:])
                    pos = self._search_column(idx, ['current', fn_info[1:]])
                    self._maps[f'idx_src'].append(pos)
                if 'V' in fn_info:
                    self._maps[f'measure_{measure_count}'].append(fn_info[1:])
                    pos = self._search_column(idx, ['meas_volt', fn_info[1:]])
                    self._maps[f'idx_msr_{measure_count}'].append(pos)
                    measure_count += 1
            while measure_count!=4:
                self._maps[f'measure_{measure_count}'].append('')
                self._maps[f'idx_msr_{measure_count}'].append('')
                measure_count += 1
        self._maps = pd.DataFrame(self._maps, index=indexes)
        if not self._check_consistence():
            print("There seems exist inconsistence between label in filenames "+
                  "and labels in the headline in the file(s), as listed above. "+
                  "Please correct it and run the code again!")

    def _rescale(self, plt_list: pd.DataFrame, col):
        tempmax = []
        for idx in plt_list.index:
            tempvalue = self.ds.loc[plt_list.loc[idx, 'row'], self.data_key].data.iloc[:,plt_list.loc[idx, col]].abs().max()
            tempunit = self.ds.loc[plt_list.loc[idx, 'row'], self.data_key].columns.loc[plt_list.loc[idx, col],'unit']
            tempmax.append(PhysNum(tempvalue, tempunit.scale))
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        for idx in plt_list.index:
            self.batch_set(plt_list.loc[idx, 'row'],'rescale',plt_list.loc[idx, col], new_scale)
    
    def plot_source(self, sources):
        pass