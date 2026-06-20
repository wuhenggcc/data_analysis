import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from data_analysis.basic import RawData, DataSet
from data_analysis.general import (
    NATURE_LEGEND_SIZE, axes_default, check_iter, linear_fit,
)

class PeakPlotter(DataSet):
    """
    1. set_columns()
    2. extract_infos()
    3. auto_miscs()
    4. plot_all()
    5. plot_individuals()
    """
    _base_map = {
        'current':{
            'other': 'temperature',
            'unit': 'A',
        },
        'temperature':{
            'other': 'field',
            'unit': 'K',
        },
        'field':{
            'other': 'field',
            'unit': 'T',
        }
    }

    def __init__(self, data_set, picpath, base='field') -> None:
        super().__init__(data_set)
        self._picpath = picpath
        self._meta['base'] = base
        self._check_base()
        self._base_idx = 0
    
    def _check_base(self):
        if self._meta['base'] not in PeakPlotter._base_map.keys():
            raise KeyError("SecondHarmonic class currently supports only 'current' and 'temperature' as base")

    @classmethod
    def from_filepath(cls, filepath, picpath, base='field'):
        data_set = {}
        data_set['filename'] = []
        data_set['data'] = []
        for filename in os.listdir(filepath):
            if filename.endswith('.dat'):
                data_set['filename'].append(filename[:-4])
                tempdata = RawData.from_file(filepath, filename)
                data_set['data'].append(tempdata)
        data_set = pd.DataFrame(data_set)
        return cls(data_set, picpath, base)

    def set_columns(self, col_current):
        self._colc = col_current
    
    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx: int):
        if idx not in range(len(self.ds.columns)):
            raise IndexError(f'{idx} is not in the range of the columns numbers!')
        else:
            self._base_idx = idx

    def extract_infos(self, base=True, get_idx=True):
        if base:
            match self._meta['base']:
                case 'temperature': 
                    self.get_info(self._meta['base'],-1,start=1)
                case 'field':
                    self.get_info(self._meta['base'],-1,start=1)
                case 'current':
                    self.get_info(self._meta['base'],-1)
                case 'frequency':
                    self.get_info(self._meta['base'],-1)
        if get_idx:
            self._base_idx = self.ds.columns.get_loc(self._meta['base'])
            self.sort(self.base_idx)
    
    def get_critical_currents(self):
        """This method only works while there're a positive current and
            a negative current in each files.
        """
        self.peaks = {}
        tempbase = self._meta['base']
        tempunit = PeakPlotter._base_map[self._meta['base']]['unit']
        self.peaks[f"{tempbase} ({tempunit})"] = [item.rvalue for item in self.ds.iloc[:,self.base_idx]]
        current_unit = str(self.ds.loc[0,self.data_key].columns.loc[self._colc, 'unit'])
        pyy = []
        nyy = []
        for idx in self.ds.index:
            currents = self.ds.loc[idx,self.data_key].data.iloc[:,self._colc]
            if currents.empty:
                pyy.append(0)
                nyy.append(0)
            elif len(currents.index) == 2:
                if currents[0] > currents[1]:
                    pyy.append(currents[0])
                    nyy.append(currents[1])
                else:
                    pyy.append(currents[1])
                    nyy.append(currents[0])
                """
                for current in currents:
                    if current >0:
                        pyy.append(current)
                    else:
                        nyy.append(current)
                """
            else:
                print(str(idx)+' has unexpected critical points!')
        self.peaks[f'positive_current ({current_unit})'] = pyy
        self.peaks[f'negative_current ({current_unit})'] = nyy
        #print(self.peaks)
        self.peaks = pd.DataFrame.from_dict(self.peaks, orient='index').T
        if self.peaks.isnull().values.any():
            print('Error! Wrong reading data!!')
        self.peaks[f'abs_negative_current ({current_unit})'] = -self.peaks[f'negative_current ({current_unit})']
        ### efficiency means (Ic+ - |Ic-|)/(Ic+ + |Ic-|)
        self.peaks['efficiency (a.u.)'] = (self.peaks.iloc[:,1]-self.peaks.iloc[:,3])/(self.peaks.iloc[:,1]+self.peaks.iloc[:,3])*100   
        self.peaks = RawData(self.peaks)
        self.peaks.auto_scale([0,1,2,3])
        self.peaks.set_label(1,'$I_{c+}$')
        self.peaks.set_label(2,'$I_{c-}$')
        self.peaks.set_label(3,'$|I_{c-}|$')

    def set_ignores(self, base_values):
        xignores = check_iter(base_values)
        self.ignores = []
        for idx in self.peaks.data.index:
            if self.peaks.data.iloc[idx,0] in xignores:
                self.ignores.append(False)
            else:
                self.ignores.append(True)

    def plot_cxy(self, ignore=False):
        if ignore:
            ignore = self.ignores
        else:
            ignore = None
        self.fig,ax=self.peaks.show([0,0],[1,3],ls='',marker='.',colors=['orange','green'],ignore=ignore)
        ax.legend(fontsize=NATURE_LEGEND_SIZE)
        self.peaks.set_axis_labels(ax,0,1, ylabel='I_\mathrm{c}')
        return self.fig, ax

    def plot_eff(self, ignore=False):
        if ignore:
            ignore = self.ignores
        else:
            ignore = None
        self.fig,ax=self.peaks.show(0,4,ls='',marker='.',ignore=ignore)
        self.peaks.set_axis_labels(ax,0,4, ylabel='\mathrm{efficiency}',yunit='\%')
        return self.fig,ax

    def save_fig(self, filename, fig_type=None, **kwargs):
        return super().save_fig(self._picpath, filename, fig_type, **kwargs)
