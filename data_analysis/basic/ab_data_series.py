from abc import ABC, abstractmethod
import pandas as pd
import os

from .data_set import DataSet

class AbDataSeries(DataSet, ABC):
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

    def __init__(self, data_set, metadata=None, base='field') -> None:
        DataSet.__init__(self, data_set, metadata)
        self._meta['base'] = base
        self._check_base()
        temppicpath=os.getcwd()
        self._picpath = os.path.join(temppicpath, 'temppics')
        self._base_idx = 0
    
    def _check_base(self):
        if self._meta['base'] not in AbDataSeries._base_map.keys():
            raise KeyError(f"The base can only be one among the {AbDataSeries._base_map.keys()}")

    @classmethod
    def from_inventory(cls, data_inventory: pd.DataFrame, base='field'):
        #print("Ab_from_inventory")
        temp = super().from_inventory(data_inventory)
        return cls(temp.data_set, temp.meta, base)

    @property
    def picpath(self):
        return self._picpath
    
    @picpath.setter
    def picpath(self, newpath):
        """
        Only input the relative folder!
        """
        temppicpath=os.getcwd()
        self._picpath = os.path.join(temppicpath, newpath)

    @property
    def base(self):
        return self._meta['base']

    @base.setter
    def base(self, newbase):
        if newbase not in AbDataSeries._base_map.keys():
            raise KeyError(f"The base can only be one among the {AbDataSeries._base_map.keys()}")
        else:
            self._meta['base'] = newbase

    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx: int):
        if idx not in range(len(self.ds.columns)):
            raise IndexError(f'{idx} is not in the range of the columns numbers!')
        else:
            self._base_idx = idx

    @abstractmethod
    def init_from_inventory(self):
        pass

    @abstractmethod
    def init_data(self):
        pass
    
    @abstractmethod
    def extract_infos(self):
        pass

    @abstractmethod
    def show_guide(self):
        pass
