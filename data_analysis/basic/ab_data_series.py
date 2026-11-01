from abc import ABC
import os

from .data_set import DataSet
from data_analysis.general import check_iter

class AbDataSeries(ABC):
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

    def __init__(self, data_set, base, metadata=None) -> None:
        if isinstance(data_set, DataSet):
            self.dataset = data_set
        else:
            self.dataset = DataSet(data_set, metadata)
        self._meta = self.dataset.meta
        self._meta['base'] = base
        self._check_base()
        temppicpath=os.getcwd()
        self._picpath = os.path.join(temppicpath, 'temppics')
    
    def _check_base(self):
        if self._meta['base'] not in AbDataSeries._base_map.keys():
            raise KeyError(f"The base can only be one among the {AbDataSeries._base_map.keys()}")

    @classmethod
    def from_inventory(cls, data_inventory, base):
        #print("Ab_from_inventory")
        temp = DataSet.from_inventory(data_inventory)
        return cls(temp, base)

    @classmethod
    def from_dataset(cls, data_set, base):
        return cls(data_set, base)

    @property
    def data_set(self):
        return self.dataset.data_set

    @data_set.setter
    def data_set(self, value):
        self.dataset.data_set = value

    @property
    def ds(self):
        return self.dataset.ds

    @property
    def meta(self):
        return self.dataset.meta

    @property
    def data_key(self):
        return self.dataset.data_key

    @data_key.setter
    def data_key(self, newkey):
        self.dataset.data_key = newkey

    @property
    def columns(self):
        return self.dataset.columns

    @property
    def info_columns(self):
        return self.dataset.info_columns

    @property
    def fig(self):
        return getattr(self.dataset, 'fig', None)

    @fig.setter
    def fig(self, value):
        self.dataset.fig = value

    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx):
        self._base_idx = idx

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def set_condition(self, file_ids, key, value, unit='', *, inventory=None,
                      source='manual', reason='', save=False):
        """Correct a scalar condition in the underlying dataset and inventory."""
        self.dataset.set_condition(
            file_ids, key, value, unit=unit, inventory=inventory,
            source=source, reason=reason, save=save,
        )
        return self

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
    def subtype(self):
        return self._subtype
    
    @subtype.setter
    def subtype(self, new_subtype):
        self._subtype = new_subtype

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
    def measure(self):
        return self._measure
    
    @measure.setter
    def measure(self, new_measure: str):
        self._measure = new_measure
    
    @property
    def source(self):
        return self._source

    @source.setter
    def source(self, new_source: str):
        self._source = new_source

    def _check_idx(self, key):
         ### check idx source:
        a = self.data_set.loc[:, key].to_numpy() # s.values (pandas<0.24)
        if (a[0] == a).all():
            self._colx = int(a[0])
        else:
            print("Can't get source index from the inventory, seems the data set has different current column index!")

    def _show_sources_measures(self):
        self.measures = []
        self.sources = self.ds.loc[:,'source'].unique()
        for count in range(1,4):
            self.measures += self.ds.loc[:,f'measure_{count}'].unique().tolist()
        while '' in self.measures:
            self.measures.remove('')
        print("The following sources and measures can be used to plot:\n"+
              f"sources: {self.sources}\n"+
              f"measures: {self.measures}")
        self.source = self.sources[0]
        self.measure=self.measures[0]

    def _check_idx_voltages(self):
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

    def _check_unique(self, key):
        a = self.data_set.loc[:,key].to_numpy()
        if (a[0] == a).all():
            return a[0]
        else:
            return None

    def init_data(self):
        return None

    def run_plot_recipe(self, recipe):
        return recipe.run(self)

    def run_plot_recipes(self, recipes):
        return [self.run_plot_recipe(recipe) for recipe in recipes]

    def run_auto_plot_strategy(self, **kwargs):
        from data_analysis.curves.registry import auto_plot_strategy

        strategy = auto_plot_strategy(getattr(self, '_series_kind', self.__class__.__name__))
        return strategy(self, **kwargs)

    def init_from_inventory(self):
        return None

    def extract_infos(self):
        return None

    def show_guide(self):
        print("*override auto_plot() or register an auto_plot strategy.")

