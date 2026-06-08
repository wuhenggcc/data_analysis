import pandas as pd
import os
import json

from data_analysis.basic import RawData
from data_analysis.quantity import PhysNum
from data_analysis.general import check_iter

def init_empty_inventory():
    inventory = {}
    inventory['filedir'] = []
    inventory['filename'] = []
    inventory['order'] = []
    inventory['type'] = []
    inventory['subtype'] = []
    inventory['tag'] = []
    inventory['temperature'] = []
    inventory['current'] = []
    inventory['field'] = []
    inventory['source'] = []
    inventory['measure_1'] = []
    inventory['measure_2'] = []
    inventory['measure_3'] = []
    inventory['idx_temperature'] = []
    inventory['idx_field'] = []
    inventory['idx_source'] = []
    inventory['idx_measure_1'] = []
    inventory['idx_measure_2'] = []
    inventory['idx_measure_3'] = []
    inventory['idx_time'] = []
    return inventory

class DataInventory():
    _dtype = {
        'filedir': str,
        'filename': str,
        'order': str,
        'type': str,
        'subtype': str,
        'tag': str,
        'temperature': str,
        'current': str,
        'field': str,
        'source': str,
        'measure_1': str,
        'measure_2': str,
        'measure_3': str,
        'idx_temperature': str,
        'idx_field': str,
        'idx_source': str,
        'idx_measure_1': str,
        'idx_measure_2': str,
        'idx_measure_3': str,
        'idx_time': str,
    }


    def __init__(self, inventory: pd.DataFrame) -> None:
        self.inventory = inventory
    

    @classmethod
    def init_from_filedir(cls, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'raw_data')
        inventory = init_empty_inventory()
        for root, dirs, files in os.walk(filedir):
            for file in files:
                if file.endswith('.dat'):
                    for key in inventory.keys():
                        if key == 'filedir':
                            inventory[key].append(os.path.relpath(root))
                        elif key == 'filename':
                            inventory[key].append(file[:-4])
                        else:
                            inventory[key].append('')
        inventory = pd.DataFrame(inventory)
        return cls(inventory)
    
    @classmethod
    def from_json(cls, filepath=None):
        if filepath is None:
            temppath = os.getcwd()
            filepath = os.path.join(temppath, 'data_inventory')
            filepath = os.path.join(filepath, 'data_inventory.json')
        tempdf = pd.read_json(filepath, orient='records', lines=True, dtype=DataInventory._dtype)
        return cls(tempdf)
    
    def analyze_filename(self):
        for idx in self.inventory.index:
            infos = self.inventory.loc[idx, 'filename'].split('_')
            if 'IV' in infos[2]:
                self.inventory.loc[idx, 'type'] = 'IV'
            elif 'RH' in infos[2]:
                self.inventory.loc[idx, 'type'] = 'RH'
            elif 'RT' in infos[2]:
                self.inventory.loc[idx, 'type'] = 'RT'
            elif 'VI' in infos[2]:
                self.inventory.loc[idx, 'type'] = 'VI'
            else:
                print(f"{idx}: Can't read curve type from its filename "+
                      "{self.inventory.loc[idx, 'filename']}. Plase enter it manually.")
            self.inventory.loc[idx, 'order'] = infos[1]
            self.inventory.loc[idx, 'subtype'] = infos[2]
            self._read_source_measure(idx)
            self._get_temperature(idx, infos)
            self._get_field(idx, infos)
            self._get_current(idx, infos)

    def _read_source_measure(self, idx):
        fn_infos = self.inventory.loc[idx, 'filename'].split('_')[3:]
        title_infos = self._read_title(idx)
        measure_count = 1
        for fn_info in fn_infos:
            if len(fn_info) !=3:
                continue
            if fn_info.startswith('I'):
                if self.inventory.loc[idx, 'type'] == 'IV':
                    self.inventory.loc[idx, 'source'] = fn_info[1:]
                    self.inventory.loc[idx, 'idx_source'] = self._get_column_index(title_infos, ['set_', 'curr', fn_info[1:]])
                elif self.inventory.loc[idx, 'type'] == 'VI':
                    self.inventory.loc[idx, 'source'] = fn_info[1:]
                    self.inventory.loc[idx, f'idx_source'] = self._get_column_index(title_infos, ['set_', 'volt', fn_info[1:]])
            if fn_info.startswith('V'):
                self.inventory.loc[idx, f'measure_{measure_count}'] = fn_info[1:]
                if self.inventory.loc[idx, 'type'] == 'IV':
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_column_index(title_infos, f'meas_volt_{fn_info[1:]}')
                elif self.inventory.loc[idx, 'type'] == 'VI':
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_column_index(title_infos, f'meas_volt_{fn_info[1:]}')
                else:
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_column_index(title_infos, f'meas_volt_X_{fn_info[1:]}')
                measure_count += 1
        self.inventory.loc[idx, f'idx_temperature'] = self._get_column_index(title_infos, 'temperature')
        self.inventory.loc[idx, f'idx_field'] = self._get_column_index(title_infos, 'field')
        self.inventory.loc[idx, f'idx_time'] = self._get_column_index(title_infos, 'elapsed_time')

    def _read_title(self, idx):
        with open(os.path.join(self.inventory.loc[idx,'filedir'], self.inventory.loc[idx,'filename']+'.dat')) as rf:
            title  = rf.readline()
            title_infos = title.split('\t')
        return title_infos

    def _get_column_index(self, title_infos, tags):
        tags = check_iter(tags)
        for idx, title_info in enumerate(title_infos):
            if all(tag in title_info for tag in tags):
                return idx

    def _get_temperature(self, idx, infos):
        for info in infos:
            if info.startswith('t'):
                try:
                    temperature = PhysNum.from_str(info[1:])
                    self.inventory.loc[idx,'temperature'] = temperature
                except ValueError:
                    continue
            elif info.endswith('K'):
                try:
                    temperature = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'temperature'] = temperature
                except ValueError:
                    continue

    def _get_field(self, idx, infos):
        for info in infos:
            if info.startswith('f'):
                try:
                    field = PhysNum.from_str(info[1:])
                    self.inventory.loc[idx,'field'] = field
                except ValueError:
                    continue
            elif info.endswith('T'):
                try:
                    field = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'field'] = field
                except ValueError:
                    continue
    
    def _get_current(self, idx, infos):
        for info in infos:
            if info.startswith('ac') or info.startswith('dc'):
                try:
                    current = PhysNum.from_str(info[2:-1])
                    self.inventory.loc[idx,'current'] = current
                except ValueError:
                    continue
            elif info.endswith('A'):
                try:
                    current = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'current'] = current
                except ValueError:
                    continue
    
    def get_blank_lines(self, type):
        if type == 'IV':
            temp = self.inventory.loc[(self.inventory['type']=='IV') & ((self.inventory['temperature']=='') | (self.inventory['field']==''))]
        elif type == 'VI':
            temp = self.inventory.loc[(self.inventory['type']=='VI') & ((self.inventory['temperature']=='') | (self.inventory['field']==''))]
        elif type == 'RH':
            temp = self.inventory.loc[(self.inventory['type']=='RH') & ((self.inventory['temperature']=='') | (self.inventory['current']==''))]
        elif type == 'RT':
            temp = self.inventory.loc[(self.inventory['type']=='RT') & ((self.inventory['current']=='') | (self.inventory['field']==''))]
        else:
            raise KeyError(f"Unsupported type keyword {type}.")
        return temp

    def set_field(self, rows, field_value: int|float|str):
        """
        set the field value of multiple rows to a same value.
        """
        self.set_value(rows, 'field', field_value)

    def set_temperature(self, rows, temperature_value: int|float|str):
        """
        set the temperature value of multiple rows to a same value.
        """
        self.set_value(rows, 'temperature', temperature_value)

    def set_current(self, rows, current_value: int|float|str):
        """
        set the current value of multiple rows to a same value.
        """
        self.set_value(rows, 'current', current_value)
    
    def set_value(self, rows, key, value, string=False):
        if isinstance(value, int|float):
            value = str(value)
        rows = check_iter(rows)
        for row in rows:
            if string:
                self.inventory.loc[row, key] = value
            else:
                try:
                    self.inventory.loc[row, key] = PhysNum.from_str(value)
                except ValueError:
                    print(f"Can't convert {value} into a valid number.")

    def get_value(self, key, rows, col, start=0, end=None):
        for row in rows:
            info = self.inventory.loc[row, 'filename'].split('_')[col]
            if end is None:
                new_element = info[start:]
            else:
                new_element = info[start:end]
            try:
                self.inventory.loc[row, key] = PhysNum.from_str(new_element)
            except ValueError:
                print(f"{row}: Can't convert {info} into a valid number.")

    def save_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                os.makedirs(filedir)
        filepath = os.path.join(filedir, 'data_inventory.json')
        """if os.path.exists(filepath):
            raise FileExistsError("Data inventory file already exists, can't override it.")"""
        self.inventory.astype(str)
        self.inventory.astype(str).to_json(filepath, orient='records',lines=True)
    
    def add_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                raise FileNotFoundError(f"There's no data_inventory.json file in the folder,"+
                                        "Please use save_inventory() instead if you are trying to save a brand new data inventory.")
        filepath = os.path.join(filedir, 'data_inventory.json')
        try:
            self.inventory.astype(str)
            with open(filepath, mode="a") as wf:
                self.inventory.astype(str)
                #for idx in self.inventory.index:
                tempjson = self.inventory.to_json(orient="records", lines=True)
                wf.write(tempjson)
                    #wf.write('\n')
        except FileNotFoundError:
            print(f"There's no data_inventory.json file in the folder,"+
                "Please use save_inventory() instead if you are trying to save a brand new data inventory.")
        wf.close()
    
    def __add__(self, other):
        if not isinstance(other, DataInventory):
            raise TypeError(f"{other} is not DataInventory type!")
        else:
            new_data_set = pd.concat([self.inventory, other.inventory], ignore_index=True)
            return DataInventory(new_data_set)
    
    def get_lastest_folder(self):
        return self.inventory['filedir'].iloc[-1]
    
    def set_tag(self, rows, tags):
        rows = check_iter(rows)
        tags = check_iter(tags)
        for row, tag in zip(rows, tags):
            self.inventory.loc[row, 'tag'] = tag
    
    def get(self, **kwargs):
        tempinventory = self.inventory
        for key, value in kwargs.items():
            if key in self.inventory.columns:
                tempinventory = tempinventory.loc[tempinventory[key]==value]
            if key == 'has':
                tempinventory = tempinventory.loc[tempinventory['filename'].str.contains(value)]
        return DataInventory(tempinventory)

    def drop(self, rows):
        rows = check_iter(rows)
        self.inventory.drop(rows, inplace=True)
        return self
        # return DataInventory(self.inventory.drop(rows))
    
    def select(self, rows):
        rows = check_iter(rows)
        return DataInventory(self.inventory.loc[rows,:])
    
    def __repr__(self) -> str:
        return "DataInventory Instance"