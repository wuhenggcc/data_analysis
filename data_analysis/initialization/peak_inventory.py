import pandas as pd
import os
import json

from data_analysis.basic import RawData
from data_analysis.quantity import PhysNum
from data_analysis.general import check_iter

class PeakInventory():

    def __init__(self, inventory: pd.DataFrame, type) -> None:
        self.inventory = inventory
        self.type = type
    
    def _init_empty_inventory(length):
        inventory = {}
        inventory['filedir'] = ['' for idx in range(length)]
        inventory['filename'] = ['' for idx in range(length)]
        inventory['type'] = ['' for idx in range(length)]
        inventory['subtype'] = ['' for idx in range(length)]
        inventory['temperature'] = ['' for idx in range(length)]
        inventory['current'] = ['' for idx in range(length)]
        inventory['field'] = ['' for idx in range(length)]
        inventory['source'] = ['' for idx in range(length)]
        inventory['measure'] = ['' for idx in range(length)]
        inventory = pd.DataFrame(inventory)
        return inventory

    @classmethod
    def init_from_filedir(cls, type, filedir=None):
        """
        type: 'Hc' or 'Ic'
        base: 'temperature' or 'field'
        """
        if filedir is None:
            temppath = os.getcwd()
            if type == 'Hc':
                subdir = 'extracted_Hc'
            elif type == 'Ic':
                subdir = 'extracted_peaks'
            filedir = os.path.join(temppath, subdir)
        inventory = PeakInventory._init_empty_inventory(len(os.listdir(filedir)))
        #return inventory
        for idx, subdir in enumerate(os.listdir(filedir)):
            inventory.loc[idx, 'filedir'] = os.path.relpath(os.path.join(filedir, subdir))
            inventory.loc[idx, 'filename'] = os.path.relpath(subdir)
            inventory.loc[idx, 'type'] = subdir.split('_')[0]
            if 'IVT' in subdir:
                inventory.loc[idx, 'subtype']='IVT'
                inventory.loc[idx, 'field']=0
            elif 'IVH' in subdir:
                inventory.loc[idx, 'subtype']='IVH'
            elif 'RHT' in subdir:
                inventory.loc[idx, 'subtype']='RHT'
                inventory.loc[idx, 'field']=0
            elif 'RHI' in subdir:
                inventory.loc[idx, 'subtype'] = 'RHI'
                inventory.loc[idx, 'field']=0
            else:
                inventory.loc[idx, 'subtype']='IVH'
        return cls(inventory, type)
    
    @classmethod
    def from_json(cls, type, filepath=None):
        if filepath is None:
            temppath = os.getcwd()
            filename = PeakInventory.gen_filename(type)
            filepath = os.path.join(temppath, 'data_inventory')
            filepath = os.path.join(filepath, filename)
        tempdf = pd.read_json(filepath, orient='records', lines=True)
        return cls(tempdf, type)

    def analyze_filename(self):
        for idx in self.inventory.index:
            infos = self.inventory.loc[idx, 'filedir'].split('_')
            self._read_source_measure(idx, infos)
            self._get_temperature(idx, infos)
            self._get_field(idx, infos)
            self._get_current(idx, infos)


    def _read_source_measure(self, idx, infos):
        for fn_info in infos:
            if len(fn_info) !=3:
                continue
            if fn_info.startswith('I'):
                self.inventory.loc[idx, 'source'] = fn_info[1:]
            if fn_info.startswith('V'):
                self.inventory.loc[idx, f'measure'] = fn_info[1:]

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
    
    def set_field(self, rows, field_value: int|float|str):
        """
        set the field value of multiple rows to a same value.
        """
        self.set_value('field', rows, field_value)

    def set_temperature(self, rows, temperature_value: int|float|str):
        """
        set the temperature value of multiple rows to a same value.
        """
        self.set_value('temperature', rows, temperature_value)

    def set_current(self, rows, current_value: int|float|str):
        """
        set the current value of multiple rows to a same value.
        """
        self.set_value('current', rows, current_value)
    
    def set_value(self, key, rows, value):
        if isinstance(value, int|float):
            value = str(value)
        rows = check_iter(rows)
        for row in rows:
            try:
                self.inventory.loc[row, key] = PhysNum.from_str(value)
            except ValueError:
                print(f"Can't convert {value} into a valid number.")
    
    def save_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                os.makedirs(filedir)
        filename = PeakInventory.gen_filename(self.type)
        filepath = os.path.join(filedir,filename)
        if os.path.exists(filepath):
            raise FileExistsError("Data inventory file already exists, can't override it.")
        self.inventory.astype(str)
        self.inventory.astype(str).to_json(filepath, orient='records',lines=True)
    
    def gen_filename(type):
        if type == 'Ic':
            filename = 'Ic_inventory.json'
        elif type == 'Hc':
            filename = 'Hc_inventory.json'
        return filename

    def get(self, **kwargs):
        tempinventory = self.inventory
        for key, value in kwargs.items():
            if key in self.inventory.columns:
                tempinventory = tempinventory.loc[tempinventory[key]==value]
        return PeakInventory(tempinventory, self.type)
    
    def drop(self, rows):
        rows = check_iter(rows)
        return PeakInventory(self.inventory.drop(rows), self.type)
    
    def select(self, rows):
        rows = check_iter(rows)
        return PeakInventory(self.inventory.loc[rows,:], self.type)
    
    def __repr__(self) -> str:
        return "PeakInventory Instance"

    def __add__(self, other):
        if not isinstance(other, PeakInventory):
            raise TypeError(f"{other} is not PeakInventory type!")
        else:
            new_data_set = pd.concat([self.inventory, other.inventory], ignore_index=True)
            return PeakInventory(new_data_set, self.type)