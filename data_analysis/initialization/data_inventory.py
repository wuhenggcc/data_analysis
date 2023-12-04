import pandas as pd
import os
import json

from data_analysis.basic import RawData
from data_analysis.quantity import PhysNum

class DataInventory():
    def __init__(self, inventory: pd.DataFrame) -> None:
        self.inventory = inventory
    
    @classmethod
    def init_from_filedir(cls, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'raw_data')
        inventory = {}
        inventory['filedir'] = []
        inventory['filename'] = []
        inventory['temperature'] = []
        inventory['current'] = []
        inventory['field'] = []
        inventory['source'] = []
        inventory['measure_1'] = []
        inventory['measure_2'] = []
        inventory['idx_src'] = []
        inventory['idx_msr_x_1'] = []
        inventory['idx_msr_y_1'] = []
        inventory['idx_msr_shx_1'] = []
        inventory['idx_msr_shy_1'] = []
        inventory['idx_msr_x_2'] = []
        inventory['idx_msr_y_2'] = []
        inventory['idx_msr_shx_2'] = []
        inventory['idx_msr_shy_2'] = []
        inventory['label'] = []
        inventory['remark'] = []
        for root, dirs, files in os.walk(filedir):
            for file in files:
                if file.endswith('.dat'):
                    for key in inventory.keys():
                        if key == 'filedir':
                            inventory[key].append(root)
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
        pd.read_json(filepath, orient='records')
    
    def renew_inventory(self, filepath=None):
        pass
    
    def save_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                os.makedirs(filedir)
        filepath = os.path.join(filedir, 'data_inventory.json')
        self.inventory.to_json(filepath, orient='records')