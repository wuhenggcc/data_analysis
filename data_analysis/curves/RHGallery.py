import os
import pandas as pd

from data_analysis.basic import DataSet, RawData
from data_analysis.quantity import PhysNum


class RHGallery():
    """
    1. extract_infos()
    2. set_res_columns()
    3. cal_fhsh()
    4. plot curves.
    """
    _base_map = {
        'current':{
            'other': 'temperature',
            'unit': 'A',
        },
        'temperature':{
            'other': 'field',
            'unit': 'K',
        }
    }

    def __init__(self, filepath) -> None:
        self._filepath = filepath
        self._find_all_RH()

    def _find_all_RH(self):
        data_set = {}
        data_set['filepath'] = []
        data_set['filename'] = []
        data_set['data'] = []
        for root, dirs, files in os.walk(self._filepath):
            for file in files:
                if file.endswith('.dat') and 'RH' in file:
                    rawidx = root.split(os.sep).index('raw_data')
                    data_set['filepath'].append(os.sep.join(root.split(os.sep)[rawidx+1:]))
                    data_set['filename'].append(file[:-4])
                    tempdata = RawData.from_file(root, file)
                    data_set['data'].append(tempdata)
        data_set = pd.DataFrame(data_set)
        self.data_gallery = DataSet(data_set)
        self._create_maps()
        #self._analyse_RH_file(root, file)
    
    @property
    def dg(self):
        return self.data_gallery

    @property
    def ds(self):
        return self.data_gallery.data_set

    @property
    def maps(self):
        return self._maps

    def _create_maps(self):
        indexes = []
        maps = {}
        maps['filename'] = []
        maps['temperature'] = []
        maps['current'] = []
        maps['field'] = []
        maps['fdir'] = []
        maps['source'] = []
        maps['measure_1'] = []
        maps['measure_2'] = []
        maps['idx_src'] = []
        maps['idx_msr_x_1'] = []
        maps['idx_msr_y_1'] = []
        maps['idx_msr_shx_1'] = []
        maps['idx_msr_shy_1'] = []
        maps['idx_msr_x_2'] = []
        maps['idx_msr_y_2'] = []
        maps['idx_msr_shx_2'] = []
        maps['idx_msr_shy_2'] = []
        for idx in self.data_gallery.ds.index:
            indexes.append(idx)
            for key in maps.keys():
                if key == 'filename':
                    maps[key].append(self.data_gallery.ds.loc[idx, 'filename'])
                else:
                    maps[key].append('')
        self._maps = pd.DataFrame(maps, index=indexes)

    def _analyse_RH_file(self):
        for idx in self.data_gallery.ds.index:
            fn_infos = self.ds.loc[idx, 'filename'].split('_')
            msr_count=1
            for fn_info in fn_infos[3:]:
                if fn_info.startswith('I'):
                    self._maps.loc[idx, 'source'] = fn_info[1:]
                    pos = self._search_column(idx, ['set', 'curr', fn_info[1:]])
                    self._maps.loc[idx, 'idx_src'] = pos
                elif fn_info.startswith('V'):
                    self._maps.loc[idx, f'measure_{msr_count}'] = fn_info[1:]
                    msr_count += 1
                elif fn_info.startswith('t'):
                    self._maps.loc[idx, 'temperature'] = PhysNum.from_str(fn_info[1:])
                elif fn_info.startswith('f'):
                    self._maps.loc[idx, 'field'] = PhysNum.from_str(fn_info[1:])
                elif fn_info.endswith('K'):
                    self._maps.loc[idx, 'temperature'] = PhysNum.from_str(fn_info[:-1])
                elif fn_info.startswith('ac'):
                    self._maps.loc[idx, 'current'] = PhysNum.from_str(fn_info[2:-1])
                else:
                    continue

    def _search_column(self, idx, labels):
        temp_columns = self.data_gallery.data_set.loc[idx, self.data_gallery.data_key].columns
        for index, title in enumerate(temp_columns.loc[:,'short']):
            if all(label in title for label in labels):
                return index

    def _check_consistence(self):
        consist = True
        for idx in self._maps.index:
            for count in range(1,4):
                if (self._maps.loc[idx, f'measure_{count}']!='') and (self._maps.loc[idx, f'idx_msr_{count}'] == ''):
                    print(self.data_set.loc[idx, 'filename'])
                    consist = False
        return consist