import pandas as pd
import numpy as np

from data_analysis.general import axes_default, check_iter, make_cmap, make_colors
from data_analysis.basic import RawData, DataSet
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale

class IV4p(DataSet):
    """
    This is a class mainly focusing on plotting and analyzing the 
    4-probe IV measurements.\n
    The source and measure indexes are gotten from the filename, so 
    if there exists inconsistence between the fileanme and the label of 
    the data, please correct them before using this class.\n
    -------------------------------------------------------------
    """

    def __init__(self, data_set, metadata=None):
        DataSet.__init__(self, data_set, metadata)
        self._create_maps()
        self._generate_labels()

    @property
    def maps(self):
        return self._maps

    @classmethod
    def init_from_inventory(cls, inventory):
        pass

    def _create_maps(self):
        indexes = []
        self._maps = {}
        self._maps['source'] = []
        self._maps['measure_1'] = []
        self._maps['measure_2'] = []
        self._maps['measure_3'] = []
        self._maps['idx_src'] = []
        self._maps['idx_msr_1'] = []
        self._maps['idx_msr_2'] = []
        self._maps['idx_msr_3'] = []
        for idx in self.data_set.index:
            indexes.append(idx)
            measure_count = 1
            filename = self.data_set.loc[idx, 'filename']
            fn_infos = filename.split('_')
            for fn_info in fn_infos:
                if len(fn_info) !=3:
                    continue
                if fn_info.startswith('I'):
                    if fn_info.startswith('IV'):
                        continue
                    self._maps['source'].append(fn_info[1:])
                    pos = self._search_column(idx, ['set', 'curr', fn_info[1:]])
                    self._maps[f'idx_src'].append(pos)
                if fn_info.startswith('V'):
                    self._maps[f'measure_{measure_count}'].append(fn_info[1:])
                    pos = self._search_column(idx, ['meas_volt', fn_info[1:]])
                    self._maps[f'idx_msr_{measure_count}'].append(pos)
                    measure_count += 1
            while measure_count!=4:
                self._maps[f'measure_{measure_count}'].append('')
                self._maps[f'idx_msr_{measure_count}'].append('')
                measure_count += 1
        #print(self._maps)
        self._maps = pd.DataFrame(self._maps, index=indexes)
        if not self._check_consistence():
            print("There seems exist inconsistence between label in filenames "+
                  "and labels in the headline in the file(s), as listed above. "+
                  "Please correct it and run the code again!")

    def _search_column(self, idx, labels):
        temp_columns = self.data_set.loc[idx, self.data_key].columns
        result_column = 0
        for index, title in enumerate(temp_columns.loc[:,'short']):
            if all(label in title for label in labels):
                result_column = index
                break
        return result_column

    def _check_consistence(self):
        consist = True
        for idx in self._maps.index:
            for count in range(1,4):
                if (self._maps.loc[idx, f'measure_{count}']!='') and (self._maps.loc[idx, f'idx_msr_{count}'] == ''):
                    print(self.data_set.loc[idx, 'filename'])
                    consist = False
        return consist

    def _get_msr_list(self, idx):
        templist = [self.maps.loc[idx, f'idx_msr_{count}'] for count in range(1,4)]
        msr_list = [x for x in templist if x != '']
        return msr_list
    
    def _generate_labels(self):
        for idx in self.maps.index:
            msr_list = self._get_msr_list(idx)
            self.batch_set(idx, 'gen_label', msr_list, prefix='I'+self.maps.loc[idx,'source']+'_V')
    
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
        
    def plot_source(self, sources, measures=None, **kwargs):
        positions = []
        sources = check_iter(sources)
        #print(sources)
        for source in sources:
            positions.extend(self._search_label(source, self.maps.loc[:,['source','idx_src']]))
        #print(positions)
        if positions is None:
            raise KeyError(f'Unable to find corresponding data with source: {source}. Please check the source label again.')
        else:
            if measures is None:
                key_list = []
                for position in positions:
                    for count in range(1,4):
                        if self.maps.loc[position[0], f'idx_msr_{count}'] == '':
                            continue
                        key_list.append([position[0], 'idx_src', f'idx_msr_{count}', 'source', f'measure_{count}'])
            else:
                msr_labels = []
                if isinstance(measures, str):
                    measures = [measures]
                for measure in measures:
                    msr_labels += self._expand_label(measure)
                rows = [position[0] for position in positions]
                #print(msr_labels)
                filtered_positions = []
                for msr_label in msr_labels:
                    filtered_positions += self._search_label(msr_label, self.maps.loc[rows,:])
                #print(filtered_positions)
                if not len(filtered_positions):
                    raise KeyError(f'Unable to find corresponding data with source: {measures}. Please check the measure label again.')
                key_list = []
                for position in filtered_positions:
                    count = self.maps.columns[position[1]].split('_')[-1]
                    key_list.append([position[0], 'idx_src', f'idx_msr_{count}', 'source', f'measure_{count}'])
            plt_list = pd.DataFrame([[key_list[idx][0]]+self.maps.loc[key_list[idx][0],key_list[idx][1:]].to_list() for idx in range(len(key_list))],
                            columns=['row', 'x', 'y', 'xlabel', 'ylabel'])
            plt_list['row'] = plt_list['row'].astype(int)
            plt_list['x'] = plt_list['x'].astype(int)
            plt_list['y'] = plt_list['y'].astype(int)
            #self._rescale(plt_list, 'x')
            #self._rescale(plt_list, 'y')
            plt_list = plt_list.sort_values('ylabel', ignore_index=True)
            print(plt_list)
            #print(plt_list.dtypes)
            self.aligned_rescale(plt_list.loc[:,'row'], plt_list.loc[:,'x'])
            self.aligned_rescale(plt_list.loc[:,'row'], plt_list.loc[:,'y'])
            colors = kwargs.get('colors')
            if colors is None:
                colors = make_colors('rainbow', len(plt_list.index))
                kwargs['colors'] = colors
            labels = kwargs.get('labels')
            if labels is None:
                labels = [rf"$I_\mathrm{{{plt_list.loc[idx, 'xlabel']}}}-V_\mathrm{{{plt_list.loc[idx, 'ylabel']}}}$" for idx in plt_list.index]
                kwargs['labels'] = labels
            self.fig, ax = self.shows_array(plt_list.loc[:,'row'], plt_list.loc[:,'x'], plt_list.loc[:,'y'], 'iv', **kwargs)
            self.show_legend(ax)
            return self.fig,ax

    def plot_measure(self, measure, **kwargs):
        positions = self._search_label(measure)
        if positions is None:
            raise KeyError(f'Unable to find corresponding data with source: {measure}. Please check the source label again.')
        else:
            key_list = []
            for position in positions:
                count = self.maps.columns[position[1]].split('_')[-1]
                key_list.append([position[0], 'idx_src', f'idx_msr_{count}', 'source', f'measure_{count}'])
                #print(key_list)
            plt_list = pd.DataFrame([[key_list[idx][0]]+self.maps.loc[key_list[idx][0],key_list[idx][1:]].to_list() for idx in range(len(key_list))],
                              columns=['row', 'x', 'y', 'xlabel', 'ylabel'])
            #print(plt_list)
            plt_list['row'] = plt_list['row'].astype(int)
            plt_list['x'] = plt_list['x'].astype(int)
            plt_list['y'] = plt_list['y'].astype(int)
            self._rescale(plt_list, 'x')
            self._rescale(plt_list, 'y')
            plt_list = plt_list.sort_values('xlabel', ignore_index=True)
            colors = kwargs.get('colors')
            if colors is None:
                colors = make_colors('rainbow', len(plt_list.index))
                kwargs['colors'] = colors
            labels = kwargs.get('labels')
            if labels is None:
                labels = [rf"$I_\mathrm{{{plt_list.loc[idx, 'xlabel']}}}-V_\mathrm{{{plt_list.loc[idx, 'ylabel']}}}$" for idx in plt_list.index]
                kwargs['labels'] = labels
            self.fig, ax = self.shows_array(plt_list.loc[:,'row'], plt_list.loc[:,'x'], plt_list.loc[:,'y'], 'iv', **kwargs)
            """colors = make_colors('rainbow', len(plt_list.index))
            self.fig,ax=self.show(plt_list.loc[0,'row'], plt_list.loc[0,'x'], plt_list.loc[0,'y'], 'iv', color=colors[0])
            for idx in range(1, len(plt_list)):
                self.add_show(ax, plt_list.loc[idx,'row'], plt_list.loc[idx,'x'], plt_list.loc[idx,'y'], color=colors[idx])"""
            self.show_legend(ax)
            return self.fig,ax

    def plot_range(self, connections, order=0, **kwargs):
        """
        connections include 4 digits/letters, the first two will be interpreted as the source and the latter two as the measure.
        """
        connections = check_iter(connections)
        key_list = []
        for connection in connections:
            if len(connection)!=4:
                raise ValueError(r"connections must contain 4 digits/letters.")
            else:
                source = connection[:2]
                measure = connection[2:]
                positions = self._search_label(source)
                if positions is None:
                    raise KeyError(f'Unable to find corresponding data with source: {source}. Please check the source label again.')
                else:
                    rows = [position[0] for position in positions]
                    filtered_positions = []
                    filtered_positions += self._search_label(measure, self.maps.loc[rows,:])
                    #print(filtered_positions)
                    if not len(filtered_positions):
                        raise KeyError(f'Unable to find corresponding data with source: {measure}. Please check the measure label again.')
                    else:
                        for position in filtered_positions:
                            count = self.maps.columns[position[1]].split('_')[-1]
                            key_list.append([position[0], 'idx_src', f'idx_msr_{count}', 'source', f'measure_{count}'])
                        print(key_list)
        plt_list = pd.DataFrame([[key_list[idx][0]]+self.maps.loc[key_list[idx][0],key_list[idx][1:]].to_list() for idx in range(len(key_list))],
                        columns=['row', 'x', 'y', 'xlabel', 'ylabel'])
        print(plt_list)
        plt_list['row'] = plt_list['row'].astype(int)
        plt_list['x'] = plt_list['x'].astype(int)
        plt_list['y'] = plt_list['y'].astype(int)
        self._rescale(plt_list, 'x')
        self._rescale(plt_list, 'y')
        plt_list = plt_list.sort_values('ylabel', ignore_index=True)
        if kwargs.get('colors') is None:
            colors = make_colors('rainbow', len(plt_list.index))
            kwargs['colors'] = colors
        if kwargs.get('labels') is None:
            labels = [rf"$I_\mathrm{{{plt_list.loc[idx, 'xlabel']}}}-V_\mathrm{{{plt_list.loc[idx, 'ylabel']}}}$" for idx in plt_list.index]
            kwargs['labels'] = labels
        self.fig, ax = self.shows_array(plt_list.loc[:,'row'], plt_list.loc[:,'x'], plt_list.loc[:,'y'], 'iv', **kwargs)
        """colors = make_colors('rainbow', len(plt_list.index))
        self.fig,ax=self.show(plt_list.loc[0,'row'], plt_list.loc[0,'x'], plt_list.loc[0,'y'], 'iv', color=colors[0])
        for idx in range(1, len(plt_list)):
            self.add_show(ax, plt_list.loc[idx,'row'], plt_list.loc[idx,'x'], plt_list.loc[idx,'y'], color=colors[idx])"""
        self.show_legend(ax)
        return self.fig,ax
    
    def _search_measures(self, measures, df=None):
        if df is None:
            df = self.maps
        exp_measures = []
        if isinstance(measures, str):
            measures = [measures]
        for label in measures:
            exp_measures += self._expand_label(label)
        positions = []
        for exp_label in exp_measures:
            if (df.isin([label])).any().any():
                row_indices, col_indices = np.where(df.isin([label]))
                row_indices = df.index[row_indices]
                positions += list(zip(row_indices, col_indices))
            #positions += self._search_label(exp_label, df)
        if len(positions):
            return positions
        else:
            return None
    
    def _search_sources(self, label, df=None):
        pass
    
    def _search_label(self, label, df=None):
        #print(label)
        if df is None:
            df = self.maps
        if (df.isin([label])).any().any():
            row_indices, col_indices = np.where(df.isin([label]))
            row_indices = df.index[row_indices]
            return list(zip(row_indices, col_indices))
        else:
            return []

    def _expand_label(self, label):
        try:
            ref_strings = '123456789abcdefghijklmnopqrstuvwxyz'
            start_idx = ref_strings.index(label[0])
            end_idx = ref_strings.index(label[1])
        except ValueError:
            ref_strings = '123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            start_idx = ref_strings.index(label[0])
            end_idx = ref_strings.index(label[1])
        labels = []
        for idx in range(start_idx, end_idx):
            labels.append(ref_strings[idx:idx+2])
        return labels
    
    def _expand_labels(self, labels):
        exp_labels = []
        if isinstance(labels, str):
            labels = [labels]
        for label in labels:
            exp_labels += self._expand_label(label)
        return exp_labels