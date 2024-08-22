import pandas as pd
import numpy as np
from scipy.optimize import curve_fit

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

    def __init__(self, data_set, metadata=None):
        DataSet.__init__(self, data_set, metadata)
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
                    self._maps[f'measure'].append(fn_info[1:])
                    pos = self._search_column(idx, ['meas_volt', fn_info[1:]])
                    self._maps[f'idx_msr'].append(pos)
        self._maps = pd.DataFrame(self._maps, index=indexes)
        #self._maps['idx_src'] = self._maps['idx_src'].astype(int)
        #self._maps['idx_msr'] = self._maps['idx_msr'].astype(int)
        if not self._check_consistence():
            print("There seems exist inconsistence between label in filenames "+
                  "and labels in the headline in the file(s), as listed above. "+
                  "Please correct it and run the code again!")
    
    @property
    def maps(self):
        return self._maps

    def _search_column(self, idx, labels):
        temp_columns = self.data_set.loc[idx, self.data_key].columns
        for index, title in enumerate(temp_columns.loc[:,'short']):
            if all(label in title for label in labels):
                return index

    def _check_consistence(self):
        consist = True
        for idx in self._maps.index:
            if (self._maps.loc[idx, f'measure']!='') and np.isnan(self._maps.loc[idx, f'idx_msr']):
                print(self.data_set.loc[idx, 'filename'])
                consist = False
        return consist
    
    def _generate_labels(self):
        for idx in self.maps.index:
            self.batch_set(idx, 'gen_label', self.maps.loc[idx, 'idx_msr'].astype(int), prefix='I'+self.maps.loc[idx,'source']+'_V')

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
    
    def plot_range(self, sources, **kwargs):
        """
        if the sources parameter has the form of '491' then it will be
        interpreted as a single curve of '49'. If the sources parameter
        has the form '49', then it will be interpreted as a collection of
        '45', '56', '67', '78', and '89'.
        """
        sources = check_iter(sources)
        keys = []
        for source in sources:
            if len(source) == 3:
                if source.endswith('1'):
                    keys.append(source[:2])
                else:
                    raise KeyError(f"Can't intepret the source patameter {source}, it has to end with '1'.")
            elif len(source)==2:
                keys += self._expand_label(source)
        positions = []
        #print(keys)
        for key in keys:
            is_string_present = self.maps.isin([key]).any().any()
            if is_string_present:
                # Get the position (index) of the row where the string is found
                positions += self.maps.index[self.maps.isin([key]).any(axis=1)].tolist()
        if len(positions)==0:
            raise KeyError(f'Unable to find corresponding data with source: {sources}. Please check the source label again.')
        else:
            key_list = []
            for position in positions:
                key_list.append([position, 'idx_src', f'idx_msr', 'source', f'measure'])
            plt_list = pd.DataFrame([[key_list[idx][0]]+self.maps.loc[key_list[idx][0],key_list[idx][1:]].to_list() \
                                    for idx in range(len(key_list))],
                              columns=['row', 'x', 'y', 'xlabel', 'ylabel'])
            #print(plt_list)
            plt_list['row'] = plt_list['row'].astype(int)
            plt_list['x'] = plt_list['x'].astype(int)
            plt_list['y'] = plt_list['y'].astype(int)

            self._rescale(plt_list, 'x')
            self._rescale(plt_list, 'y')
            plt_list = plt_list.sort_values('xlabel', ignore_index=True)
            self._check_colors_labels(plt_list, **kwargs)
            #print(plt_list.loc[:,'colors'])
            labels = kwargs.get('labels')
            if labels is None:
                kwargs['labels'] = plt_list.loc[:,'labels']
            colors = kwargs.get('colors')
            if colors is None:
                kwargs['colors'] = plt_list.loc[:,'colors']
            self.fig,ax=self.shows_array(plt_list.loc[:,'row'], plt_list.loc[:,'x'],\
                                        plt_list.loc[:,'y'], 'iv', **kwargs)
            self.show_legend(ax)
            return self.fig, ax

    def _check_colors_labels(self, plt_list, **kwargs):
        colors = kwargs.get('colors')
        labels = kwargs.get('labels')
        if colors is not None:
            plt_list['colors'] = colors
            kwargs.pop('colors')
        else:
            plt_list['colors'] = make_colors('rainbow', len(plt_list.index))
        if labels is not None:
            plt_list['labels'] = labels
            kwargs.pop('labels')
        else:
            plt_list['labels'] = '$I_\mathrm{'+plt_list['xlabel']+'}-V_\mathrm{'+plt_list['ylabel']+'}$'
        return kwargs

    def _search_label(self, label, df=None):
        if df is None:
            df = self.maps
        if (df.isin([label])).any().any():
            row_indices, col_indices = np.where(df.isin([label]))
            row_indices = df.index[row_indices]
            return list(zip(row_indices, col_indices))
        else:
            return None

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
    
    def debg(self, rows, xcol, ycols, range, func=None, examine=True, savefig=True, replace=True, suffix=None):
        rows = check_iter(rows)
        ycols = check_iter(ycols)
        if (func == 'linear') or (func is None):
            fit_func = IV2p._linear
        else:
            raise ValueError(r"Only support linear background in current version.")
        if suffix is None:
            suffix = ''
        else:
            suffix = '_'+str(suffix)
        for row in rows:
            temp = self.ds.loc[row, self.data_key]
            for ycol in ycols:
                duped_col = temp.dup_column(ycol)
                popt, pcov = curve_fit(fit_func, temp.data.iloc[range, xcol], temp.data.iloc[range, ycol])
                suby = temp.data.iloc[:,xcol]*popt[0]+popt[1]
                temp.data.iloc[:,duped_col]-=suby
                if examine:
                    fig,ax = self.show(row, xcol, ycol,'iv',labels=['original'])
                    ax.plot(temp.data.iloc[:,xcol], suby, ls=(0,(3,5)), label='background')
                    self.add_show(ax,row,xcol,duped_col,label='after')
                    self.show_legend(ax)
                    if savefig:
                        self.save_fig(f'IV2p_debg_process{suffix}', f'IV2p_debg_IV{self.maps.loc[row,"source"]}{suffix}')
                if replace:
                    self.maps.loc[row,'idx_msr']=duped_col

    def _linear(x, a, b):
        return a*x+b
