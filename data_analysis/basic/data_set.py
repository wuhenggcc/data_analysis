import pandas as pd
import numpy as np
import os
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from .raw_data import RawData
from data_analysis.general import (axes_default, check_iter,
                                make_colors, check_fig_ax,
                                check_colors_labels)
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale
from data_analysis.initialization import DataInventory

class DataSet():
    def __init__(self, data_set, metadata=None) -> None:
        #print('init ds')
        self.data_set = data_set
        self._init_columns()
        """if 'default_color' not in self.data_set.columns:
            self.data_set.insert(len(self.data_set.columns), 'default_color', self.colors)"""
        if metadata is None:
            self._meta = self._init_meta()
        else:
            self._meta = metadata
        self._info_columns = ['filename', 'tag', 'subtype', 'temperature', 'current',
                            'field', 'source', 'measure_1','measure_2', 'measure_3',
                            'source_alias', 'gate_alias', 'measure_1_alias',
                            'measure_2_alias', 'measure_3_alias',
                            'idx_temperature', 'idx_field', 'idx_source', 'idx_measure_1',
                            'idx_measure_2', 'idx_measure_3', 'label']
    
    def _init_columns(self):
        colors = make_colors('rainbow', len(self.data_set.index))
        if 'color' not in self.data_set.columns:
            self.data_set.insert(len(self.data_set.columns), 'color', colors)
        for key in ['label']:
            if key not in self.data_set.columns:
                self.data_set.insert(len(self.data_set.columns), key, '')

    @classmethod
    def from_filepath(cls, filepath):
        data_set = {}
        data_set['filename'] = []
        data_set['data'] = []
        for filename in os.listdir(filepath):
            if filename.endswith('.dat'):
                data_set['filename'].append(filename[:-4])
                tempdata = RawData.from_file(filepath, filename)
                data_set['data'].append(tempdata)
        data_set = pd.DataFrame(data_set)
        return cls(data_set)
    
    @classmethod
    def from_inventory(cls, data_inventory):
        #print("from_inventory")
        #columns = ['filename', 'temperature', 'current', 'field']
        #data_set = data_inventory.loc[:,columns]
        if isinstance(data_inventory, DataInventory):
            data_inventory = data_inventory.inventory
        data_inventory = data_inventory.astype(object)
        if 'data' not in data_inventory.columns:
            temp = ['' for idx in data_inventory.index]
            data_inventory.insert(len(data_inventory.columns), 'data', temp)
        data_inventory['data'] = data_inventory['data'].astype(object)
        for idx in data_inventory.index:
            data_inventory.loc[idx, 'data'] = RawData.from_file(data_inventory.loc[idx, 'filedir'], data_inventory.loc[idx, 'filename']+'.dat')
            for key in data_inventory.columns:
                if 'idx' in key:
                    try:
                        data_inventory.loc[idx, key] = int(data_inventory.loc[idx, key])
                    except (ValueError, TypeError):
                        pass
                if key in ['temperature', 'field', 'current']:
                    try:
                        data_inventory.loc[idx, key] = PhysNum.from_str(data_inventory.loc[idx, key])
                    except ValueError:
                        pass
        meta = DataSet._init_meta()
        return cls(data_inventory.reset_index(drop=True), meta)
    
    @classmethod
    def _init_meta(self):
        meta = {}
        meta['units'] = {}
        meta['units']['temperature'] = 'K'
        meta['units']['field'] = 'T'
        meta['units']['current'] = 'A'
        meta['colors'] = {}
        meta['datakey']='data'
        return meta

    @property
    def ds(self):
        return self.data_set
    
    @property
    def meta(self):
        """1. ['units']: store units information of some columns"""
        return self._meta

    @property
    def data_key(self):
        return self._meta['datakey']
    
    @data_key.setter
    def data_key(self, newkey):
        if newkey in self.data_set.columns:
            self._meta['datakey'] = newkey
        else:
            raise KeyError(f'{newkey} is not the columns of the dataset.')
    
    @property
    def info_columns(self):
        return self._info_columns
    
    @property
    def info(self):
        return self.ds.reindex(columns=self._info_columns)

    def reg_unit(self, key, unit):
        self._meta['units'][key] = unit

    def del_row(self, rows, inverse=False):
        temprows = check_iter(rows)
        if inverse:
            rows = list(range(self.ds.index.size))
            for drow in temprows:
                rows.remove(drow)
            droprow = [self.ds.index[row] for row in rows]
        else:
            droprow = [self.ds.index[row] for row in temprows]
        temp_data_set = self.data_set.drop(droprow)
        temp_data_set = temp_data_set.reset_index(drop=True)
        return DataSet(temp_data_set, self._meta)

    def del_column(self, cols, inverse=False, replace=False):
        tempcols = check_iter(cols)
        if inverse:
            cols = list(range(self.ds.columns.size))
            for dcol in tempcols:
                cols.remove(dcol)
            dropcol = [self.ds.columns[col] for col in cols]
        else:
            dropcol = [self.ds.columns[col] for col in tempcols]
        temp_data_set = self.data_set.drop(columns=dropcol)
        if replace:
            self.data_set = temp_data_set
        return DataSet(temp_data_set, self._meta)

    def get_info(self, key, col, rows=None, start=0, end=None, string=False):
        """
        extra information from the filename column.
        -----------------------------------------------------------
        example:
            filename	                        data	        
        0	NbRing06_008_IVmap_I16_V23_3K_f-5	RawData instance

        get_info('field', 6, 1):
        
        the filename will be split by '_' to several segments,
        this method will take the 6th one, which is 'f-5' in this
        case, then 1 means it will extract info from the 1th character
        from this string, which is '-5' in this case. Parameter "end"
        can also be specified, which means the end index of the 
        extracted string
        
          | filename                          | data             | field
        0 | NbRing06_008_IVmap_I16_V23_3K_f-5 | RawData instance | -5.0
        """
        new_col = ['' for idx in range(self.data_set.shape[0])]
        if rows is None:
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        for row in rows:
            info = self.data_set['filename'][row].split('_')[col]
            if end is None:
                new_element = info[start:]
            else:
                new_element = info[start:end]
            #print(new_element)
            if string:
                new_col[row] = str(new_element)
                continue
            try:
                new_col[row] = PhysNum.from_str(new_element)
            except ValueError:
                new_col[row] = str(new_element)
        try:
            keyinfo = PhysVar.from_var(key)
            self.reg_unit(key, keyinfo.unit)
        except ValueError:
            pass
        self.data_set[key] = new_col
    
    def add_info(self, key, col, rows=None, start=0, end=None):
        if key not in self.data_set.columns:
            raise KeyError(r'can only add info to an exist key.')
        else:
            rows = check_iter(rows)
            for row in rows:
                info = self.data_set['filename'][row].split('_')[col]
                if end is None:
                    new_element = info[start:]
                else:
                    new_element = info[start:end]
                self.data_set.loc[row, key] = PhysNum.from_str(new_element)
    
    def set_info(self, key, rows, info, string=False):
        if key not in self.data_set.columns:
            raise KeyError(r'can only add info to an exist key.')
        else:
            rows = check_iter(rows)
            for row in rows:
                if string:
                    self.data_set.loc[row, key] = str(info)
                else:
                    self.data_set.loc[row, key] = PhysNum.from_str(info)

    def search_tags(self, labels):
        labels=check_iter(labels)
        droprows = []
        for idx in self.ds.index:
            if not all(label in self.ds.loc[idx,'filename'] for label in labels):
                droprows.append(idx)
        temp_data_set = self.data_set.drop(droprows)
        temp_data_set = temp_data_set.reset_index(drop=True)
        if temp_data_set.empty:
            return None
        else:
            return DataSet(temp_data_set)

    def sort(self, cols, **kwargs):
        cols = check_iter(cols)
        keys = []
        for col in cols:
            if isinstance(col, int):
                keys.append(self.data_set.columns[col])
            else:
                keys.append(col)
        self.data_set = self.data_set.sort_values(by = keys, ignore_index=True, **kwargs)

    def show(self, row, xcol, ycol, plottype='xy', **kwargs):
        """
        plottype options:
            'iv': add zero lines at both x and y axis
            'ivflip': filp the -x to x while remaining the -y values
        supported keyword arguments:
            mask_ol: (default: False)
            ol_threshold: (default: 1e35)
        """
        self.fig, ax = self.data_set.loc[row, self.data_key].show(xcol, ycol, plottype, **kwargs)
        return self.fig, ax

    def add_show(self, ax, row, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        self.data_set.loc[row, self.data_key].add_show(ax, xcol, ycol, **kwargs)
    
    def add_twin(self, ax, row, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        ax2 = self.data_set.loc[row, self.data_key].add_twin(ax, xcol, ycol, **kwargs)
        return ax2

    def shows(self, rows, xcol, ycol, plottype=None, markers = None, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        self.fig, ax, kwargs = check_fig_ax(**kwargs)
        if plottype == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')
        rows = check_iter(rows)
        kwargs = self._check_params(rows, **kwargs)
        if markers is not None:
            markers = check_iter(markers)
        for ridx, row in enumerate(rows):
            if self.data_set.loc[row, 'color'] != '':
                kwargs['color'] = self.data_set.loc[row, 'color']
            if self.data_set.loc[row, 'label'] != '':
                kwargs['label'] = self.data_set.loc[row, 'label']
            if markers is None:
                self.data_set[self.data_key][row].plot_simple(ax, xcol, ycol, **kwargs)
            else:
                self.data_set[self.data_key][row].plot_simple(ax, xcol, ycol, marker=markers[ridx], fillstyle='none', **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
            except KeyError:
                pass
        self.set_axis_labels(ax, rows[-1], xcol, ycol)
        axes_default(ax)
        return self.fig, ax
    
    def add_shows(self, ax, rows, xcol, ycol, **kwargs):
        """
        supported keyword arguments:
        mask_ol: (default: False)
        ol_threshold: (default: 1e35)
        """
        rows = check_iter(rows)
        kwargs = self._check_params(rows, **kwargs)
        for row in rows:
            if self.data_set.loc[row, 'color'] != '':
                kwargs['color'] = self.data_set.loc[row, 'color']
            if self.data_set.loc[row, 'label'] != '':
                kwargs['label'] = self.data_set.loc[row, 'label']
            self.data_set.loc[row, self.data_key].plot_simple(ax, xcol, ycol, **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
            except KeyError:
                pass
    
    def shows_array(self, rows, xcols, ycols, plottype=None, **kwargs):
        self.fig, ax, kwargs = check_fig_ax(**kwargs)
        if plottype == 'iv':
            ax.axhline(y=0, color='grey', ls='--')
            ax.axvline(x=0, color='grey', ls='--')
        rows = check_iter(rows)
        xcols = check_iter(xcols)
        ycols = check_iter(ycols)
        #kwargs = self._check_params(rows, **kwargs)
        colors, labels, kwargs = check_colors_labels(**kwargs)
        if colors is None:
            colors = self.data_set.loc[rows, 'color'].tolist()
        if labels is None:
            labels = self.data_set.loc[rows, 'label'].tolist()
        xshifts, yshifts, kwargs = self._check_xyshifts(rows, **kwargs)
        print(xshifts, yshifts)
        for idx, item in enumerate(zip(rows, xcols, ycols)):
            kwargs['color'] = colors[idx]
            if labels[idx] != '':
                kwargs['label'] = labels[idx]
            kwargs['xshift'] = xshifts[idx]
            kwargs['yshift'] = yshifts[idx]
            self.data_set[self.data_key][item[0]].plot_simple(ax, item[1], item[2], **kwargs)
            try:
                kwargs.pop('color')
                kwargs.pop('label')
                kwargs.pop('xshift')
                kwargs.pop('yshift')
            except KeyError:
                pass
        self.set_axis_labels(ax, rows[-1], xcols[-1], ycols[-1])
        axes_default(ax)
        return self.fig, ax

    def create_labels(self, infos, rows=None, prefix=None, suffix=None, new_scale=None, digits=None, infoprefix=None, infosuffix=None):
        """too complicate"""
        if 'label' not in self.ds.columns:
            labels = ['' for idx in self.ds.index]
            self.ds['label'] = labels    
        if prefix is None:
            prefix = ''
        else:
            prefix += '_'
        if suffix is None:
            suffix = ''
        else:
            suffix = suffix
        infos = check_iter(infos)
        if new_scale is None:
            new_scale = [None for i in range(len(infos))]
        else:
            new_scale = check_iter(new_scale)
        if infoprefix is None:
            infoprefix = [None for i in range(len(infos))]
        else:
            infoprefix = check_iter(infoprefix)
        if infosuffix is None:
            infosuffix = [None for i in range(len(infos))]
        else:
            infosuffix = check_iter(infosuffix)
        if digits is None:
            digits = [None for i in range(len(infos))]
        else:
            digits = check_iter(digits)
        if rows is None:
            rows = self.data_set.index.tolist()
        else:
            rows = check_iter(rows)
        for idx in self.data_set.index:
            if idx not in rows:
                continue
            label = prefix
            for info_idx, info in enumerate(infos):
                if isinstance(info, int):
                    item = self.data_set.loc[idx, self.data_set.columns[info]]
                elif isinstance(info, str):
                    item = self.data_set.loc[idx, info]
                if isinstance(item, PhysNum):
                    label = label + item.output(new_scale[info_idx], digits[info_idx], infoprefix[info_idx], infosuffix[info_idx]) +'_'
                elif isinstance(item, str):
                    if infoprefix[info_idx] is None:
                        label = label+item
                    else:
                        label = label+infoprefix[info_idx]+item
                    if infosuffix[info_idx] is None:
                        label = label+'_'
                    else:
                        label = label+infosuffix[info_idx]+'_'
            if suffix == '':
                label = label[:-1] + suffix
            else:
                label += suffix
            self.data_set.loc[idx,'label'] = label

    def _check_params(self, rows, **kwargs):
        colors = kwargs.get('colors')
        labels = kwargs.get('labels')
        if colors is not None:
            self.set_colors(rows, colors)
            kwargs.pop('colors')
        if labels is not None:
            self.set_labels(rows, labels)
            kwargs.pop('labels')
        return kwargs

    def _check_xyshifts(self, rows, **kwargs):
        xshift = kwargs.get('xshift')
        yshift = kwargs.get('yshift')
        xshifts = kwargs.get('xshifts')
        yshifts = kwargs.get('yshifts')
        if xshift is None:
            temp_xshifts = [None for row in rows]
        else:
            temp_xshifts = [xshift for row in rows]
            kwargs.pop('xshift')
        if yshift is None:
            temp_yshifts = [None for row in rows]
        else:
            temp_yshifts = [yshift for row in rows]
            kwargs.pop('yshift')
        if xshifts is None:
            xshifts = temp_xshifts
        else:
            xshifts = check_iter(xshifts)
            kwargs.pop('xshifts')
        if yshifts is None:
            yshifts = temp_yshifts
        else:
            yshifts = check_iter(yshifts)
            kwargs.pop('yshifts')
        return xshifts, yshifts, kwargs
        
    def _create_shifts(rows, shift):
        shifts = [shift*idx for idx in range(len(rows))]
        return shifts

    def set_labels(self, rows, labels):
        rows = check_iter(rows)
        labels = check_iter(labels)
        for item in zip(rows, labels):
            self.data_set.loc[item[0], 'label'] = item[1]
    
    def set_colors(self, rows, colors):
        rows = check_iter(rows)
        colors = check_iter(colors)
        for row, color in zip(rows, colors):
            self.data_set.at[row, 'color'] = color

    def set_axis_labels(self, ax, row, xcol=None, ycol=None, xlabel=None, ylabel=None, xunit=None, yunit=None):
        self.data_set.loc[row, self.data_key].set_axis_labels(ax, xcol, ycol, xlabel, ylabel, xunit, yunit)

    def create_colors(self, rows=None, colormap='rainbow'):
        if rows is None:
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        nums = len(rows)
        colors = make_colors(colormap, nums)
        for item in zip(rows, colors):
            self.data_set.at[item[0], 'color'] = item[1]
        return colors
    
    def clear_colors(self):
        self.data_set.loc[:,'color'] = ''

    def save_fig(self, filepath, filename, fig_type=None):
        if not os.path.exists(filepath):
            print("Created new folder: "+filepath)
            os.makedirs(filepath)
        if fig_type is None:
            fig_type = [0]
        elif isinstance(fig_type, int):
            fig_type = [fig_type]
        fig_type_list = ['.png', '.pdf', '.eps','.svg']
        for i in fig_type:
            targetname = os.path.join(filepath, filename+fig_type_list[i])
            self.fig.savefig(targetname, bbox_inches='tight', transparent=True, dpi=700)

    def batch_set(self, rows, func, col, item=None, **kwargs):
        """
        supported func parameters:
        1. 'set_label':
        2. 'set_unit':
        3. 'rescale':
        4. 'auto_scale':
        5. 'del_column':
        6. 'gen_label':
            kwargs parameters: prefix, suffix, labels
        """
        if isinstance(rows, str) and rows == 'all':
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        for row in rows:
            self.data_set.loc[row, self.data_key].set(func, col, item, **kwargs)
    
    def show_legend(self, ax, **kwargs):
        frameon = kwargs.get('frameon')
        fontsize = kwargs.get('fontsize')
        if frameon is None:
            kwargs['frameon'] = False
        else:
            kwargs['frameon'] = frameon
        if fontsize is None:
            kwargs['fontsize'] = 11
        else:
            kwargs['fontsize'] = fontsize
        ft = fm.FontProperties(family='Arial',size=kwargs['fontsize'])
        ax.legend(prop=ft, **kwargs)

    def auto_scale_info(self, datacol, new_scale=None, digits=None):
        if isinstance(datacol, int):
            key = self.data_set.columns[datacol]
        else:
            key = datacol
        current_unit = PhysUnit.from_str(self._meta['units'][key])
        if new_scale is None:
            temp_num = max(abs(self.data_set.loc[:,datacol].max().rvalue), abs(self.data_set.loc[:,datacol].min().rvalue))
            temp_num = PhysNum.from_str(temp_num)
            prev_temp_num_scale = temp_num.scale
            temp_num.auto_scale()
            self.data_set.loc[:,datacol] = self.data_set.loc[:,datacol] / (temp_num.scale-prev_temp_num_scale).ratio
            new_unit_scale = temp_num.scale - prev_temp_num_scale + current_unit.scale
        else:
            new_unit_scale = Scale.from_prefix(new_scale)
            self.data_set.loc[:,datacol] = self.data_set.loc[:,datacol] / (new_unit_scale-current_unit.scale).ratio
        if (digits is not None) and (digits > 0):
            for num in self.data_set.iloc[:,datacol]:
                num._value = round(num._value, digits)
        current_unit.scale = new_unit_scale
        self._meta['units'][key] = current_unit.unit
    
    def rescale_info(self, datacol, new_scale):
        for idx in self.data_set.index:
            self.data_set.iloc[idx, datacol].rescale(new_scale)

    def get_column(self, rowx=0, coly=None):
        if coly is None:
            coly = self.data_key
            print(self.data_set.loc[rowx,'filename'])
            return self.data_set.loc[rowx, coly].columns
        else:
            print(self.data_set.loc[rowx,'filename'])
            return self.data_set.iloc[rowx, coly].columns
    
    def cal_res(self, rows, colv, current, key='res', unit='Ohm', label=None):
        rows = check_iter(rows)
        for row in rows:
            self.data_set.loc[row, self.data_key].cal_res(colv, current, key, unit, label)
    
    def __add__(self, other):
        if not isinstance(other, DataSet):
            raise TypeError(f"{other} is not DataSet type!")
        else:
            new_data_set = pd.concat([self.data_set, other.data_set], ignore_index=True)
            return DataSet(new_data_set)

    def align_data(self, rows, ref_row, cols, inverse=False, data_key='data'):
        """
        have a potential bug: the columns can still be in different orders
        """
        raw_data_key = data_key
        aligned_data = []
        tempcols = check_iter(cols)
        rows = check_iter(rows)
        rows = list(rows)
        tempkeys = []
        for col in tempcols:
            tempkeys.append(self.data_set.loc[ref_row, raw_data_key].data.columns[col])
        for idx in self.data_set.index:
            if idx in rows:
                #print(idx)
                aligned_data.append(self.data_set.loc[idx, raw_data_key].del_column(tempkeys, inverse, True))
            else:
                aligned_data.append('')
        self.data_set['aligned_data'] = aligned_data
        self.data_key='aligned_data'

    def __repr__(self) -> str:
        return "DataSet instance"
    
    def _search_labels(self, labels, keys=None, rows=None):
        if keys is None:
            if rows is None:
                df = self.data_set
            else:
                rows = check_iter(rows)
                df = self.data_set.loc[rows,:]
        else:
            keys = check_iter(keys)
            if rows is None:
                df = self.data_set.loc[:,keys]
            else:
                rows = check_iter(rows)
                df = self.data_set.loc[rows,keys]
        labels = check_iter(labels)
        results = []
        for label in labels:
            if (df.isin([label])).any().any():
                row_indices,_ = np.where(df.isin([label]))
                row_indices = df.index[row_indices]
                results += list(row_indices)
        return results
    
    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colv = self.ds.loc[idx, f'idx_measure_{count}']
                break
        else:
            raise KeyError(f"Can't find measure {self.measure} in row {idx}.")
        return count, colv

    def factor_datas(self, rows=None, col=None, factor=None):
        """
        divide the data of the coly by the factor.
        default factor value is 1.022, which is the factor of M2b2."""
        if rows is None:
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        for row in rows:
            if col is None:
                coly = self.data_set.loc[row, 'idx_measure_2']
                if coly == '':
                    print(f'skipped the data row {row} due to missing idx_measure_2 column.')
                    continue
            else:
                if isinstance(col, str):
                    if col.startswith('measure'):
                        coly = self.data_set.loc[row, col]
                    else:
                        coly = self._search_measure(col)[1]
                elif isinstance(col, int):
                    coly = col
                else:
                    raise TypeError("cn't find target column! unsupported col type!")
            #print(row, coly)
            self.data_set.loc[row, self.data_key].factor_data(coly, factor)
    
    def norm_datas(self, rows, key, normidx=None, normvalue=None):
        """
        key: e.g., 'idx_measure_1'
        """
        count = int(key.split('_')[-1])
        try:
            self.data_set.insert(len(self.data_set.columns), f'idx_norm_{count}', '')
        except ValueError:
            pass
        if f'idx_norm_{count}' not in self._info_columns:
            self._info_columns.append(f'idx_norm_{count}')
        rows = check_iter(rows)
        for row in rows:
            tempcol = self.data_set.loc[row, self.data_key].norm_data(self.data_set.loc[row, key], normidx, normvalue)
            self.data_set.loc[row, f'idx_norm_{count}']=tempcol

    def get(self, **kwargs):
        tempds = self.data_set
        for key, value in kwargs.items():
            if key in self.data_set.columns:
                tempds = tempds.loc[tempds[key]==value]
        return tempds.index
    
    def aligned_rescale(self, rows, cols):
        rows = check_iter(rows)
        cols = check_iter(cols)
        if len(rows)!= len(cols):
            raise ValueError(r"rows and cols should have the same length.")
        tempmax = []
        for row, col in zip(rows, cols):
            #print(idx, count, coly)
            tempvalue = self.ds.loc[row, self.data_key].data.iloc[:,col].abs().max()
            tempunit = self.ds.loc[row, self.data_key].columns.loc[col,'unit']
            tempmax.append(PhysNum(tempvalue, tempunit.scale))
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        for row, col in zip(rows, cols):
            self.batch_set(row, 'rescale', col, new_scale)
    
    def drop(self, rows):
        rows = check_iter(rows)
        return DataSet(self.ds.drop(rows), self._meta)

    def create_tag(self, rows, tags):
        rows = check_iter(rows)
        tags = check_iter(tags)
        for row, tag in zip(rows, tags):
            self.data_set.loc[row, 'tag'] = tag
