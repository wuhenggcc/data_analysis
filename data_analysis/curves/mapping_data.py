import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib import cm

from data_analysis.general import (
    NATURE_AXIS_LABEL_SIZE, NATURE_FONT_FAMILY, axes_default, check_iter,
    make_cmap, publication_subplots,
)
from data_analysis.basic import RawData, DataSet, AbDataSeries
from data_analysis.curves.registry import register_series
from .peak_finder import PeakFinder
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale


@register_series(
    kind='Mapping',
    subtypes={'IVmapH': 'field', 'IVmapT': 'temperature'},
    default_base='field',
    aliases=('IVmap',),
)
class MappingData(AbDataSeries):
    """
    1. set_columns()
    2. extract_infos()
    3. create_mapping_data()
    4. cal_diff()
    5. auto_miscs()
    """

    def __init__(self, data_set, base='field', metadata=None) -> None:
        #print('init iv')
        AbDataSeries.__init__(self, data_set, base, metadata)
        self._clmap = cm.get_cmap('hot', 512)
        self._cmax = 10
        self._cmin = 0
        self.dvdi=False
    
    def init_from_inventory(self):
        self.sort(self.base)
        self.create_mapping_data()
        if not self.dvdi:
            self.cal_diff()
        self._show_sources_measures()

    @property
    def clmap(self):
        return self._clmap

    @property
    def cmax(self):
        return self._cmax

    @property
    def cmin(self):
        return self._cmin

    @clmap.setter
    def clmap(self, new_clmap):
        self._clmap = cm.get_cmap(new_clmap, 512)

    @cmax.setter
    def cmax(self, new_cmax):
        self._cmax = new_cmax
    
    @cmin.setter
    def cmin(self, new_cmin):
        self._cmin = new_cmin
    
    def set_columns(self, col_current, col_voltages: int|list):
        colc = col_current
        self._colvs = check_iter(col_voltages)
    
    def extract_infos(self):
        match self._meta['base']:
            case 'temperature': 
                self.get_info(self._meta['base'],-1,start=1)
            case 'field':  
                self.get_info(self._meta['base'],-1,start=1)
            case 'current':
                self.get_info(self._meta['base'],-1)
            case 'frequency':
                self.get_info(self._meta['base'],-1)
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base_idx)
    
    """
    def auto_miscs(self):
        tempc = []
        for idx in self.data_set.index:
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,colc].max()
            tempc.append(temp)
        temp = PhysNum(max(tempc), Scale.from_prefix(''))
        temp.auto_scale()
        new_scale = str(temp.scale)
        self.batch_set('rescale', colc, new_scale)
        self.auto_scale_info(self._base_idx)
    """
    
    def get_climit(self):
        """ can only be used after using the create_mapping_data() """
        tempcmax = []
        tempcmin = []
        for idx in self.data_set.index:
            coly = self._get_coldv(idx)
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,coly].max()
            tempcmax.append(temp)
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,coly].min()
            tempcmin.append(temp)
        self._cmax = max(tempcmax)
        self._cmin = min(tempcmin)
    
    def create_cmap(self, colors, nodes):
        self._clmap = make_cmap(colors, nodes)
    
    def reset_cmap(self):
        self._clmap = cm.get_cmap('hot')
    
    def init_mapping(self):
        self.auto_scale_info(self.base)
        self.aligned_rescale(keys='idx_source')
        self.aligned_rescale()
        self.get_climit()

    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colv = self.ds.loc[idx, f'idx_measure_{count}']
                if self.dvdi:
                    coldv = None
                else:
                    coldv = self.ds.loc[idx, f'idx_diff_{count}']
                break
        return (count, colv, coldv)

    def mapping_alignedy(self, picname=None, **kwargs):
        """
        This method is to plot mapping only for IV mapping.
        """
        #cmax = kwargs.get('cmax')
        #cmap = kwargs.get('cmap')
        new_x = [x.rvalue for x in self.data_set.loc[:,self.base]]
        new_x = self._create_corners(new_x)
        colc = self.data_set.loc[0, 'idx_source']
        new_y = self._create_corners(self.data_set.loc[0, self.data_key].data.iloc[:,colc].to_numpy())
        coldv = self._search_measure(0)[2]
        new_z = np.asarray([self.data_set.loc[idx, self.data_key].data.iloc[:,coldv] for idx in self.data_set.index])
        print(new_x.size, new_y.size, new_z.size)
        self.fig, ax = publication_subplots()
        lc = ax.pcolormesh(new_x, new_y, new_z.T, cmap=self._clmap, **kwargs)
        lc.set_clim(self._cmin, self._cmax)
        axcb = self.fig.colorbar(lc, ax=ax)
        cbunit = self.data_set.loc[0, self.data_key].columns.loc[coldv, 'unit'].latex
        axcb.set_label(
            r'$\mathrm{d}V/\mathrm{d}I\ \mathrm{(%s)}$' % cbunit,
            fontsize=NATURE_AXIS_LABEL_SIZE,
            fontfamily=NATURE_FONT_FAMILY,
        )
        xphys = PhysUnit.from_str(self._meta['units'][self.base])
        xvar = xphys.abvar
        yvar = self.data_set.loc[0, self.data_key].columns.loc[colc, 'unit'].abvar
        xunit = xphys.latex
        yunit = self.data_set.loc[0, self.data_key].columns.loc[colc, 'unit'].latex
        ax.set_xlabel(r"$%s\ \mathrm{(%s)}$" % (xvar, xunit), fontsize=NATURE_AXIS_LABEL_SIZE)
        ax.set_ylabel(r"$%s\ \mathrm{(%s)}$" % (yvar, yunit), fontsize=NATURE_AXIS_LABEL_SIZE)
        axes_default(ax)
        if picname is None:
            return self.fig, ax, axcb
        else:
            self.save_fig(self.picpath, picname)

    def mapping(self, picname=None, **kwargs):
        """
        This method is to plot mapping only for IV mapping.
        """
        #cmax = kwargs.get('cmax')
        #cmap = kwargs.get('cmap')
        new_x = [x.rvalue for x in self.data_set.loc[:,self.base]]
        new_x = self._create_corners(new_x)
        self.fig, ax = publication_subplots()
        for idx in self.data_set.index:
            colc = self.data_set.loc[idx, 'idx_source']
            coldv = self._get_coldv(idx)
            dim = self.data_set.loc[idx, self.data_key].data.iloc[:,colc].size
            x_idx = self.data_set.index.get_loc(idx)
            new_xx = np.repeat([[new_x[x_idx],new_x[x_idx+1]]], dim+1, axis=1).reshape(2,-1)
            #new_yy = np.zeros(dim+1)
            new_zz = self.data_set.loc[idx, self.data_key].data.iloc[:,coldv].to_numpy()
            #print(idx, new_zz)
            new_zz = new_zz[np.newaxis,:]
            new_yy = self._create_corners(self.data_set.loc[idx, self.data_key].data.iloc[:,colc].to_numpy())
            new_yy = np.repeat(new_yy[np.newaxis, :], 2, axis=0)
            lc = ax.pcolormesh(new_xx, new_yy, new_zz, cmap=self._clmap, **kwargs)
            lc.set_clim(self._cmin, self._cmax)
        axcb = self.fig.colorbar(lc, ax=ax)
        cbunit = self.data_set.loc[0, self.data_key].columns.loc[coldv, 'unit'].latex
        axcb.set_label(
            r'$\mathrm{d}V/\mathrm{d}I\ \mathrm{(%s)}$' % cbunit,
            fontsize=NATURE_AXIS_LABEL_SIZE,
            fontfamily=NATURE_FONT_FAMILY,
        )
        xphys = PhysUnit.from_str(self._meta['units'][self.base])
        xvar = xphys.abvar
        yvar = self.data_set.loc[0, self.data_key].columns.loc[colc, 'unit'].abvar
        xunit = xphys.latex
        yunit = self.data_set.loc[0, self.data_key].columns.loc[colc, 'unit'].latex
        ax.set_xlabel(r"$%s\ \mathrm{(%s)}$" % (xvar, xunit), fontsize=NATURE_AXIS_LABEL_SIZE)
        ax.set_ylabel(r"$%s\ \mathrm{(%s)}$" % (yvar, yunit), fontsize=NATURE_AXIS_LABEL_SIZE)
        axes_default(ax)
        if picname is None:
            return self.fig, ax, axcb
        else:
            self.save_fig(self.picpath, picname)

    def _create_corners(self, source):
        source = np.array(source)
        corner = np.zeros(source.size+1)
        for idx in range(corner.size):
            if idx == 0:
                corner[0] = source[0]-(source[1]-source[0])/2
            elif idx == corner.size-1:
                corner[idx] = source[idx-1]+(source[idx-1]-source[idx-2])/2
            else:
                corner[idx] = (source[idx]+source[idx-1])/2
        return corner
    
    def create_mapping_data(self):
        mapping_data = []
        for idx in self.data_set.index:
            colc = self.data_set.loc[idx, 'idx_source']
            tempdata = self.data_set.loc[idx, 'data'].data
            length = len(tempdata)
            try:
                zero_index = tempdata.loc[tempdata.iloc[:,colc]==0].index
                max_index = tempdata.loc[tempdata.iloc[:,colc]==tempdata.iloc[:,colc].max()].index
                min_index = tempdata.loc[tempdata.iloc[:,colc]==tempdata.iloc[:,colc].min()].index
            except ValueError:
                raise ValueError(f"{idx} has wrong data format!")
            # print(idx, zero_index, max_index, min_index)
            # there is a potential bug here, if the index is not ordered number, then the syntax below will cause a bug!
            if len(zero_index)==3:
                middle_zero = zero_index[1]
                drop_list = list(range(max_index[-1], middle_zero))+list(range(min_index[-1], zero_index[-1]+1))
            elif len(zero_index)==4:
                ### potential bug here, need detail data structure
                try:
                    middle_zero = zero_index[-2]
                    drop_list = list(range(max_index[-1], middle_zero+1))+list(range(min_index[-1], zero_index[-1]+1))
                    # print(drop_list)
                    #drop_list = list(range(max_index[-1], middle_zero))+list(range(min_index[-1], zero_index[-1]+1))
                except IndexError:
                    print(idx)
            elif len(zero_index)==2:
                middle_zero = zero_index[1]
                drop_list = list(range(max_index[-1], middle_zero))+list(range(min_index[-1], length))
            try:
                # print(drop_list)
                drop_index = pd.Index(drop_list)
            except IndexError:
                print(f'{idx} has a problem')
                continue
            temp_newdata = tempdata.drop(index=drop_index)
            temp_newdata = temp_newdata.sort_values(temp_newdata.columns[colc], ignore_index=True)
            #temp_newdata = temp_newdata.sort_values(temp_newdata.columns[colc])
            temp_newdata = RawData(temp_newdata)
            mapping_data.append(temp_newdata)
        self.data_set['mapping_data'] = mapping_data
        self.data_key = 'mapping_data'
    
    def cal_diff(self):
        for count in range(1,4):
            self.ds[f'idx_diff_{count}'] = ''
        for idx in self.ds.index:
            for count in range(1,4):
                label = self.data_set.loc[idx, f'measure_{count}']
                if label == '':
                    continue
                colc = self.data_set.loc[idx, 'idx_source']
                colv = self.data_set.loc[idx, f'idx_measure_{count}']
                self.data_set.loc[idx, self.data_key].cal_deri(colc, colv)
                temp = self.ds.loc[idx, self.data_key].columns
                newkey = f'd{colv}/d{colc}'
                self.ds.loc[idx, f'idx_diff_{count}'] = temp.loc[:,'short'].loc[temp.loc[:,'short']==newkey].index.item()
    
    def __add__(self, other):
        if isinstance(other, MappingData):
            other = other.dataset
        if not isinstance(other, DataSet):
            raise TypeError(f"{other} is not DataSet or MappingData type!")
        tempmpd = self.dataset + other
        return MappingData(tempmpd, self.base)
    
    def plot_each(self, picpath, suffix=None, Ir=False):
        old_data_key = self.data_key
        self.init_from_inventory()
        try:
            extra_info=self._get_extra_info()
            if suffix is None:
                suffix = ''
            else:
                suffix = '_'+suffix
            if Ir:
                self.data_key = 'data'
            for idx in self.data_set.index:
                colvs = []
                counts = []
                for measure in self.measures:
                    self.measure = measure
                    count, colv, _ = self._search_measure(idx)
                    counts.append(count)
                    colvs.append(colv)
                colcs = [self.data_set.loc[idx, 'idx_source'] for colv in colvs]
                self.aligned_rescale(idx, [f'idx_measure_{count}' for count in counts])
                self.batch_set(idx, 'gen_label', colvs, prefix='V')
                self.batch_set(idx, 'auto_scale', self.data_set.loc[idx, 'idx_source'])
                fig,ax=self.show(idx, colcs, colvs, 'iv')
                ax.legend(frameon=False)
                # picname=str(idx)+'_'+str(f"I{self.source}{extra_info}_{self.data_set.loc[idx,'field']}{suffix}")
                picname=str(idx)+'_'+str(f"I{self.source}{extra_info}_{self.data_set.loc[idx,f'{self.base}']}{suffix}")
                #print(picname)
                self.save_fig(picpath, picname)
        finally:
            self.data_key = old_data_key
    
    def export_data(self, filepath, filename=None):
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        for idx in self.data_set.index:
            filename = 'treated'+self.data_set.loc[idx,'filename']
            self.data_set.loc[idx, self.data_key].export_data(filepath, filename)
    
    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")
    
    def aligned_rescale(self, rows=None, keys=None):
        tempmax = []
        if rows is None:
            rows = self.ds.index
        else:
            rows = check_iter(rows)
        for idx in rows:
            if keys is None:
                colys = [self._get_coldv(idx)]
            else:
                colys = []
                keys = check_iter(keys)
                for key in keys:
                    colys.append(self.ds.loc[idx, key])
            #print(idx, count, coly)
            for coly in colys:
                tempvalue = self.ds.loc[idx, self.data_key].data.iloc[:,coly].abs().max()
                tempunit = self.ds.loc[idx, self.data_key].columns.loc[coly,'unit']
                tempmax.append(PhysNum(tempvalue, tempunit.scale))
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        for idx in rows:
            self.batch_set(idx, 'rescale', colys, new_scale)

    ### For using all the methods in PeakFInder class
    def init_peak_finder(self, dvdi=False):
        self.peak_finder = PeakFinder(self, dvdi)
    
    def auto_plot(self, picpath=None, suffix=None):
        old_data_key = self.data_key
        self.init_from_inventory()
        try:
            if picpath is None:
                self.picpath = 'IVmap_pics'
            else:
                self.picpath = picpath
            extra_info=self._get_extra_info()
            if suffix is None:
                suffix = ''
            else:
                suffix = '_'+suffix
            for measure in self.measures:
                if measure == '':
                    continue
                self.measure = measure
                self.init_mapping()
                self.mapping(f'IVmap_I{self.source}_V{self.measure}{extra_info}{suffix}')
        finally:
            self.data_key = old_data_key
    
    def auto_peak(self, prominence=None, prefix=None, suffix=None):
        if prefix is None:
            prefix = 'IVmap'
        if suffix is None:
            suffix = ''
        else:
            suffix = '_'+str(suffix)
        self.init_from_inventory()
        if prominence is None:
            prominence = [1 for measure in self.measures]
        else:
            if isinstance(prominence, int|float):
                prominence = [prominence for measure in self.measures]
            else:
                prominence = check_iter(prominence)
        for idx, measure in enumerate(self.measures):
            if measure == '':
                continue
            self.measure = measure
            print(self.measure)
            self.init_mapping()
            self.init_peak_finder()
            #print(self.peak_finder.measure)
            self.peak_finder.set_prominence(prominence[idx])
            self.peak_finder.extract_peaks()
            self.peak_finder.examine_peaks()
            extra_info=self._get_extra_info()
            self.peak_finder.export_peaks(f'{prefix}_I{self.source}_V{self.measure}{extra_info}{suffix}')
        
    def _get_extra_info(self):
        if self.base == 'temperature':
            extra_info = self.ds.loc[:,'field'].unique()
            if len(extra_info)==1:
                result = '_'+str(extra_info[0])+'T'
            else:
                result=''
        elif self.base == 'field':
            extra_info = self.ds.loc[:,'temperature'].unique()
            if len(extra_info)==1:
                result = '_'+str(extra_info[0])+'K'
            else:
                result=''
        return result
    
    def _get_coldv(self, idx):
        if self.dvdi:
            coly = self._search_measure(idx)[1]
        else:
            coly = self._search_measure(idx)[2]
        return coly
