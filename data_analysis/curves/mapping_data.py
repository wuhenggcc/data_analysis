import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib import cm

from data_analysis.general import axes_default, check_iter, make_cmap
from data_analysis.basic import RawData, DataSet
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale


class MappingData(DataSet):
    """
    1. set_columns()
    2. extract_infos()
    3. create_mapping_data()
    4. cal_diff()
    5. auto_miscs()
    """
    _base_map = {
        'current':{
            'unit': 'A',
        },
        'temperature':{
            'unit': 'K',
        },
        'field':{
            'unit': 'T',
        },
        'frequency':{
            'unit': 'Hz',
        }
    }
    def __init__(self, mapping_data, picpath, base='field') -> None:
        super().__init__(mapping_data)
        self._picpath = picpath
        self._meta['base'] = base
        self._clmap = cm.get_cmap('hot', 512)
        self._cmax = 10
        self._cmin = 0
    
    @classmethod
    def from_exported(self, exported_filepath):
        pass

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
        self._clmap = new_clmap

    @cmax.setter
    def cmax(self, new_cmax):
        self._cmax = new_cmax
    
    @cmin.setter
    def cmin(self, new_cmin):
        self._cmin = new_cmin
    
    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx: int):
        if idx not in range(len(self.ds.columns)):
            raise IndexError(f'{idx} is not in the range of the columns numbers!')
        else:
            self._base_idx = idx
    
    def info_from_inventory(self):
        ### check idx source:
        a = self.data_set.loc[:,'idx_source'].to_numpy() # s.values (pandas<0.24)
        if (a[0] == a).all():
            self._colc = int(a[0])
        else:
            print("Can't get source index from the inventory, seems the data set has different current column index!")

        ### check measure indices
        tempv = []
        for idx in range(1,4,1):
            temp = self._check_unique(f'idx_measure_{idx}')
            if temp is None:
                print("Can't get measure index from the inventory, seems the data set has different voltage column index!")
            else:
                tempv.append(int(temp))
        if len(tempv)!=0:
            self._colvs = check_iter(tempv)
        else:
            print("Can't get measure index from the inventory, please add it manually!")

        ### extract_infos
        self.extract_infos()
    
    def _check_unique(self, key):
        a = self.data_set.loc[:,key].to_numpy()
        if (a[0] == a).all():
            return a[0]
        else:
            return None

    def set_columns(self, col_current, col_voltages: int|list):
        self._colc = col_current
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
    
    def auto_miscs(self):
        tempc = []
        for idx in self.data_set.index:
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,self._colc].max()
            tempc.append(temp)
        temp = PhysNum(max(tempc), Scale.from_prefix(''))
        temp.auto_scale()
        new_scale = str(temp.scale)
        self.batch_set('rescale', self._colc, new_scale)
        self.auto_scale_info(self._base_idx)

    def get_climit(self, col_diffvoltage):
        """ can only be used after using the create_mapping_data() """
        tempcmax = []
        tempcmin = []
        for idx in self.data_set.index:
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,col_diffvoltage].max()
            tempcmax.append(temp)
            temp = self.data_set.loc[idx, self.data_key].data.iloc[:,col_diffvoltage].min()
            tempcmin.append(temp)
        self._cmax = max(tempcmax)
        self._cmin = min(tempcmin)
    
    def create_cmap(self, colors, nodes):
        self._clmap = make_cmap(colors, nodes)
    
    def reset_cmap(self):
        self._clmap = cm.get_cmap('hot')

    def mapping(self, col_diffvoltage, rescale=True, auto_climit=True, **kwargs):
        """
        This method is to plot mapping only for IV mapping.
        """
        #cmax = kwargs.get('cmax')
        #cmap = kwargs.get('cmap')
        if auto_climit:
            self.get_climit(col_diffvoltage)
        if rescale:
            self.get_climit(col_diffvoltage)
            temp_unit = str(self.data_set.iloc[-1, self._data_idx].columns.loc[col_diffvoltage, 'unit'])
            temp_unit = PhysUnit.from_str(temp_unit)
            temp_cmax = PhysNum(self.cmax, temp_unit.scale)
            temp_cmax.auto_scale()
            new_scale = str(temp_cmax.scale)
            self.batch_set('rescale', col_diffvoltage, new_scale)
            self.get_climit(col_diffvoltage)
        new_x = [x.rvalue for x in self.data_set.iloc[:,self._base_idx]]
        new_x = self._create_corners(new_x)
        self.fig, ax = plt.subplots()
        for idx in self.data_set.index:
            dim = self.data_set.loc[idx, self.data_key].data.iloc[:,self._colc].size
            x_idx = self.data_set.index.get_loc(idx)
            new_xx = np.repeat([[new_x[x_idx],new_x[x_idx+1]]], dim+1, axis=1).reshape(2,-1)
            #new_yy = np.zeros(dim+1)
            new_zz = self.data_set.loc[idx, self.data_key].data.iloc[:,col_diffvoltage].to_numpy()
            #print(idx, new_zz)
            new_zz = new_zz[np.newaxis,:]
            new_yy = self._create_corners(self.data_set.loc[idx, self.data_key].data.iloc[:,self._colc].to_numpy())
            new_yy = np.repeat(new_yy[np.newaxis, :], 2, axis=0)
            lc = ax.pcolormesh(new_xx, new_yy, new_zz, cmap=self._clmap)
            lc.set_clim(self._cmin, self._cmax)
        axcb = self.fig.colorbar(lc, ax=ax)
        cbunit = self.data_set.iloc[-1, self._data_idx].columns.loc[col_diffvoltage, 'unit'].latex
        axcb.set_label('$\mathrm{d}V/\mathrm{d}I\ \mathrm{(%s)}$' % cbunit, fontsize = 13)
        xphys = PhysUnit.from_str(self._meta['units'][self.data_set.columns[self._base_idx]])
        xvar = xphys.abvar
        yvar = self.data_set.iloc[-1, self._data_idx].columns.loc[self._colc, 'unit'].abvar
        xunit = xphys.latex
        yunit = self.data_set.iloc[-1, self._data_idx].columns.loc[self._colc, 'unit'].latex
        ax.set_xlabel("$%s\ \mathrm{(%s)}$" % (xvar, xunit), fontsize=15)
        ax.set_ylabel("$%s\ \mathrm{(%s)}$" % (yvar, yunit), fontsize=15)
        axes_default(ax)
        return self.fig, ax, axcb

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
            tempdata = self.data_set.loc[idx, 'data'].data
            zero_index = tempdata.loc[tempdata.iloc[:,self._colc]==0].index
            max_index = tempdata.loc[tempdata.iloc[:,self._colc]==tempdata.iloc[:,self._colc].max()].index
            min_index = tempdata.loc[tempdata.iloc[:,self._colc]==tempdata.iloc[:,self._colc].min()].index
            #print(idx, zero_index, max_index, min_index)
            # there is a potential bug here, if the index is not ordered number, then the syntax below will cause a bug!
            if len(zero_index)==3:
                middle_zero = zero_index[1]
                drop_list = list(range(max_index[-1], middle_zero))+list(range(min_index[-1], zero_index[-1]+1))
            else:
                ### potential bug here, need detail data structure
                try:
                    middle_zero = zero_index[-2]
                    drop_list = list(range(max_index[-1], middle_zero+1))+list(range(min_index[-1], zero_index[-1]+1))
                    #print(drop_list)
                    #drop_list = list(range(max_index[-1], middle_zero))+list(range(min_index[-1], zero_index[-1]+1))
                except IndexError:
                    print(idx)
            try:
                drop_index = pd.Index(drop_list)
            except IndexError:
                print(f'{idx} has a problem')
                continue
            temp_newdata = tempdata.drop(index=drop_index)
            temp_newdata = temp_newdata.sort_values(temp_newdata.columns[self._colc], ignore_index=True)
            #temp_newdata = temp_newdata.sort_values(temp_newdata.columns[self._colc])
            temp_newdata = RawData(temp_newdata)
            mapping_data.append(temp_newdata)
        self.data_set['mapping_data'] = mapping_data
        self._meta['datakey'] = 'mapping_data'
        self._data_idx = self.ds.columns.get_loc('mapping_data')
            
    def cal_diff(self):
        for idx in self.data_set.index:
            for colv in self._colvs:
                self.data_set.loc[idx, self.data_key].cal_deri(self._colc, colv)
        self._coldvs = []
    
    def batch_set(self, func, col, item=None, **kwargs):
        for idx in self.data_set.index:
            self.data_set.loc[idx, self.data_key].set(func, col, item, **kwargs)
    
    def __add__(self, other):
        tempmpd = super().__add__(other)
        tempmpd = MappingData(tempmpd.data_set)
        return tempmpd
    
    def plot_each(self, picpath, picname_prefix, col_voltage, rescale=None):
        """
        plot each curves
        """
        col_voltage = check_iter(col_voltage)
        curs = [self._colc for idx in col_voltage]
        # not good enough
        self.batch_set('gen_label', col_voltage, prefix='V')
        if rescale is None:
            self.batch_set('auto_scale', col_voltage)
        else:
            self.batch_set('rescale', col_voltage, rescale)
        for idx in self.data_set.index:
            fig,ax=self.show(idx, curs, col_voltage, 'iv')
            ax.legend(frameon=False)
            picname=str(idx)+'_'+picname_prefix+'_'+str(self.ds.iloc[idx,self.base_idx])+self._meta['units'][self._meta['base']]
            self.save_fig(picpath, picname)
    
    def export_data(self, filepath, filename=None):
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        for idx in self.data_set.index:
            filename = 'treated'+self.data_set.loc[idx,'filename']
            self.data_set.loc[idx, self.data_key].export_data(filepath, filename)