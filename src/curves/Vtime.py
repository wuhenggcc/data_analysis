import matplotlib.pyplot as plt
from pandas import DataFrame
from math import sqrt

from .raw_data import RawData
from .data_set import DataSet
from .general_plot_functions import make_colors, check_iter, axes_default
from .physical_number import PhysNum, PhysVar, PhysUnit, Scale

class Vtime(DataSet):
    """
    1. set_columns()
    2. extract_infos()
    3. plot_individuals()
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

    def __init__(self, data_set, picpath, base='field') -> None:
        super().__init__(data_set)
        self._picpath = picpath
        self._meta['base'] = base
        self._check_base()
        self._base_idx = 0
    
    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx: int):
        if idx not in range(len(self.ds.columns)):
            raise IndexError(f'{idx} is not in the range of the columns numbers!')
        else:
            self._base_idx = idx
    
    def _check_base(self):
        if self._meta['base'] not in Vtime._base_map.keys():
            raise KeyError(f"Vtime class currently supports only {' '.join(Vtime._base_map.keys())} as base")
        
    def set_columns(self, col_time, col_voltages: int|list):
        self._colt = col_time
        self._colvs = check_iter(col_voltages)
    
    def extract_infos(self):
        match self._meta['base']:
            case 'temperature': 
                self.get_info(self._meta['base'],-2,start=1)
            case 'field':  
                self.get_info(self._meta['base'],-2,start=1)
            case 'current':
                self.get_info(self._meta['base'],-2)
            case 'frequency':
                self.get_info(self._meta['base'],-2)
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base_idx)

    def auto_miscs(self):
        pass
    
    def _check_base_idx(self):
        temp_base_idx = self.ds.columns.get_loc(self.meta['base'])
        if temp_base_idx != self.base_idx:
            print('Detected wrong base index, change to the correct value.')
            self.base_idx = temp_base_idx            

    def cal_ave(self, col_voltages: int|list =None, mask_ol=True, ol_threshold=1e35):
        if col_voltages is None:
            colvs = self._colvs
        else:
            colvs = col_voltages
        colvs = check_iter(colvs)
        self.batch_set(self.ds.index,'rescale',colvs,'')
        self.tempvt = {}
        base_key = self.meta['base']+' ('+self.meta['units'][self.meta['base']]+')'
        self.tempvt[base_key] = [item.rvalue for item in self.ds.iloc[:,self.base_idx]]
        for colv in colvs:
            vaves = []
            eplus = []
            eminus = []
            surfix = self.ds.loc[0,self.data_key].columns.loc[colv, 'short'].split('_')[-1]
            for idx in self.ds.index:
                if mask_ol:
                    tempdata = self.ds.loc[idx,self.data_key].data.mask(self.ds.loc[idx,self.data_key].data>ol_threshold)
                else:
                    tempdata = self.ds.loc[idx,self.data_key].data
                vave = tempdata.iloc[:,colv].mean()
                vaves.append(vave)
                eplus.append(tempdata.iloc[:,colv].max() - vave)
                eminus.append(vave - tempdata.iloc[:,colv].min())
            self.tempvt['V_'+surfix+' (V)'] = vaves
            self.tempvt['Eplus_'+surfix+' (V)'] = eplus
            self.tempvt['Eminus_'+surfix+' (V)'] = eminus
        self.tempvt = DataFrame(self.tempvt)
        self.vtdata = RawData(self.tempvt)

    def plot_vt(self, rescale=None, with_errorbar=True, default_style=True, Ipeak=False, **kwargs):
        self._check_base_idx()
        if rescale is None:
            self.vtdata.auto_scale([0,1])
            self.vtdata.rescale([2,3], str(self.vtdata.columns.loc[1,'unit'].scale))
        else:
            self.vtdata.auto_scale([0])
            self.vtdata.rescale([1,2,3], rescale)
        self.fig, ax = plt.subplots()
        self.fig.set_size_inches(5,5)
        if Ipeak:
            self.vtdata.data.iloc[:,0] *=sqrt(2)
            kwargs['xlabel'] = 'I_\mathrm{peak}'
        if with_errorbar:
            if default_style:
                kwargs['ls'] = ''
                kwargs['marker'] = 's'
                kwargs['fillstyle'] = 'none'
                kwargs['capsize'] = 3
            self.vtdata.plot_error(ax, 0, 1, [2,3], **kwargs)
        else:
            if default_style:
                kwargs['ls'] = ''
                kwargs['marker'] = 's'
                kwargs['fillstyle'] = 'none'
            self.vtdata.plot_xy(ax, 0, 1, **kwargs)
        axes_default(ax)
        return self.fig, ax
    
    def plot_individuals(self, picname_prefix, col_voltage:int|list, rescale=None, label_scale=None, label_digits=None, **kwargs):
        self._check_base_idx()
        if rescale is None:
            self.batch_set(self.ds.index,'auto_scale', col_voltage)
        else:
            self.batch_set(self.ds.index,'rescale', col_voltage, rescale)
        if label_scale is None:
            self.create_labels(self.base_idx, infosuffix=Vtime._base_map[self._meta['base']]['unit'])
        else:
            self.auto_scale_info(self.base_idx, label_scale, label_digits)
            self.create_labels(self.base_idx, infosuffix=label_scale+Vtime._base_map[self._meta['base']]['unit'])
        for idx in self.data_set.index:
            fig,ax=self.show(idx, self._colt, col_voltage, ls='', marker='.',ms=1, **kwargs)
            picname=picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)
            plt.close(fig)