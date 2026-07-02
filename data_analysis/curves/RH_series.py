import os
import matplotlib.pyplot as plt

from data_analysis.basic import RawData, AbDataSeries
from data_analysis.curves.registry import register_series
from data_analysis.general import check_iter


@register_series(kind='RH', subtypes={'RHT': 'temperature', 'RHI': 'current', 'RnnH': 'field', 'RnhH': 'field'})
class RHSeries(AbDataSeries):
    def __init__(self, data_set, base, metadata=None) -> None:
        #print('init iv')
        AbDataSeries.__init__(self, data_set, base, metadata)
        #print(self.meta)
        self._SH=False
        self._info_columns = ['filename', 'subtype', 'temperature', 'current',
                            'source', 'measure_1','measure_2',
                            'idx_temperature', 'idx_field', 'idx_measure_1',
                            'idx_measure_2', 'label']

    @property
    def SH(self):
        return self._SH
    
    @SH.setter
    def SH(self, second_harmonic):
        if isinstance(second_harmonic, bool):
            self._SH = second_harmonic
        else:
            raise TypeError(r"SH can only be bool type value.")

    def init_data(self):
        return super().init_data()

    def init_from_inventory(self):
        ### check idx source:
        #self._check_idx('idx_field')
        ### check measure indices
        #self._check_idx_voltages()
        ### extract_infos
        if self.base == 'temperature':
            self.subtype = 'RHT'
        elif self.base == 'current':
            self.subtype = 'RHI'
        self.sort([self.base, 'field'])
        self.ds['fdir'] = ''
        self.ds.loc[self.ds['field']>0,'fdir']='up'
        self.ds.loc[self.ds['field']<0,'fdir']='down'
        ### generate labels and rescale
        self._info_columns.append('fdir')
        self.auto_miscs()
        self._show_sources_measures()

    def extract_infos(self, base=True, field=True, fdir=True, get_idx=True):
        if base:
            match self._meta['base']:
                case 'temperature': 
                    self.get_info(self._meta['base'],-2,start=1)
                case 'current':  
                    self.get_info(self._meta['base'],-2)
        if field:
            self.get_info('field',-1,start=1)
        if fdir:
            self.ds['fdir'] = ''
            self.ds.loc[self.ds['field']>0,'fdir']='up'
            self.ds.loc[self.ds['field']<0,'fdir']='down'
            self.sort([2,4])
        if get_idx:
            self.base_idx = self.ds.columns.get_loc(self._meta['base'])
            self.field_idx = self.ds.columns.get_loc('field')
            self.fdir_idx= self.ds.columns.get_loc('fdir')
    
    def auto_miscs(self, current=None):
        for count in range(1,4):
            self.ds[f'idx_res_{count}'] = ''
        for idx in self.ds.index:
            for count in range(1,4):
                label = self.data_set.loc[idx, f'measure_{count}']
                if label == '':
                    continue
                try:
                    current = float(self.ds.loc[idx,'current'])
                except ValueError:
                    current = self.ds.loc[idx,'current'].rvalue
                measure_idx = self.ds.loc[idx, f'idx_measure_{count}']                
                self.cal_res(idx, measure_idx, current, key='res_FHX_'+label, label='FH_X_'+label)
                self.cal_res(idx, measure_idx+1, current, key='res_FHY_'+label, label='FH_Y_'+label)
                if self.SH:
                    self.cal_res(idx, measure_idx+2, current, key='res_SHX_'+label, label='SH_X_'+label)
                    self.cal_res(idx, measure_idx+3, current, key='res_SHY_'+label, label='SH_Y_'+label)
                temp = self.ds.loc[idx, self.data_key].columns
                try:
                    self.ds.loc[idx, f'idx_res_{count}'] = temp.loc[:,'short'].loc[temp.loc[:,'short']=='res_FHX_'+label].index.item()
                except ValueError:
                    pass
        self._info_columns.append('idx_res_1')
        self._info_columns.append('idx_res_2')

    def plot_all(self, fdir, picname_prefix=None):
        """pic = 'up' or 'down'
        picname = picname_prefix_fdir"""
        self.create_labels(self.base, infosuffix=self.meta['units'][self.base])
        if fdir == 'up':
            indices = self.ds.loc[self.ds['fdir']=='up'].index
        elif fdir == 'down':
            indices = self.ds.loc[self.ds['fdir']=='down'].index
        #print(indices)
        rows = []
        xcols = []
        ycols = []
        for idx in indices:
            for count in range(1,4):
                if self.measure in self.ds.loc[idx, f'measure_{count}']:
                    rows.append(idx)
                    xcols.append(self.ds.loc[idx,'idx_field'])
                    ycols.append(self.ds.loc[idx, f'idx_res_{count}'])
        self.create_colors(rows)
        fig, ax = self.shows_array(rows, xcols, ycols)
        ax.legend()
        if picname_prefix is not None:
            picname = picname_prefix+'_'+fdir
            self.save_fig(self._picpath, picname)
        return fig, ax

    def plot_updown(self, picname_prefix):
        self.create_labels([self.base, 'fdir'],infosuffix=[self.meta['units'][self.base],''])
        for idx in range(0,self.ds.index.shape[0],2):
            colx = self.ds.loc[idx, 'idx_field']
            coly = self._search_measure(idx)[2]
            #print(colx, coly)
            fig,ax=self.shows(idx,colx,coly,colors=['orange'])
            colx = self.ds.loc[idx+1, 'idx_field']
            coly = self._search_measure(idx+1)[2]
            #print(colx, coly)
            self.add_shows(ax, idx+1,colx,coly,colors=['green'])
            ax.legend(frameon=False)
            picname= picname_prefix+'_'+str(self.ds.loc[idx, self.base])+self.meta['units'][self.base]
            self.save_fig(self._picpath, picname)

    def plot_shxy(self, picname_prefix):
        self.create_labels([self.base, 'fdir'],infosuffix=[self.meta['units'][self.base],''])
        for idx in self.ds.index:
            colx = self.ds.loc[idx, 'idx_field']
            coly = self._search_measure(idx)[2]
            fig,ax=self.show(idx,[colx,colx],[coly+3,coly+2],ls='',marker='.')
            ax.legend(frameon=False)
            picname='SHxy_'+picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)

    def plot_fhsh(self, picname_prefix):
        self.create_labels([self.base, 'fdir'],infosuffix=[self.meta['units'][self.base],''])
        for idx in self.ds.index:
            colx = self.ds.loc[idx, 'idx_field']
            coly = self._search_measure(idx)[2]
            fig,ax=self.show(idx,colx,coly)
            ax2 = self.add_twin(ax, idx,colx,coly+3,ls='',marker='.',color='purple')
            ax2.legend(loc='lower right')
            ax.legend(loc='lower left')
            picname='FHSH_'+picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)

    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colv = self.ds.loc[idx, f'idx_measure_{count}']
                colfh = self.ds.loc[idx, f'idx_res_{count}']
                break
        return count, colv, colfh

    def extract_rn(self, row, field, examine=True):
        tempdata = self.ds.loc[row, self.data_key].data
        colf = self.ds.loc[row, 'idx_field']
        seldata = tempdata.loc[tempdata.iloc[:, colf]>field]
        colfh = self._search_measure(row)[2]
        self.rn = seldata.iloc[:, colfh].mean()
        if examine:
            self.examine_rn(row)
    
    def extract_hc(self, rn=None, examine=True, ratio=0.5, fdir='up', method='pick'):
        """
        Can only use this method after extract_rn()\n
        method parameters: 
        -'pick' (pick the nearest field point from the measured curve)\n
        -'linear' (use the nearest two data points to do a linear fit, and get the field value of the Rn, not supported yet)
        """
        hcp = []
        hcn = []
        if rn is None:
            rn = self.rn*ratio
        for idx in self.ds.index:
            colf = self.ds.loc[idx, 'idx_field']
            colfh = self._search_measure(idx)[2]
            temp = self.ds.loc[idx, self.data_key].data
            zero_idx = abs(temp.iloc[:, colf]).idxmin()
            #print(idx, zero_idx)
            idx_hc1 = abs(temp.iloc[:zero_idx, colfh]-rn).idxmin()
            idx_hc2 = abs(temp.iloc[zero_idx:, colfh]-rn).idxmin()
            if self.ds.loc[idx, 'fdir']==fdir:
                hcp.append(idx_hc2)
                hcn.append(idx_hc1)
            else:
                hcp.append(idx_hc2)
                hcn.append(idx_hc1)
        self.ds['hcp'] = hcp
        self.ds['hcn'] = hcn
        #print(hcp, hcn)
        if examine:
            indices = self.ds.loc[self.ds['fdir']==fdir].index
            self.create_colors(rows=indices)
            fig,ax=self.shows(indices, colf, colfh)
            for idx in indices:
                tempdata = self.ds.loc[idx, self.data_key].data
                hcpidx = self.ds.loc[idx, 'hcp']
                hcnidx = self.ds.loc[idx, 'hcn']
                ax.plot(tempdata.iloc[hcpidx, colf], tempdata.iloc[hcpidx, colfh], ls='', marker='x', ms=5, mec='purple')
                ax.plot(tempdata.iloc[hcnidx, colf], tempdata.iloc[hcnidx, colfh], ls='', marker='x', ms=5, mec='purple')
            #indices = self.ds.loc[self.ds['fdir']=='down'].index
    
    def export_hcs(self, subfilepath, hctype='Hc', fdir='up'):
        """
        create folder in the folder of sample ID and export data there.
        """
        temppath = os.getcwd()
        temppath = os.path.join(temppath, 'extracted_Hc')
        temppath = os.path.join(temppath, f'{hctype}_{self.subtype}_{subfilepath}')
        print(temppath)
        rows = self.ds.loc[self.ds['fdir']==fdir].index
        for idx in rows:
            #filename_infos = self.data_set.loc[idx, 'filename'].split('_')
            #voltage_info = self.data_set.loc[idx, self.data_key].columns.loc[colfh, 'short'].split('_')[-1]
            filename = '_'.join([hctype,f'I{self.source}',f'V{self.measure}',self.base[0]+str(self.ds.loc[idx, self.base])])
            tempdata = self.data_set.loc[idx, self.data_key].data
            temphcs = tempdata.iloc[[self.data_set.loc[idx, 'hcp'], self.data_set.loc[idx, 'hcn']],:]
            temphcs = RawData(temphcs)
            newname = filename+'.dat'
            temphcs.export_data(temppath, newname)

    def examine_rn(self, row, rn=None):
        if rn is None:
            rn = self.rn
        colf = self.ds.loc[row, 'idx_field']
        colfh = self._search_measure(row)[2]
        fig,ax = self.show(row, colf, colfh)
        ax.axhline(y=rn, color='red')
    
    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")

    def auto_plot(self, SH=False, picpath=None):
        self.SH = SH
        self.init_from_inventory()
        self._show_sources_measures()
        temppicpath=os.getcwd()
        temppicpath = os.path.join(temppicpath, 'RH_pics')
        for measure in self.measures:
            if measure == '':
                continue
            self.measure = measure
            if picpath is None:
                if self.base == 'temperature':
                    temp = f'RHT_I{self.source}_V{self.measure}'
                elif self.base == 'current':
                    temp = f'RHI_I{self.source}_V{self.measure}'
                self.picpath = os.path.join(temppicpath, temp)
            extra_info = self._get_extra_info()
            if self.base == 'temperature':
                self.auto_scale_info(self.base, '')
            self.plot_all('up', 'RHall_'+temp+f'{extra_info}')
            self.plot_all('down', 'RHall_'+temp+f'{extra_info}')
            self.plot_updown('RHupdown_'+temp+f'{extra_info}')
            if self.SH:
                self.plot_fhsh(temp+f'{extra_info}')
                self.plot_shxy(temp+f'{extra_info}')

    def auto_hcs(self, rn_row=None, rn_field=None, ratio=None, suffix=None):
        self.init_from_inventory()
        self._show_sources_measures()
        if ratio is None:
            ratio = 0.5
        if suffix is None:
            suffix = '_'+str(ratio)
        else:
            suffix = '_'+suffix
        for measure in self.measures:
            if measure == '':
                continue
            self.measure = measure
            if rn_row is None:
                rn_row = len(self.ds.index)-1
            if rn_field is None:
                rn_field = 1
            self.extract_rn(rn_row, rn_field)
            self.examine_rn(0)
            for fdir in ['up', 'down']:
                self.extract_hc(ratio=ratio, fdir=fdir)
                extra_info = self._get_extra_info()
                subpath = f'I{self.source}_V{self.measure}'+f'{extra_info}'+f'_{fdir}'+suffix
                self.export_hcs(subpath,fdir=fdir)

    def _get_extra_info(self):
        if self.base == 'temperature':
            extra_info = self.ds.loc[:,'current'].unique()
            if len(extra_info)==1:
                result = '_'+str(extra_info[0])+'A'
            else:
                result=''
        elif self.base == 'current':
            extra_info = self.ds.loc[:,'temperature'].unique()
            if len(extra_info)==1:
                result = '_'+str(extra_info[0])+'K'
            else:
                result=''
        return result

    def factor_datas(self, rows=None, col=None, factor=None, Force=False):
        """
        divide the data of the coly by the factor.
        default factor value is 1.022, which is the factor of M2b2."""
        if rows is None:
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        for row in rows:
            if col is None:
                coly = self.data_set.loc[row, 'idx_res_2']
                if coly == '':
                    print(f'skipped the data row {row} due to missing idx_measure_2 column.')
                    continue
            else:
                if isinstance(col, str):
                    if col.startswith('measure'):
                        coly = self.data_set.loc[row, col]
                    else:
                        coly = self._search_measure(col)[2]
                elif isinstance(col, int):
                    coly = col
                else:
                    raise TypeError("cn't find target column! unsupported col type!")
            #print(row, coly)
            self.data_set.loc[row, self.data_key].factor_data(coly, factor)
            self.data_set.loc[row, self.data_key].factor_data(coly+1, factor)
            if self.SH:
                self.data_set.loc[row, self.data_key].factor_data(coly+2, factor)
                self.data_set.loc[row, self.data_key].factor_data(coly+3, factor)
    
    def plot_same_measure(self, rows, measure=None, **kwargs):
        """
        requires self.measure
        """
        if measure is not None:
            self.measure = measure
        rows = check_iter(rows)
        colxs = []
        colys = []
        self.create_labels('source', infoprefix='I', suffix=f'R{self.measure}')
        for row in rows:
            colxs.append(self.ds.loc[row, 'idx_field'])
            colys.append(self._search_measure(row)[2])
        self.fig, ax = self.shows_array(rows, colxs, colys, colors=['darkorange','green'], **kwargs)
        self.show_legend(ax)
        return self.fig, ax
    
    def plot_single_row(self, row, datatype='res', **kwargs):
        colys = []
        for count in range(1,4):
            try:
                tempcoly = self.data_set.loc[row, f'idx_{datatype}_{count}']
                if tempcoly != '':
                    colys.append(tempcoly)
            except KeyError:
                pass
        self.batch_set(row, 'gen_label', colys, prefix='I'+self.data_set.loc[row, 'source']+'_R')
        colxs = [self.data_set.loc[row, 'idx_field'] for coly in colys]
        self.fig, ax=self.show(row, colxs, colys, colors=['darkorange','green'], **kwargs)
        self.show_legend(ax)
        return self.fig, ax

    def norm_datas(self, rows=None, normfield=None):
        """
        normalize data based on self.measure and target field
        """
        if rows is None:
            rows = self.data_set.index
        else:
            rows = check_iter(rows)
        if normfield is None:
            normfield = 0
        for row in rows:
            count = self._search_measure(row)[0]
            tempdata = self.data_set.loc[row, self.data_key]
            idx_field = self.data_set.loc[row, 'idx_field']
            if normfield == 'max':
                normfield = tempdata.data.iloc[:,idx_field].max()
                normfieldidx = tempdata.data.iloc[:,idx_field].idxmax()
            elif normfield == 'min':
                normfield = tempdata.data.iloc[:,idx_field].min()
                normfieldidx = tempdata.data.iloc[:,idx_field].idxmax()
            elif isinstance(normfield, int|float):
                tempfielderror = (tempdata.data.iloc[:,idx_field]-normfield).abs()
                normfieldidx = tempfielderror.idxmin()
            else:
                raise ValueError(r"Can't normalize target on target field!")
            normvalue = tempdata.data.iloc[normfieldidx, self.data_set.loc[row,f'idx_measure_{count}']].mean()
            self.dataset.norm_datas(row, f'idx_measure_{count}', normvalue=normvalue)
