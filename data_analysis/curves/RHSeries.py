import os

from pandas import DataFrame

from data_analysis.basic import DataSet, RawData, AbDataSeries

class RHSeries(AbDataSeries):
    """
    1. extract_infos()
    2. set_columns()
    3. auto_miscs()
    4. plot curves.
    """

    def __init__(self, data_set, base, metadata=None) -> None:
        #print('init iv')
        AbDataSeries.__init__(self, data_set, base, metadata)
        #print(self.meta)
        self._SH=False
    
    @property
    def info(self):
        columns = ['filename', 'type', 'subtype', 'temperature', 'field', 'source',
                'measure_1', 'measure_2', 'measure_3', 'idx_temperature',
                'idx_field', 'idx_source', 'idx_measure_1', 'idx_measure_2', 'idx_measure_3']
        return self.data_set.loc[:,columns]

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
        self.sort([self._meta['base'], 'field'])
        self.ds['fdir'] = ''
        self.ds.loc[self.ds['field']>0,'fdir']='up'
        self.ds.loc[self.ds['field']<0,'fdir']='down'
        ### generate labels and rescale
        self.auto_miscs()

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
        sources = self.ds.loc[:,'source'].unique()
        measures = [self.ds.loc[:,f'measure_{count}'].unique().item() for count in range(1,4)]
        print("The following sources and measures can be used to plot:\n"+
              f"sources: {sources}\n"+
              f"measures: {measures}")

    def plot_all(self, fdir, picname_prefix=None):
        """pic = 'up' or 'down'
        picname = picname_prefix_fdir"""
        self.create_labels(self.base, infosuffix=RHSeries._base_map[self._meta['base']]['unit'])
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
        fig, ax = self.shows(rows[0], xcols[0], ycols[0])
        for idx in range(1, len(rows)):
            #print(rows[idx],xcols[idx],ycols[idx])
            self.add_shows(ax, rows[idx], xcols[idx], ycols[idx])
        ax.legend()
        if picname_prefix is not None:
            picname = picname_prefix+'_'+fdir
            self.save_fig(self._picpath, picname)
        return fig, ax

    def plot_updown(self, picname_prefix):
        self.create_labels([self.base_idx,self.fdir_idx],infosuffix=[RHSeries._base_map[self._meta['base']]['unit'],''])
        for idx in range(0,self.ds.index.shape[0],2):
            fig,ax=self.shows([idx,idx+1],self._colx,self._colvs,colors=['orange','green'])
            ax.legend(frameon=False)
            picname= picname_prefix+'_'+str(self.ds.loc[idx, self._meta['base']])+RHSeries._base_map[self._meta['base']]['unit']
            self.save_fig(self._picpath, picname)

    def _search_measure(self, idx):
        for count in range(1,4):
            if self.measure in self.ds.loc[idx, f'measure_{count}']:
                colfh = self.ds.loc[idx, f'idx_res_{count}']
        return colfh

    def extract_rn(self, row, field, examine=True):
        tempdata = self.ds.loc[row, self.data_key].data
        colf = self.ds.loc[row, 'idx_field']
        seldata = tempdata.loc[tempdata.iloc[:, colf]>field]
        colfh = self._search_measure(row)
        self.rn = seldata.iloc[:, colfh].mean()
        if examine:
            self.examine_rn(row)
    
    def extract_hc(self, examine=True, method='pick'):
        """
        Can only use this method after extract_rn()\n
        method parameters: 
        -'pick' (pick the nearest field point from the measured curve)\n
        -'linear' (use the nearest two data points to do a linear fit, and get the field value of the Rn, not supported yet)
        """
        hcp = []
        hcn = []
        for idx in self.ds.index:
            colf = self.ds.loc[idx, 'idx_field']
            colfh = self._search_measure(idx)
            temp = self.ds.loc[idx, self.data_key].data
            zero_idx = abs(temp.iloc[:, colf]).idxmin()
            #print(idx, zero_idx)
            idx_hc1 = abs(temp.iloc[:zero_idx, colfh]-self.rn/2).idxmin()
            idx_hc2 = abs(temp.iloc[zero_idx:, colfh]-self.rn/2).idxmin()
            if self.ds.loc[idx, 'fdir']=='up':
                hcp.append(idx_hc2)
                hcn.append(idx_hc1)
            else:
                hcp.append(idx_hc2)
                hcn.append(idx_hc1)
        self.ds['hcp'] = hcp
        self.ds['hcn'] = hcn
        #print(hcp, hcn)
        if examine:
            indices = self.ds.loc[self.ds['fdir']=='up'].index
            self.set_colors(nums=indices.shape[0])
            fig,ax=self.shows(indices, colf, colfh)
            for idx in indices:
                tempdata = self.ds.loc[idx, self.data_key].data
                hcpidx = self.ds.loc[idx, 'hcp']
                hcnidx = self.ds.loc[idx, 'hcn']
                ax.plot(tempdata.iloc[hcpidx, colf], tempdata.iloc[hcpidx, colfh], ls='', marker='x', ms=5, mec='purple')
                ax.plot(tempdata.iloc[hcnidx, colf], tempdata.iloc[hcnidx, colfh], ls='', marker='x', ms=5, mec='purple')
            #indices = self.ds.loc[self.ds['fdir']=='down'].index
    
    def export_hcs(self, subfilepath):
        """
        create folder in the folder of sample ID and export data there.
        """
        temppath = self._picpath
        temppath = os.path.join(temppath, os.pardir)
        temppath = os.path.join(temppath, 'extracted_Hc')
        temppath = os.path.join(temppath, f'Hc_{subfilepath}')
        for idx in self.data_set.index:
            #filename_infos = self.data_set.loc[idx, 'filename'].split('_')
            #voltage_info = self.data_set.loc[idx, self.data_key].columns.loc[colfh, 'short'].split('_')[-1]
            filename = '_'.join(['Hc',f'I_{self.source}',f'V_{self.measure}',str(self.ds.loc[idx, self.base])])
            tempdata = self.data_set.loc[idx, self.data_key].data
            temphcs = tempdata.iloc[[self.data_set.loc[idx, 'hcp'], self.data_set.loc[idx, 'hcn']],:]
            temphcs = RawData(temphcs)
            newname = filename+'.dat'
            temphcs.export_data(temppath, newname)

    def examine_rn(self, row, rn=None):
        if rn is None:
            rn = self.rn
        colf = self.ds.loc[row, 'idx_field']
        colfh = self._search_measure(row)
        fig,ax = self.show(row, colf, colfh)
        ax.axhline(y=rn, color='red')
    
    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()")