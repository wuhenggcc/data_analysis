import os

from data_analysis.basic import DataSet, RawData

class RHSeries(DataSet):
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

    def __init__(self, data_set, picpath, base='current') -> None:
        super().__init__(data_set)
        self._picpath = picpath
        self._meta['base'] = base
        self._check_base()
    
    def _check_base(self):
        if self._meta['base'] not in RHSeries._base_map.keys():
            raise KeyError("RHSeries class currently supports only 'current' and 'temperature' as base")
    
    def set_res_columns(self, col_field, col_first_harmonic):
        self._colf = col_field
        self._colfh = col_first_harmonic

    @property
    def colf(self):
        return self._colf

    @property
    def colfh(self):
        return self._colfh
    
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
    
    def cal_fh(self, current=None):
        if current is None:
            VarC = True
        else:
            VarC = False
        for idx in self.ds.index:
            if VarC:
                current = self.ds.loc[idx,'current'].rvalue
            #print(idx, current)
            self.cal_res(idx, self._colfh, current, key='res', label='FH')
        temp = self.ds.loc[0,self.data_key].columns
        residx = temp.loc[:,'short'].loc[temp.loc[:,'short']=='res'].index.item()
        self._colfh = residx

    def plot_all(self, fdir, picname_prefix=None):
        """pic = 'up' or 'down'
        picname = picname_prefix_fdir"""
        self.create_labels(self.base_idx, infosuffix=RHSeries._base_map[self._meta['base']]['unit'])
        if fdir == 'up':
            indices = self.ds.loc[self.ds['fdir']=='up'].index
        elif fdir == 'down':
            indices = self.ds.loc[self.ds['fdir']=='down'].index
        #print(indices)
        self.set_colors(nums=indices.shape[0])
        fig,ax=self.shows(indices,self._colf,self._colfh)
        ax.legend()
        if picname_prefix is not None:
            picname = 'RH_'+picname_prefix+'_'+fdir
            self.save_fig(self._picpath, picname)

    def plot_updown(self, picname_prefix):
        self.create_labels([self.base_idx,self.fdir_idx],infosuffix=[RHSeries._base_map[self._meta['base']]['unit'],''])
        for idx in range(0,self.ds.index.shape[0],2):
            fig,ax=self.shows([idx,idx+1],self._colf,self._colfh,colors=['orange','green'])
            ax.legend(frameon=False)
            picname='RHud_'+picname_prefix+'_'+str(self.ds.loc[idx, self._meta['base']])+RHSeries._base_map[self._meta['base']]['unit']
            self.save_fig(self._picpath, picname)
    
    def extract_rn(self, row, field, examine=True):
        tempdata = self.ds.loc[row, self.data_key].data
        seldata = tempdata.loc[tempdata.iloc[:,self.colf]>field]
        self.rn = seldata.iloc[:,self.colfh].mean()
        if examine:
            self.examine_rn(row)
    
    def extract_hc(self, examine=True, method='pick'):
        """
        Can only use this method after extract_rn()\n
        method parameters: 
        -'pick' (pick the nearest field point from the measured curve)\n
        -'linear' (not supported yet)
        """
        hcp = []
        hcn = []
        for idx in self.ds.index:
            temp = self.ds.loc[idx, self.data_key].data
            zero_idx = abs(temp.iloc[:, self.colf]).idxmin()
            #print(idx, zero_idx)
            idx_hc1 = abs(temp.iloc[:zero_idx, self.colfh]-self.rn/2).idxmin()
            idx_hc2 = abs(temp.iloc[zero_idx:, self.colfh]-self.rn/2).idxmin()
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
            fig,ax=self.shows(indices, self.colf, self.colfh)
            for idx in indices:
                tempdata = self.ds.loc[idx, self.data_key].data
                hcpidx = self.ds.loc[idx, 'hcp']
                hcnidx = self.ds.loc[idx, 'hcn']
                ax.plot(tempdata.iloc[hcpidx, self.colf], tempdata.iloc[hcpidx, self.colfh], ls='', marker='x', ms=5, mec='purple')
                ax.plot(tempdata.iloc[hcnidx, self.colf], tempdata.iloc[hcnidx, self.colfh], ls='', marker='x', ms=5, mec='purple')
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
            filename_infos = self.data_set.loc[idx, 'filename'].split('_')
            voltage_info = self.data_set.loc[idx, self.data_key].columns.loc[self.colfh, 'short'].split('_')[-1]
            filename = '_'.join(['Hc',filename_infos[3],'V'+voltage_info,filename_infos[-2],filename_infos[-1]])
            tempdata = self.data_set.loc[idx, self.data_key].data
            temphcs = tempdata.iloc[[self.data_set.loc[idx, 'hcp'], self.data_set.loc[idx, 'hcn']],:]
            temphcs = RawData(temphcs)
            newname = filename+'.dat'
            temphcs.export_data(temppath, newname)

    def examine_rn(self, row, rn=None):
        if rn is None:
            rn = self.rn
        fig,ax = self.show(row, self.colf, self.colfh)
        ax.axhline(y=rn, color='red')