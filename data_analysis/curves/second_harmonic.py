from data_analysis.basic import DataSet

class SecondHarmonic(DataSet):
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
        if self._meta['base'] not in SecondHarmonic._base_map.keys():
            raise KeyError("SecondHarmonic class currently supports only 'current' and 'temperature' as base")
    
    def set_res_columns(self, col_field, col_first_harmonic, col_second_harmonic_x, col_second_harmonic_y):
        self._colf = col_field
        self._colfh = col_first_harmonic
        self._colshx = col_second_harmonic_x
        self._colshy = col_second_harmonic_y

    @property
    def colf(self):
        return self._colf

    @property
    def colfh(self):
        return self._colfh
    
    @property
    def colshx(self):
        return self._colshx

    @property
    def colshy(self):
        return self._colshy

    def extract_infos(self, base=True, field=True):
        if base:
            match self._meta['base']:
                case 'temperature': 
                    self.get_info(self._meta['base'],-2,start=1)
                case 'current':  
                    self.get_info(self._meta['base'],-2)
        if field:
            self.get_info('field',-1,start=1)
            self.ds['fdir'] = ''
            self.ds.loc[self.ds['field']>0,'fdir']='up'
            self.ds.loc[self.ds['field']<0,'fdir']='down'
            self.sort([2,4])
            self.base_idx = self.ds.columns.get_loc(self._meta['base'])
            self.field_idx = self.ds.columns.get_loc('field')
            self.fdir_idx= self.ds.columns.get_loc('fdir')

    def cal_fhsh(self, current=None):
        if current is None:
            VarC = True
        else:
            VarC = False
        for idx in self.ds.index:
            if VarC:
                current = self.ds.loc[idx,'current'].rvalue
            #print(idx, current)
            self.cal_res(idx, self._colfh, current, key='res', label='FH')
            self.cal_res(idx, self._colshx, current, key='shx', label='SH_x')
            self.cal_res(idx, self._colshy, current, key='shy', label='SH_y')
        residx = self.ds.loc[0,self.data_key].columns[self.ds.loc[0,self.data_key].columns['full']=='res'].index.item()
        shxidx = self.ds.loc[0,self.data_key].columns[self.ds.loc[0,self.data_key].columns['full']=='shx'].index.item()
        shyidx = self.ds.loc[0,self.data_key].columns[self.ds.loc[0,self.data_key].columns['full']=='shy'].index.item()
        self._colfh = residx
        self._colshx = shxidx
        self._colshy = shyidx

    def plot_all(self, fdir, picname_prefix):
        """pic = 'up' or 'down'
        picname = picname_prefix_fdir"""
        self.create_labels(self.base_idx, infosuffix=SecondHarmonic._base_map[self._meta['base']]['unit'])
        picname = 'RH_'+picname_prefix+'_'+fdir
        if fdir == 'up':
            indices = self.ds.loc[self.ds['fdir']=='up'].index
        elif fdir == 'down':
            indices = self.ds.loc[self.ds['fdir']=='down'].index
        #print(indices)
        self.set_colors(nums=indices.shape[0])
        fig,ax=self.shows(indices,self._colf,self._colfh)
        ax.legend()
        self.save_fig(self._picpath, picname)

    def plot_updown(self, picname_prefix):
        self.create_labels([self.base_idx,self.fdir_idx],infosuffix=[SecondHarmonic._base_map[self._meta['base']]['unit'],''])
        for idx in range(0,self.ds.index.shape[0],2):
            fig,ax=self.shows([idx,idx+1],self._colf,self._colfh,colors=['orange','green'])
            ax.legend(frameon=False)
            picname='RHud_'+picname_prefix+'_'+str(self.ds.loc[idx, self._meta['base']])+SecondHarmonic._base_map[self._meta['base']]['unit']
            self.save_fig(self._picpath, picname)

    def plot_shxy(self, picname_prefix):
        self.create_labels([self.base_idx,self.fdir_idx],infosuffix=[SecondHarmonic._base_map[self._meta['base']]['unit'],''])
        for idx in range(self.ds.index.shape[0]):
            fig,ax=self.show(idx,[self._colf,self._colf],[self._colshy,self._colshx],ls='',marker='.')
            ax.legend(frameon=False)
            picname='SHxy_'+picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)

    def plot_fhsh(self, picname_prefix):
        self.create_labels([self.base_idx,self.fdir_idx],infosuffix=[SecondHarmonic._base_map[self._meta['base']]['unit'],''])
        for idx in range(self.ds.index.shape[0]):
            fig,ax=self.show(idx,self._colf,self._colfh)
            ax2 = self.add_twin(ax, idx,self._colf,self._colshy,ls='',marker='.',color='purple')
            ax2.legend(loc='lower right')
            ax.legend(loc='lower left')
            picname='FHSH_'+picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)