from data_analysis.basic import DataSet
from data_analysis.general import NATURE_DOUBLE_COLUMN_FIGSIZE

class LPRH(DataSet):
    """
    1. set_columns()
    2. extract_infos()
    3. cal_res()

    """
    _base_map = {
        'current':{
            'unit': 'A'
        },
        'temperature':{
            'unit': 'K'
        }
    }

    def __init__(self, data_set, picpath) -> None:
        super().__init__(data_set)
        self._picpath = picpath
    
    def set_columns(self, colf, colt, colx):
        self._colf = colf
        self._colt = colt
        self._colx = colx
    
    @property
    def colf(self):
        return self._colf

    @property
    def colt(self):
        return self._colt
    
    @property
    def colx(self):
        return self._colx

    def extract_infos(self):
        self.get_info('temperature',-2,start=1)
        self.get_info('field',-1,start=1)
        self.ds['fdir'] = ''
        self.ds.loc[self.ds['field']>0,'fdir']='up'
        self.ds.loc[self.ds['field']<0,'fdir']='down'
        self.sort([2,4])
        self.temperature_idx = self.ds.columns.get_loc('temperature')
        self.field_idx = self.ds.columns.get_loc('field')
        self.fdir_idx= self.ds.columns.get_loc('fdir')

    def cal_res(self, current):
        rows = range(self.ds.shape[0])
        colv = self._colx
        super().cal_res(rows, colv, current)
        residx = self.ds.iloc[0,1].columns[self.ds.iloc[0,1].columns['short']=='res'].index.item()
        self._colx = residx
        self.batch_set(range(self.ds.shape[0]), 'auto_scale', [self._colf, self._colx])

    def plot_updown(self, picname_prefix):
        self.create_labels([self.temperature_idx,self.fdir_idx],infosuffix=['K',''])
        for idx in range(0,self.ds.index.shape[0],2):
            fig,ax=self.shows([idx,idx+1],self._colf,self._colx,colors=['orange','green'])
            ax.legend(frameon=False)
            picname=picname_prefix+'_'+str(self.ds.loc[idx,'temperature'])+'K'
            self.save_fig(self._picpath, picname)
    
    def plot_rth(self, picname_prefix):
        self.create_labels([self.temperature_idx,self.fdir_idx],infosuffix=['K',''])
        for idx in range(self.ds.index.shape[0]):
            fig , ax = self.shows(idx, self._colf, self._colx,colors='blue')
            ax.legend(frameon=False)
            ax2 = self.add_twin(ax,idx,self._colf,self._colt,color='darkgrey')
            picname = picname_prefix+'_'+str(self.ds.iloc[idx,5])
            self.save_fig(self._picpath, picname)

    def plot_all(self, fdir, picname_prefix):
        """pic = 'up' or 'down'
        picname = picname_prefix_fdir"""
        self.create_labels(self.temperature_idx, infosuffix='K')
        picname = picname_prefix+'_'+fdir
        if fdir == 'up':
            indices = self.ds.loc[self.ds['fdir']=='up'].index
        elif fdir == 'down':
            indices = self.ds.loc[self.ds['fdir']=='down'].index
        #print(indices)
        self.set_colors(nums=indices.shape[0])
        fig,ax=self.shows(indices,self._colf,self._colx)
        fig.set_size_inches(*NATURE_DOUBLE_COLUMN_FIGSIZE)
        ax.legend(frameon=False)
        self.save_fig(self._picpath, picname)
        return fig, ax
