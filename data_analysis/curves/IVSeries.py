from data_analysis.basic import DataSet
from data_analysis.general import make_colors, check_iter, axes_default

class IVSeries(DataSet):
    """
    1. set_columns()
    2. extract_infos()
    3. auto_miscs()
    4. plot_all()
    5. plot_individuals()
    """
    _base_map = {
        'current':{
            'other': 'temperature',
            'unit': 'A',
        },
        'temperature':{
            'other': 'field',
            'unit': 'K',
        },
        'field':{
            'other': 'field',
            'unit': 'T',
        }
    }

    def __init__(self, data_set, picpath, base='field') -> None:
        super().__init__(data_set)
        self._picpath = picpath
        self._meta['base'] = base
        self._check_base()
        self._base_idx = 0
    
    def _check_base(self):
        if self._meta['base'] not in IVSeries._base_map.keys():
            raise KeyError("SecondHarmonic class currently supports only 'current' and 'temperature' as base")
    
    def set_columns(self, col_current, col_voltages: int|list):
        self._colc = col_current
        self._colvs = check_iter(col_voltages)

    def extract_infos(self):
        match self._meta['base']:
            case 'temperature': 
                self.get_info(self._meta['base'],-1,start=1)
            case 'field':  
                self.get_info(self._meta['base'],-1,start=1)
        self._base_idx = self.ds.columns.get_loc(self._meta['base'])
        self.sort(self.base_idx)
    
    @property
    def base_idx(self):
        return self._base_idx

    @base_idx.setter
    def base_idx(self, idx: int):
        if idx not in range(len(self.ds.columns)):
            raise IndexError(f'{idx} is not in the range of the columns numbers!')
        else:
            self._base_idx = idx

    def auto_miscs(self, gen_label=True, create_labels=True, rescale=True, **kwargs):
        if gen_label:
            self.batch_set(self.data_set.index, 'gen_label',self._colvs, prefix='V')
        if create_labels:
            self.create_labels(self.base_idx, infosuffix=IVSeries._base_map[self._meta['base']]['unit'])
        if rescale:
            self.batch_set(self.data_set.index, 'auto_scale', self._colc)
            unit=kwargs.get('unit')
            if unit is None:
                unit = 'm'
            self.batch_set(self.data_set.index, 'rescale', self._colvs, unit)
    
    def plot_all(self, picname, voltage_column: int):
        picname = picname
        self.set_colors()
        fig,ax=self.shows(self.data_set.index, self._colc, voltage_column, 'iv')
        ax.legend()
        self.save_fig(self._picpath, picname)
    
    def plot_individuals(self, picname_prefix):
        curs = [self._colc for idx in self._colvs]
        #print(curs)
        for idx in self.data_set.index:
            fig,ax=self.show(idx, curs, self._colvs, 'iv')
            ax.legend(frameon=False)
            picname=picname_prefix+'_'+str(self.ds.loc[idx,'label'])
            self.save_fig(self._picpath, picname)
    