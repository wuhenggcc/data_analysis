import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from data_analysis.basic import RawData, DataSet
from data_analysis.general import (axes_default, check_iter)
from data_analysis.quantity import PhysNum

class PeakSeries(DataSet):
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
    _label_map = {
        'ylabel': {
            'Hc': 'B_\mathrm{c}',
            'Hc_p': 'B_\mathrm{c+}',
            'Hc1_p': 'B_\mathrm{c1+}',
            'Hc_n': 'B_\mathrm{c-}',
            'Hc1_n': 'B_\mathrm{c1-}',
            'Ic': 'I_\mathrm{c}',
            'Ic_p': 'I_\mathrm{c+}',
            'Ic_n': 'I_\mathrm{c-}',
        },
        'xlabel': {
            'Hc': 'B',
            'Hc1': 'B',
            'Ic': 'I',
        }
    }
    _markers = ['s', 'o', 'd', '^', 'v', '<', '>', 'p', '*', 'h', 'H', 'P', 'X']

    def __init__(self, data_set, type) -> None:
        DataSet.__init__(self, data_set)
        self.type = type
        try:
            temp = ['' for idx in self.data_set.index]
            self.data_set.insert(len(self.data_set.columns), 'peak', temp)
        except ValueError:
            pass
        for idx in self.data_set.index:
            self.get_two_peaks(idx)
        self.data_set = self.data_set.drop('data_set', axis=1)
        self.data_key = 'peak'
        #self.data_set=self.data_set.rename(columns={'filedir':'filename'})
        self.sort(0)

    @classmethod
    def from_inventory(cls, peak_inventory, type):
        """filedir = os.getcwd()
        if type.startswith('Hc'):
            subdir = 'extracted_Hc'
        elif type == 'Ic':
            subdir = 'extracted_peaks'
        filedir = os.path.join(filedir, subdir)"""
        try:
            temp = ['' for idx in peak_inventory.inventory.index]
            peak_inventory.inventory.insert(len(peak_inventory.inventory.columns), 'data_set', temp)
        except ValueError:
            pass
        for idx in peak_inventory.inventory.index:
            peak_inventory.inventory.loc[idx,'data_set'] = DataSet.from_filepath(peak_inventory.inventory.loc[idx, 'filedir'])
        return cls(peak_inventory.inventory, type)

    def get_peaks(self, count):
        """This method only works while there're a positive current and
            a negative current in each files.
        """
        peaks = {}
        data_set_type = self.data_set.loc[count, 'subtype']
        tempdata = self.data_set.loc[count, 'data_set']
        if data_set_type == 'IVH':
            peak_key = ['set_', 'curr']
            tempdata.base = 'field'
        elif data_set_type == 'IVT':
            peak_key = ['set_', 'curr']
            tempdata.base = 'temperature'
        elif data_set_type == 'RHT':
            peak_key = 'field'
            tempdata.base = 'temperature'
        elif data_set_type == 'RHI':
            peak_key = 'field'
            tempdata.base = 'current'
        match tempdata.base:
            case 'temperature': 
                tempdata.get_info(tempdata.base,-1,start=1)
            case 'field':
                tempdata.get_info(tempdata.base,-1,start=1)
            case 'current':
                tempdata.get_info(tempdata.base,-1,start=1)
        tempdata.sort(tempdata.base)
        tempbase = tempdata.base
        tempunit = tempdata._meta['units'][tempdata.base]
        peaks[f"{tempbase} ({tempunit})"] = [item.rvalue for item in tempdata.ds.loc[:,tempdata.base]]
        pyy = []
        nyy = []
        for idx in tempdata.ds.index:
            coly = self._get_column_index(tempdata.ds.loc[idx, 'data'].columns['short'], peak_key)
            currents = tempdata.ds.loc[idx, tempdata.data_key].data.iloc[:,coly]
            current_unit = str(tempdata.ds.loc[idx,tempdata.data_key].columns.loc[coly, 'unit'])
            if currents.empty:
                pyy.append(0)
                nyy.append(0)
            elif len(currents.index) == 2:
                if currents[0] > currents[1]:
                    pyy.append(currents[0])
                    nyy.append(currents[1])
                else:
                    pyy.append(currents[1])
                    nyy.append(currents[0])
                """
                for current in currents:
                    if current >0:
                        pyy.append(current)
                    else:
                        nyy.append(current)
                """
            else:
                print(str(count)+': '+str(tempdata.ds.loc[idx, tempdata.base])+' has unexpected critical points!')
        peaks[f'positive ({current_unit})'] = pyy
        peaks[f'negative ({current_unit})'] = nyy
        #print(peaks)
        peaks = pd.DataFrame.from_dict(peaks, orient='index').T
        if peaks.isnull().values.any():
            print(str(count)+': '+'Error! Wrong reading data!!')
        peaks[f'abs_negative ({current_unit})'] = -peaks[f'negative ({current_unit})']
        ### efficiency means (Ic+ - |Ic-|)/(Ic+ + |Ic-|)
        peaks['efficiency (a.u.)'] = (peaks.iloc[:,1]-peaks.iloc[:,3])/(peaks.iloc[:,1]+peaks.iloc[:,3])*100
        peaks[f'delta ({current_unit})'] = abs(peaks.iloc[:,1]-peaks.iloc[:,3])
        peaks = RawData(peaks)
        #print(peaks)
        #peaks.auto_scale([0,1,2,3])
        #peaks.set_label(1,f"${critical_positive}$")
        peaks.set_label(1,f"${PeakSeries._label_map['ylabel'][self.type+'_p']}$")
        peaks.set_label(2,f"${PeakSeries._label_map['ylabel'][self.type+'_n']}$")
        peaks.set_label(3,f"$|{PeakSeries._label_map['ylabel'][self.type+'_n']}|$")
        self.data_set.loc[count, 'peak'] = peaks

    def _get_column_index(self, title_infos, tags):
        tags = check_iter(tags)
        for idx, title_info in enumerate(title_infos):
            if all(tag in title_info for tag in tags):
                return idx

    def set_ignores(self, row, base_values):
        xignores = check_iter(base_values)
        self.ignores = []
        peaks = self.data_set.loc[row, 'peak']
        for idx in peaks.data.index:
            if peaks.data.iloc[idx,0] in xignores:
                self.ignores.append(False)
            else:
                self.ignores.append(True)

    def plot_cxy(self, row, ignore=False, **kwargs):
        if ignore:
            ignore = self.ignores
        else:
            ignore = None
        peaks = self.data_set.loc[row, 'peak']
        self.fig,ax=peaks.show([0,0],[1,3],ls='',marker='.',colors=['orange','green'], ignore=ignore, **kwargs)
        ax.legend(fontsize=11)
        peaks.set_axis_labels(ax,0,1, ylabel=f"{PeakSeries._label_map['ylabel'][self.type]}")
        return self.fig, ax

    def plot_eff(self, row, ignore=False, **kwargs):
        if ignore:
            ignore = self.ignores
        else:
            ignore = None
        self.batch_set(row, 'auto_scale', 0)
        peaks = self.data_set.loc[row, 'peak']
        self.fig,ax=peaks.show(0,4,'iv',ls='',marker='.',ignore=ignore)
        peaks.set_axis_labels(ax,0,4, ylabel='\eta',yunit='\%')
        return self.fig,ax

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
    
    def plot_icp(self, datatype, leads, autolabels=True, **kwargs):
        """
        datatype can be 's', 'm', 'sm', 'r' stand for 'source', 'measure', 'source measure' and 'rows', respectively.
        - 'source' and 'measure': leads are 2-char strings, can be '14', '23'...
        - 'source measue': leads are 4-char strings, can be '1423', '1c67'...
        - 'rows': leads are rows.
        """
        rows = self._rows_from_leads(datatype, leads)
        if autolabels:
            self.create_labels(['source', 'measure'],self.ds.index,infoprefix=['I','V'])
        self.fig, ax = self._uni_plot(rows, 1, **kwargs)
        self.set_axis_labels(ax,rows[-1],0,1,ylabel=f"{PeakSeries._label_map['ylabel'][self.type+'_p']}")
        self.show_legend(ax, handlelength=0.5, frameon=True)
        return self.fig, ax

    def plot_icn(self, datatype, leads, autolabels=True, **kwargs):
        """
        datatype can be 's', 'm', 'sm', 'r' stand for 'source', 'measure', 'source measure' and 'rows', respectively.
        - 'source' and 'measure': leads are 2-char strings, can be '14', '23'...
        - 'source measue': leads are 4-char strings, can be '1423', '1c67'...
        - 'rows': leads are rows.
        """
        rows = self._rows_from_leads(datatype, leads)
        if autolabels:
            self.create_labels(['source', 'measure'],self.ds.index,infoprefix=['I','V'])
        self.fig, ax = self._uni_plot(rows, 2, **kwargs)
        self.set_axis_labels(ax,rows[-1],0,2,ylabel=f"{PeakSeries._label_map['ylabel'][self.type+'_n']}")
        return self.fig, ax

    def plot_effs(self, datatype, leads, autolabels=True, **kwargs):
        """
        datatype can be 's', 'm', 'sm', 'r' stand for 'source', 'measure', 'source measure' and 'rows', respectively.
        - 'source' and 'measure': leads are 2-char strings, can be '14', '23'...
        - 'source measue': leads are 4-char strings, can be '1423', '1c67'...
        - 'rows': leads are rows.
        """
        rows = self._rows_from_leads(datatype, leads)
        if autolabels:
            self.create_labels(['source', 'measure'],self.ds.index,infoprefix=['I','V'])
        self.fig, ax = self._uni_plot(rows, 4, plottype='iv', **kwargs)
        self.set_axis_labels(ax,rows[-1],0,4, ylabel='\eta',yunit='\%')
        self.show_legend(ax, handlelength=0.5, frameon=True)
        return self.fig, ax
    
    def _uni_plot(self, rows, col, **kwargs):
        self.aligned_rescale(rows, 0)
        self.aligned_rescale(rows, col)
        self.create_colors(rows)
        self.fig, ax =self.shows(rows, 0, col, ls='', markers=PeakSeries._markers, **kwargs)
        self.show_legend(ax, handlelength=0.2)
        return self.fig, ax

    def aligned_rescale(self, rows, cols):
        rows = check_iter(rows)
        cols = check_iter(cols)
        tempmax = []
        for row in rows:
            for col in cols:
                tempvalue = self.ds.loc[row, self.data_key].data.iloc[:,col].abs().max()
                tempunit = self.ds.loc[row, self.data_key].columns.loc[col,'unit']
                tempmax.append(PhysNum(tempvalue, tempunit.scale))
        #print(tempmax)
        temp = max(tempmax)
        temp.auto_scale()
        new_scale = str(temp.scale)
        #print(new_scale)
        for row in rows:
            for col in cols:
                #print(row, col)
                self.batch_set(row, 'rescale', col, new_scale)
    
    def auto_plot(self):
        for idx in self.ds.index:
            subtype = self.ds.loc[idx, 'subtype']
            picpath = f"{subtype}_peak_pics"
            self.aligned_rescale(idx, [1,2,3])
            self.batch_set(idx, 'auto_scale', 0)
            self.plot_cxy(idx)
            self.save_fig(picpath, 'Ic_'+'_'.join(self.ds.loc[idx,'filename'].split('_')[2:]))
            self.plot_eff(idx)
            self.save_fig(picpath, 'Eff_'+'_'.join(self.ds.loc[idx,'filename'].split('_')[2:]))
    
    def _search_sources(self, sources):
        return self._search_labels(sources, keys=['source'])

    def _search_measures(self, measures):
        return self._search_labels(measures, keys=['measure'])

    def _search_source_measure(self, srcmsrs):
        """
        srcmsrs stands for 'sources and measures', taking the form as
        '1423', meaning source is 14 and measure is 23.
        """
        results=[]
        srcmsrs = check_iter(srcmsrs)
        for srcmsr in srcmsrs:
            roughresults = self._search_labels(srcmsr[:2], keys='source')
            results += self._search_labels(srcmsr[2:], keys='measure', rows=roughresults)
        return results

    def _rows_from_leads(self, datatype, leads):
        if datatype == 's':
            rows = self._search_sources(leads)
        elif datatype == 'm':
            rows = self._search_measures(leads)
        elif datatype == 'sm':
            rows = self._search_source_measure(leads)
        elif datatype == 'r':
            rows = check_iter(leads)
        else:
            raise ValueError(r"datatype can only be 's', 'm', 'sm' or 'r', stand for 'source', 'measure', 'source measure' and 'rows', respectively.")
        return rows
    
    def get_two_peaks(self, count):
        peaks = {}
        data_set_type = self.data_set.loc[count, 'subtype']
        tempdata = self.data_set.loc[count, 'data_set']
        if data_set_type == 'IVH':
            peak_key = ['set_', 'curr']
            tempdata.base = 'field'
        elif data_set_type == 'IVT':
            peak_key = ['set_', 'curr']
            tempdata.base = 'temperature'
        elif data_set_type == 'RHT':
            peak_key = 'field'
            tempdata.base = 'temperature'
        elif data_set_type == 'RHI':
            peak_key = 'field'
            tempdata.base = 'current'
        match tempdata.base:
            case 'temperature': 
                tempdata.get_info(tempdata.base,-1,start=1)
            case 'field':
                tempdata.get_info(tempdata.base,-1,start=1)
            case 'current':
                tempdata.get_info(tempdata.base,-1,start=1)
        tempdata.sort(tempdata.base)
        tempbase = tempdata.base
        tempunit = tempdata._meta['units'][tempdata.base]
        peaks[f"{tempbase} ({tempunit})"] = [item.rvalue for item in tempdata.ds.loc[:,tempdata.base]]
        pyy = []
        nyy = []
        for idx in tempdata.ds.index:
            coly = self._get_column_index(tempdata.ds.loc[idx, 'data'].columns['short'], peak_key)
            peakdata = tempdata.ds.loc[idx, tempdata.data_key].data
            current_unit = str(tempdata.ds.loc[idx,tempdata.data_key].columns.loc[coly, 'unit'])
            #print(len(peakdata.index))
            if peakdata.empty:
                pyy.append(np.nan)
                nyy.append(np.nan)
            elif len(peakdata.index) == 2:
                if (peakdata.iloc[0,coly] > 0) and (peakdata.iloc[1,coly] <0):
                    pyy.append(peakdata.iloc[0,coly])
                    nyy.append(peakdata.iloc[1,coly])
                elif (peakdata.iloc[0,coly] < 0) and (peakdata.iloc[1,coly] > 0):
                    pyy.append(peakdata.iloc[1,coly])
                    nyy.append(peakdata.iloc[0,coly])
                else:
                    pyy.append(np.nan)
                    nyy.append(np.nan)
            else:
                ppeakdata = peakdata.loc[peakdata.iloc[:,coly]>0]
                npeakdata = peakdata.loc[peakdata.iloc[:,coly]<0]
                #print(ppeakdata, npeakdata)
                try:
                    pmaxidx = ppeakdata.loc[:,'prominences (a.u.)'].abs().idxmax()
                    nmaxidx = npeakdata.loc[:,'prominences (a.u.)'].abs().idxmax()
                    #print(pmaxidx, nmaxidx)
                    pyy.append(peakdata.iloc[pmaxidx,coly])
                    nyy.append(peakdata.iloc[nmaxidx,coly])
                except (ValueError, KeyError) as e:
                    print(idx, e)
                    pyy.append(np.nan)
                    nyy.append(np.nan)
                #print(ppeakdata)
                #print(tempdata.ds.loc[idx, tempdata.base], pmaxpeakdata)
                #print(str(count)+': '+str(tempdata.ds.loc[idx, tempdata.base])+' has unexpected critical points!')
        peaks[f'positive ({current_unit})'] = pyy
        peaks[f'negative ({current_unit})'] = nyy
        #print(peaks)
        peaks = pd.DataFrame.from_dict(peaks, orient='index').T
        if peaks.isnull().values.any():
            print(str(count)+': '+'Error! Wrong reading data!!')
        # the negative sign for getting the absolute values is essential! don't use abs()
        peaks[f'abs_negative ({current_unit})'] = -peaks[f'negative ({current_unit})']
        ### efficiency means (Ic+ - |Ic-|)/(Ic+ + |Ic-|)
        peaks['efficiency (a.u.)'] = (peaks.iloc[:,1]-peaks.iloc[:,3])/(peaks.iloc[:,1]+peaks.iloc[:,3])*100
        peaks[f'delta ({current_unit})'] = abs(peaks.iloc[:,1]-peaks.iloc[:,3])
        peaks = RawData(peaks)
        #peaks.auto_scale([0,1,2,3])
        #peaks.set_label(1,f"${critical_positive}$")
        peaks.set_label(1,f"${PeakSeries._label_map['ylabel'][self.type+'_p']}$")
        peaks.set_label(2,f"${PeakSeries._label_map['ylabel'][self.type+'_n']}$")
        peaks.set_label(3,f"$|{PeakSeries._label_map['ylabel'][self.type+'_n']}|$")
        self.data_set.loc[count, 'peak'] = peaks
    