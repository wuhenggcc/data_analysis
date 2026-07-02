import pandas as pd
import numpy as np
import os
import sys
from scipy import signal
import matplotlib.pyplot as plt
from matplotlib import cm

from data_analysis.general import (axes_default, check_iter, linear_fit, publication_subplots)
from data_analysis.basic import RawData
from data_analysis.quantity import PhysNum, PhysVar, PhysUnit, Scale


class PeakFinder():
    """
    1. set_columns()
    2. set corresponding peak finder parameters
    3. peak_finder()
    4. examine_peaks()
    5. export_peaks()
    """

    def __init__(self, mapping_data, dvdionly=False, data_key=None) -> None:
        self.mpdata = mapping_data
        self.dvdionly = dvdionly
        self.data_key = mapping_data.mapping_data_key if data_key is None else data_key
        self._check_mpdata()
        #self.init_mapping_data(measure)
        self.test_single = True
        self.init_scipy_find_peaks_parameters()
        self.init_linearfit_parameters()
    
    def _check_mpdata(self):
        if self.data_key not in self.mpdata.data_set.columns:
            raise TypeError(
                f'Unsupported MappingData: {self.data_key} is not prepared. '
                'Call mapping.prepare() first.'
            )
        else:
            self.mpdata.data_set['peaks'] = ''
    
    def init_mapping_data(self, measure):
        self.mpdata.measure = measure
        self.mpdata.prepare(result_data_key=self.data_key)

    def reset_peaks(self):
        self.mpdata.data_set['peaks'] = ''
    
    """
    def set_columns(self, col_diffv):
        self._coldv = col_diffv
        if not self.dvdionly:
            self._colv = int(self.mpdata.ds.loc[0,self.mpdata.data_key].columns.loc[self._coldv, 'full'][1])
    """

    def get_index(self, xvalue):
        xtemp = self.mpdata.ds.iloc[:,self.mpdata._base_idx]
        return (xtemp-xvalue).abs().argsort()[0]

    def set_test_single(self, test_single:bool=True, test_indice=None):
        self.test_single = test_single
        if test_indice is None:
            self.test_idx = 0
        else:
            self.test_idx = check_iter(test_indice)
    
    def init_linearfit_parameters(self):
        self.num = 2
        self.distance = 2
        self.threshold_max = np.inf
        self.threshold_min = 0
        self.peak_height = 0
        self.peak_xmin = -np.inf
        self.peak_xmax = np.inf
    
    def init_scipy_find_peaks_parameters(self):
        self.height=None
        self.threshold=None
        self.distance=None
        self.prominence=10
        self.width=None
        self.wlen=None
        self.rel_height=0.5
        self.plateau_size=None

    def extract_peaks(self, method='scipy', rows=None, **kwargs):
        self.temppeakprops = []
        match method:
            case 'scipy':
                print("If the results are not good enough, try to play with the parameter self.prominence.")
                func = self.scipy_find_peaks
            case 'linearfit':
                func = self.linearfit_find_peaks
            case _:
                raise KeyError('Only support keywords: scipy and linearfit.')
        if rows is None:
            indices = check_iter(self.mpdata.data_set.index)
        else:
            indices = check_iter(rows)
        for idx in indices:
            temppeaks, temppeakprop = func(idx, **kwargs)
            prepared = self.mpdata.ds.loc[idx, self.data_key]
            tempdata = prepared.take_rows(temppeaks)
            for key in temppeakprop:
                tempdata.data.insert(
                    len(tempdata.data.columns), key+' (a.u.)', temppeakprop[key]
                )
                tempdata.update_columns()
            #print(tempdata)
            self.mpdata.ds.loc[idx,'peaks'] = tempdata
            self.temppeakprops.append(temppeakprop)
        
    def examine_peaks(self, rows=None, single=False, mode='iv'):
        """
        rows: default all. It indicates which rows want to examine.
        single: default False. It indicates show the peaks in a single \
                IV plot (if True) or in the mapping plot (if False).
        mode: default 'iv'. It only works when single is True. \
              'iv' means show peaks on the IV curve.
              'dvdi' means show peaks on the dV/dI vs I curve.
        """
        if rows is None:
            indices = check_iter(self.mpdata.data_set.index)
        else:
            indices = check_iter(rows)
        if single:
            for idx in indices:
                fig,ax = publication_subplots()
                tempdata = self.mpdata.ds.loc[idx, self.data_key]
                source_col = self.mpdata._source_col(idx, tempdata)
                xx = tempdata.data.iloc[:, source_col]
                match mode:
                    case 'iv':
                        colv = self.mpdata._search_measure(idx, data_key=self.data_key)[1]
                        yy = tempdata.data.iloc[:, colv]
                        pyy = self.mpdata.ds.loc[idx,'peaks'].data.iloc[:, colv]
                    case 'dvdi':
                        coldv = self.mpdata._search_measure(idx, data_key=self.data_key)[2]
                        yy = tempdata.data.iloc[:, coldv]
                        pyy = self.mpdata.ds.loc[idx,'peaks'].data.iloc[:, coldv]
                    case _:
                        raise ValueError("mode should be 'iv' or 'dvdi'.")
                ax.plot(xx, yy)
                if 'filename' in self.mpdata.ds.columns:
                    ax.set_title(self.mpdata.ds.loc[idx,'filename'])
                pxx = self.mpdata.ds.loc[idx,'peaks'].data.iloc[:, source_col]
                ax.plot(pxx,pyy,ls='',marker='x',ms=10,mec='darkorange')
        else:
            fig,ax,axcb = self.mpdata.plot_map(
                self.mpdata.measure,
                quantity='dvdi',
                data_key=self.data_key,
            )
            for idx in indices:
                tempdata = self.mpdata.ds.loc[idx,'peaks']
                tempx = self.mpdata.data_set.loc[idx,self.mpdata.base]
                if isinstance(tempdata, RawData):
                    source_col = self.mpdata._source_col(idx, tempdata)
                    xx = [tempx for item in tempdata.data.iloc[:, source_col]]
                    yy = tempdata.data.iloc[:, source_col]
                    ax.plot(xx,yy,ls='',marker='x',ms=10,mec='lightgreen')
            return fig, ax, axcb

    def scipy_find_peaks(self, idx):
        tempdata = self.mpdata.data_set.loc[idx, self.data_key]
        coly = self.mpdata._search_measure(idx, data_key=self.data_key)[2]
        peaks, props = signal.find_peaks(tempdata.data.iloc[:,coly], self.height, self.threshold,\
                                   self.distance, self.prominence, self.width, self.wlen,\
                                   self.rel_height, self.plateau_size)
        return peaks, props

    def linearfit_find_peaks(self, index, TEST_SINGLE=True,\
                showax2=True, showax3=False, peak_xmin=-np.inf, peak_xmax=np.inf):
        forpeaks = {}
        forpeaks['a'] = []
        forpeaks['b'] = []
        loc = []
        tempdata = self.mpdata.data_set.loc[index, self.data_key]
        for idx in tempdata.data.index[:-self.num-1]:
            x = tempdata.data.iloc[idx:idx+self.num, self.mpdata._colc]
            y = tempdata.data.iloc[idx:idx+self.num, self._coldv]
            #print(x, y)
            ta, tb = linear_fit(x, y)
            forpeaks['a'].append(ta)
            forpeaks['b'].append(tb)
        
        forpeaks['I'] = tempdata.data.iloc[:-self.num-1, self.mpdata._colc]
        forpeaks['dR'] = tempdata.data.iloc[:-self.num-1, self._coldv]
        forpeaks = pd.DataFrame(forpeaks)
        return forpeaks
        """
        for i in range(1, len(b)):
            if (datas['I'][i] > peak_xmax) or (datas['I'][i] < peak_xmin):
                continue
            if is_peak(i, b, distance, threshold_max, threshold_min):
                #print(i)
                peak_locate(i, distance, datas, loc, peak_height, b, threshold_min)
                #print("ture peak: "+str(loc[-1]))
        if len(loc):
            for i in range(len(loc)):
                peaks['filename'].append(filename)
                peaks['I'].append(datas['I'][loc[i]])
                peaks['B'].append(datas['B'][loc[i]])
                peaks['V'].append(datas['V'][loc[i]])
                peaks['dR'].append(datas['dR'][loc[i]])
        else:
            peaks['filename'].append(filename)
            peaks['I'].append('None')
            peaks['B'].append('None')
            peaks['V'].append('None')
            peaks['dR'].append('None')

        if TEST_SINGLE:
            fig , ax1 = publication_subplots()
            ax1.axhline(y=0, color='grey', ls='--')
            #plt.plot(datas['V'][:1-num], b, color='b', marker='x', label='slope',alpha=0.5)
            if showax2:
                ax2=ax1.twinx()
                ax2.plot(datas['I'], datas['dR'], color='b', marker = 'o', label='dV/dI',alpha=0.5)
            if showax3:
                ax3=ax1.twinx()
                ax3.plot(datas['I'][:1-num], b, color='b', marker='x',ms=2, label='d2V/dI2', alpha=0.3)
            ax1.plot(datas['I'], datas['V'], color='green', marker='+', label='IV',alpha=0.5)
            for i in range(len(loc)):
                if showax2:
                    ax2.plot(datas['I'][loc[i]], datas['dR'][loc[i]], 'purple', ls='', marker='d')
                #if showax3:
                    #ax3.plot(datas['I'][loc[i]], b[loc[i]],'purple', ls='', marker='s')
                ax1.plot(datas['I'][loc[i]], datas['V'][loc[i]], 'orange', ls='', marker='d')
            ax1.legend(loc='best')
            if showax2:
                ax2.legend(loc='best')
            if showax3:
                ax3.legend(loc='best')
            plt.title(filename[:-4])
            #ax1.set_ylim(-0.001,0.001)"""

    def is_peak(self, i, b, distance, threshold_max, threshold_min):
        if b[i]*b[i-1] < 0:
            bmax = max(b[i],b[i-1])
            bmin = min(b[i],b[i-1])
            for j in range(i-distance, i+distance+1):
                if j >= len(b) or j < 0:
                    continue
                if b[j] > bmax:
                    bmax = b[j]
                if b[j] < bmin:
                    bmin = b[j]
            if (bmax - bmin) > threshold_min and (bmax - bmin) < threshold_max:
                if bmax > threshold_min/10 and bmin < -threshold_min/10:
                    #print(bmax, bmin, bmax-bmin)
                    return True
            else:
                return False
        else:
            return False

    def peak_locate(self, i, distance, datas, loc, peak_height, b, threshold_min):
        temp = i
        for j in range(i-distance, i+distance+1):
            if j < 0 or j >= len(b):
                continue
            if datas['dR'][j] > datas['dR'][temp]:
                temp = j
        if temp != (i-distance) and temp != (i+distance):
            if abs(b[temp]) > threshold_min/10:
                if temp not in loc:
                    if datas['dR'][temp] > peak_height:
                        loc.append(temp)

    def select_peaks(peaks, s_peaks, relation):
        for i in range(len(peaks['filename'])):
            if peaks['filename'][i] in s_peaks['filename']:
                temp = s_peaks['filename'].index(peaks['filename'][i])
                if relation == 'outer':
                    if peaks['V'][i] > s_peaks['V'][temp]:
                        for item in s_peaks.keys():
                            s_peaks[item][temp] = peaks[item][i]
                elif relation == 'inner':
                    if peaks['V'][i] < s_peaks['V'][temp]:
                        for item in s_peaks.keys():
                            s_peaks[item][temp] = peaks[item][i]
                else:
                    print('relation can noly be inner or outer!\n')
            else:
                for item in s_peaks.keys():
                    s_peaks[item].append(peaks[item][i])

    def sort_peaks(peaks):
        for i in range(len(peaks['B'])):
            for j in range(i+1, len(peaks['B'])):
                if peaks['B'][j] < peaks['B'][i]:
                    for item in peaks.keys():
                        peaks[item][j], peaks[item][i] = peaks[item][i], peaks[item][j]

    def select_peaks(peaks, s_peaks):
        tempf = peaks['filename'][0]
        ic = []
        ic.append(peaks['I'][0])
        index=[]
        index.append(0)
        for i in range(1, len(peaks['filename'])):
            if peaks['filename'][i] == tempf and i != len(peaks['filename'])-1:
                ic.append(peaks['I'][i])
                index.append(i)
                continue
            else:
                if len(ic) == 4:
                    for j in range(2):
                        for item in peaks.keys():
                            s_peaks[item].append(peaks[item][index[j+1]])
                else:
                    for j in range(len(index)):
                        for item in peaks.keys():
                            s_peaks[item].append(peaks[item][index[j]])
                tempf = peaks['filename'][i]
                ic = []
                ic.append(peaks['I'][i])
                index=[]
                index.append(i)

    def export_peaks(self, subfilepath):
        """
        create folder in the folder of sample ID and export data there.
        """
        temppath = os.getcwd()
        temppath = os.path.join(temppath, 'extracted_peaks')
        temppath = os.path.join(temppath, f'Peaks_{subfilepath}')
        for idx in self.mpdata.data_set.index:
            filename_infos = self.mpdata.data_set.loc[idx, 'filename'].split('_')
            #filename = '_'.join(['Peaks',f'I{self.mpdata.source}',f'V{self.mpdata.measure}',str(self.mpdata.ds.loc[idx, self.mpdata.base])])
            filename = '_'.join(['Peaks',f'I{self.mpdata.source}',f'V{self.mpdata.measure}', filename_infos[-1]])
            temp = self.mpdata.data_set.loc[idx, 'peaks']
            newname = filename+'.dat'
            temp.export_data(temppath, newname)

    def set_prominence(self, new_value):
        self.prominence = new_value
