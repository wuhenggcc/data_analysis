import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import matplotlib.cm as cmx
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator

mpl.rcParams['pdf.fonttype'] = 42


def axes_default(ax, spine_width=None, tick_fs=None, twinx=False, inset=False):
	if spine_width is None:
		spine_width = 1
	if tick_fs is None:
		tick_fs = 14
	major_ticker_length = 4
	major_ticker_width = 0.5
	minor_ticker_length = 2.5
	minor_ticker_width = 0.5
	if inset:
		tick_fs = 12
		spine_width = 1
		major_ticker_length = 3
		major_ticker_width = 0.5
		minor_ticker_length = 2
		minor_ticker_width = 0.5
	ax.spines['bottom'].set_linewidth(spine_width)
	ax.spines['top'].set_linewidth(spine_width)
	ax.spines['left'].set_linewidth(spine_width)
	ax.spines['right'].set_linewidth(spine_width)
	labels=ax.get_xticklabels()+ax.get_yticklabels()
	for label in labels:
		label.set_fontname('Arial')
		label.set_fontsize(tick_fs)
	ax.xaxis.set_ticks_position('both')
	ax.xaxis.set_minor_locator(AutoMinorLocator(5))
	ax.yaxis.set_minor_locator(AutoMinorLocator(5))
	if not twinx:
		ax.yaxis.set_ticks_position('both')
	ax.tick_params(axis='both',direction='in', length=major_ticker_length, width=major_ticker_width)
	ax.tick_params(axis='both',which='minor',direction='in', length=minor_ticker_length, width=minor_ticker_width)

def make_colors(colormap, nums):
	colors = []
	values = range(nums)
	jet = plt.get_cmap(colormap)
	cNorm  = mc.Normalize(vmin=0, vmax=values[-1])
	scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)
	for i in range(nums):
		colors.append(scalarMap.to_rgba(values[i]))
	return colors

def check_iter(items):
	if isinstance(items, str):
		return [items]
	else:
		try:
			iter(items)
			return items
		except TypeError:
			if isinstance(items, (int, np.int32, np.int64)):
				return [items]
			else:
				raise TypeError(f'{items} should be iterable.')

def save_pics(fig, filepath, filename, form=None):
	#filepath = filepath + '\\' + folder
	if not os.path.exists(filepath):
		print("Created new folder: "+filepath)
		os.makedirs(filepath)
	if form is None:
		form = [0]
	elif isinstance(form, int):
		form = [form]
	form_list = ['.png', '.pdf', '.eps','.svg']
	for i in form:
		targetname = filepath+'\\'+filename+form_list[i]
		fig.savefig(targetname, bbox_inches='tight', transparent=True, dpi=700)

def make_cmap(colors, nodes):
	"""
	create self defined colormap from a list of colors and nodes.
	For example:
	colors = ["black", "red", "gold", "yellow"]
	nodes = [0, 0.1, 0.5, 1]
	"""
	clmap = LinearSegmentedColormap.from_list("mycmap", list(zip(nodes, colors)))
	return clmap

def modify_cmap(cmap, cmin, cmax):
	"""
	modify current colormap form matplotlib,
	cmin and cmax are in the range of [0,1]
	cmap can be 'hot', 'rainbow' for instance.
	"""
	maked_cmap = cmx.get_cmap(cmap, 512)
	clmap = ListedColormap(maked_cmap(np.linspace(cmin, cmax, 512)))
	return clmap	