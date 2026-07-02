import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import matplotlib.cm as cmx
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.collections import Collection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import AutoMinorLocator
from types import MethodType

from .publication_style import (
	NATURE_DPI, NATURE_FONT_FAMILY, NATURE_INSET_TEXT_SIZE,
	NATURE_SPINE_WIDTH, NATURE_TICK_LABEL_SIZE, apply_nature_defaults,
	publication_subplots,
)

mpl.rcParams['pdf.fonttype'] = 42
apply_nature_defaults()


def register_twin_axis(primary_ax, twin_ax):
	"""Register a project-created twin axis with its primary legend host."""
	host = getattr(primary_ax, '_data_analysis_legend_host', primary_ax)
	twins = getattr(host, '_data_analysis_twin_axes', None)
	if twins is None:
		twins = []
		setattr(host, '_data_analysis_twin_axes', twins)
	if twin_ax not in twins:
		twins.append(twin_ax)
	setattr(twin_ax, '_data_analysis_legend_host', host)
	return host


def _combined_auto_legend_data(legend, renderer):
	"""Collect display-space collision data from all combined legend axes."""
	bboxes = []
	lines = []
	offsets = []
	for current_ax in legend._data_analysis_legend_axes:
		for artist in current_ax._children:
			if not artist.get_visible():
				continue
			if isinstance(artist, Line2D):
				lines.append(artist.get_transform().transform_path(artist.get_path()))
			elif isinstance(artist, Rectangle):
				bboxes.append(artist.get_bbox().transformed(artist.get_data_transform()))
			elif isinstance(artist, Patch):
				lines.append(artist.get_transform().transform_path(artist.get_path()))
			elif isinstance(artist, PolyCollection):
				lines.extend(
					artist.get_transform().transform_path(path)
					for path in artist.get_paths()
				)
			elif isinstance(artist, Collection):
				_, trans_offset, offsets_in, _ = artist._prepare_points()
				if len(offsets_in):
					offsets.extend(trans_offset.transform(offsets_in))
			elif isinstance(artist, Text):
				bboxes.append(artist.get_window_extent(renderer))
	return bboxes, lines, offsets


def combined_legend(ax, *, deduplicate=True, **kwargs):
	"""Render one legend for a primary axis and its registered twins."""
	host = getattr(ax, '_data_analysis_legend_host', ax)
	registered = getattr(host, '_data_analysis_twin_axes', [])
	axes = [host] + [item for item in registered if item in host.figure.axes]
	handles = []
	labels = []
	seen = set()
	for current_ax in axes:
		current_handles, current_labels = current_ax.get_legend_handles_labels()
		for handle, label in zip(current_handles, current_labels):
			if not label or label.startswith('_'):
				continue
			if deduplicate and label in seen:
				continue
			seen.add(label)
			handles.append(handle)
			labels.append(label)

	for current_ax in axes:
		legend = current_ax.get_legend()
		if legend is not None:
			legend.remove()
	if not handles:
		return None
	legend = host.legend(handles, labels, **kwargs)
	if legend._loc == 0 and len(axes) > 1:
		legend._data_analysis_legend_axes = tuple(axes)
		legend._auto_legend_data = MethodType(_combined_auto_legend_data, legend)
	return legend


def axes_default(ax, spine_width=None, tick_fs=None, twinx=False, inset=False, minorlocator=2):
	twinx = twinx or hasattr(ax, '_data_analysis_legend_host')
	if spine_width is None:
		spine_width = NATURE_SPINE_WIDTH
	if tick_fs is None:
		tick_fs = NATURE_TICK_LABEL_SIZE
	major_ticker_length = 3
	major_ticker_width = 0.5
	minor_ticker_length = 1.5
	minor_ticker_width = 0.5
	if inset:
		tick_fs = NATURE_INSET_TEXT_SIZE
		spine_width = NATURE_SPINE_WIDTH
		major_ticker_length = 2.5
		major_ticker_width = 0.5
		minor_ticker_length = 1.25
		minor_ticker_width = 0.5
	ax.spines['bottom'].set_linewidth(spine_width)
	ax.spines['top'].set_linewidth(spine_width)
	ax.spines['left'].set_linewidth(spine_width)
	ax.spines['right'].set_linewidth(spine_width)
	labels=ax.get_xticklabels()+ax.get_yticklabels()
	for label in labels:
		label.set_fontfamily(NATURE_FONT_FAMILY)
		label.set_fontsize(tick_fs)
	ax.xaxis.set_ticks_position('both')
	ax.xaxis.set_minor_locator(AutoMinorLocator(minorlocator))
	ax.yaxis.set_minor_locator(AutoMinorLocator(minorlocator))
	if twinx:
		ax.yaxis.set_ticks_position('right')
		ax.yaxis.set_label_position('right')
		ax.tick_params(
			axis='y', which='both', left=False, labelleft=False,
			right=True, labelright=True,
		)
	else:
		ax.yaxis.set_ticks_position('both')
	ax.tick_params(axis='both',direction='in', length=major_ticker_length, width=major_ticker_width)
	ax.tick_params(axis='both',which='minor',direction='in', length=minor_ticker_length, width=minor_ticker_width)

def make_colors(colormap, nums):
	colors = []
	if nums == 0:
		return colors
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
	if isinstance(items, pd.Series):
		return items.to_list()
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
		fig.savefig(targetname, bbox_inches='tight', transparent=True, dpi=NATURE_DPI)


def save_figure(fig, filepath, filename, fig_type=None, *, dpi=NATURE_DPI, close=True,
				bbox_inches='tight', transparent=True, **savefig_kwargs):
	"""Save one figure in the requested formats and optionally release it."""
	if fig is None:
		raise RuntimeError("No figure is available to save.")
	os.makedirs(filepath, exist_ok=True)
	if fig_type is None:
		fig_type = [0]
	elif isinstance(fig_type, int):
		fig_type = [fig_type]
	else:
		fig_type = list(fig_type)
	extensions = ['.png', '.pdf', '.eps', '.svg']
	try:
		for format_index in fig_type:
			targetname = os.path.join(filepath, filename + extensions[format_index])
			fig.savefig(
				targetname,
				bbox_inches=bbox_inches,
				transparent=transparent,
				dpi=dpi,
				**savefig_kwargs,
			)
	finally:
		if close:
			plt.close(fig)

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

def check_fig_ax(**kwargs):
	fig = kwargs.get('fig')
	ax = kwargs.get('ax')
	if fig is None:
		if ax is None:
			fig, ax = publication_subplots()
		else:
			raise KeyError(r"ax should be provided!")
	else:
		if ax is None:
			raise KeyError(r"fig should be provided!")
		else:
			kwargs.pop('fig')
			kwargs.pop('ax')
	return fig, ax, kwargs

def check_colors_labels(**kwargs):
	colors = kwargs.get('colors')
	labels = kwargs.get('labels')
	if colors is not None:
		kwargs.pop('colors')
	if labels is not None:
		kwargs.pop('labels')
	return colors, labels, kwargs
