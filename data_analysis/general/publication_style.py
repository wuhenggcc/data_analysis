import matplotlib as mpl
import matplotlib.pyplot as plt


MM_PER_INCH = 25.4
# NATURE_SINGLE_COLUMN_WIDTH_MM = 89
NATURE_SINGLE_COLUMN_WIDTH_MM = 60 ### 89 seems too big making font less readable
NATURE_DOUBLE_COLUMN_WIDTH_MM = 183
NATURE_SINGLE_COLUMN_FIGSIZE = (
    NATURE_SINGLE_COLUMN_WIDTH_MM / MM_PER_INCH,
    NATURE_SINGLE_COLUMN_WIDTH_MM / MM_PER_INCH,
)
NATURE_DOUBLE_COLUMN_FIGSIZE = (
    NATURE_DOUBLE_COLUMN_WIDTH_MM / MM_PER_INCH,
    NATURE_SINGLE_COLUMN_WIDTH_MM / MM_PER_INCH,
)
NATURE_DPI = 600
NATURE_AXIS_LABEL_SIZE = 7
NATURE_TICK_LABEL_SIZE = 6.5
NATURE_LEGEND_SIZE = 6
NATURE_INSET_TEXT_SIZE = 5
NATURE_PANEL_LABEL_SIZE = 8
NATURE_LINE_WIDTH = 0.75
NATURE_SPINE_WIDTH = 0.75
NATURE_FONT_FAMILY = 'sans-serif'
NATURE_SANS_SERIF_FONTS = ['Arial', 'Helvetica', 'DejaVu Sans']


def apply_nature_defaults():
    mpl.rcParams.update({
        'font.family': NATURE_FONT_FAMILY,
        'font.sans-serif': NATURE_SANS_SERIF_FONTS,
        'font.size': NATURE_AXIS_LABEL_SIZE,
        'axes.labelsize': NATURE_AXIS_LABEL_SIZE,
        'axes.linewidth': NATURE_SPINE_WIDTH,
        'xtick.labelsize': NATURE_TICK_LABEL_SIZE,
        'ytick.labelsize': NATURE_TICK_LABEL_SIZE,
        'legend.fontsize': NATURE_LEGEND_SIZE,
        'lines.linewidth': NATURE_LINE_WIDTH,
        'savefig.dpi': NATURE_DPI,
    })


def publication_subplots(*, double_column=False, **kwargs):
    kwargs.setdefault(
        'figsize',
        NATURE_DOUBLE_COLUMN_FIGSIZE if double_column else NATURE_SINGLE_COLUMN_FIGSIZE,
    )
    return plt.subplots(**kwargs)
