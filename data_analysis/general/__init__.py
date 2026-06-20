from .general_data_functions import (
    read_data,
    linear_fit,
)

from .general_plot_functions import (
    axes_default, make_colors, check_iter,
    make_cmap, check_fig_ax, check_colors_labels,
    combined_legend, register_twin_axis, save_figure,
)
from .publication_style import (
    NATURE_AXIS_LABEL_SIZE, NATURE_DOUBLE_COLUMN_FIGSIZE, NATURE_DPI,
    NATURE_FONT_FAMILY, NATURE_INSET_TEXT_SIZE, NATURE_LEGEND_SIZE,
    NATURE_LINE_WIDTH, NATURE_PANEL_LABEL_SIZE, NATURE_SINGLE_COLUMN_FIGSIZE,
    NATURE_SPINE_WIDTH, NATURE_TICK_LABEL_SIZE, publication_subplots,
)
