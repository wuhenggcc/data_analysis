from dataclasses import dataclass, field

from data_analysis.general import check_iter, make_colors


class PlotRecipe:
    def run(self, series):
        raise NotImplementedError


@dataclass
class SingleRowMeasures(PlotRecipe):
    row: object
    x: object
    measures: object
    folder: str | None = None
    filename: str | None = None
    labels: object = None
    plot_kwargs: dict = field(default_factory=dict)

    def run(self, series):
        measures = list(check_iter(self.measures))
        labels = list(check_iter(self.labels)) if self.labels is not None else measures
        xcols = [self.x for _ in measures]
        fig, ax = series.show(
            self.row,
            xcols,
            measures,
            labels=labels,
            **self.plot_kwargs,
        )
        series.show_legend(ax)
        if self.folder is not None and self.filename is not None:
            series.save_fig(self.folder, self.filename)
        return fig, ax


@dataclass
class AllRowsByMeasure(PlotRecipe):
    measures: object
    x: object
    rows: object = None
    folder: str | None = None
    filename_prefix: str = ''
    plot_kwargs: dict = field(default_factory=dict)

    def run(self, series):
        rows = series.ds.index if self.rows is None else check_iter(self.rows)
        results = []
        for measure in check_iter(self.measures):
            fig, ax = series.shows(rows, self.x, measure, **self.plot_kwargs)
            # series.show_legend(ax)
            if self.folder is not None:
                series.save_fig(self.folder, self._filename(measure))
            results.append((fig, ax))
        return results

    def _filename(self, measure):
        if self.filename_prefix == '':
            return str(measure)
        return f'{self.filename_prefix}_{measure}'


@dataclass
class PairMeasuresByRow(PlotRecipe):
    x: object
    measures: object
    rows: object = None
    pairs: object = None
    folder: str | None = None
    filename_prefix: str = ''
    row_label_column: str = 'label'
    plot_kwargs: dict = field(default_factory=dict)

    def run(self, series):
        rows = series.ds.index if self.rows is None else check_iter(self.rows)
        pairs = self.pairs if self.pairs is not None else pair_measure_aliases(self.measures)
        results = []
        for measure_x, measure_y in pairs:
            for row in rows:
                fig, ax = series.show(
                    row,
                    [self.x, self.x],
                    [measure_x, measure_y],
                    labels=[measure_x, measure_y],
                    **self.plot_kwargs,
                )
                series.show_legend(ax)
                if self.folder is not None:
                    series.save_fig(self.folder, self._filename(series, row, measure_x, measure_y))
                results.append((fig, ax))
        return results

    def _filename(self, series, row, measure_x, measure_y):
        label = ''
        if self.row_label_column in series.ds.columns:
            label = str(series.ds.loc[row, self.row_label_column])
        parts = [self.filename_prefix, str(measure_x), str(measure_y), label]
        return '_'.join(part for part in parts if part != '')


@dataclass
class AllMeasuresByRow(PlotRecipe):
    x: object
    measures: object
    rows: object = None
    folder: str | None = None
    filename_prefix: str = ''
    row_label_column: str = 'label'
    colormap: str = 'rainbow'
    plot_kwargs: dict = field(default_factory=dict)

    def run(self, series):
        rows = series.ds.index if self.rows is None else check_iter(self.rows)
        measures = list(check_iter(self.measures))
        colors = make_colors(self.colormap, len(measures))
        results = []
        for row in rows:
            fig, ax = series.show(
                row,
                [self.x for _ in measures],
                measures,
                labels=measures,
                colors=colors,
                **self.plot_kwargs,
            )
            series.show_legend(ax)
            if self.folder is not None:
                series.save_fig(self.folder, self._filename(series, row))
            results.append((fig, ax))
        return results

    def _filename(self, series, row):
        label = ''
        if self.row_label_column in series.ds.columns:
            label = str(series.ds.loc[row, self.row_label_column])
        parts = [self.filename_prefix, label]
        return '_'.join(part for part in parts if part != '')


def pair_measure_aliases(measures):
    measures = list(check_iter(measures))
    lower_to_measure = {str(measure).lower(): measure for measure in measures}
    pairs = []
    for measure in measures:
        lower = str(measure).lower()
        partner = _partner_for_x_alias(lower)
        if partner is not None and partner in lower_to_measure:
            pairs.append((measure, lower_to_measure[partner]))
    return pairs


def _partner_for_x_alias(alias):
    for suffix in ('xfoh', 'xsh', 'x'):
        if alias.endswith(suffix):
            return alias[:-len(suffix)] + suffix.replace('x', 'y', 1)
    return None
