import os

from data_analysis.basic import AbDataSeries, RawData
from data_analysis.curves.plot_recipes import (
    AllMeasuresByRow,
    AllRowsByMeasure,
    PairMeasuresByRow,
    pair_measure_aliases,
)
from data_analysis.curves.registry import register_series


@register_series(
    kind='IVnn',
    subtypes={'IVnnT': 'temperature', 'IVnnH': 'field'},
)
class IVnnSeries(AbDataSeries):
    def __init__(self, data_set, base='temperature', metadata=None) -> None:
        AbDataSeries.__init__(self, data_set, base, metadata)

    def init_from_inventory(self):
        if self.base in self.ds.columns:
            self.sort(self.base)
            self.create_labels(self.base, infosuffix=self.meta['units'].get(self.base, ''))
        self.source = self._default_x()
        self.measures = self._default_measures()

    def extract_infos(self):
        if self.base == 'temperature':
            self.get_info(self.base, -1, start=1)
        elif self.base == 'field':
            self.get_info(self.base, -1, start=1)
        if self.base in self.ds.columns:
            self._base_idx = self.ds.columns.get_loc(self.base)
            self.sort(self.base)

    def auto_plot(
        self,
        measures=None,
        x=None,
        picpath=None,
        suffix=None,
        include_pairs=True,
        include_all_measures=True,
        plot_kwargs=None,
    ):
        self.init_from_inventory()
        measures = list(measures) if measures is not None else list(self.measures)
        x = self._default_x() if x is None else x
        folder = self._plot_folder(picpath)
        plot_kwargs = {'marker': 'o', 'fillstyle': 'none'} if plot_kwargs is None else dict(plot_kwargs)
        subtype = self._subtype_name()
        suffix = '' if suffix is None else f'_{suffix}'
        recipes = [
            AllRowsByMeasure(
                measures=measures,
                x=x,
                folder=folder,
                filename_prefix=f'{subtype}_{self.base}_dependence{suffix}',
                plot_kwargs=plot_kwargs,
            )
        ]
        if include_pairs:
            recipes.append(
                PairMeasuresByRow(
                    x=x,
                    measures=measures,
                    pairs=pair_measure_aliases(measures),
                    folder=folder,
                    filename_prefix=f'{subtype}{suffix}',
                    plot_kwargs=plot_kwargs,
                )
            )
        if include_all_measures:
            recipes.append(
                AllMeasuresByRow(
                    x=x,
                    measures=measures,
                    folder=folder,
                    filename_prefix=f'{subtype}_all{suffix}',
                    plot_kwargs=plot_kwargs,
                )
            )
        return self.run_plot_recipes(recipes)

    def show_guide(self):
        print("*data from DataInventory:\n -self.init_from_inventory()\n -self.auto_plot()")

    def _subtype_name(self):
        if self.base == 'temperature':
            return 'IVnnT'
        if self.base == 'field':
            return 'IVnnH'
        return 'IVnn'

    def _plot_folder(self, picpath):
        if picpath is not None:
            return picpath
        return os.path.join(f'{self._subtype_name()}', f'{self.base}_dependence')

    def _default_x(self):
        for column in ('source_alias', 'idx_source'):
            if column not in self.ds.columns:
                continue
            for value in self.ds[column]:
                if value != '':
                    return value
        raw_data = self._first_raw_data()
        if raw_data is not None:
            for position in raw_data.columns.index:
                short = str(raw_data.columns.loc[position, 'short']).lower()
                if short.startswith('i') and 'set' in short:
                    return raw_data.columns.loc[position, 'short']
        raise KeyError("Can't infer IVnn source column. Pass x explicitly.")

    def _default_measures(self):
        measures = self._measure_aliases_from_dataset()
        if measures:
            return measures
        raw_data = self._first_raw_data()
        if raw_data is None:
            return []
        result = []
        for position in raw_data.columns.index:
            short = raw_data.columns.loc[position, 'short']
            if self._is_voltage_measure(short):
                result.append(short)
        return result

    def _measure_aliases_from_dataset(self):
        result = []
        for column in self.ds.columns:
            if not (str(column).startswith('measure_') and str(column).endswith('_alias')):
                continue
            for value in self.ds[column]:
                if value != '' and value not in result:
                    result.append(value)
        if result:
            return result
        for column in self.ds.columns:
            if not str(column).startswith('measure_') or str(column).endswith('_alias'):
                continue
            for value in self.ds[column]:
                if value != '' and value not in result:
                    result.append(value)
        return result

    def _first_raw_data(self):
        for value in self.ds[self.data_key]:
            if isinstance(value, RawData):
                return value
        return None

    @staticmethod
    def _is_voltage_measure(short):
        short = str(short).lower()
        return short.startswith('v') and not short.endswith('set') and not short.endswith('ret')
