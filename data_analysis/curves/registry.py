from dataclasses import dataclass


def normalized(value):
    return str(value).strip().upper()


@dataclass(frozen=True)
class SeriesSpec:
    kind: str
    series_class: type
    subtype_to_base: dict
    default_base: str | None = None
    aliases: tuple = ()


_SERIES_BY_KIND = {}
_SERIES_BY_SUBTYPE = {}
_ALIASES = {}
_AUTO_PLOT_STRATEGIES = {}


def register_series(kind, subtypes=None, default_base=None, aliases=()):
    def decorator(series_class):
        register_series_type(kind, series_class, subtypes, default_base, aliases)
        return series_class

    return decorator


def register_series_type(kind, series_class, subtypes=None, default_base=None, aliases=()):
    kind_key = normalized(kind)
    subtype_to_base = {
        normalized(subtype): base
        for subtype, base in (subtypes or {}).items()
    }
    alias_keys = tuple(normalized(alias) for alias in aliases)
    previous = _SERIES_BY_KIND.get(kind_key)
    if previous is not None:
        for subtype in previous.subtype_to_base:
            _SERIES_BY_SUBTYPE.pop(subtype, None)
        for alias in previous.aliases:
            _ALIASES.pop(alias, None)
    spec = SeriesSpec(kind_key, series_class, subtype_to_base, default_base, alias_keys)
    _SERIES_BY_KIND[kind_key] = spec
    series_class._series_kind = kind_key
    series_class._series_subtypes = tuple(subtype_to_base.keys())
    for alias in alias_keys:
        _ALIASES[alias] = kind_key
    for subtype in subtype_to_base:
        _SERIES_BY_SUBTYPE[subtype] = spec
    return spec


def register_auto_plot_strategy(kind, func):
    if not callable(func):
        raise TypeError("auto_plot strategy should be callable.")
    _AUTO_PLOT_STRATEGIES[normalized(kind)] = func
    return func


def auto_plot_strategy(kind):
    kind_key = _resolve_kind_key(kind)
    try:
        return _AUTO_PLOT_STRATEGIES[kind_key]
    except KeyError as exc:
        raise ValueError(f"No auto_plot strategy registered for {kind}.") from exc


def resolve_series(dataset, kind=None, base=None):
    if kind is not None:
        spec = _spec_from_kind(kind)
        return spec.series_class, _resolve_base_for_kind(dataset, spec, base)

    subtype_specs = _specs_from_dataset_subtypes(dataset)
    if len(subtype_specs) == 1:
        _, (spec, bases) = next(iter(subtype_specs.items()))
        return spec.series_class, base or _unique_base(bases, spec)

    if len(subtype_specs) > 1:
        raise ValueError("Can't infer a unique series type/base from this DataSet. Pass kind and base explicitly.")

    type_specs = _specs_from_dataset_type(dataset)
    if len(type_specs) == 1 and base is not None:
        spec = next(iter(type_specs.values()))
        return spec.series_class, base

    if not _dataset_values(dataset, 'subtype') and not _dataset_values(dataset, 'type'):
        raise ValueError("Can't infer series type: DataSet has no subtype or type column. Pass kind and base explicitly.")
    raise ValueError("Can't infer a registered series type/base from this DataSet. Pass kind and base explicitly.")


def _resolve_kind_key(kind):
    kind_key = normalized(kind)
    return _ALIASES.get(kind_key, kind_key)


def _spec_from_kind(kind):
    kind_key = _resolve_kind_key(kind)
    try:
        return _SERIES_BY_KIND[kind_key]
    except KeyError as exc:
        raise ValueError(f"Unknown series kind: {kind}.") from exc


def _resolve_base_for_kind(dataset, spec, base):
    if base is not None:
        return base
    bases = {
        spec.subtype_to_base[normalized(subtype)]
        for subtype in _dataset_values(dataset, 'subtype')
        if normalized(subtype) in spec.subtype_to_base
    }
    bases = {item for item in bases if item is not None}
    if len(bases) == 1:
        return next(iter(bases))
    if spec.default_base is not None:
        return spec.default_base
    raise ValueError(f"Can't infer base for series kind {spec.kind}. Pass base explicitly.")


def _specs_from_dataset_subtypes(dataset):
    specs = {}
    for subtype in _dataset_values(dataset, 'subtype'):
        subtype_key = normalized(subtype)
        if subtype_key not in _SERIES_BY_SUBTYPE:
            continue
        spec = _SERIES_BY_SUBTYPE[subtype_key]
        specs.setdefault(spec.kind, [spec, set()])[1].add(spec.subtype_to_base[subtype_key])
    return specs


def _specs_from_dataset_type(dataset):
    specs = {}
    for value in _dataset_values(dataset, 'type'):
        kind_key = _resolve_kind_key(value)
        if kind_key in _SERIES_BY_KIND:
            specs[kind_key] = _SERIES_BY_KIND[kind_key]
    return specs


def _unique_base(bases, spec):
    bases = {base for base in bases if base is not None}
    if len(bases) == 1:
        return next(iter(bases))
    if spec.default_base is not None:
        return spec.default_base
    raise ValueError(f"Can't infer base for series kind {spec.kind}. Pass base explicitly.")


def _dataset_values(dataset, column):
    if column not in dataset.ds.columns:
        return []
    return [
        value
        for value in dataset.ds[column].dropna().unique().tolist()
        if str(value).strip() != ''
    ]
