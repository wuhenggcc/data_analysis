"""Explicit, scoped Matplotlib rendering and export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..model import DomainError
from ..units import convert
from .specs import Artifact, ExportSpec, MapSpec, PlotResult, PlotSpec, TraceSpec

STYLES = {
    "compact": {"width_mm": 60, "height_mm": 60},
    "publication": {"width_mm": 89, "height_mm": 89},
    "double_column": {"width_mm": 183, "height_mm": 89},
}
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.linewidth": 0.75,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6,
    "lines.linewidth": 0.75,
}


def cell_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError("Mapping coordinates need at least two finite, strictly increasing values.")
    return np.r_[
        values[0] - (values[1] - values[0]) / 2,
        (values[:-1] + values[1:]) / 2,
        values[-1] + (values[-1] - values[-2]) / 2,
    ]


def _record(data, measurement_id):
    if measurement_id not in data:
        raise DomainError(
            "unknown_plot_input", "Plot refers to unavailable data.", measurement=measurement_id
        )
    return data[measurement_id].record


def trace_key(trace):
    return trace.measurement_id if trace.data_key == "current" else f"{trace.data_key}:{trace.measurement_id}"


def validate_plot(spec: PlotSpec, records):
    """Metadata-only checks, also used by dry-run validation."""
    if spec.kind == "map" and len(spec.traces) < 2:
        raise ValueError("Mapping requires at least two traces.")
    targets = {"x": spec.xunit, "left": spec.yunit, "right": spec.right_yunit}
    base_target = source_target = value_target = color_target = None
    bases = []
    for trace in spec.traces:
        record = records.get(trace_key(trace))
        if record is None:
            raise DomainError(
                "unknown_plot_input", "Unknown plot measurement.", measurement=trace.measurement_id
            )
        xcol, ycol = record.column(trace.x), record.column(trace.y)
        if spec.kind != "map":
            targets["x"] = targets["x"] or xcol.unit
            targets[trace.axis] = targets[trace.axis] or ycol.unit
            convert(1.0, xcol.unit, targets["x"])
            convert(1.0, ycol.unit, targets[trace.axis])
        if trace.yerr:
            for alias in trace.yerr:
                convert(1.0, record.column(alias).unit, ycol.unit)
        if spec.colorby:
            value = record.scalar(spec.colorby)
            color_target = color_target or value.unit
            value.to(color_target)
        if spec.mapping:
            base = record.scalar(spec.mapping.base)
            base_target = base_target or spec.mapping.base_unit or base.unit
            source_target = source_target or spec.mapping.source_unit or xcol.unit
            value_target = value_target or spec.mapping.value_unit or ycol.unit
            bases.append(base.to(base_target))
            convert(1.0, xcol.unit, source_target)
            convert(1.0, ycol.unit, value_target)
    if bases and len(set(bases)) != len(bases):
        raise ValueError("Mapping base condition must have distinct values.")
    return targets


def render(spec: PlotSpec | dict, measurements) -> PlotResult:
    spec = PlotSpec.model_validate(spec)
    records = {key: value.record for key, value in measurements.items()}
    units = validate_plot(spec, records)
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    style = STYLES[spec.style]
    size = spec.size_inches or (style["width_mm"] / 25.4, style["height_mm"] / 25.4)
    figure = None
    try:
        with mpl.rc_context(RC):
            figure = Figure(figsize=size)
            FigureCanvasAgg(figure)
            ax = figure.subplots()
            axes = {"left": ax}
            if any(t.axis == "right" for t in spec.traces):
                axes["right"] = ax.twinx()
            if spec.mapping:
                _render_map(figure, ax, spec, measurements)
            else:
                color_values, color_unit = [], None
                if spec.legend == "colorbar":
                    color_unit = records[trace_key(spec.traces[0])].scalar(spec.colorby).unit
                    color_values = [
                        records[trace_key(t)].scalar(spec.colorby).to(color_unit) for t in spec.traces
                    ]
                    norm = mpl.colors.Normalize(min(color_values), max(color_values))
                    palette = mpl.colormaps[spec.cmap]
                elif len(spec.traces) > 4:
                    palette = mpl.colormaps[spec.cmap]
                for index, trace in enumerate(spec.traces):
                    raw = measurements[trace_key(trace)]
                    x = raw.column_values(trace.x, units["x"]) + trace.xshift
                    y = raw.column_values(trace.y, units[trace.axis]) + trace.yshift
                    mask = np.ones(len(x), dtype=bool)
                    for ignored in trace.ignore:
                        if ignored < -len(mask) or ignored >= len(mask):
                            raise ValueError("Ignored sample index is out of range.")
                        mask[ignored] = False
                    for bound, values, compare in (
                        (trace.xmin, x, np.greater),
                        (trace.xmax, x, np.less),
                        (trace.ymin, y, np.greater),
                        (trace.ymax, y, np.less),
                    ):
                        if bound is not None:
                            mask &= compare(values, bound)
                    if trace.overload_threshold is not None:
                        mask &= (np.abs(x) < trace.overload_threshold) & (
                            np.abs(y) < trace.overload_threshold
                        )
                    kwargs = dict(label=trace.label or raw.record.id, linestyle=trace.linestyle)
                    if trace.color:
                        kwargs["color"] = trace.color
                    elif color_values:
                        kwargs["color"] = palette(norm(color_values[index]))
                    elif len(spec.traces) > 4:
                        kwargs["color"] = palette(index / max(1, len(spec.traces) - 1))
                    if trace.marker is not None:
                        kwargs["marker"] = trace.marker
                    if trace.linewidth is not None:
                        kwargs["linewidth"] = trace.linewidth
                    axis = axes[trace.axis]
                    if trace.yerr:
                        error = np.stack([raw.column_values(a, units[trace.axis])[mask] for a in trace.yerr])
                        axis.errorbar(x[mask], y[mask], yerr=error, **kwargs)
                    elif spec.kind == "scatter":
                        kwargs.pop("linestyle")
                        axis.scatter(x[mask], y[mask], **kwargs)
                    elif spec.kind == "absolute_iv":
                        xx, yy = x[mask], y[mask]
                        positive = xx >= 0
                        negative = xx <= 0
                        if not np.any(xx > 0) or not np.any(xx < 0):
                            raise ValueError("Absolute IV comparison requires both current polarities.")
                        label = kwargs.pop("label")
                        axis.plot(
                            np.abs(xx[positive]), np.abs(yy[positive]), label=f"{label} positive", **kwargs
                        )
                        axis.plot(
                            np.abs(xx[negative]), np.abs(yy[negative]), label=f"{label} negative", **kwargs
                        )
                    elif spec.kind == "ivflip":
                        xx, yy = x[mask], y[mask]
                        zeros = np.flatnonzero(xx == 0)
                        if not len(zeros):
                            raise ValueError("IV flipping requires a zero-current sample.")
                        middle = zeros[1] if len(zeros) == 3 else zeros[-2] if len(zeros) >= 2 else zeros[0]
                        label = kwargs.pop("label")
                        axis.plot(xx[:middle], yy[:middle], label=f"{label} positive", **kwargs)
                        axis.plot(-xx[middle:], yy[middle:], label=f"{label} negative", **kwargs)
                    else:
                        axis.plot(x[mask], y[mask], **kwargs)
                first = spec.traces[0]
                ax.set_xlabel(spec.xlabel or _label(records[trace_key(first)].column(first.x), units["x"]))
                if spec.kind == "absolute_iv" and not spec.xlabel:
                    ax.set_xlabel(f"|{records[trace_key(first)].column(first.x).alias}| ({units['x']})")
                for name, axis in axes.items():
                    trace = next(t for t in spec.traces if t.axis == name)
                    override = spec.ylabel if name == "left" else spec.right_ylabel
                    axis.set_ylabel(
                        override or _label(records[trace_key(trace)].column(trace.y), units[name])
                    )
                    if spec.kind == "absolute_iv" and override is None:
                        axis.set_ylabel(
                            f"|{records[trace_key(trace)].column(trace.y).alias}| ({units[name]})"
                        )
                if spec.kind in {"iv", "ivflip"}:
                    ax.axhline(0, color="grey", ls="--", lw=0.5)
                    if spec.kind == "iv":
                        ax.axvline(0, color="grey", ls="--", lw=0.5)
                if color_values:
                    bar = figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), ax=ax)
                    bar.set_label(spec.colorbar_label or f"{spec.colorby} ({color_unit})")
                elif spec.legend == "auto":
                    handles, labels = [], []
                    for axis in axes.values():
                        axis_handles, axis_labels = axis.get_legend_handles_labels()
                        handles.extend(axis_handles)
                        labels.extend(axis_labels)
                    if handles:
                        ax.legend(handles, labels, frameon=False)
            ax.set_title(spec.title)
            ax.set_xscale(spec.xscale)
            ax.set_yscale(spec.yscale)
            if spec.xlim:
                ax.set_xlim(*spec.xlim)
            if spec.ylim:
                ax.set_ylim(*spec.ylim)
            for axis in axes.values():
                axis.tick_params(direction="in", top=True, right=True)
            return PlotResult(
                id=spec.id, spec=spec, figure=figure, axes=tuple(axes.values()), trace_count=len(spec.traces)
            )
    except Exception:
        if figure is not None:
            figure.clear()
        raise


def _label(column, unit):
    return f"{column.label or column.alias} ({unit})"


def _render_map(figure, ax, spec, measurements):
    options = spec.mapping
    first = measurements[trace_key(spec.traces[0])]
    first_trace = spec.traces[0]
    base_unit = options.base_unit or first.record.scalar(options.base).unit
    source_unit = options.source_unit or first.record.column(first_trace.x).unit
    value_unit = options.value_unit or first.record.column(first_trace.y).unit
    rows = sorted(
        [
            (
                measurements[trace_key(t)].record.scalar(options.base).to(base_unit),
                measurements[trace_key(t)].column_values(t.x, source_unit),
                measurements[trace_key(t)].column_values(t.y, value_unit),
            )
            for t in spec.traces
        ],
        key=lambda r: r[0],
    )
    edges = cell_edges([r[0] for r in rows])
    for row in rows:
        cell_edges(row[1])
    aligned = all(len(row[1]) == len(rows[0][1]) and np.allclose(row[1], rows[0][1]) for row in rows[1:])
    if options.grid == "aligned" and not aligned:
        raise ValueError("Aligned maps require identical source grids.")
    finite = np.concatenate([r[2][np.isfinite(r[2])] for r in rows])
    if not len(finite):
        raise ValueError("Mapping contains no finite values.")
    limits = options.clim or (float(np.min(finite)), float(np.max(finite)))
    if options.clim and limits[0] >= limits[1]:
        raise ValueError("Invalid map color limits.")
    if limits[0] == limits[1]:
        pad = abs(limits[0]) * 0.01 or 1
        limits = (limits[0] - pad, limits[1] + pad)
    kwargs = dict(cmap=spec.cmap, vmin=limits[0], vmax=limits[1])
    if aligned and options.grid != "strips":
        mesh = ax.pcolormesh(edges, cell_edges(rows[0][1]), np.column_stack([r[2] for r in rows]), **kwargs)
    else:
        for i, row in enumerate(rows):
            mesh = ax.pcolormesh(edges[i : i + 2], cell_edges(row[1]), row[2][:, None], **kwargs)
    figure.colorbar(mesh, ax=ax).set_label(
        spec.colorbar_label or _label(first.record.column(first_trace.y), value_unit)
    )
    ax.set_xlabel(spec.xlabel or f"{options.base} ({base_unit})")
    ax.set_ylabel(spec.ylabel or _label(first.record.column(first_trace.x), source_unit))


def export_plot(result: PlotResult, options: ExportSpec | dict, *, close=True):
    options = ExportSpec.model_validate(options)
    destination = Path(options.directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = []
    try:
        for extension in dict.fromkeys(options.formats):
            path = destination / f"{result.id}.{extension}"
            result.figure.savefig(
                path, format=extension, dpi=options.dpi, transparent=options.transparent, bbox_inches="tight"
            )
            artifacts.append(Artifact(path=str(path), kind="plot", result_id=result.id))
    finally:
        if close:
            result.close()
    return tuple(artifacts)


__all__ = [
    "PlotSpec",
    "TraceSpec",
    "MapSpec",
    "PlotResult",
    "ExportSpec",
    "Artifact",
    "render",
    "export_plot",
]
