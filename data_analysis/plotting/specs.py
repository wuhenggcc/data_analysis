"""Declarative plots. Importing these types never imports Matplotlib."""

from typing import Any, Literal

from pydantic import Field, StrictStr, model_validator

from ..model import Model


class TraceSpec(Model):
    measurement_id: StrictStr
    data_key: str = "current"
    x: str
    y: str
    axis: Literal["left", "right"] = "left"
    label: str | None = None
    color: str | None = None
    marker: str | None = None
    linestyle: str = "-"
    linewidth: float | None = Field(default=None, gt=0)
    yerr: tuple[str, str] | None = None
    xshift: float = 0
    yshift: float = 0
    ignore: tuple[int, ...] = ()
    xmin: float | None = None
    xmax: float | None = None
    ymin: float | None = None
    ymax: float | None = None
    overload_threshold: float | None = None


class MapSpec(Model):
    base: str
    base_unit: str | None = None
    source_unit: str | None = None
    value_unit: str | None = None
    grid: Literal["auto", "aligned", "strips"] = "auto"
    clim: tuple[float, float] | None = None


class PlotSpec(Model):
    id: str = Field(default="plot", pattern=r"^[\w.-]+$")
    traces: tuple[TraceSpec, ...] = Field(min_length=1)
    kind: Literal["line", "scatter", "iv", "ivflip", "absolute_iv", "map"] = "line"
    style: Literal["compact", "publication", "double_column"] = "compact"
    size_inches: tuple[float, float] | None = None
    xunit: str | None = None
    yunit: str | None = None
    right_yunit: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    right_ylabel: str | None = None
    title: str = ""
    legend: Literal["auto", "none", "colorbar"] = "auto"
    colorby: str | None = None
    colorbar_label: str | None = None
    cmap: str = "rainbow"
    xscale: Literal["linear", "log", "symlog"] = "linear"
    yscale: Literal["linear", "log", "symlog"] = "linear"
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    mapping: MapSpec | None = None

    @model_validator(mode="after")
    def coherent(self):
        if (self.kind == "map") != (self.mapping is not None):
            raise ValueError("Mapping plots require mapping options; other plots must omit them.")
        if self.legend == "colorbar" and not self.colorby:
            raise ValueError("A colorbar requires colorby.")
        if self.size_inches is not None and min(self.size_inches) <= 0:
            raise ValueError("Figure dimensions must be positive.")
        if not any(t.axis == "left" for t in self.traces):
            raise ValueError("A plot must include at least one trace on its primary axis.")
        if self.kind == "map" and any(t.axis == "right" for t in self.traces):
            raise ValueError("Mapping plots do not support twin-axis traces.")
        if self.kind == "absolute_iv" and any(t.yerr for t in self.traces):
            raise ValueError("Absolute IV branch plots require traces without error bars.")
        return self


class PlotResult(Model):
    id: str
    spec: PlotSpec
    figure: Any = Field(exclude=True, repr=False)
    axes: tuple[Any, ...] = Field(exclude=True, repr=False)
    trace_count: int
    diagnostics: tuple[str, ...] = ()

    def close(self):
        self.figure.clear()
        object.__setattr__(self, "axes", ())


class ExportSpec(Model):
    directory: str
    formats: tuple[Literal["png", "pdf", "svg", "eps"], ...] = ("png",)
    dpi: int = Field(default=600, gt=0)
    transparent: bool = True
    tables: bool = True


class Artifact(Model):
    path: str
    kind: Literal["plot", "table", "workflow"]
    result_id: str
