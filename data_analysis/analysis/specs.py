"""Small, independently discoverable operation schemas."""

from typing import Annotated, Literal

from pydantic import Field, StrictStr, model_validator

from ..model import Model, ScalarCondition


class Step(Model):
    file_ids: tuple[StrictStr, ...] | Literal["all"] = "all"


class Snapshot(Step):
    operation: Literal["snapshot"] = "snapshot"
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class ColumnOperand(Model):
    kind: Literal["column"] = "column"
    alias: str


class ConditionOperand(Model):
    kind: Literal["condition"] = "condition"
    key: str


class NumberOperand(Model):
    kind: Literal["number"] = "number"
    value: float


class QuantityOperand(ScalarCondition):
    pass


Operand = Annotated[
    ColumnOperand | ConditionOperand | NumberOperand | QuantityOperand, Field(discriminator="kind")
]


class Calculate(Step):
    operation: Literal["calculate"] = "calculate"
    left: Operand
    operator: Literal["add", "subtract", "multiply", "divide"]
    right: Operand
    result: str
    unit: str | None = None


class ScaleColumn(Step):
    operation: Literal["scale"] = "scale"
    column: str
    factor: float
    result: str


class Normalize(Step):
    operation: Literal["normalize"] = "normalize"
    column: str
    result: str
    representation: Literal["fraction", "percent"] = "fraction"
    reference_index: int | None = None
    reference_value: float | None = None
    at_column: str | None = None
    at_value: float | None = None

    @model_validator(mode="after")
    def one_reference(self):
        if (self.at_column is None) != (self.at_value is None):
            raise ValueError("at_column and at_value must be provided together.")
        if sum(v is not None for v in (self.reference_index, self.reference_value, self.at_column)) != 1:
            raise ValueError("Provide exactly one normalization reference.")
        return self


class Derivative(Step):
    operation: Literal["derivative"] = "derivative"
    y: str
    x: str
    result: str


class Resistance(Step):
    operation: Literal["resistance"] = "resistance"
    voltage: str
    current: Operand
    result: str
    unit: str | None = None


class ACPolar(Step):
    operation: Literal["ac_polar"] = "ac_polar"
    x: str
    y: str
    magnitude: str
    phase: str


class ACPolarAuto(Step):
    operation: Literal["ac_polar_auto"] = "ac_polar_auto"


class SweepSegment(Model):
    direction: Literal["up", "down"]
    run: int | Literal["first", "last"] = 0
    start: float | Literal["max", "min", "-max", "-min"] | None = None
    end: float | Literal["max", "min", "-max", "-min"] | None = None


class SweepRuns(Step):
    operation: Literal["sweep_runs"] = "sweep_runs"
    column: str
    direction: Literal["both", "up", "down"] = "both"
    tolerance: float = Field(default=0, ge=0)
    min_points: int = Field(default=2, ge=2)
    result: str = "sweep_runs"


class ExtractSweep(Step):
    operation: Literal["extract_sweep"] = "extract_sweep"
    column: str
    direction: Literal["up", "down"]
    run: int | Literal["all", "first", "last"] = "all"
    tolerance: float = Field(default=0, ge=0)
    min_points: int = Field(default=2, ge=2)


class ExtractSegments(Step):
    operation: Literal["extract_segments"] = "extract_segments"
    column: str
    segments: tuple[SweepSegment, ...] = Field(min_length=1)
    tolerance: float = Field(default=0, ge=0)
    min_points: int = Field(default=2, ge=2)


class OutwardSweep(Step):
    operation: Literal["outward_sweep"] = "outward_sweep"
    column: str
    tolerance: float = Field(default=0, ge=0)
    min_points: int = Field(default=2, ge=2)
    allow_partial: bool = False
    deduplicate: Literal["none", "first", "last"] = "none"


class FindPeaks(Step):
    operation: Literal["find_peaks"] = "find_peaks"
    x: str
    y: str
    result: str = "peaks"
    select_samples: bool = False
    height: float | tuple[float | None, float | None] | None = None
    threshold: float | tuple[float | None, float | None] | None = None
    distance: float | None = Field(default=None, ge=1)
    prominence: float | tuple[float | None, float | None] | None = None
    width: float | tuple[float | None, float | None] | None = None
    wlen: int | None = Field(default=None, ge=2)
    rel_height: float = Field(default=0.5, ge=0)
    plateau_size: float | tuple[float | None, float | None] | None = None


class CriticalPair(Step):
    operation: Literal["critical_pair"] = "critical_pair"
    column: str
    result: str = "critical_pair"
    prominence_column: str | None = None


class CriticalFields(Step):
    operation: Literal["critical_fields"] = "critical_fields"
    x: str
    y: str
    normal_value: float | None = None
    normal_above: float | None = None
    ratio: float = Field(default=0.5, ge=0, le=1)
    result: str = "critical_fields"

    @model_validator(mode="after")
    def normal_reference(self):
        if (self.normal_value is None) == (self.normal_above is None):
            raise ValueError("Provide normal_value or normal_above.")
        return self


class Statistics(Step):
    operation: Literal["statistics"] = "statistics"
    column: str
    overload_threshold: float | None = 1e35
    result: str = "statistics"


class LinearFit(Step):
    operation: Literal["linear_fit"] = "linear_fit"
    x: str
    y: str
    result: str = "linear_fit"


class SubtractLinearBackground(Step):
    operation: Literal["subtract_linear_background"] = "subtract_linear_background"
    x: str
    y: str
    result: str
    fit_indices: tuple[int, ...] | None = Field(default=None, min_length=2)
    fit_range: tuple[float, float] | None = None

    @model_validator(mode="after")
    def fit_selection(self):
        if self.fit_indices is not None and self.fit_range is not None:
            raise ValueError("Choose fit_indices or fit_range.")
        if self.fit_range is not None and self.fit_range[0] >= self.fit_range[1]:
            raise ValueError("fit_range requires lower < upper.")
        return self


Operation = Annotated[
    Snapshot
    | Calculate
    | ScaleColumn
    | Normalize
    | Derivative
    | Resistance
    | ACPolar
    | ACPolarAuto
    | SweepRuns
    | ExtractSweep
    | ExtractSegments
    | OutwardSweep
    | FindPeaks
    | CriticalPair
    | CriticalFields
    | Statistics
    | LinearFit
    | SubtractLinearBackground,
    Field(discriminator="operation"),
]

OPERATION_TYPES = (
    Snapshot,
    Calculate,
    ScaleColumn,
    Normalize,
    Derivative,
    Resistance,
    ACPolar,
    ACPolarAuto,
    SweepRuns,
    ExtractSweep,
    ExtractSegments,
    OutwardSweep,
    FindPeaks,
    CriticalPair,
    CriticalFields,
    Statistics,
    LinearFit,
    SubtractLinearBackground,
)


def peak_property_names(step):
    properties = []
    if step.height is not None:
        properties.append("peak_heights")
    if step.threshold is not None:
        properties.extend(("left_thresholds", "right_thresholds"))
    if step.prominence is not None or step.width is not None:
        properties.extend(("prominences", "left_bases", "right_bases"))
    if step.width is not None:
        properties.extend(("widths", "width_heights", "left_ips", "right_ips"))
    if step.plateau_size is not None:
        properties.extend(("plateau_sizes", "left_edges", "right_edges"))
    return tuple(properties)
