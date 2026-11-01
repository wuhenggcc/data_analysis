# data_analysis

`data_analysis` is a small Python package for indexing and plotting measurement
curves produced by Meas_GUI-style experiments. It is designed for folders that
contain many similar `.dat` files whose filenames and headers describe the
measurement type, source channels, measured voltages, gate channels, temperature,
field, and other conditions.

The package focuses on two tasks:

- Build a reusable `DataInventory` for raw data files.
- Plot curves by readable column aliases instead of fragile numeric column
  indexes.

## Installation

From the project root:

```powershell
uv venv
uv pip install -e . --python .venv\Scripts\python.exe
```

## Data Inventory

`DataInventory` scans a raw-data folder and stores one row per `.dat` file. Each
row has stable file metadata plus a JSON `record` that contains parsed column
aliases, signal roles, and experimental conditions.

The inventory is cache-aware: after `save_inventory()`, unchanged files reuse the
saved analysis on the next run. File IDs are stable short strings such as
`001`, `002`, and new files are appended without shifting existing IDs.

```python
from data_analysis import DataInventory

di = DataInventory.init_from_filedir("raw_data")
di.analyze_filename()
di.save_inventory()
```

Filename analysis restores saved and pending manual corrections from the
changelog by default. Use a clean analysis only when you deliberately want to
inspect the uncorrected filename and header result:

```python
di.analyze_filename()                    # analyze, then replay corrections
di.analyze_filename(load_history=False) # analyze without correction history
```

Later:

```python
di = DataInventory.init_from_filedir("raw_data")
```

New or changed files are analyzed; unchanged files are loaded from
`data_inventory/data_inventory.json`.

## Usage Example

Inspect the parsed metadata for one file:

```python
file_id = di.inventory.loc[0, "file_id"]
record = di.record(file_id)

print(record.subtype)
print(record.roles["measures"])
print(record.conditions)
```

Example aliases:

```text
set_curr_16 (A)        -> i16set
ret_volt_76 (V)        -> v76ret
meas_volt_X_23FH (V)   -> v23xfh
meas_volt_Y_23SH (V)   -> v23ysh
temperature (K)        -> temp
field (T)              -> field
```

Load selected files and plot by alias:

```python
from data_analysis import DataSet

iv_gate = di.get(subtype="IVgateT")
ds = DataSet.from_inventory(iv_gate)

fig, ax = ds.show(0, "v76ret", "v23xfh")
ds.show_legend(ax)
```

When a file contains `timestamp`, its loaded `RawData` also has an
`elapsed_time` column: each value is measured from the first timestamp. Plot
against its alias `etime`:

```python
fig, ax = ds.show(0, "etime", "v23xfh")
```

For files with many measured outputs, use the dynamic measure list:

```python
file_id = iv_gate.inventory.loc[0, "file_id"]
measures = iv_gate.measures(file_id)

for alias in measures:
    fig, ax = ds.show(0, "v76ret", alias, label=alias)
    ds.show_legend(ax)
```

## Unit-Aware Analysis

`RawData` columns carry physical-variable and unit metadata. Column expressions
therefore calculate both the numeric values and the resulting unit. SI prefixes
are parsed automatically, and common derived units are resolved through their
seven-base-quantity dimensional signatures.

```python
import pandas as pd

from data_analysis import RawData
from data_analysis.quantity import PhysScalar, PhysUnit

rd = RawData(pd.DataFrame({
    "current (uA)": [1, 2, 4],
    "voltage (mV)": [2, 6, 16],
}))

rd["resistance"] = rd["voltage"] / rd["current"]
print(rd.data["resistance (kOhm)"])

assert str(PhysUnit.from_str("mV") / PhysUnit.from_str("uA")) == "kOhm"
```

Supported unit algebra includes common SI units such as `Hz`, `N`, `Pa`, `J`,
`W`, `C`, `V`, `Ohm`, `F`, `H`, `S`, and `Wb`, together with project units such
as `T`, `Oe`, `deg`, `%`, and `a.u.`. For example, `V / A` resolves to `Ohm`
and `W / A` resolves to `V`.

### Scalars With Units

A plain number is dimensionless, so dividing a voltage column by `2.0` keeps a
voltage unit. Use `PhysScalar` when the scalar itself represents a physical
quantity:

```python
rd["half_voltage"] = rd["voltage"] / 2.0

current = PhysScalar(1, "uA")
rd["resistance_at_1uA"] = rd["voltage"] / current

# Compact equivalent:
rd["resistance_at_2uA"] = rd["voltage"] / PhysScalar.from_str("2uA")
```

Assigning an explicit target unit rescales the calculated values:

```python
rd["resistance_ohm (Ohm)"] = rd["voltage"] / PhysScalar(1, "uA")
```

Addition and subtraction require compatible dimensions and convert the right
operand to the left operand's display scale. Multiplication and division infer
the corresponding derived unit.

### Derived Columns And Batch Operations

Derivatives use the same unit algebra. This example creates `dV/dI` with a
resistance unit:

```python
rd.derivative("voltage", "current", result_key="dV_dI")
```

Apply the same expression or derivative to selected `RawData` rows in a
`DataSet`:

```python
ds.apply_raw_expr(
    "resistance",
    lambda raw: raw["voltage"] / raw["current"],
    file_ids="all",
)

# Use a scalar condition stored in the corresponding DataSet row.
ds.apply_raw_expr(
    "resistance_from_setpoint",
    lambda raw, row: raw["voltage"] / row.scalar("current"),
    file_ids="all",
)

ds.apply_raw_derivative(
    "dV_dI",
    ycol="voltage",
    xcol="current",
    file_ids="all",
)
```

The batch methods add the generated column to every selected `RawData` and
store its per-row column position in `idx_resistance` or `idx_dV_dI`. Missing
aliases and invalid unit operations raise errors with dataset row/file context.

The optional row context is read-only. `row.position` is the DataFrame index,
`row.file_id` is the file identifier when present, and `row[key]` returns the
original DataSet cell. `row.scalar(key)` combines that value with DataSet unit
metadata and returns a `PhysScalar`. For example, a DataSet `current` value of
`PhysNum.from_str("1m")` with registered unit `A` becomes a scalar representing
`1 mA`. Plain numeric values are interpreted in the registered display unit.

For an unregistered scalar column, provide the unit explicitly:

```python
ds.apply_raw_expr(
    "resistance_from_bias",
    lambda raw, row: raw["voltage"] / row.scalar("bias", unit="uA"),
)
```

### Multi-Curve Plotting

Labels and colors can be supplied once or per curve. Legends appear
automatically when labels are available; pass `legend=None` to suppress them.
Compatible units are normalized to the first curve's display unit without
modifying stored data, or can be selected explicitly with `xunit` and `yunit`.
Plots with up to four curves use Matplotlib's default color cycle. Larger plots
generate a fresh palette for the selected rows using `cmap="rainbow"` by
default; pass `cmap` to choose another palette.

```python
fig, ax = ds.shows(
    [0, 1, 2],
    "current",
    "voltage",
    labels=["2 K", "4 K", "6 K"],
    colors=["navy", "teal", "orange"],
    xunit="uA",
    yunit="mV",
)
```

To multiply `v12` by 10 for both curves, create a derived column and plot it:

```python
ds.apply_raw_expr("v12_x10", lambda raw: raw["v12"] * 10, file_ids=[0, 1])
fig, ax = ds.shows([0, 1], "i56set", "v12_x10")
```

To scale only the first curve, start from the original dataset and plot the
derived column beside the second curve's unscaled `v12`:

```python
ds.apply_raw_expr("v12_x10", lambda raw: raw["v12"] * 10, file_ids=[0])
fig, ax = ds.shows_array(
    [0, 1],
    ["i56set", "i56set"],
    ["v12_x10", "v12"],
    labels=["first x 10", "second"],
)
```

The original `v12` values remain available in both cases. The derived column
keeps the voltage unit because 10 is dimensionless.

For AC measurements with X and Y components, calculate signal magnitude and
phase for all selected rows. `R` is the magnitude, in the voltage unit of X;
phase is `atan2(Y, X)` in degrees.

```python
ds.calculate_ac_polar(file_ids=[0, 1])
fig_r, ax_r = ds.shows([0, 1], "i56set", "v23_R")
fig_phase, ax_phase = ds.shows([0, 1], "i56set", "v23_phase")
```

Pairs are normally matched by measurement channel and harmonic. For custom
column names, provide a result stem and the X/Y aliases:

```python
ds.calculate_ac_polar(
    file_ids=[0, 1],
    pairs={"signal": ("custom_x", "custom_y")},
    data_key="data",
)
# The generated columns are signal_R and signal_phase.
```

For dense parameter sweeps, replace a long legend with a physical-symbol
colorbar:

```python
fig, ax = ds.shows(
    "all",
    "current",
    "voltage",
    legend="colorbar",
    colorby="temperature",
    cmap="viridis",
)
```

Dataset column metadata renders the colorbar as a physical quantity, for
example `$T\ \mathrm{(K)}$` for temperature or `$B\ \mathrm{(T)}$` for field.
An explicit `cbar_label` overrides this generated label.

Twin-axis curves contribute to one consolidated legend on the primary axis:

```python
fig, ax = ds.show(0, "current", "voltage", label="voltage")
ax2 = ds.add_twin(ax, 0, "current", "resistance", label="resistance")
ds.show_legend(ax, loc="best")
```

Package-created figures use Nature's 89 mm single-column width with a square
canvas. Axis text is 7 pt, tick and legend text is 6 pt, and lines and spines
default to 0.75 pt. These values follow Nature's production-artwork guidance
for 5--7 pt text and 0.25--1 pt strokes:
[Nature final-submission guidance](https://www.nature.com/nature/for-authors/final-submission).

`save_fig()` defaults to 300 dpi and closes and releases the figure after all
requested formats are written, which keeps long plotting runs from accumulating
Matplotlib figures:

```python
ds.save_fig(picpath, "curve")
```

Use `close=False` only when the same figure must remain open for more editing or
another save. Pass `dpi=...` to override the raster resolution. For line plots,
PDF is preferable for publication because text and strokes remain vector-based:

```python
ds.save_fig(picpath, "curve", fig_type=1)  # PDF
```

To override the publication canvas, supply an existing figure and axes or resize
the returned figure before saving:

```python
fig, ax = plt.subplots(figsize=(6, 4))
ds.add_shows(ax, "all", "current", "voltage")
```

`add_show()`, `add_shows()`, and `add_twin()` use the same temporary
`color`/`colors` and `label`/`labels` rules as the corresponding `show` methods;
plot-time styling does not overwrite stored metadata.

### Sweep Detection And Segment Extraction

`RawData.sweep_runs()` identifies monotonic `up` and `down` runs while allowing
a numeric tolerance for flat or noisy points. Extract a complete branch with
`extract_sweep()`:

```python
descending = rd.extract_sweep("current", "down", run="first")
descending.show("current", "voltage")
```

Use `SweepSegment` to clip ranges inside runs and concatenate them in a chosen
order. Bounds are inclusive and expressed in the selected column's display
unit:

```python
from data_analysis import SweepSegment

segments = [
    SweepSegment("up", run=0, start=0, end="max"),
    SweepSegment("down", run=0, start=0, end="-max"),
]

selected = rd.extract_sweep_segments("current", segments)
selected.show("current", "voltage")
```

Symbolic bounds are resolved independently from the selected run, excluding
zero and NaN values:

- `"max"`: largest positive run value.
- `"min"`: smallest positive run value.
- `"-max"`: most negative run value.
- `"-min"`: negative run value closest to zero.

Keywords can be used for either `start` or `end`. This is useful when repeated
cycles have different amplitudes because each segment follows the extrema of
its own selected run.

For a measurement acquired as `0 -> 100 -> -100 -> 0`, this produces the
ordered trace `0 -> 100`, followed by only the `0 -> -100` portion of the
descending run. Source row order, units, labels, and colors are preserved.

Apply the same segment recipe to a dataset without modifying its original
`data` column:

```python
ds.extract_raw_sweep_segments(
    "current",
    segments,
    result_data_key="data_selected",
)

ds.data_key = "data_selected"
fig, ax = ds.shows("all", "current", "voltage")

# Restore the original RawData column when finished.
ds.data_key = "data"
```

## Measurement Series and Auto Plotting

`DataSet` is the generic container for inventory rows and raw data. Registered
measurement series such as `IVSeries`, `VISeries`, `RHSeries`, `MappingData`,
and `IVnnSeries` are typed wrappers around a `DataSet`; they add
measurement-specific setup, labels, derived columns, and `auto_plot()`
workflows.

If the selected files have an inferable subtype, call `auto_plot()` directly on
the dataset:

```python
from data_analysis import DataSet

ivh = di.get(subtype="IVH")
ds = DataSet.from_inventory(ivh)

ds.auto_plot()
```

You can also create the typed wrapper explicitly. This is useful when the
dataset subtype is mixed, missing, or when you want to choose the scan base
yourself:

```python
from data_analysis import IVSeries, RHSeries

iv = ds.as_series("IV", base="field")
iv.auto_plot(suffix="device_A")

rh = DataSet.from_inventory(di.get(subtype="RHT")).as_series("RH", base="temperature")
rh.auto_plot(SH=True)
```

The wrapper shares the underlying `DataSet` by default, so labels, colors,
derived columns, and rescaling are visible from both objects:

```python
iv = ds.as_series("IV", base="field")
iv.create_labels("field", infosuffix="T")

print(ds.info)
```

Use `copy=True` when you want an independent working copy:

```python
iv_copy = ds.as_series("IV", base="field", copy=True)
iv_copy.auto_plot(suffix="trial")
```

`IVnnT` and `IVnnH` are registered as `IVnnSeries`, so they can use the same
entry point:

```python
ivnn_t = DataSet.from_inventory(di.get(subtype="IVnnT"))
ivnn_t.auto_plot()

ivnn = ivnn_t.as_series("IVnn")
ivnn.auto_plot(
    measures=["v23x", "v23y", "v35x", "v35y"],
    x="i89set",
    picpath="IVnnT/T_dependence",
)
```

### Custom Series

Package code can register a new series with a decorator:

```python
from data_analysis import AbDataSeries, register_series

@register_series(kind="MySeries", subtypes={"MySeriesT": "temperature"})
class MySeries(AbDataSeries):
    def auto_plot(self, **kwargs):
        ...
```

Notebook or runtime code can register an existing class:

```python
from data_analysis import register_series_type

register_series_type(
    kind="MySeries",
    series_class=MySeries,
    subtypes={"MySeriesT": "temperature", "MySeriesH": "field"},
)
```

For reusable plotting protocols, register a strategy function. Runtime
registrations last only for the current Python session; put them in an imported
module if you want them to be persistent.

```python
from data_analysis import register_auto_plot_strategy

def my_protocol(series, **kwargs):
    series.run_plot_recipe(...)

register_auto_plot_strategy("MySeries", my_protocol)
```

Record-aware filters can select files by parsed metadata:

```python
di.get(has="IVgateT")                         # filename substring
di.get(has_alias="v35xsh")                    # column alias exists
di.get(has_measure="v35xsh")                  # alias is a measured output
di.get(has_role=("gate_return", "v76ret"))    # role contains alias
di.get(condition={"temperature": "40K"})      # scalar condition match
```

Unknown filter keys raise `KeyError`, so spelling mistakes fail early instead of
silently returning the wrong files.

## Manual Corrections

Raw `.dat` files are never edited. Corrections are stored in the inventory
`record`. When `save_inventory()` is called, pending edits are appended to
`data_inventory/data_inventory_changelog.jsonl`.

```python
file_id = "001"

di.set_condition(file_id, "temperature", "40", unit="K", reason="filename typo")
di.set_condition(file_id, "field", "-8", unit="T", reason="raw header missing field")
di.rename_alias(file_id, "v35xsh", "v23yfh", reason="header typo")
di.set_role(file_id, "measures", ["v23yfh"])
di.set_column_field(file_id, "v23yfh", "component", "y")
di.set_record_tag(file_id, "checked")

di.save_inventory()
```

To correct a condition in both the inventory and an already-loaded `DataSet`,
pass the dataset to `set_condition()`. A combined value such as `"300mT"` is
accepted; `save=True` immediately writes the inventory JSON and changelog to
the inventory's configured location.

```python
ds = DataSet.from_inventory(di)
di.set_condition("010", "field", "300mT", dataset=ds, save=True,
                 reason="corrected field")

# Equivalent direct entry points for the same inventory-backed correction:
ds.set_condition("010", "field", "1T", save=True, reason="corrected field")
rd = ds.ds.loc[ds._position_from_file_id("010"), "data"]
rd.set_condition("temperature", "300mK", save=True)

iv = ds.as_series("IV", base="field")
iv.set_condition("010", "field", "1T", save=True)
```

The `DataSet` field value and its `RawData` inventory-record metadata are
updated. Measured field samples and raw `.dat` files are not changed. Without
`save=True`, the edit remains in memory until `di.save_inventory()` is called.
`DataSet.from_inventory(di)` retains the inventory link in selected and copied
datasets. Datasets made from a DataFrame or files need `inventory=di` on each
direct call. An independent `RawData` (including one returned by `take_rows()`)
also needs `file_id` and updates only its own record snapshot:

```python
ds.set_condition("010", "field", "1T", inventory=di)
rd.take_rows([0, 1]).set_condition("field", "1T", inventory=di, file_id="010")
```

Series wrappers also expose `set_condition()` directly and return the series
for chaining. With `ds.as_series(..., copy=True)`, the correction updates the
series' copied dataset and the inventory; the original dataset stays unchanged.

### Filename Condition Corrections

Temperature and field tokens support SI prefixes `m`, `u`, `n`, `p`, `k`, and
`a`. For example, `t300m` means 300 mK, `f200m` means 200 mT, and `f20u`
means 20 microtesla. Explicit units also work: `t300mK`, `300mK`, and `f20uT`.
Signed decimal values such as `f-2.5m` are supported. Use `t2kK` or `2kK` for
kilokelvin; `t2K` continues to mean 2 kelvin.

Refresh previously cached filename conditions and save the updated inventory:

```python
di.analyze_filename()
di.save_inventory()
```

Use conditions for scalar values that describe a whole file, even if the key is
not one of the standard fields. For example, a fixed gate value or a bottom gate
voltage can be stored as `gate` or `bottom_gate`:

```python
file_id = "064"

di.set_condition(file_id, "current", "10u", unit="A")
di.set_condition(file_id, "gate", "-10", unit="V")
di.set_condition(file_id, "bottom_gate", "-10", unit="V")
di.save_inventory()
```

If the value is present in the filename, extract it by token position. The
filename is split on underscores:

```python
# NANE35_064_IVnhG_V76_I16_V23_V35_10K_10u
di.set_condition_from_filename("064", "current", token=-1, unit="A")

# NANE35_045_IVnnH_I89_V23_V35_V76_5K_ac1mA
di.set_condition_from_filename("045", "current", token=-1)

# NANE35_045_IVnnH_I89_V23_V35_V76_5K_17.77Hz
di.set_condition_from_filename("045", "frequency", token=-1)

# NANE35_064_IVnhG_V76_I16_V23_V35_10K_-10_f-12
di.set_condition_from_filename("064", "gate", token=-2, unit="V")
di.set_condition_from_filename("064", "bottom_gate", token=-2, unit="V")
di.save_inventory()
```

For `current` and `frequency`, unit suffixes are understood automatically:
`ac1mA` is stored as value `1m` with unit `A`, and `17.77Hz` is stored as
value `17.77` with unit `Hz`.

For safer extraction from irregular filenames, use a regex with a named
`value` group:

```python
di.set_condition_from_filename(
    "064",
    "bottom_gate",
    pattern=r"_(?P<value>-?\d+)_f-12$",
    unit="V",
)
di.save_inventory()
```

Custom scalar conditions are queryable and are exported by
`DataSet.from_inventory()`:

```python
selected = di.get(condition={"bottom_gate": "-10V"})
ds = DataSet.from_inventory(selected)

ds.ds[["filename", "current", "gate", "bottom_gate"]]
ds.meta["units"]["bottom_gate"]
```

## Filtering a DataSet

`DataSet.get()` returns a new dataset and accepts physical values with units:

```python
ds = DataSet.from_inventory(di.get(subtype="IV"))

ds_10k = ds.get(temperature="10K")
ds_selected = ds.get(temperature="10K", subtype="IVnnT")
ds_by_name = ds.get(has="IVnnT")
```

Filtering uses the current dataset values, including manual edits. The subset
has independent row metadata but reuses the loaded `RawData` objects.

Select stable file IDs in a specific order, or remove files while preserving
the current dataset order:

```python
comparison = ds.select(["005", "002", "009"])
without_bad_file = ds.drop("004")
empty = ds.drop("all")
```

## Comparing Devices

Load several saved inventories with explicit device names. The public `file_id`
is namespaced, while `local_file_id` keeps the original short ID:

```python
combined = DataInventory.from_jsons({
    "devA": "devA/data_inventory/data_inventory.json",
    "devB": "devB/data_inventory/data_inventory.json",
})

combined.inventory[["file_id", "device", "local_file_id"]]
combined.get(device="devA", has_measure="v23yfh")
```

## Notes

- `file_id` is the stable identifier for inventory helper methods.
- The dataframe row number is not intended to be stable when files are added or
  removed.
- Temperature and field may be column-backed, such as `temp` or `field`, or
  scalar conditions parsed from the filename.

## License

This project is licensed under the MIT License.
