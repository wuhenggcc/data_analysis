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

For files with many measured outputs, use the dynamic measure list:

```python
file_id = iv_gate.inventory.loc[0, "file_id"]
measures = iv_gate.measures(file_id)

for alias in measures:
    fig, ax = ds.show(0, "v76ret", alias, label=alias)
    ds.show_legend(ax)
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

### Filename Condition Corrections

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
