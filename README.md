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
`record` and every edit is appended to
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
