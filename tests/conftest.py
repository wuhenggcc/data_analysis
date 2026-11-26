import json
from pathlib import Path

import pytest

from data_analysis import Catalog, Column, Measurement, MeasurementRecord, Source


@pytest.fixture
def baseline():
    return json.loads((Path(__file__).parent / "fixtures/scientific_baseline.json").read_text())["cases"]


@pytest.fixture
def make_measurement():
    def make(values, units=None, conditions=None, roles=None, metadata=None, measurement_id="001"):
        units = units or {}
        columns = tuple(
            Column(alias=k, unit=units.get(k, "a.u."), **(metadata or {}).get(k, {})) for k in values
        )
        record = MeasurementRecord(
            id=measurement_id,
            source=Source(path="memory"),
            columns=columns,
            conditions=conditions or {},
            roles=roles or {},
        )
        return Measurement(record, values)

    return make


@pytest.fixture
def make_catalog(tmp_path):
    def make(count=2, *, current=None, units=("uA", "mV"), subtype="IVnnT"):
        root = tmp_path / "raw"
        root.mkdir(exist_ok=True)
        x = current if current is not None else [0, 1, 2, 3, 2, 1, 0, -1, -2, -1, 0]
        for i in range(count):
            path = root / f"device_{i + 1:03d}_{subtype}_I16_V23_{2 + i * 2}K_ac1uA.dat"
            path.write_text(
                f"timestamp\tset_curr_16 ({units[0]})\tmeas_volt_X_23FH ({units[1]})\tmeas_volt_Y_23FH ({units[1]})\tfield (T)\ttemperature (K)\n"
                + "\n".join(
                    f"{100 + j}\t{value}\t{value * (i + 2)}\t{value * (i + 3)}\t{value}\t{2 + i * 2}"
                    for j, value in enumerate(x)
                )
                + "\n",
                encoding="utf-8",
            )
        return Catalog.scan(root)

    return make
