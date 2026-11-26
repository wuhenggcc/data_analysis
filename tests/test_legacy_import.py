import json
from pathlib import Path

import pytest

from data_analysis import Catalog, DomainError
from data_analysis.io.legacy import import_legacy


def legacy_inventory(catalog, path, events=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in catalog.records:
        value = {
            "sample": record.sample,
            "order": record.order,
            "curve_type": record.kind,
            "subtype": record.subtype,
            "columns": {
                c.alias: {
                    "idx": c.source_index,
                    "raw": c.source_header,
                    "alias": c.alias,
                    "kind": c.signal_kind,
                    "unit": c.unit,
                    "channel": c.channel,
                    "role": c.role,
                    "component": c.component,
                    "harmonic": c.harmonic,
                }
                for c in record.columns
                if c.source_index is not None
            },
            "conditions": {
                k: {**c.model_dump(), "value": str(c.value)} if c.kind == "scalar" else c.model_dump()
                for k, c in record.conditions.items()
            },
            "roles": {k: [a for a in v if a != "etime"] for k, v in record.roles.items()},
            "tags": record.tags,
            "filename_tokens": record.filename_tokens,
            "sidecar": record.sidecar,
        }
        rows.append(
            {
                "file_id": record.id,
                "filedir": str(Path(record.source.path).parent),
                "filename": Path(record.source.path).stem,
                "record": json.dumps(value),
                "device": record.device,
                "local_file_id": record.local_id,
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if events:
        path.with_name("data_inventory_changelog.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )
    return path


def test_import_preserves_snapshot_metadata_and_raw_files(make_catalog, tmp_path):
    old = make_catalog(1)
    raw_path = Path(old.record("001").source.path)
    raw_before = raw_path.read_bytes()
    old.set_condition("001", "field", "300mT")
    old.correct("001", "rename_alias", old="v23xfh", new="signal")
    old.correct("001", "set_tags", tags=["checked"])
    source = legacy_inventory(old, tmp_path / "old/data_inventory.json")
    before = source.read_bytes()
    destination = tmp_path / "new/inventory.json"
    imported = import_legacy(source, destination)
    assert imported.ids == ("001",)
    assert imported.record("001").scalar("field").to("T") == pytest.approx(0.3)
    assert imported.record("001").column("signal").channel == "23"
    assert imported.record("001").tags == ("checked",)
    assert imported.load("001")["signal"].tolist() == old.load("001")["signal"].tolist()
    assert Catalog.open(destination).record("001") == imported.record("001")
    assert source.read_bytes() == before and raw_path.read_bytes() == raw_before
    # A source change reparses metadata and reapplies imported corrections.
    raw_path.write_bytes(raw_before + b"200\t1\t2\t3\t1\t2\n")
    refreshed = Catalog.scan(raw_path.parent, previous=imported)
    assert refreshed.record("001").column("signal")
    assert refreshed.record("001").scalar("field").to("T") == pytest.approx(0.3)


def test_history_after_snapshot_and_original_audit(make_catalog, tmp_path):
    old = make_catalog(1)
    events = [
        {
            "file_id": "001",
            "operation": "set_condition",
            "path": "conditions.field",
            "new_value": {"kind": "scalar", "value": "300m", "unit": "T", "source": "manual"},
            "reason": "correct",
        }
    ]
    source = legacy_inventory(old, tmp_path / "old/data_inventory.json", events)
    destination = tmp_path / "v2/inventory.json"
    imported = import_legacy(source, destination)
    assert imported.record("001").scalar("field").to("T") == pytest.approx(0.3)
    audit = [
        json.loads(line)
        for line in (destination.parent / json.loads(destination.read_text())["legacy_history"])
        .read_text()
        .splitlines()
    ]
    assert audit[0]["event"] == events[0]
    assert imported.history[0].reason == "correct"


def test_history_alias_chain_replays_from_raw(make_catalog, tmp_path):
    old = make_catalog(1)
    column = old.record("001").column("v23xfh")
    events = []
    for before, after in [("v23xfh", "signal"), ("signal", "final")]:
        events.append(
            {
                "file_id": "001",
                "operation": "rename_alias",
                "path": f"columns.{before}",
                "new_value": {"alias": after},
            }
        )
    old.correct("001", "rename_alias", old="v23xfh", new="final")
    source = legacy_inventory(old, tmp_path / "old/data_inventory.json", events)
    imported = import_legacy(source, tmp_path / "v2.json")
    assert imported.record("001").column("final").source_index == column.source_index


@pytest.mark.parametrize(
    "bad_event",
    [
        {"file_id": "999", "operation": "set_record_tag", "path": "tags", "new_value": []},
        {"file_id": "001", "operation": "unknown", "path": "tags", "new_value": []},
    ],
)
def test_unresolved_history_aborts_import(make_catalog, tmp_path, bad_event):
    source = legacy_inventory(make_catalog(1), tmp_path / "old/data_inventory.json", [bad_event])
    destination = tmp_path / "v2.json"
    with pytest.raises(DomainError) as caught:
        import_legacy(source, destination)
    assert caught.value.diagnostic.code == "legacy_import_failed"
    assert caught.value.diagnostic.context["diagnostics"][0]["context"]["line"] == 1
    assert not destination.exists()


def test_malformed_records_and_id_conflicts(make_catalog, tmp_path):
    source = legacy_inventory(make_catalog(1), tmp_path / "old/data_inventory.json")
    source.write_text(source.read_text() + source.read_text())
    with pytest.raises(DomainError):
        import_legacy(source, tmp_path / "v2.json")
    source.write_text("{broken\n")
    with pytest.raises(DomainError):
        import_legacy(source, tmp_path / "v2.json")


def test_combined_device_import(make_catalog, tmp_path):
    old = make_catalog(1)
    a = legacy_inventory(old, tmp_path / "a/data_inventory.json")
    b = legacy_inventory(old, tmp_path / "b/data_inventory.json")
    combined = import_legacy({"deviceA": a, "deviceB": b}, tmp_path / "combined.json")
    assert combined.ids == ("deviceA:001", "deviceB:001")
    assert combined.record("deviceA:001").local_id == "001"
    with pytest.raises(DomainError):
        import_legacy(a, a)
