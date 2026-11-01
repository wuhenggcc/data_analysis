import json

import pandas as pd
import pytest

from data_analysis import DataInventory, DataSet


def _inventory(tmp_path, count=2):
    raw_dir = tmp_path / 'raw_data'
    raw_dir.mkdir()
    raw_paths = []
    for number in range(1, count + 1):
        path = raw_dir / f'dev_{number:03d}_IVT_I16_V23_10K_{number}T.dat'
        path.write_text(
            'timestamp\tset_curr_16 (A)\tmeas_volt_X_23 (V)\ttemperature (K)\tfield (T)\n'
            '0\t0\t0\t10\t0\n'
            '1\t1\t2\t10\t1\n',
            encoding='utf-8',
        )
        raw_paths.append(path)
    inventory_path = tmp_path / 'inventory' / 'data_inventory.json'
    di = DataInventory.init_from_filedir(raw_dir, inventory_path=inventory_path)
    di.analyze_filename()
    di.save_inventory()
    return di, DataSet.from_inventory(di), inventory_path, raw_paths


def _events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_immediate_save_synchronizes_dataset_and_raw_records(tmp_path):
    di, ds, path, raw_paths = _inventory(tmp_path)
    raw = ds.ds.loc[0, 'data']
    derived = raw.take_rows([0, 1])
    ds.ds['mapping_data'] = pd.Series([derived, ''], dtype=object)
    original_samples = raw.data.copy(deep=True)
    original_files = [item.read_bytes() for item in raw_paths]

    di.set_condition('001', 'field', '300mT', dataset=ds, save=True, reason='corrected field')

    condition = di.record('001').conditions['field']
    assert condition.unit == 'T'
    assert ds._physical_scalar_at(0, 'field').rvalue == pytest.approx(0.3)
    assert str(ds.columns.loc[ds.columns['full'] == 'field', 'unit'].iloc[0]) == 'T'
    assert raw._inventory_record.conditions['field'] == condition
    assert derived._inventory_record.conditions['field'] == condition
    assert DataInventory._record_from_json(ds.ds.loc[0, 'record']).conditions['field'] == condition
    pd.testing.assert_frame_equal(raw.data, original_samples)
    assert [item.read_bytes() for item in raw_paths] == original_files
    assert DataInventory.from_json(path).record('001').conditions['field'] == condition
    events = _events(path.with_name('data_inventory_changelog.jsonl'))
    assert len(events) == 1
    assert events[0]['reason'] == 'corrected field'
    assert events[0]['path'] == 'conditions.field'


def test_deferred_save_and_batch_update_do_not_duplicate_history(tmp_path):
    di, ds, path, _ = _inventory(tmp_path)
    history = path.with_name('data_inventory_changelog.jsonl')

    di.set_condition(['001', '002'], 'temperature', '1', unit='K', dataset=ds)

    assert not history.exists()
    assert DataInventory.from_json(path).record('001').conditions['temperature'].value == '10'
    assert all(ds._physical_scalar_at(row, 'temperature').rvalue == 1 for row in ds.ds.index)
    di.save_inventory()
    assert len(_events(history)) == 2
    di.save_inventory()
    assert len(_events(history)) == 2


def test_filtered_view_save_updates_full_inventory(tmp_path):
    di, ds, path, _ = _inventory(tmp_path)
    di.set_condition('002', 'gate', '1V')
    selected = di.get(filename=di.inventory.loc[0, 'filename']).select('001')

    selected.set_condition('001', 'field', '4', unit='T', dataset=ds, save=True)

    persisted = DataInventory.from_json(path)
    assert len(persisted.inventory) == 2
    assert persisted.record('001').conditions['field'].value == '4'
    assert persisted.record('002').conditions['field'].value == '2'
    assert persisted.record('002').conditions['gate'].value == '1'
    assert di.record('001').conditions['field'].value == '4'
    assert selected.record('001').conditions['field'].value == '4'
    assert len(_events(path.with_name('data_inventory_changelog.jsonl'))) == 2


def test_custom_condition_converts_into_established_unit(tmp_path):
    di, ds, path, _ = _inventory(tmp_path, count=1)

    di.set_condition('001', 'gate', '300mV', dataset=ds, save=True)
    assert ds._physical_scalar_at(0, 'gate').rvalue == pytest.approx(0.3)
    assert 'gate' in ds.info_columns
    assert str(ds.columns.loc[ds.columns['full'] == 'gate', 'unit'].iloc[0]) == 'mV'

    di.set_condition('001', 'gate', '1V', dataset=ds, save=True)
    condition = DataInventory.from_json(path).record('001').conditions['gate']
    assert condition.unit == 'mV'
    assert condition.value == '1000'
    assert ds._physical_scalar_at(0, 'gate').rvalue == pytest.approx(1)


def test_save_failure_keeps_pending_event_for_retry(tmp_path, monkeypatch):
    di, ds, path, _ = _inventory(tmp_path, count=1)
    before = path.read_bytes()
    save_inventory = di.save_inventory

    def fail_save():
        raise OSError('disk unavailable')

    monkeypatch.setattr(di, 'save_inventory', fail_save)
    with pytest.raises(OSError, match='disk unavailable'):
        di.set_condition('001', 'field', '3T', dataset=ds, save=True)

    assert path.read_bytes() == before
    assert len(di._pending_changelog) == 1
    assert ds._physical_scalar_at(0, 'field').rvalue == 3

    monkeypatch.setattr(di, 'save_inventory', save_inventory)
    di.save_inventory()
    assert len(_events(path.with_name('data_inventory_changelog.jsonl'))) == 1


def test_invalid_batch_leaves_inventory_dataset_and_history_unchanged(tmp_path):
    di, ds, path, _ = _inventory(tmp_path)
    before_json = path.read_bytes()
    before_field = di.record('001').conditions['field']
    before_value = ds.ds.loc[0, 'field']

    with pytest.raises(KeyError, match='999'):
        di.set_condition(['001', '999'], 'field', '3T', dataset=ds, save=True)
    with pytest.raises(TypeError, match='incompatible units'):
        di.set_condition('001', 'field', '3A', dataset=ds, save=True)
    with pytest.raises(KeyError, match='002'):
        di.set_condition('002', 'field', '3T', dataset=DataSet.from_inventory(di.select('001')))

    assert di.record('001').conditions['field'] == before_field
    assert ds.ds.loc[0, 'field'] == before_value
    assert path.read_bytes() == before_json
    assert di._pending_changelog == []


def test_column_condition_cannot_sync_dataset(tmp_path):
    di, ds, _, _ = _inventory(tmp_path)

    with pytest.raises(ValueError, match='scalar'):
        di.set_condition('001', 'field_measured', '', kind='column', alias='fmeas', dataset=ds)


@pytest.mark.parametrize(
    ('value', 'unit', 'expected'),
    [('1T', '', 1), ('300mT', '', 0.3), ('3m', 'T', 0.003), ('1', 'T', 1)],
)
def test_scalar_value_forms_keep_field_dimensions(tmp_path, value, unit, expected):
    di, ds, _, _ = _inventory(tmp_path, count=1)

    di.set_condition('001', 'field', value, unit=unit, dataset=ds)

    assert ds._physical_scalar_at(0, 'field').rvalue == pytest.approx(expected)
    assert di.record('001').conditions['field'].unit == 'T'


def test_combined_temperature_unit_survives_reload(tmp_path):
    di, ds, path, _ = _inventory(tmp_path, count=1)

    di.set_condition('001', 'temperature', '300mK', dataset=ds, save=True)

    reloaded = DataSet.from_inventory(DataInventory.from_json(path))
    assert ds._physical_scalar_at(0, 'temperature').rvalue == pytest.approx(0.3)
    assert reloaded._physical_scalar_at(0, 'temperature').rvalue == pytest.approx(0.3)


def test_direct_dataset_and_bound_raw_setters_save_once(tmp_path):
    di, ds, path, raw_paths = _inventory(tmp_path, count=1)
    raw = ds.ds.loc[0, 'data']
    derived = raw.take_rows([0, 1])
    ds.ds['mapping_data'] = pd.Series([derived], dtype=object)
    samples = raw.data.copy(deep=True)
    file_bytes = raw_paths[0].read_bytes()

    assert ds.set_condition('001', 'field', '300mT', save=True, reason='field fix') is ds
    assert raw.set_condition('temperature', '300mK', save=True, reason='temperature fix') is raw

    assert di.record('001').conditions['field'].value == '0.3'
    assert ds._physical_scalar_at(0, 'field').rvalue == pytest.approx(0.3)
    assert ds._physical_scalar_at(0, 'temperature').rvalue == pytest.approx(0.3)
    for item in (raw, derived):
        assert item._inventory_record.conditions['field'] == di.record('001').conditions['field']
        assert item._inventory_record.conditions['temperature'] == di.record('001').conditions['temperature']
    assert DataInventory.from_json(path).record('001').conditions['temperature'].value == '0.3'
    assert [event['reason'] for event in _events(path.with_name('data_inventory_changelog.jsonl'))] == [
        'field fix', 'temperature fix',
    ]
    pd.testing.assert_frame_equal(raw.data, samples)
    assert raw_paths[0].read_bytes() == file_bytes


def test_direct_setter_deferred_save_and_explicit_inventory(tmp_path):
    di, ds, path, _ = _inventory(tmp_path, count=1)
    plain = DataSet(ds.ds.copy(deep=True))
    history = path.with_name('data_inventory_changelog.jsonl')
    assert plain.ds.loc[0, 'data'] is not ds.ds.loc[0, 'data']

    with pytest.raises(ValueError, match='inventory context'):
        plain.set_condition('001', 'field', '2T')
    with pytest.raises(ValueError, match='inventory context'):
        plain.ds.loc[0, 'data'].set_condition('field', '2T')

    assert plain.set_condition('001', 'field', '2T', inventory=di, source='user') is plain
    assert di.record('001').conditions['field'].value == '2'
    assert plain._physical_scalar_at(0, 'field').rvalue == 2
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert ds.ds.loc[0, 'data']._inventory_record.conditions['field'].value == '1'
    assert not history.exists()
    plain.ds.loc[0, 'data'].set_condition('temperature', '2K', inventory=di)
    di.save_inventory()
    assert len(_events(history)) == 2
    assert DataInventory.from_json(path).record('001').conditions['temperature'].value == '2'


def test_filtered_and_copied_dataset_rebind_raw_objects(tmp_path):
    di, ds, path, _ = _inventory(tmp_path)
    filtered = DataSet.from_inventory(di.select('001'))
    selected = ds.select('001')
    copied = ds.as_series('IV', base='field', copy=True).dataset
    original_raw = ds.ds.loc[0, 'data']

    assert selected.ds.loc[0, 'data'] is not original_raw
    assert copied.ds.loc[0, 'data'] is not original_raw
    assert selected._inventory is di
    assert copied._inventory is di
    filtered.ds.loc[0, 'data'].set_condition('field', '2T', save=True)
    assert len(DataInventory.from_json(path).inventory) == 2
    selected.ds.loc[0, 'data'].set_condition('temperature', '2K')
    copied.ds.loc[0, 'data'].set_condition('field', '3T')
    assert filtered._physical_scalar_at(0, 'field').rvalue == 2
    assert selected._physical_scalar_at(0, 'temperature').rvalue == 2
    assert copied._physical_scalar_at(0, 'field').rvalue == 3
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert original_raw._inventory_record.conditions['field'].value == '1'


def test_detached_raw_requires_context_and_updates_only_its_record(tmp_path):
    di, ds, path, _ = _inventory(tmp_path, count=1)
    original = ds.ds.loc[0, 'data']
    detached = original.take_rows([0])

    with pytest.raises(ValueError, match='inventory and file_id'):
        detached.set_condition('field', '2T')
    with pytest.raises(KeyError, match='999'):
        detached.set_condition('field', '2T', inventory=di, file_id='999')
    assert detached.set_condition('field', '2T', inventory=di, file_id='001', save=True) is detached
    assert detached._inventory_record.conditions['field'].value == '2'
    assert original._inventory_record.conditions['field'].value == '1'
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert DataInventory.from_json(path).record('001').conditions['field'].value == '2'


def test_direct_setters_validate_identity_and_units_before_change(tmp_path):
    di, ds, _, _ = _inventory(tmp_path, count=1)
    raw = ds.ds.loc[0, 'data']
    before = di.record('001').conditions['field']

    with pytest.raises(ValueError, match='belongs to file_id'):
        raw.set_condition('field', '2T', file_id='999')
    with pytest.raises(TypeError, match='incompatible units'):
        ds.set_condition('001', 'field', '2A')
    with pytest.raises(KeyError, match='999'):
        ds.set_condition('999', 'field', '2T')
    assert di.record('001').conditions['field'] == before
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert di._pending_changelog == []


@pytest.mark.parametrize(('kind', 'base'), [('IV', 'field'), ('RH', 'temperature')])
def test_series_set_condition_is_chainable_and_saves(tmp_path, kind, base):
    di, ds, path, _ = _inventory(tmp_path, count=1)
    series = ds.as_series(kind, base=base)

    assert series.set_condition(
        '001', 'field', '300mT', save=True, source='user', reason='series fix',
    ) is series

    condition = di.record('001').conditions['field']
    assert condition.value == '0.3'
    assert condition.source == 'user'
    assert ds._physical_scalar_at(0, 'field').rvalue == pytest.approx(0.3)
    assert ds.ds.loc[0, 'data']._inventory_record.conditions['field'] == condition
    assert DataInventory.from_json(path).record('001').conditions['field'] == condition
    events = _events(path.with_name('data_inventory_changelog.jsonl'))
    assert len(events) == 1
    assert events[0]['reason'] == 'series fix'


def test_series_set_condition_supports_explicit_inventory_and_deferred_save(tmp_path):
    di, ds, path, _ = _inventory(tmp_path, count=1)
    plain = DataSet(ds.ds.copy(deep=True))
    series = plain.as_series('IV', base='field')
    history = path.with_name('data_inventory_changelog.jsonl')

    with pytest.raises(ValueError, match='inventory context'):
        series.set_condition('001', 'field', '2T')
    assert series.set_condition('001', 'field', '2T', inventory=di) is series
    assert plain._physical_scalar_at(0, 'field').rvalue == 2
    assert plain.ds.loc[0, 'data']._inventory_record.conditions['field'].value == '2'
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert not history.exists()
    di.save_inventory()
    assert DataInventory.from_json(path).record('001').conditions['field'].value == '2'
    assert len(_events(history)) == 1


def test_copied_series_set_condition_keeps_original_dataset_snapshot(tmp_path):
    di, ds, _, _ = _inventory(tmp_path, count=1)
    series = ds.as_series('IV', base='field', copy=True)
    original_raw = ds.ds.loc[0, 'data']

    assert series.set_condition('001', 'field', '3T') is series
    assert di.record('001').conditions['field'].value == '3'
    assert series.dataset._physical_scalar_at(0, 'field').rvalue == 3
    assert series.ds.loc[0, 'data']._inventory_record.conditions['field'].value == '3'
    assert ds._physical_scalar_at(0, 'field').rvalue == 1
    assert original_raw._inventory_record.conditions['field'].value == '1'
    with pytest.raises(TypeError, match='incompatible units'):
        series.set_condition('001', 'field', '2A')
    assert di.record('001').conditions['field'].value == '3'
