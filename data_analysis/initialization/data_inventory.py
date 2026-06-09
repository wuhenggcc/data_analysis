import pandas as pd
import os
import hashlib
import re
import json
from dataclasses import asdict, dataclass

from data_analysis.quantity import PhysNum
from data_analysis.general import check_iter
from data_analysis.general.column_alias import HeaderColumn, parse_header_columns, alias_map


@dataclass(frozen=True)
class FilenameSignal:
    kind: str
    channel: str
    role: str = ''


@dataclass(frozen=True)
class InventoryAliases:
    source: str = ''
    gate: str = ''
    measures: tuple = ()


@dataclass(frozen=True)
class QuantityInfo:
    kind: str
    alias: str = ''
    value: str = ''
    unit: str = ''
    source: str = ''


@dataclass(frozen=True)
class InventoryRecord:
    sample: str
    order: str
    curve_type: str
    subtype: str
    columns: dict
    roles: dict
    conditions: dict
    filename_tokens: list
    sidecar: dict
    tags: list

def init_empty_inventory():
    inventory = {}
    inventory['filedir'] = []
    inventory['filename'] = []
    inventory['order'] = []
    inventory['type'] = []
    inventory['subtype'] = []
    inventory['tag'] = []
    inventory['temperature'] = []
    inventory['current'] = []
    inventory['field'] = []
    inventory['source'] = []
    inventory['measure_1'] = []
    inventory['measure_2'] = []
    inventory['measure_3'] = []
    inventory['idx_temperature'] = []
    inventory['idx_field'] = []
    inventory['idx_source'] = []
    inventory['idx_measure_1'] = []
    inventory['idx_measure_2'] = []
    inventory['idx_measure_3'] = []
    inventory['idx_time'] = []
    inventory['source_alias'] = []
    inventory['gate_alias'] = []
    inventory['measure_1_alias'] = []
    inventory['measure_2_alias'] = []
    inventory['measure_3_alias'] = []
    inventory['columns'] = []
    inventory['record'] = []
    inventory['file_id'] = []
    inventory['relpath'] = []
    inventory['file_size'] = []
    inventory['modified_time'] = []
    inventory['header_hash'] = []
    inventory['needs_analysis'] = []
    return inventory

class DataInventory():
    _dtype = {
        'filedir': str,
        'filename': str,
        'order': str,
        'type': str,
        'subtype': str,
        'tag': str,
        'temperature': str,
        'current': str,
        'field': str,
        'source': str,
        'measure_1': str,
        'measure_2': str,
        'measure_3': str,
        'idx_temperature': str,
        'idx_field': str,
        'idx_source': str,
        'idx_measure_1': str,
        'idx_measure_2': str,
        'idx_measure_3': str,
        'idx_time': str,
        'source_alias': str,
        'gate_alias': str,
        'measure_1_alias': str,
        'measure_2_alias': str,
        'measure_3_alias': str,
        'columns': str,
        'record': str,
        'file_id': str,
        'relpath': str,
        'file_size': str,
        'modified_time': str,
        'header_hash': str,
        'needs_analysis': str,
    }

    _curve_type_re = re.compile(r'^(IV|VI|RH|RT)', re.IGNORECASE)
    _signal_re = re.compile(r'^(?P<kind>[IV])(?P<channel>[A-Za-z0-9]+)(?:\((?P<role>[^)]+)\))?$')


    def __init__(self, inventory: pd.DataFrame) -> None:
        self.inventory = inventory.astype(object)
    

    @classmethod
    def init_from_filedir(cls, filedir=None, inventory_path=None, use_cache=True, analyze_changed=True):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'raw_data')
        inventory = cls._scan_filedir(filedir)
        cache_loaded = False
        if use_cache:
            filepath = cls._inventory_path(inventory_path)
            if os.path.exists(filepath):
                cached = cls.from_json(filepath).inventory
                inventory = cls._merge_cached_inventory(inventory, cached)
                cache_loaded = True
        data_inventory = cls(inventory)
        if analyze_changed and cache_loaded:
            data_inventory.analyze_changed()
        return data_inventory

    @classmethod
    def _scan_filedir(cls, filedir):
        inventory = init_empty_inventory()
        for root, dirs, files in os.walk(filedir):
            files = sorted(files)
            for file in files:
                if file.endswith('.dat'):
                    fullpath = os.path.join(root, file)
                    relpath = os.path.relpath(fullpath)
                    file_stat = os.stat(fullpath)
                    for key in inventory.keys():
                        if key == 'filedir':
                            inventory[key].append(os.path.relpath(root))
                        elif key == 'filename':
                            inventory[key].append(file[:-4])
                        elif key == 'file_id':
                            inventory[key].append(cls._make_file_id(relpath))
                        elif key == 'relpath':
                            inventory[key].append(relpath)
                        elif key == 'file_size':
                            inventory[key].append(str(file_stat.st_size))
                        elif key == 'modified_time':
                            inventory[key].append(str(file_stat.st_mtime_ns))
                        elif key == 'header_hash':
                            inventory[key].append('')
                        elif key == 'needs_analysis':
                            inventory[key].append('True')
                        else:
                            inventory[key].append('')
        inventory = pd.DataFrame(inventory)
        return cls._sort_inventory(inventory).reset_index(drop=True)

    @staticmethod
    def _inventory_path(filepath=None):
        if filepath is not None:
            return filepath
        temppath = os.getcwd()
        return os.path.join(temppath, 'data_inventory', 'data_inventory.json')

    @staticmethod
    def _make_file_id(relpath):
        normalized = relpath.replace(os.sep, '/')
        return hashlib.sha1(normalized.encode('utf-8')).hexdigest()[:12]

    @staticmethod
    def _header_hash(filepath):
        with open(filepath, encoding='utf-8', errors='replace') as rf:
            header = rf.readline()
        return hashlib.sha1(header.encode('utf-8')).hexdigest()

    @staticmethod
    def _columns_to_json(header_columns):
        return json.dumps([asdict(column) for column in header_columns])

    @staticmethod
    def _columns_from_json(columns_json):
        if columns_json in ('', None) or pd.isna(columns_json):
            return None
        try:
            columns = json.loads(columns_json)
        except (TypeError, json.JSONDecodeError):
            return None
        return [HeaderColumn(**column) for column in columns]

    @staticmethod
    def _record_to_json(record):
        return json.dumps(asdict(record))

    @staticmethod
    def _record_from_json(record_json):
        if record_json in ('', None) or pd.isna(record_json):
            return None
        try:
            data = json.loads(record_json)
        except (TypeError, json.JSONDecodeError):
            return None
        data['conditions'] = {
            key: QuantityInfo(**value)
            for key, value in data.get('conditions', {}).items()
        }
        return InventoryRecord(**data)

    @staticmethod
    def _sort_inventory(inventory):
        temp = inventory.copy()
        temp['_sort_date'] = temp['filedir'].str.extract(r'(\d{8})', expand=False).fillna('')
        temp['_sort_order'] = pd.to_numeric(temp['filename'].str.extract(r'^[^_]+_(\d+)', expand=False), errors='coerce')
        temp['_sort_mtime'] = pd.to_numeric(temp['modified_time'], errors='coerce')
        temp = temp.sort_values(
            by=['_sort_date', '_sort_order', '_sort_mtime', 'filename'],
            na_position='last',
            ignore_index=True,
        )
        return temp.drop(columns=['_sort_date', '_sort_order', '_sort_mtime'])

    @classmethod
    def _merge_cached_inventory(cls, inventory, cached):
        cached = cached.copy().astype(object)
        missing_columns = set(init_empty_inventory().keys()) - set(cached.columns)
        force_alias_analysis = any(key.endswith('_alias') for key in missing_columns) or 'record' in missing_columns
        for key in init_empty_inventory().keys():
            if key not in cached.columns:
                cached[key] = ''
        missing_relpath = cached['relpath'].isna() | (cached['relpath'] == '')
        cached.loc[missing_relpath, 'relpath'] = cached.loc[missing_relpath].apply(
            lambda row: os.path.join(str(row['filedir']), str(row['filename']) + '.dat'),
            axis=1,
        )
        missing_file_id = cached['file_id'].isna() | (cached['file_id'] == '')
        cached.loc[missing_file_id, 'file_id'] = cached.loc[missing_file_id, 'relpath'].map(cls._make_file_id)
        cached_order = {relpath: order for order, relpath in enumerate(cached['relpath'])}
        cached_by_relpath = cached.set_index('relpath', drop=False)
        merged_rows = []
        new_file_count = 0
        for _, row in inventory.iterrows():
            relpath = row['relpath']
            if relpath not in cached_by_relpath.index:
                row = row.copy()
                row['_cached_order'] = len(cached_order) + new_file_count
                new_file_count += 1
                merged_rows.append(row)
                continue
            old_row = cached_by_relpath.loc[relpath].copy()
            unchanged = all(
                str(old_row.get(key, '')) == str(row[key])
                for key in ['file_size', 'modified_time']
            ) and not force_alias_analysis and str(old_row.get('columns', '')) != '' and str(old_row.get('record', '')) != ''
            for key in ['file_id', 'relpath', 'filedir', 'filename', 'file_size', 'modified_time']:
                old_row[key] = row[key]
            old_row['needs_analysis'] = str(not unchanged)
            old_row['_cached_order'] = cached_order[relpath]
            merged_rows.append(old_row)
        merged = pd.DataFrame(merged_rows)
        return merged.sort_values('_cached_order', ignore_index=True).drop(columns=['_cached_order'])
    
    @classmethod
    def from_json(cls, filepath=None):
        filepath = cls._inventory_path(filepath)
        tempdf = pd.read_json(filepath, orient='records', lines=True, dtype=DataInventory._dtype)
        for key in init_empty_inventory().keys():
            if key not in tempdf.columns:
                tempdf[key] = ''
        return cls(tempdf)
    
    def analyze_changed(self):
        changed_rows = self.inventory.index[
            self.inventory['needs_analysis'].isin([True, 'True', 'true', '1', 1])
        ]
        self.analyze_filename(changed_rows)

    def analyze_filename(self, rows=None):
        if rows is None:
            rows = self.inventory.index
        else:
            rows = check_iter(rows)
        for idx in rows:
            self._analyze_file(idx)
            self.inventory.loc[idx, 'needs_analysis'] = 'False'

    def _analyze_file(self, idx):
        infos = self.inventory.loc[idx, 'filename'].split('_')
        if len(infos) < 3:
            print(f"{idx}: Can't parse filename {self.inventory.loc[idx, 'filename']}. Please enter it manually.")
            return
        sample, order, subtype = infos[:3]
        curve_type = self._parse_curve_type(subtype)
        if curve_type == '':
            print(f"{idx}: Can't read curve type from its filename "+
                  f"{self.inventory.loc[idx, 'filename']}. Please enter it manually.")

        self.inventory.loc[idx, 'order'] = order
        self.inventory.loc[idx, 'subtype'] = subtype
        self.inventory.loc[idx, 'type'] = curve_type

        header_columns = self._read_header_columns(idx)
        record = self._build_record(idx, sample, order, curve_type, subtype, infos, header_columns)
        self.inventory.loc[idx, 'record'] = self._record_to_json(record)
        self._apply_record_compatibility(idx, record)

    def _build_record(self, idx, sample, order, curve_type, subtype, infos, header_columns):
        columns = {column.alias: asdict(column) for column in header_columns}
        roles = self._build_roles(infos, header_columns, curve_type)
        conditions = self._build_conditions(infos, header_columns)
        sidecar = self._read_sidecar(idx)
        tags = [token for token in infos[3:] if token and self._parse_signal_token(token) is None]
        return InventoryRecord(
            sample=sample,
            order=order,
            curve_type=curve_type,
            subtype=subtype,
            columns=columns,
            roles=roles,
            conditions=conditions,
            filename_tokens=infos,
            sidecar=sidecar,
            tags=tags,
        )

    def _build_roles(self, infos, header_columns, curve_type):
        roles = {
            'time': [column.alias for column in header_columns if column.kind == 'time'],
            'temperature': [column.alias for column in header_columns if column.kind == 'temperature'],
            'field': [column.alias for column in header_columns if column.kind == 'field'],
            'source': [],
            'source_return': [],
            'gate': [],
            'gate_return': [],
            'measures': [],
            'voltage_sources': [column.alias for column in header_columns if column.kind == 'voltage_source' and column.role == 'set'],
            'current_sources': [column.alias for column in header_columns if column.kind == 'current_source' and column.role == 'set'],
        }
        signals = [self._parse_signal_token(token) for token in infos[3:]]
        signals = [signal for signal in signals if signal is not None]
        measure_channels = []
        for signal in signals:
            if signal.kind == 'i':
                set_alias = self._find_header_alias(header_columns, 'current_source', signal.channel, role='set')
                ret_alias = self._find_header_alias(header_columns, 'current_source', signal.channel, role='ret')
                if set_alias and not roles['source']:
                    roles['source'].append(set_alias)
                if ret_alias and not roles['source_return']:
                    roles['source_return'].append(ret_alias)
            elif signal.kind == 'v':
                set_alias = self._find_header_alias(header_columns, 'voltage_source', signal.channel, role='set')
                ret_alias = self._find_header_alias(header_columns, 'voltage_source', signal.channel, role='ret')
                if signal.role == 'gate':
                    if set_alias:
                        roles['gate'].append(set_alias)
                    if ret_alias:
                        roles['gate_return'].append(ret_alias)
                else:
                    measure_channels.append(signal.channel)

        if not roles['source'] and roles['voltage_sources']:
            roles['source'].append(roles['voltage_sources'][0])

        if measure_channels:
            for channel in measure_channels:
                roles['measures'].extend(
                    column.alias for column in header_columns
                    if column.kind == 'voltage_measure' and column.channel == channel
                )
        else:
            roles['measures'] = [
                column.alias for column in header_columns if column.kind == 'voltage_measure'
            ]
        roles['measures'] = list(dict.fromkeys(roles['measures']))
        for key, value in roles.items():
            roles[key] = list(dict.fromkeys(value))
        return roles

    def _build_conditions(self, infos, header_columns):
        conditions = {}
        temp_alias = self._find_header_alias(header_columns, 'temperature')
        field_alias = self._find_header_alias(header_columns, 'field')
        if temp_alias:
            conditions['temperature'] = QuantityInfo('column', alias=temp_alias, unit='K', source='header')
        else:
            value = self._parse_temperature_value(infos)
            if value:
                conditions['temperature'] = QuantityInfo('scalar', value=value, unit='K', source='filename')
        if field_alias:
            conditions['field'] = QuantityInfo('column', alias=field_alias, unit='T', source='header')
        else:
            value = self._parse_field_value(infos)
            if value:
                conditions['field'] = QuantityInfo('scalar', value=value, unit='T', source='filename')
        current = self._parse_current_value(infos)
        if current:
            conditions['current'] = QuantityInfo('scalar', value=current, unit='A', source='filename')
        voltage = self._parse_voltage_value(infos)
        if voltage:
            conditions['voltage'] = QuantityInfo('scalar', value=voltage, unit='V', source='filename')
        return conditions

    @staticmethod
    def _parse_temperature_value(infos):
        for info in infos:
            match = re.match(r'^t?(?P<value>-?\d+(?:\.\d+)?)K', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
        return ''

    @staticmethod
    def _parse_field_value(infos):
        for info in infos:
            match = re.match(r'^f(?P<value>-?\d+(?:\.\d+)?)$', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
            match = re.match(r'^(?P<value>-?\d+(?:\.\d+)?)T$', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
        return ''

    @staticmethod
    def _parse_current_value(infos):
        for info in infos:
            match = re.match(r'^(?:ac|dc)_?(?P<value>-?\d+(?:\.\d+)?[munpka]?)A?$', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
            match = re.search(r'\((?:I[a-z0-9]+)?=?(?P<value>-?\d+(?:\.\d+)?[munpka]?)A\)', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
        return ''

    @staticmethod
    def _parse_voltage_value(infos):
        for info in infos:
            match = re.match(r'^(?:dc|ac|gate)?_?(?P<value>-?\d+(?:\.\d+)?[munpka]?)V$', str(info), re.IGNORECASE)
            if match:
                return match.group('value')
        return ''

    def _read_sidecar(self, idx):
        filepath = os.path.join(self.inventory.loc[idx,'filedir'], self.inventory.loc[idx,'filename']+'.json')
        if not os.path.exists(filepath):
            return {}
        try:
            with open(filepath, encoding='utf-8', errors='replace') as rf:
                data = json.load(rf)
        except (OSError, json.JSONDecodeError):
            return {'path': filepath}
        return {
            'path': filepath,
            'timestamp': data.get('timestamp', ''),
            'version': data.get('version', ''),
            'note': data.get('note', ''),
        }

    def _apply_record_compatibility(self, idx, record):
        self.inventory.loc[idx, 'columns'] = self._columns_to_json(
            [HeaderColumn(**column) for column in record.columns.values()]
        )
        self.inventory.loc[idx, 'source_alias'] = record.roles.get('source', [''])[0] if record.roles.get('source') else ''
        self.inventory.loc[idx, 'gate_alias'] = (
            record.roles.get('gate_return', [''])[0]
            if record.roles.get('gate_return')
            else (record.roles.get('gate', [''])[0] if record.roles.get('gate') else '')
        )
        source_alias = self.inventory.loc[idx, 'source_alias']
        self.inventory.loc[idx, 'idx_source'] = self._get_alias_index_from_record(record, source_alias)
        for count in range(1, 4):
            self.inventory.loc[idx, f'measure_{count}'] = ''
            self.inventory.loc[idx, f'measure_{count}_alias'] = ''
            self.inventory.loc[idx, f'idx_measure_{count}'] = ''
        for count, alias in enumerate(record.roles.get('measures', [])[:3], start=1):
            column = record.columns.get(alias, {})
            self.inventory.loc[idx, f'measure_{count}'] = column.get('channel', '')
            self.inventory.loc[idx, f'measure_{count}_alias'] = alias
            self.inventory.loc[idx, f'idx_measure_{count}'] = self._get_alias_index_from_record(record, alias)
        self.inventory.loc[idx, 'idx_temperature'] = self._get_alias_index_from_record(
            record, record.roles.get('temperature', [''])[0] if record.roles.get('temperature') else ''
        )
        self.inventory.loc[idx, 'idx_field'] = self._get_alias_index_from_record(
            record, record.roles.get('field', [''])[0] if record.roles.get('field') else ''
        )
        self.inventory.loc[idx, 'idx_time'] = self._get_alias_index_from_record(
            record, record.roles.get('time', [''])[0] if record.roles.get('time') else ''
        )
        for key in ['temperature', 'field', 'current']:
            condition = record.conditions.get(key)
            if condition is not None and condition.kind == 'scalar' and condition.value != '':
                try:
                    self.inventory.loc[idx, key] = PhysNum.from_str(condition.value)
                except ValueError:
                    self.inventory.loc[idx, key] = condition.value

    @staticmethod
    def _get_alias_index_from_record(record, alias):
        if not alias:
            return ''
        column = record.columns.get(alias)
        if column is None:
            return ''
        return str(column.get('idx', ''))

    @classmethod
    def _parse_curve_type(cls, subtype):
        match = cls._curve_type_re.match(str(subtype))
        if match is None:
            return ''
        return match.group(1).upper()

    @classmethod
    def _parse_signal_token(cls, token):
        match = cls._signal_re.match(str(token))
        if match is None:
            return None
        return FilenameSignal(
            kind=match.group('kind').lower(),
            channel=match.group('channel').lower(),
            role=(match.group('role') or '').lower(),
        )

    @staticmethod
    def _find_header_alias(header_columns, kind, channel=None, role=None, component=None, harmonic=None):
        for column in header_columns:
            if column.kind != kind:
                continue
            if channel is not None and column.channel != channel:
                continue
            if role is not None and column.role != role:
                continue
            if component is not None and column.component != component:
                continue
            if harmonic is not None and column.harmonic != harmonic:
                continue
            return column.alias
        return ''

    def _row_from_file_id(self, file_id):
        matches = self.inventory.index[self.inventory['file_id'] == file_id].tolist()
        if len(matches) != 1:
            raise KeyError(f"Can't find unique file_id: {file_id}.")
        return matches[0]

    def _rows_from_file_ids(self, file_ids):
        return [self._row_from_file_id(file_id) for file_id in check_iter(file_ids)]

    def record(self, file_id):
        row = self._row_from_file_id(file_id)
        cached_record = self._record_from_json(self.inventory.loc[row, 'record'])
        if cached_record is not None:
            return cached_record
        self._analyze_file(row)
        return self._record_from_json(self.inventory.loc[row, 'record'])

    def get_header_columns(self, file_id):
        row = self._row_from_file_id(file_id)
        cached_columns = self._columns_from_json(self.inventory.loc[row, 'columns'])
        if cached_columns is not None:
            return cached_columns
        return self._read_header_columns(row)

    def _read_header_columns(self, row):
        filepath = os.path.join(self.inventory.loc[row,'filedir'], self.inventory.loc[row,'filename']+'.dat')
        title_infos = self._read_title(row)
        header_columns = parse_header_columns(title_infos)
        self.inventory.loc[row, 'columns'] = self._columns_to_json(header_columns)
        self.inventory.loc[row, 'header_hash'] = self._header_hash(filepath)
        return header_columns

    def get_alias_map(self, file_id):
        return alias_map(self.get_header_columns(file_id))

    def get_aliases(self, file_id):
        record = self.record(file_id)
        source = record.roles.get('source', [''])
        gate = record.roles.get('gate_return') or record.roles.get('gate') or ['']
        return InventoryAliases(
            source=source[0] if source else '',
            gate=gate[0] if gate else '',
            measures=tuple(record.roles.get('measures', [])),
        )

    def columns(self, file_id):
        return self.record(file_id).columns

    def roles(self, file_id):
        return self.record(file_id).roles

    def conditions(self, file_id):
        return self.record(file_id).conditions

    def measures(self, file_id):
        return self.record(file_id).roles.get('measures', [])

    def sources(self, file_id):
        record = self.record(file_id)
        return {
            'source': record.roles.get('source', []),
            'source_return': record.roles.get('source_return', []),
            'voltage_sources': record.roles.get('voltage_sources', []),
            'current_sources': record.roles.get('current_sources', []),
        }

    def _read_source_measure(self, idx):
        fn_infos = self.inventory.loc[idx, 'filename'].split('_')[3:]
        header_columns = self._read_header_columns(idx)
        title_infos = [column.raw for column in header_columns]
        measure_count = 1
        for fn_info in fn_infos:
            signal = self._parse_signal_token(fn_info)
            if signal is None:
                continue
            if signal.kind == 'i':
                if self.inventory.loc[idx, 'type'] == 'IV':
                    source_alias = self._find_header_alias(
                        header_columns, 'current_source', signal.channel, role='set'
                    )
                    if source_alias:
                        self.inventory.loc[idx, 'source'] = signal.channel
                        self.inventory.loc[idx, 'source_alias'] = source_alias
                        self.inventory.loc[idx, 'idx_source'] = self._get_alias_index(header_columns, source_alias)
                elif self.inventory.loc[idx, 'type'] == 'VI':
                    source_alias = self._find_header_alias(
                        header_columns, 'voltage_source', signal.channel, role='set'
                    )
                    if source_alias:
                        self.inventory.loc[idx, 'source'] = signal.channel
                        self.inventory.loc[idx, f'source_alias'] = source_alias
                        self.inventory.loc[idx, f'idx_source'] = self._get_alias_index(header_columns, source_alias)
            if signal.kind == 'v':
                if signal.role == 'gate':
                    self.inventory.loc[idx, 'gate_alias'] = (
                        self._find_header_alias(header_columns, 'voltage_source', signal.channel, role='ret')
                        or self._find_header_alias(header_columns, 'voltage_source', signal.channel, role='set')
                    )
                    continue
                self.inventory.loc[idx, f'measure_{measure_count}'] = signal.channel
                self.inventory.loc[idx, f'measure_{measure_count}_alias'] = self._find_header_alias(
                    header_columns, 'voltage_measure', signal.channel, component='x', harmonic='fh'
                )
                if self.inventory.loc[idx, 'type'] == 'IV':
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_alias_index(
                        header_columns, self.inventory.loc[idx, f'measure_{measure_count}_alias']
                    )
                elif self.inventory.loc[idx, 'type'] == 'VI':
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_alias_index(
                        header_columns, self.inventory.loc[idx, f'measure_{measure_count}_alias']
                    )
                else:
                    self.inventory.loc[idx, f'idx_measure_{measure_count}'] = self._get_alias_index(
                        header_columns, self.inventory.loc[idx, f'measure_{measure_count}_alias']
                    )
                measure_count += 1
        self.inventory.loc[idx, f'idx_temperature'] = self._get_column_index(title_infos, 'temperature')
        self.inventory.loc[idx, f'idx_field'] = self._get_column_index(title_infos, 'field')
        self.inventory.loc[idx, f'idx_time'] = self._get_column_index(title_infos, 'elapsed_time')

    @staticmethod
    def _get_alias_index(header_columns, alias):
        if alias == '':
            return ''
        for column in header_columns:
            if column.alias == alias:
                return str(column.idx)
        return ''

    def _read_title(self, idx):
        with open(os.path.join(self.inventory.loc[idx,'filedir'], self.inventory.loc[idx,'filename']+'.dat'), encoding='utf-8', errors='replace') as rf:
            title  = rf.readline()
            title_infos = title.split('\t')
        return title_infos

    def _get_column_index(self, title_infos, tags):
        tags = check_iter(tags)
        for idx, title_info in enumerate(title_infos):
            if all(tag in title_info for tag in tags):
                return str(idx)
        return ''

    def _get_temperature(self, idx, infos):
        for info in infos:
            if info.startswith('t'):
                try:
                    temperature = PhysNum.from_str(info[1:])
                    self.inventory.loc[idx,'temperature'] = temperature
                except ValueError:
                    continue
            elif info.endswith('K'):
                try:
                    temperature = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'temperature'] = temperature
                except ValueError:
                    continue

    def _get_field(self, idx, infos):
        for info in infos:
            if info.startswith('f'):
                try:
                    field = PhysNum.from_str(info[1:])
                    self.inventory.loc[idx,'field'] = field
                except ValueError:
                    continue
            elif info.endswith('T'):
                try:
                    field = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'field'] = field
                except ValueError:
                    continue
    
    def _get_current(self, idx, infos):
        for info in infos:
            if info.startswith('ac') or info.startswith('dc'):
                try:
                    current = PhysNum.from_str(info[2:-1])
                    self.inventory.loc[idx,'current'] = current
                except ValueError:
                    continue
            elif info.endswith('A'):
                try:
                    current = PhysNum.from_str(info[:-1])
                    self.inventory.loc[idx,'current'] = current
                except ValueError:
                    continue
    
    def get_blank_lines(self, type):
        if type == 'IV':
            temp = self.inventory.loc[(self.inventory['type']=='IV') & ((self.inventory['temperature']=='') | (self.inventory['field']==''))]
        elif type == 'VI':
            temp = self.inventory.loc[(self.inventory['type']=='VI') & ((self.inventory['temperature']=='') | (self.inventory['field']==''))]
        elif type == 'RH':
            temp = self.inventory.loc[(self.inventory['type']=='RH') & ((self.inventory['temperature']=='') | (self.inventory['current']==''))]
        elif type == 'RT':
            temp = self.inventory.loc[(self.inventory['type']=='RT') & ((self.inventory['current']=='') | (self.inventory['field']==''))]
        else:
            raise KeyError(f"Unsupported type keyword {type}.")
        return temp

    def set_field(self, file_ids, field_value: int|float|str):
        """
        set the field value of multiple files to a same value.
        """
        self.set_value(file_ids, 'field', field_value)

    def set_temperature(self, file_ids, temperature_value: int|float|str):
        """
        set the temperature value of multiple files to a same value.
        """
        self.set_value(file_ids, 'temperature', temperature_value)

    def set_current(self, file_ids, current_value: int|float|str):
        """
        set the current value of multiple files to a same value.
        """
        self.set_value(file_ids, 'current', current_value)
    
    def set_value(self, file_ids, key, value, string=False):
        if isinstance(value, int|float):
            value = str(value)
        rows = self._rows_from_file_ids(file_ids)
        for row in rows:
            if string:
                self.inventory.loc[row, key] = value
            else:
                try:
                    self.inventory.loc[row, key] = PhysNum.from_str(value)
                except ValueError:
                    print(f"Can't convert {value} into a valid number.")

    def get_value(self, key, file_ids, col, start=0, end=None):
        rows = self._rows_from_file_ids(file_ids)
        for row in rows:
            info = self.inventory.loc[row, 'filename'].split('_')[col]
            if end is None:
                new_element = info[start:]
            else:
                new_element = info[start:end]
            try:
                self.inventory.loc[row, key] = PhysNum.from_str(new_element)
            except ValueError:
                print(f"{row}: Can't convert {info} into a valid number.")

    def save_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                os.makedirs(filedir)
        filepath = os.path.join(filedir, 'data_inventory.json')
        """if os.path.exists(filepath):
            raise FileExistsError("Data inventory file already exists, can't override it.")"""
        self.inventory.astype(str).to_json(filepath, orient='records',lines=True)
    
    def add_inventory(self, filedir=None):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'data_inventory')
            if not os.path.exists(filedir):
                raise FileNotFoundError(f"There's no data_inventory.json file in the folder,"+
                                        "Please use save_inventory() instead if you are trying to save a brand new data inventory.")
        filepath = os.path.join(filedir, 'data_inventory.json')
        try:
            self.inventory.astype(str)
            with open(filepath, mode="a") as wf:
                #for idx in self.inventory.index:
                tempjson = self.inventory.astype(str).to_json(orient="records", lines=True)
                wf.write(tempjson)
                    #wf.write('\n')
        except FileNotFoundError:
            print(f"There's no data_inventory.json file in the folder,"+
                "Please use save_inventory() instead if you are trying to save a brand new data inventory.")
    
    def __add__(self, other):
        if not isinstance(other, DataInventory):
            raise TypeError(f"{other} is not DataInventory type!")
        else:
            new_data_set = pd.concat([self.inventory, other.inventory], ignore_index=True)
            return DataInventory(new_data_set)
    
    def get_lastest_folder(self):
        return self.inventory['filedir'].iloc[-1]
    
    def set_tag(self, file_ids, tags):
        rows = self._rows_from_file_ids(file_ids)
        tags = check_iter(tags)
        for row, tag in zip(rows, tags):
            self.inventory.loc[row, 'tag'] = tag
    
    def get(self, **kwargs):
        tempinventory = self.inventory
        for key, value in kwargs.items():
            if key in self.inventory.columns:
                tempinventory = tempinventory.loc[tempinventory[key]==value]
            if key == 'has':
                tempinventory = tempinventory.loc[tempinventory['filename'].str.contains(value)]
        return DataInventory(tempinventory)

    def drop(self, file_ids):
        rows = self._rows_from_file_ids(file_ids)
        self.inventory.drop(rows, inplace=True)
        return self
        # return DataInventory(self.inventory.drop(rows))
    
    def select(self, file_ids):
        rows = self._rows_from_file_ids(file_ids)
        return DataInventory(self.inventory.loc[rows,:])
    
    def __repr__(self) -> str:
        return "DataInventory Instance"
