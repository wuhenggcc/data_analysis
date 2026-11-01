import pandas as pd
import os
import hashlib
import re
import json
import warnings
from datetime import datetime, timezone
from dataclasses import asdict, dataclass

from data_analysis.general import check_iter
from data_analysis.general.column_alias import HeaderColumn, parse_header_columns, alias_map
from data_analysis.quantity import PhysNum, PhysScalar, PhysUnit, values_match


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
    inventory['device'] = []
    inventory['local_file_id'] = []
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
        'device': str,
        'local_file_id': str,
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


    def __init__(self, inventory: pd.DataFrame, inventory_path=None) -> None:
        self.inventory = inventory.astype(object)
        self._inventory_file_path = inventory_path
        self._pending_changelog = []
        self.history_replay_errors = []
        self._root = self
    

    @classmethod
    def init_from_filedir(cls, filedir=None, inventory_path=None, use_cache=True, analyze_changed=True):
        if filedir is None:
            temppath = os.getcwd()
            filedir = os.path.join(temppath, 'raw_data')
        inventory = cls._scan_filedir(filedir)
        cache_loaded = False
        filepath = cls._inventory_path(inventory_path)
        if use_cache:
            if os.path.exists(filepath):
                cached = cls.from_json(filepath).inventory
                inventory = cls._merge_cached_inventory(inventory, cached)
                cache_loaded = True
        if not cache_loaded:
            inventory = cls._assign_new_file_ids(inventory)
        data_inventory = cls(inventory)
        data_inventory._inventory_file_path = filepath
        if analyze_changed and cache_loaded:
            changed_file_ids = data_inventory.inventory.loc[
                data_inventory.inventory['needs_analysis'].isin([True, 'True', 'true', '1', 1]),
                'file_id',
            ].tolist()
            data_inventory.analyze_changed()
            if changed_file_ids:
                data_inventory.inventory.loc[
                    data_inventory.inventory['file_id'].isin(changed_file_ids),
                    'needs_analysis',
                ] = 'True'
        return data_inventory

    @classmethod
    def _scan_filedir(cls, filedir):
        inventory = init_empty_inventory()
        for root, dirs, files in os.walk(filedir):
            files = sorted(files)
            for file in files:
                if file.endswith('.dat'):
                    fullpath = os.path.join(root, file)
                    relpath = cls._safe_relpath(fullpath)
                    file_stat = os.stat(fullpath)
                    for key in inventory.keys():
                        if key == 'filedir':
                            inventory[key].append(cls._safe_relpath(root))
                        elif key == 'filename':
                            inventory[key].append(file[:-4])
                        elif key == 'file_id':
                            inventory[key].append('')
                        elif key == 'local_file_id':
                            inventory[key].append('')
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
    def _safe_relpath(path):
        try:
            return os.path.relpath(path)
        except ValueError:
            return os.path.abspath(path)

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
    def _is_short_file_id(file_id):
        return re.fullmatch(r'\d{3,}', str(file_id or '')) is not None

    @staticmethod
    def _is_blank(value):
        return value in ('', None) or pd.isna(value)

    @classmethod
    def _next_file_id(cls, used_ids):
        nums = [int(file_id) for file_id in used_ids if cls._is_short_file_id(file_id)]
        next_num = max(nums, default=0) + 1
        return f'{next_num:03d}'

    @classmethod
    def _assign_new_file_ids(cls, inventory):
        inventory = inventory.copy()
        used_ids = []
        for idx in inventory.index:
            file_id = cls._next_file_id(used_ids)
            used_ids.append(file_id)
            inventory.loc[idx, 'file_id'] = file_id
            inventory.loc[idx, 'local_file_id'] = file_id
        return inventory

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
    def _record_columns_to_header_columns(columns):
        header_columns = []
        for column in columns.values():
            if isinstance(column, HeaderColumn):
                header_columns.append(column)
            else:
                header_columns.append(HeaderColumn(**column))
        return header_columns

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
        force_alias_analysis = 'record' in missing_columns
        for key in init_empty_inventory().keys():
            if key not in cached.columns:
                cached[key] = ''
        cached = cached.loc[:, list(init_empty_inventory().keys())]
        missing_relpath = cached['relpath'].isna() | (cached['relpath'] == '')
        cached.loc[missing_relpath, 'relpath'] = cached.loc[missing_relpath].apply(
            lambda row: os.path.join(str(row['filedir']), str(row['filename']) + '.dat'),
            axis=1,
        )
        used_ids = []
        for idx in cached.index:
            file_id = cached.loc[idx, 'local_file_id']
            if cls._is_blank(file_id):
                file_id = cached.loc[idx, 'file_id']
            if cls._is_blank(file_id):
                file_id = cls._next_file_id(used_ids)
            used_ids.append(file_id)
            cached.loc[idx, 'local_file_id'] = file_id
            cached.loc[idx, 'file_id'] = file_id
        cached_order = {relpath: order for order, relpath in enumerate(cached['relpath'])}
        cached_by_relpath = cached.set_index('relpath', drop=False)
        merged_rows = []
        for _, row in inventory.iterrows():
            relpath = row['relpath']
            if relpath not in cached_by_relpath.index:
                row = row.copy()
                file_id = cls._next_file_id(used_ids)
                used_ids.append(file_id)
                row['file_id'] = file_id
                row['local_file_id'] = file_id
                row['_cached_order'] = len(cached_order) + len(merged_rows)
                merged_rows.append(row)
                continue
            old_row = cached_by_relpath.loc[relpath].copy()
            has_cached_analysis = (
                not force_alias_analysis
                and str(old_row.get('columns', '')) != ''
                and str(old_row.get('record', '')) != ''
            )
            same_size = str(old_row.get('file_size', '')) == str(row['file_size'])
            same_mtime = str(old_row.get('modified_time', '')) == str(row['modified_time'])
            same_header = True
            if same_size and not same_mtime:
                try:
                    same_header = str(old_row.get('header_hash', '')) == cls._header_hash(relpath)
                except OSError:
                    same_header = False
            unchanged = has_cached_analysis and same_size and (same_mtime or same_header)
            for key in ['relpath', 'filedir', 'filename', 'file_size', 'modified_time']:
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
        tempdf = tempdf.loc[:, list(init_empty_inventory().keys())]
        return cls(tempdf, filepath)

    @classmethod
    def from_jsons(cls, inventories):
        frames = []
        for device, filepath in inventories.items():
            temp = cls.from_json(filepath).inventory.copy()
            for idx in temp.index:
                local_file_id = temp.loc[idx, 'local_file_id']
                if cls._is_blank(local_file_id):
                    local_file_id = temp.loc[idx, 'file_id']
                if cls._is_blank(local_file_id):
                    local_file_id = f'{idx + 1:03d}'
                temp.loc[idx, 'device'] = device
                temp.loc[idx, 'local_file_id'] = local_file_id
                temp.loc[idx, 'file_id'] = f'{device}:{local_file_id}'
            frames.append(temp)
        if not frames:
            return cls(pd.DataFrame(init_empty_inventory()))
        return cls(pd.concat(frames, ignore_index=True))
    
    def analyze_changed(self):
        changed_positions = self.inventory.index[
            self.inventory['needs_analysis'].isin([True, 'True', 'true', '1', 1])
        ]
        self._analyze_positions(changed_positions, load_history=True)

    def analyze_filename(self, file_ids=None, load_history=True):
        if file_ids is None:
            positions = self.inventory.index
        else:
            positions = self._positions_from_file_ids(file_ids)
        self._analyze_positions(positions, load_history=load_history)

    def _analyze_positions(self, positions, load_history=False):
        positions = list(positions)
        self.history_replay_errors = []
        for position in positions:
            self._analyze_file(position)
            self.inventory.loc[position, 'needs_analysis'] = 'False'
        if load_history:
            self._replay_history(positions)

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
            'temperature_measured': [column.alias for column in header_columns if column.kind == 'temperature_measured'],
            'field_measured': [column.alias for column in header_columns if column.kind == 'field_measured'],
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
        temp_value = self._parse_temperature_value(infos)
        field_value = self._parse_field_value(infos)
        temp_alias = self._find_header_alias(header_columns, 'temperature_measured')
        field_alias = self._find_header_alias(header_columns, 'field_measured')
        if temp_value:
            conditions['temperature'] = QuantityInfo('scalar', value=temp_value, unit='K', source='filename')
        if temp_alias:
            conditions['temperature_measured'] = QuantityInfo('column', alias=temp_alias, unit='K', source='header')
        if field_value:
            conditions['field'] = QuantityInfo('scalar', value=field_value, unit='T', source='filename')
        if field_alias:
            conditions['field_measured'] = QuantityInfo('column', alias=field_alias, unit='T', source='header')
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
            info = str(info)
            match = re.match(r'^t(?P<value>-?\d+(?:\.\d+)?)(?:K)?$', info, re.IGNORECASE)
            if match:
                return match.group('value')
            match = re.match(r'^(?P<value>-?\d+(?:\.\d+)?)K$', info, re.IGNORECASE)
            if match:
                return match.group('value')
            for pattern in (
                r'^t(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka])(?:K)?$',
                r'^(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka])K$',
            ):
                match = re.match(pattern, info, re.IGNORECASE)
                if match:
                    return match.group('value') + match.group('scale').lower()
        return ''

    @staticmethod
    def _parse_field_value(infos):
        for info in infos:
            info = str(info)
            match = re.match(r'^f(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka]?)(?:T)?$', info, re.IGNORECASE)
            if match:
                return match.group('value') + match.group('scale').lower()
            match = re.match(r'^(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka]?)T$', info, re.IGNORECASE)
            if match:
                return match.group('value') + match.group('scale').lower()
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
        if re.match(r'^R(?:nn|nh)H$', str(subtype), re.IGNORECASE):
            return 'RH'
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

    def _position_from_file_id(self, file_id):
        matches = self.inventory.index[self.inventory['file_id'] == file_id].tolist()
        if len(matches) != 1:
            raise KeyError(f"Can't find unique file_id: {file_id}.")
        return matches[0]

    def _positions_from_file_ids(self, file_ids):
        return [self._position_from_file_id(file_id) for file_id in check_iter(file_ids)]

    def _changelog_path(self):
        path = self._history_path()
        folder = os.path.dirname(path)
        if not os.path.exists(folder):
            os.makedirs(folder)
        return path

    def _history_path(self):
        if self._inventory_file_path is None:
            folder = os.path.join(os.getcwd(), 'data_inventory')
        else:
            folder = os.path.dirname(self._inventory_file_path)
        return os.path.join(folder, 'data_inventory_changelog.jsonl')

    @staticmethod
    def _normalized_history_relpath(relpath):
        if relpath in ('', None) or pd.isna(relpath):
            return ''
        return os.path.normcase(os.path.abspath(os.path.normpath(str(relpath))))

    def _history_error(self, message, event=None, line=None):
        error = {'error': message, 'event': event}
        if line is not None:
            error['line'] = line
        self.history_replay_errors.append(error)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _read_history_events(self):
        events = []
        path = self._history_path()
        if os.path.exists(path):
            with open(path, encoding='utf-8', errors='replace') as rf:
                for line_number, line in enumerate(rf, start=1):
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self._history_error(
                            f"Can't parse inventory history line {line_number}: {exc}.",
                            line=line_number,
                        )
                        continue
                    if not isinstance(event, dict):
                        self._history_error(
                            f"Inventory history line {line_number} is not an event object.",
                            event=event,
                            line=line_number,
                        )
                        continue
                    events.append(event)
        events.extend(dict(event) for event in self._pending_changelog)
        return events

    def _replay_history(self, positions):
        selected_positions = set(positions)
        positions_by_relpath = {}
        positions_by_file_id = {}
        for position in selected_positions:
            relpath = self._normalized_history_relpath(self.inventory.loc[position, 'relpath'])
            if relpath:
                positions_by_relpath[relpath] = position
            positions_by_file_id[str(self.inventory.loc[position, 'file_id'])] = position

        for event in self._read_history_events():
            event_relpath = self._normalized_history_relpath(event.get('relpath', ''))
            position = positions_by_relpath.get(event_relpath)
            if position is None:
                position = positions_by_file_id.get(str(event.get('file_id', '')))
            if position is None:
                continue
            try:
                self._apply_history_event(position, event)
            except (KeyError, TypeError, ValueError) as exc:
                file_id = self.inventory.loc[position, 'file_id']
                self._history_error(
                    f"Can't replay inventory history for file_id {file_id}: {exc}",
                    event=event,
                )

    def _apply_history_event(self, position, event):
        operation = event.get('operation')
        path = str(event.get('path', ''))
        new_value = event.get('new_value')
        file_id = self.inventory.loc[position, 'file_id']
        record = self.record(file_id)

        if operation == 'rename_alias':
            parts = path.split('.')
            if len(parts) != 2 or not isinstance(new_value, dict):
                raise ValueError(f"Invalid rename_alias event path {path!r}.")
            old_alias = parts[1]
            new_alias = str(new_value.get('alias', ''))
            if not new_alias:
                raise ValueError("rename_alias event has no new alias.")
            columns = dict(record.columns)
            if old_alias in columns:
                columns.pop(old_alias)
            elif new_alias not in columns:
                raise KeyError(f"Neither alias {old_alias!r} nor {new_alias!r} exists.")
            columns[new_alias] = dict(new_value)
            roles = self._replace_alias_in_roles(record.roles, old_alias, new_alias)
            record = self._updated_record(record, columns=columns, roles=roles)
        elif operation == 'set_condition':
            parts = path.split('.')
            if len(parts) != 2 or not isinstance(new_value, dict):
                raise ValueError(f"Invalid set_condition event path {path!r}.")
            conditions = dict(record.conditions)
            conditions[parts[1]] = QuantityInfo(**new_value)
            record = self._updated_record(record, conditions=conditions)
        elif operation == 'set_role':
            parts = path.split('.')
            if len(parts) != 2 or not isinstance(new_value, list):
                raise ValueError(f"Invalid set_role event path {path!r}.")
            roles = dict(record.roles)
            roles[parts[1]] = list(dict.fromkeys(new_value))
            record = self._updated_record(record, roles=roles)
        elif operation == 'set_column_field':
            parts = path.split('.')
            if len(parts) != 3:
                raise ValueError(f"Invalid set_column_field event path {path!r}.")
            alias, field = parts[1], parts[2]
            if alias not in record.columns:
                raise KeyError(f"Alias {alias!r} does not exist.")
            columns = dict(record.columns)
            column = dict(columns[alias])
            column[field] = new_value
            columns[alias] = column
            record = self._updated_record(record, columns=columns)
        elif operation == 'set_record_field':
            field = {'record.sample': 'sample'}.get(path, path)
            value = str(new_value)
            if field == 'sample':
                record = self._updated_record(record, sample=value)
            elif field == 'order':
                record = self._updated_record(record, order=value)
                self.inventory.loc[position, 'order'] = value
            elif field == 'type':
                record = self._updated_record(record, curve_type=value)
                self.inventory.loc[position, 'type'] = value
            elif field == 'subtype':
                record = self._updated_record(record, subtype=value)
                self.inventory.loc[position, 'subtype'] = value
            else:
                raise ValueError(f"Unsupported record field {path!r}.")
        elif operation == 'set_record_tag':
            if not isinstance(new_value, list):
                raise ValueError("set_record_tag event value should be a list.")
            tags = list(dict.fromkeys(new_value))
            record = self._updated_record(record, tags=tags)
            self.inventory.loc[position, 'tag'] = tags[-1] if tags else ''
        else:
            raise ValueError(f"Unsupported history operation {operation!r}.")

        self._write_record(file_id, record)

    def _log_record_edit(self, operation, file_id, path, old_value, new_value, reason):
        position = self._position_from_file_id(file_id)
        event = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'operation': operation,
            'file_id': file_id,
            'relpath': self.inventory.loc[position, 'relpath'],
            'path': path,
            'old_value': old_value,
            'new_value': new_value,
            'reason': reason,
            'raw_unchanged': True,
        }
        self._pending_changelog.append(event)

    def _flush_changelog(self):
        if not self._pending_changelog:
            return
        with open(self._changelog_path(), 'a', encoding='utf-8') as wf:
            for event in self._pending_changelog:
                wf.write(json.dumps(event) + '\n')
        self._pending_changelog = []

    def _write_record(self, file_id, record):
        position = self._position_from_file_id(file_id)
        self.inventory.loc[position, 'record'] = self._record_to_json(record)
        self.inventory.loc[position, 'columns'] = self._columns_to_json(
            self._record_columns_to_header_columns(record.columns)
        )

    @staticmethod
    def _updated_record(
            record, *, sample=None, order=None, curve_type=None, subtype=None,
            columns=None, roles=None, conditions=None, tags=None):
        return InventoryRecord(
            sample=record.sample if sample is None else sample,
            order=record.order if order is None else order,
            curve_type=record.curve_type if curve_type is None else curve_type,
            subtype=record.subtype if subtype is None else subtype,
            columns=record.columns if columns is None else columns,
            roles=record.roles if roles is None else roles,
            conditions=record.conditions if conditions is None else conditions,
            filename_tokens=record.filename_tokens,
            sidecar=record.sidecar,
            tags=record.tags if tags is None else tags,
        )

    @staticmethod
    def _replace_alias_in_roles(roles, old_alias, new_alias):
        new_roles = {}
        for role, aliases in roles.items():
            replaced = [new_alias if alias == old_alias else alias for alias in aliases]
            new_roles[role] = list(dict.fromkeys(replaced))
        return new_roles

    def rename_alias(self, file_ids, old_alias, new_alias, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            if old_alias not in record.columns:
                raise KeyError(f"Can't find alias {old_alias} in {file_id}.")
            columns = dict(record.columns)
            old_column = columns.pop(old_alias)
            old_value = dict(old_column)
            if new_alias in columns:
                new_column = dict(columns[new_alias])
            else:
                new_column = dict(old_column)
            new_column['alias'] = new_alias
            columns[new_alias] = new_column
            roles = self._replace_alias_in_roles(record.roles, old_alias, new_alias)
            updated = self._updated_record(record, columns=columns, roles=roles)
            self._write_record(file_id, updated)
            self._log_record_edit('rename_alias', file_id, f'columns.{old_alias}', old_value, new_column, reason)
        return self

    def set_condition(self, file_ids, key, value, unit='', kind='scalar', alias='', source='manual', reason='',
                      *, dataset=None, save=False):
        metadata_keys = {'sample', 'order', 'type', 'subtype', 'tag'}
        if key in metadata_keys:
            raise KeyError(
                f"{key} is record metadata, not a condition. "
                f"Use set_record_field(file_ids, {key!r}, value, reason=...) instead."
            )
        if dataset is not None and kind != 'scalar':
            raise ValueError('dataset synchronization only supports scalar conditions.')
        root = self._root
        selected_ids = list(dict.fromkeys(check_iter(file_ids)))
        for file_id in selected_ids:
            self._position_from_file_id(file_id)
            root._position_from_file_id(file_id)

        dataset_positions = {}
        if dataset is not None:
            from data_analysis.basic import DataSet

            if not isinstance(dataset, DataSet):
                raise TypeError('dataset must be a DataSet instance.')
            if 'file_id' not in dataset.ds.columns:
                raise KeyError('dataset must have a file_id column for synchronization.')
            dataset_positions = {
                file_id: dataset._position_from_file_id(file_id) for file_id in selected_ids
            }

        if kind == 'scalar':
            preferred_unit = dataset.meta.get('units', {}).get(key, '') if dataset is not None else ''
            value, unit = root._normalize_scalar_condition(
                key, value, unit, require_numeric=dataset is not None, preferred_unit=preferred_unit,
            )
        condition = QuantityInfo(kind=kind, alias=alias, value=str(value), unit=str(unit), source=source)
        updates = []
        for file_id in selected_ids:
            record = root.record(file_id)
            conditions = dict(record.conditions)
            old_condition = conditions.get(key)
            old_value = asdict(old_condition) if old_condition is not None else None
            conditions[key] = condition
            updated = self._updated_record(record, conditions=conditions)
            updates.append((file_id, old_value, updated))

        for file_id, old_value, updated in updates:
            root._write_record(file_id, updated)
            if self is not root:
                self._write_record(file_id, updated)
            root._log_record_edit('set_condition', file_id, f'conditions.{key}', old_value, asdict(condition), reason)
            if dataset is not None:
                self._sync_condition_dataset(dataset, dataset_positions[file_id], key, condition, updated)
        if save:
            root.save_inventory()
        return self

    def _normalize_scalar_condition(self, key, value, unit, *, require_numeric=False, preferred_unit=''):
        defaults = {'temperature': 'K', 'field': 'T', 'current': 'A', 'voltage': 'V', 'frequency': 'Hz'}
        target_text = defaults.get(key, '') or preferred_unit
        if not target_text:
            for file_id in reversed(self.inventory['file_id'].tolist()):
                existing = self.record(file_id).conditions.get(key)
                if existing is not None and existing.kind == 'scalar' and existing.unit:
                    target_text = existing.unit
                    break
        text = str(value).strip()
        explicit_unit = str(unit)
        scalar = None
        try:
            scalar = PhysScalar.from_str(text)
        except ValueError:
            pass
        expected = PhysUnit.from_str(target_text or explicit_unit) if target_text or explicit_unit else None
        if scalar is not None and (expected is None or scalar.unit.dimension == expected.dimension):
            supplied = scalar.unit
            physical_value = scalar.rvalue
            plain_number = False
        else:
            try:
                number = PhysNum.from_str(text)
            except ValueError:
                if scalar is not None and expected is not None:
                    raise TypeError(f"Condition {key!r} has incompatible units ({scalar.unit}, {expected}).")
                if require_numeric:
                    raise ValueError(f"Scalar condition {key!r} requires a numeric physical value: {value!r}.")
                return text, explicit_unit
            plain_number = True
            supplied = PhysUnit.from_str(explicit_unit or target_text) if explicit_unit or target_text else None
            physical_value = number.rvalue * supplied.scale.ratio if supplied is not None else None
        if explicit_unit:
            declared = PhysUnit.from_str(explicit_unit)
            if supplied is not None and supplied.dimension != declared.dimension:
                raise TypeError(f"Condition {key!r} has incompatible units ({supplied}, {declared}).")
        target_text = target_text or explicit_unit or (str(supplied) if supplied is not None else '')
        if not target_text:
            if require_numeric:
                raise ValueError(f"Scalar condition {key!r} needs a physical unit.")
            return text, ''
        target = PhysUnit.from_str(target_text)
        if supplied is not None and supplied.dimension != target.dimension:
            raise TypeError(f"Condition {key!r} has incompatible units ({supplied}, {target}).")
        if plain_number and supplied == target:
            return text, target_text
        return format(physical_value / target.scale.ratio, '.15g'), target_text

    @staticmethod
    def _sync_condition_dataset(dataset, position, key, condition, record):
        from data_analysis.basic import RawData

        dataset._ensure_object_column(key, info=True)
        dataset.ds.at[position, key] = dataset._condition_to_row_value(condition)
        if condition.unit:
            dataset.meta.setdefault('units', {})[key] = condition.unit
        dataset._set_or_add_column_metadata(key, unit=condition.unit or None)
        dataset._ensure_object_column('record')
        dataset.ds.at[position, 'record'] = DataInventory._record_to_json(record)
        for column in dataset.ds.columns:
            raw = dataset.ds.at[position, column]
            if isinstance(raw, RawData):
                raw._inventory_record = record

    def set_condition_from_filename(
            self, file_ids, key, token=None, pattern=None, unit='', source='filename_manual', reason='',
            strip_unit=False):
        if (token is None) == (pattern is None):
            raise ValueError("Pass exactly one of token or pattern.")
        compiled_pattern = re.compile(pattern) if pattern is not None else None
        if compiled_pattern is not None and 'value' not in compiled_pattern.groupindex:
            raise ValueError("pattern must contain a named value group, for example (?P<value>-?\\d+).")
        for file_id in check_iter(file_ids):
            condition_unit = unit
            position = self._position_from_file_id(file_id)
            filename = str(self.inventory.loc[position, 'filename'])
            if token is not None:
                tokens = filename.split('_')
                try:
                    value = tokens[int(token)]
                except (IndexError, ValueError) as exc:
                    raise IndexError(f"Can't read token {token} from filename {filename}.") from exc
            else:
                match = compiled_pattern.search(filename)
                if match is None:
                    raise ValueError(f"pattern did not match filename {filename}.")
                value = match.group('value')
                if not condition_unit and 'unit' in compiled_pattern.groupindex:
                    condition_unit = match.group('unit')
            value, condition_unit = self._normalize_filename_condition_value(key, value, condition_unit, strip_unit)
            self.set_condition(file_id, key, value, unit=condition_unit, source=source, reason=reason)
        return self

    @classmethod
    def _normalize_filename_condition_value(cls, key, value, unit='', strip_unit=False):
        value = str(value)
        if not strip_unit and unit:
            return value, unit
        inferred_unit = unit or cls._default_condition_unit_from_key(key)
        if not strip_unit and inferred_unit == '':
            return value, unit
        parsed = cls._split_unit_suffix(value, inferred_unit)
        if parsed is None:
            return value, unit
        parsed_value, parsed_unit = parsed
        return parsed_value, unit or parsed_unit

    @staticmethod
    def _default_condition_unit_from_key(key):
        defaults = {
            'current': 'A',
            'frequency': 'Hz',
        }
        return defaults.get(str(key).lower(), '')

    @staticmethod
    def _split_unit_suffix(value, expected_unit=''):
        text = str(value).strip()
        match = re.fullmatch(
            r'(?:(?P<mode>ac|dc))?'
            r'(?P<number>-?\d+(?:\.\d+)?)'
            r'(?P<prefix>[munpka]?)'
            r'(?P<unit>Hz|A|V|T|K)',
            text,
            re.IGNORECASE,
        )
        if match is None:
            return None
        unit = match.group('unit')
        if expected_unit and unit.lower() != str(expected_unit).lower():
            return None
        canonical_units = {
            'a': 'A',
            'v': 'V',
            't': 'T',
            'k': 'K',
            'hz': 'Hz',
        }
        canonical_unit = canonical_units[unit.lower()]
        return match.group('number') + match.group('prefix').lower(), canonical_unit

    def set_role(self, file_ids, role, aliases, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            roles = dict(record.roles)
            old_value = roles.get(role, [])
            roles[role] = list(dict.fromkeys(check_iter(aliases)))
            updated = self._updated_record(record, roles=roles)
            self._write_record(file_id, updated)
            self._log_record_edit('set_role', file_id, f'roles.{role}', old_value, roles[role], reason)
        return self

    def add_role_alias(self, file_ids, role, alias, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            current = list(record.roles.get(role, []))
            if alias not in current:
                current.append(alias)
            self.set_role(file_id, role, current, reason)
        return self

    def remove_role_alias(self, file_ids, role, alias, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            current = [item for item in record.roles.get(role, []) if item != alias]
            self.set_role(file_id, role, current, reason)
        return self

    def set_column_field(self, file_ids, alias, field, value, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            if alias not in record.columns:
                raise KeyError(f"Can't find alias {alias} in {file_id}.")
            columns = dict(record.columns)
            column = dict(columns[alias])
            old_value = column.get(field)
            column[field] = value
            columns[alias] = column
            updated = self._updated_record(record, columns=columns)
            self._write_record(file_id, updated)
            self._log_record_edit('set_column_field', file_id, f'columns.{alias}.{field}', old_value, value, reason)
        return self

    def set_record_field(self, file_ids, key, value, reason=''):
        editable_keys = {'sample', 'order', 'type', 'subtype', 'tag'}
        if key not in editable_keys:
            raise KeyError(
                f"Unsupported record metadata field {key}. "
                f"Use one of: {', '.join(sorted(editable_keys))}."
            )
        if key == 'tag':
            return self.set_record_tag(file_ids, value, reason=reason)
        for file_id in check_iter(file_ids):
            position = self._position_from_file_id(file_id)
            record = self.record(file_id)
            new_value = str(value)
            if key == 'sample':
                old_value = record.sample
                updated = self._updated_record(record, sample=new_value)
                path = 'record.sample'
            elif key == 'order':
                old_value = record.order
                updated = self._updated_record(record, order=new_value)
                path = 'order'
            elif key == 'type':
                old_value = record.curve_type
                updated = self._updated_record(record, curve_type=new_value)
                path = 'type'
            elif key == 'subtype':
                old_value = record.subtype
                updated = self._updated_record(record, subtype=new_value)
                path = 'subtype'

            if key in self.inventory.columns:
                self.inventory.loc[position, key] = new_value
            self._write_record(file_id, updated)
            self._log_record_edit('set_record_field', file_id, path, old_value, new_value, reason)
        return self

    def set_record_tag(self, file_ids, tag, reason=''):
        for file_id in check_iter(file_ids):
            record = self.record(file_id)
            tags = list(record.tags)
            old_value = list(tags)
            if tag not in tags:
                tags.append(tag)
            updated = self._updated_record(record, tags=tags)
            self._write_record(file_id, updated)
            position = self._position_from_file_id(file_id)
            self.inventory.loc[position, 'tag'] = tag
            self._log_record_edit('set_record_tag', file_id, 'tags', old_value, tags, reason)
        return self

    def record(self, file_id):
        position = self._position_from_file_id(file_id)
        cached_record = self._record_from_json(self.inventory.loc[position, 'record'])
        if cached_record is not None:
            return cached_record
        self._analyze_file(position)
        return self._record_from_json(self.inventory.loc[position, 'record'])

    def get_header_columns(self, file_id):
        position = self._position_from_file_id(file_id)
        cached_columns = self._columns_from_json(self.inventory.loc[position, 'columns'])
        if cached_columns is not None:
            return cached_columns
        return self._read_header_columns(position)

    def _read_header_columns(self, position):
        filepath = os.path.join(self.inventory.loc[position,'filedir'], self.inventory.loc[position,'filename']+'.dat')
        title_infos = self._read_title(position)
        header_columns = parse_header_columns(title_infos)
        self.inventory.loc[position, 'columns'] = self._columns_to_json(header_columns)
        self.inventory.loc[position, 'header_hash'] = self._header_hash(filepath)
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

    def _read_title(self, idx):
        with open(os.path.join(self.inventory.loc[idx,'filedir'], self.inventory.loc[idx,'filename']+'.dat'), encoding='utf-8', errors='replace') as rf:
            title  = rf.readline()
            title_infos = title.split('\t')
        return title_infos

    def get_blank_lines(self, type):
        required = {
            'IV': ['temperature', 'field'],
            'VI': ['temperature', 'field'],
            'RH': ['temperature', 'current'],
            'RT': ['current', 'field'],
        }
        if type not in required:
            raise KeyError(f"Unsupported type keyword {type}.")
        rows = []
        for idx in self.inventory.index[self.inventory['type'] == type]:
            record = self.record(self.inventory.loc[idx, 'file_id'])
            if any(key not in record.conditions for key in required[type]):
                rows.append(idx)
        return self.inventory.loc[rows]

    def save_inventory(self, filedir=None):
        if filedir is None:
            filepath = self._inventory_file_path or self._inventory_path()
        else:
            filepath = os.path.join(filedir, 'data_inventory.json')
        filedir = os.path.dirname(filepath)
        if not os.path.exists(filedir):
            os.makedirs(filedir)
        """if os.path.exists(filepath):
            raise FileExistsError("Data inventory file already exists, can't override it.")"""
        self.inventory.astype(str).to_json(filepath, orient='records',lines=True)
        self._inventory_file_path = filepath
        self._flush_changelog()
    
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
    
    def set_tag(self, file_ids, tags, reason=''):
        file_ids = check_iter(file_ids)
        tags = check_iter(tags)
        if len(tags) == 1 and len(file_ids) > 1:
            tags = tags * len(file_ids)
        for file_id, tag in zip(file_ids, tags):
            self.set_record_tag(file_id, tag, reason=reason)
    
    @staticmethod
    def _condition_text(condition):
        if condition is None:
            return []
        return [
            str(condition.value),
            f'{condition.value}{condition.unit}',
            str(condition.alias),
            str(condition.unit),
            str(condition.source),
            str(condition.kind),
        ]

    @classmethod
    def _condition_matches(cls, condition, expected):
        if condition is None:
            return False
        if isinstance(expected, dict):
            for key, value in expected.items():
                if not hasattr(condition, key):
                    return False
                if str(getattr(condition, key)).lower() != str(value).lower():
                    return False
            return True
        actual = condition.value
        if condition.kind == 'scalar' and condition.unit:
            try:
                actual = PhysNum.from_str(actual)
            except (TypeError, ValueError):
                pass
        if values_match(actual, expected, condition.unit):
            return True
        expected_text = str(expected).lower()
        return any(text.lower() == expected_text for text in cls._condition_text(condition))

    def _record_mask(self, matcher):
        result = []
        for position in self.inventory.index:
            file_id = self.inventory.loc[position, 'file_id']
            result.append(bool(matcher(self.record(file_id), position)))
        return pd.Series(result, index=self.inventory.index)

    def get(self, **kwargs):
        tempinventory = self.inventory
        record_filters = {'has', 'has_alias', 'has_measure', 'has_role', 'condition'}
        valid_keys = set(self.inventory.columns) | record_filters
        unknown = set(kwargs) - valid_keys
        if unknown:
            raise KeyError(f"Unknown DataInventory filter key(s): {', '.join(sorted(unknown))}.")
        for key, value in kwargs.items():
            if key in self.inventory.columns:
                tempinventory = tempinventory.loc[tempinventory[key]==value]
            elif key == 'has':
                tempinventory = tempinventory.loc[
                    tempinventory['filename'].str.contains(str(value), regex=False, na=False)
                ]
            elif key == 'has_alias':
                mask = self._record_mask(lambda record, position: value in record.columns)
                tempinventory = tempinventory.loc[tempinventory.index.intersection(mask[mask].index)]
            elif key == 'has_measure':
                mask = self._record_mask(lambda record, position: value in record.roles.get('measures', []))
                tempinventory = tempinventory.loc[tempinventory.index.intersection(mask[mask].index)]
            elif key == 'has_role':
                role, alias = value
                mask = self._record_mask(lambda record, position: alias in record.roles.get(role, []))
                tempinventory = tempinventory.loc[tempinventory.index.intersection(mask[mask].index)]
            elif key == 'condition':
                if not isinstance(value, dict):
                    raise TypeError("condition filter must be a dict, for example condition={'temperature': '40K'}.")
                for condition_key, expected in value.items():
                    mask = self._record_mask(
                        lambda record, position, condition_key=condition_key, expected=expected:
                            self._condition_matches(record.conditions.get(condition_key), expected)
                    )
                    tempinventory = tempinventory.loc[tempinventory.index.intersection(mask[mask].index)]
        selected = DataInventory(tempinventory, self._inventory_file_path)
        selected._root = self._root
        return selected

    def drop(self, file_ids):
        positions = self._positions_from_file_ids(file_ids)
        self.inventory.drop(positions, inplace=True)
        return self
        # return DataInventory(self.inventory.drop(rows))
    
    def select(self, file_ids):
        positions = self._positions_from_file_ids(file_ids)
        selected = DataInventory(self.inventory.loc[positions,:], self._inventory_file_path)
        selected._root = self._root
        return selected
    
    def __repr__(self) -> str:
        return "DataInventory Instance"
