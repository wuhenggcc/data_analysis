from dataclasses import dataclass
import re


@dataclass(frozen=True)
class HeaderColumn:
    idx: int
    raw: str
    alias: str
    kind: str
    unit: str = ''
    channel: str = ''
    role: str = ''
    component: str = ''
    harmonic: str = ''


_UNIT_RE = re.compile(r'^(?P<name>.+?)\s*\((?P<unit>[^()]*)\)\s*$')
_CURRENT_SOURCE_RE = re.compile(r'^(?P<role>set|ret)_(?:ofst)?curr(?:ent)?_(?P<channel>[a-z0-9]+)$')
_VOLTAGE_SOURCE_RE = re.compile(r'^(?P<role>set|ret)_volt_(?P<channel>[a-z0-9]+)$')
_VOLTAGE_MEASURE_RE = re.compile(
    r'^meas_volt_(?:(?P<component>[xy])_)?(?P<channel>[a-z0-9]+?)(?P<harmonic>foh|fh|sh|th)?$'
)


def compact_alias(value):
    return re.sub(r'[^a-z0-9]+', '', str(value).lower())


def parse_header_column(idx, raw_header):
    raw_header = str(raw_header).strip()
    unit_match = _UNIT_RE.match(raw_header)
    if unit_match:
        name = unit_match.group('name').strip().lower()
        unit = unit_match.group('unit').strip()
    else:
        name = raw_header.lower()
        unit = ''

    if name == 'timestamp':
        return HeaderColumn(idx, raw_header, 'time', 'time', unit)
    if name == 'elapsed_time':
        return HeaderColumn(idx, raw_header, 'etime', 'time', unit)
    if name == 'temperature':
        return HeaderColumn(idx, raw_header, 'tmeas', 'temperature_measured', unit or 'K')
    if name == 'field':
        return HeaderColumn(idx, raw_header, 'fmeas', 'field_measured', unit or 'T')

    match = _CURRENT_SOURCE_RE.match(name)
    if match:
        channel = compact_alias(match.group('channel'))
        role = compact_alias(match.group('role'))
        return HeaderColumn(
            idx=idx,
            raw=raw_header,
            alias=f'i{channel}{role}',
            kind='current_source',
            unit=unit,
            channel=channel,
            role=role,
        )

    match = _VOLTAGE_SOURCE_RE.match(name)
    if match:
        channel = compact_alias(match.group('channel'))
        role = compact_alias(match.group('role'))
        return HeaderColumn(
            idx=idx,
            raw=raw_header,
            alias=f'v{channel}{role}',
            kind='voltage_source',
            unit=unit,
            channel=channel,
            role=role,
        )

    match = _VOLTAGE_MEASURE_RE.match(name)
    if match:
        channel = compact_alias(match.group('channel'))
        component = compact_alias(match.group('component') or '')
        harmonic = compact_alias(match.group('harmonic') or '')
        return HeaderColumn(
            idx=idx,
            raw=raw_header,
            alias=f'v{channel}{component}{harmonic}',
            kind='voltage_measure',
            unit=unit,
            channel=channel,
            component=component,
            harmonic=harmonic,
        )

    return HeaderColumn(idx, raw_header, compact_alias(name), 'unknown', unit)


def parse_header_columns(raw_headers):
    return [parse_header_column(idx, raw_header) for idx, raw_header in enumerate(raw_headers)]


def alias_map(header_columns):
    return {column.alias: column for column in header_columns}
