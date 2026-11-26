"""Meas_GUI filename rules, isolated at the input boundary."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FilenameSignal:
    kind: str
    channel: str
    role: str = ""


@dataclass(frozen=True)
class QuantityInfo:
    kind: str
    alias: str = ""
    value: str = ""
    unit: str = ""
    source: str = ""


class FilenameParser:
    _curve_type_re = re.compile(r"^(IV|VI|RH|RT)", re.IGNORECASE)
    _signal_re = re.compile(r"^(?P<kind>[IV])(?P<channel>[A-Za-z0-9]+)(?:\((?P<role>[^)]+)\))?$")

    def _build_roles(self, infos, header_columns, curve_type):
        roles = {
            "time": [column.alias for column in header_columns if column.kind == "time"],
            "temperature_measured": [
                column.alias for column in header_columns if column.kind == "temperature_measured"
            ],
            "field_measured": [column.alias for column in header_columns if column.kind == "field_measured"],
            "source": [],
            "source_return": [],
            "gate": [],
            "gate_return": [],
            "measures": [],
            "voltage_sources": [
                column.alias
                for column in header_columns
                if column.kind == "voltage_source" and column.role == "set"
            ],
            "current_sources": [
                column.alias
                for column in header_columns
                if column.kind == "current_source" and column.role == "set"
            ],
        }
        signals = [self._parse_signal_token(token) for token in infos[3:]]
        signals = [signal for signal in signals if signal is not None]
        measure_channels = []
        for signal in signals:
            if signal.kind == "i":
                set_alias = self._find_header_alias(
                    header_columns, "current_source", signal.channel, role="set"
                )
                ret_alias = self._find_header_alias(
                    header_columns, "current_source", signal.channel, role="ret"
                )
                if set_alias and not roles["source"]:
                    roles["source"].append(set_alias)
                if ret_alias and not roles["source_return"]:
                    roles["source_return"].append(ret_alias)
            elif signal.kind == "v":
                set_alias = self._find_header_alias(
                    header_columns, "voltage_source", signal.channel, role="set"
                )
                ret_alias = self._find_header_alias(
                    header_columns, "voltage_source", signal.channel, role="ret"
                )
                if signal.role == "gate":
                    if set_alias:
                        roles["gate"].append(set_alias)
                    if ret_alias:
                        roles["gate_return"].append(ret_alias)
                else:
                    measure_channels.append(signal.channel)

        if not roles["source"] and roles["voltage_sources"]:
            roles["source"].append(roles["voltage_sources"][0])

        if measure_channels:
            for channel in measure_channels:
                roles["measures"].extend(
                    column.alias
                    for column in header_columns
                    if column.kind == "voltage_measure" and column.channel == channel
                )
        else:
            roles["measures"] = [
                column.alias for column in header_columns if column.kind == "voltage_measure"
            ]
        roles["measures"] = list(dict.fromkeys(roles["measures"]))
        for key, value in roles.items():
            roles[key] = list(dict.fromkeys(value))
        return roles

    def _build_conditions(self, infos, header_columns):
        conditions = {}
        temp_value = self._parse_temperature_value(infos)
        field_value = self._parse_field_value(infos)
        temp_alias = self._find_header_alias(header_columns, "temperature_measured")
        field_alias = self._find_header_alias(header_columns, "field_measured")
        if temp_value:
            conditions["temperature"] = QuantityInfo("scalar", value=temp_value, unit="K", source="filename")
        if temp_alias:
            conditions["temperature_measured"] = QuantityInfo(
                "column", alias=temp_alias, unit="K", source="header"
            )
        if field_value:
            conditions["field"] = QuantityInfo("scalar", value=field_value, unit="T", source="filename")
        if field_alias:
            conditions["field_measured"] = QuantityInfo(
                "column", alias=field_alias, unit="T", source="header"
            )
        current = self._parse_current_value(infos)
        if current:
            conditions["current"] = QuantityInfo("scalar", value=current, unit="A", source="filename")
        voltage = self._parse_voltage_value(infos)
        if voltage:
            conditions["voltage"] = QuantityInfo("scalar", value=voltage, unit="V", source="filename")
        return conditions

    @staticmethod
    def _parse_temperature_value(infos):
        for info in infos:
            info = str(info)
            match = re.match(r"^t(?P<value>-?\d+(?:\.\d+)?)(?:K)?$", info, re.IGNORECASE)
            if match:
                return match.group("value")
            match = re.match(r"^(?P<value>-?\d+(?:\.\d+)?)K$", info, re.IGNORECASE)
            if match:
                return match.group("value")
            for pattern in (
                r"^t(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka])(?:K)?$",
                r"^(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka])K$",
            ):
                match = re.match(pattern, info, re.IGNORECASE)
                if match:
                    return match.group("value") + match.group("scale").lower()
        return ""

    @staticmethod
    def _parse_field_value(infos):
        for info in infos:
            info = str(info)
            match = re.match(r"^f(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka]?)(?:T)?$", info, re.IGNORECASE)
            if match:
                return match.group("value") + match.group("scale").lower()
            match = re.match(r"^(?P<value>-?\d+(?:\.\d+)?)(?P<scale>[munpka]?)T$", info, re.IGNORECASE)
            if match:
                return match.group("value") + match.group("scale").lower()
        return ""

    @staticmethod
    def _parse_current_value(infos):
        for info in infos:
            match = re.match(r"^(?:ac|dc)_?(?P<value>-?\d+(?:\.\d+)?[munpka]?)A?$", str(info), re.IGNORECASE)
            if match:
                return match.group("value")
            match = re.search(
                r"\((?:I[a-z0-9]+)?=?(?P<value>-?\d+(?:\.\d+)?[munpka]?)A\)", str(info), re.IGNORECASE
            )
            if match:
                return match.group("value")
        return ""

    @staticmethod
    def _parse_voltage_value(infos):
        for info in infos:
            match = re.match(
                r"^(?:dc|ac|gate)?_?(?P<value>-?\d+(?:\.\d+)?[munpka]?)V$", str(info), re.IGNORECASE
            )
            if match:
                return match.group("value")
        return ""

    @classmethod
    def _parse_curve_type(cls, subtype):
        if re.match(r"^R(?:nn|nh)H$", str(subtype), re.IGNORECASE):
            return "RH"
        match = cls._curve_type_re.match(str(subtype))
        if match is None:
            return ""
        return match.group(1).upper()

    @classmethod
    def _parse_signal_token(cls, token):
        match = cls._signal_re.match(str(token))
        if match is None:
            return None
        return FilenameSignal(
            kind=match.group("kind").lower(),
            channel=match.group("channel").lower(),
            role=(match.group("role") or "").lower(),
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
        return ""
