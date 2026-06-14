import pandas as pd
import os

class Scale():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    scale_map_path = os.path.join(current_directory, '..', 'constants', 'scale_map.json')
    _scale_map = pd.read_json(scale_map_path)

    def __init__(self, idx: int) -> None:
        self._index = idx
        self._check()
        self._get_all()
    
    def _check(self):
        if self._index not in Scale._scale_map.index.values:
            raise ValueError(f"Can't convert {self._index} to Scale instance, only support [{Scale._scale_map.index.values}]")
    
    @classmethod
    def from_prefix(cls, prefix):
        if prefix in Scale._scale_map['prefix'].values:
            temp_idx = Scale._scale_map.loc[Scale._scale_map['prefix']==prefix].index.item()
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {prefix} to Scale instance, only support [{Scale._scale_map['prefix'].values}].")
    
    @classmethod
    def from_power(cls, power):
        if power in Scale._scale_map['power'].values:
            temp_idx = Scale._scale_map.loc[Scale._scale_map['power']==power].index.item()
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {power} to Scale instance, only support [{Scale._scale_map['power'].values}].")

    def _get_all(self):
        self._scale = Scale._scale_map.loc[self._index, 'prefix']
        self._ratio = Scale._scale_map.loc[self._index, 'value']

    @property
    def scale(self):
        return self._scale
    
    @property
    def ratio(self):
        return self._ratio
    
    @property
    def index(self):
        return self._index
    
    @property
    def latex(self):
        if self._index == -2:
            return '\\mu'
        else:
            return self._scale
    
    def __repr__(self) -> str:
        return self._scale
    
    def __add__(self, other):
        new_scale = self._index + other._index
        new_scale = Scale(new_scale)
        return new_scale

    def __sub__(self, other):
        new_scale = self._index - other._index
        new_scale = Scale(new_scale)
        return new_scale
    

    def __ge__(self, other):
        if self._index >= other._index:
            return True
        else:
            return False
    
    def __gt__(self, other):
        if self._index > other._index:
            return True
        else:
            return False
    
    def __eq__(self, other):
        if self._index == other._index:
            return True
        else:
            return False
    
    def __mul__(self, other):
        new_scale = self._index + other._index
        new_scale = Scale(new_scale)
        return new_scale
    
    def __truediv__(self, other):
        new_scale = self._index - other._index
        new_scale = Scale(new_scale)
        return new_scale

class PhysVar():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    variable_map_path = os.path.join(current_directory, '..', 'constants', 'variable_map.json')
    _var_map = pd.read_json(variable_map_path, orient='records', lines=True)

    def __init__(self, idx) -> None:
        self._index = idx
        self._check()
        self._get_all()
    
    def _check(self):
        if self._index not in PhysVar._var_map.index.values:
            raise ValueError(f"Can't convert {self._index} to PhysVar, only support [{PhysVar._var_map.index.values}]")
    
    @classmethod
    def from_var(cls, var_str):
        if var_str in PhysVar._var_map['variable'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['variable']==var_str].index[0]
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {var_str} to PhysVar, only support [{PhysVar._var_map['variable'].values}]")
    
    @classmethod
    def from_abvar(cls, abvar_str):
        if abvar_str in PhysVar._var_map['abbr'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['abbr']==abvar_str].index[0]
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {abvar_str} to PhysVar, only support [{PhysVar._var_map['abbr'].values}]")
    
    @classmethod
    def from_unit(cls, unit_str):
        if unit_str in PhysVar._var_map['unit'].values:
            temp_idx = PhysVar._var_map.loc[PhysVar._var_map['unit']==unit_str].index[0]
            #print(temp_idx)
            return cls(temp_idx)
        else:
            raise ValueError(f"Can't convert {unit_str} to PhysVar, only support [{PhysVar._var_map['unit'].values}]")
    
    def _get_all(self):
        self._var = PhysVar._var_map['variable'][self._index]
        self._abvar = PhysVar._var_map['abbr'][self._index]
        self._unit = PhysVar._var_map['unit'][self._index]
        self._latex = PhysVar._var_map['latex'][self._index]
    
    @property
    def var(self):
        return self._var
    
    @property
    def abvar(self):
        return self._abvar
    
    @property
    def unit(self):
        return self._unit
    
    @property
    def latex(self):
        return self._latex
    
    def __eq__(self, other) -> bool:
        if self._var == other._var:
            return True
        else:
            return False
    
    def __truediv__(self, other):
        if self._var == 'voltage' and other._var == 'current':
            return PhysVar.from_var('resistance')
        else:
            raise TypeError('Unsupported physical unit calculation!')
    
    def __repr__(self) -> str:
        return self._var

class PhysUnit():
    """
    This is a class intended for physical units, including convertion between scales.
    """
    def __init__(self, scale: Scale, var: PhysVar) -> None:
        self._var = var
        self._scale = scale
    
    @property
    def scale(self):
        return self._scale
    
    @scale.setter
    def scale(self, new_scale):
        self._scale = new_scale
    
    @property
    def var(self):
        return self._var.var
    
    @property
    def abvar(self):
        return self._var.abvar

    @property
    def unit(self):
        return self._scale.scale+self._var.unit
    
    @property
    def latex(self):
        return self._scale.latex+ ' ' +self._var.latex

    @classmethod
    def from_str(cls, unit_str: str):
        try:
            temp_var = PhysVar.from_unit(unit_str)
            temp_scale = Scale(0)
        except ValueError:
            temp_scale = Scale.from_prefix(unit_str[0])
            temp_var = PhysVar.from_unit(unit_str[1:])
        return cls(temp_scale, temp_var)
    
    def __repr__(self) -> str:
        return str(self._scale) + self._var.unit
    
    def __eq__(self, other) -> bool:
        if (self._var == other._var) and (self._scale == other._scale):
            return True
        else:
            return False
    
    def __sub__(self, other):
        if self == other:
            new_scale = self._scale - other._scale
            new_var = self._var
            return PhysUnit(new_scale, new_var)
        else:
            raise ValueError(f"Can't calculate between different variables ({self._var}, {other._var})")
    
    def __truediv__(self, other):
        new_scale = self._scale / other._scale
        new_unit = self._var / other._var
        return PhysUnit(new_scale, new_unit)

class PhysNum():
    def __init__(self, value: float, scale: Scale) -> None:
        self._value = value
        self._scale = scale
        self._get_real_value()
    
    @property
    def value(self):
        return self._value
    
    @property
    def scale(self):
        return self._scale
    
    @property
    def rvalue(self):
        """
        return the real value of this instance
        """
        return self._rvalue
    
    @property
    def ratio(self):
        return self._ratio

    @classmethod
    def from_str(cls, value_str: str):
        """
        Create PhysNum instance from a string. e.g. "1k", "1.6M" or '1000'.
        """
        value_str = str(value_str)
        if not len(value_str):
            raise ValueError(f"Can't convert {value_str} to PhysNum.")
        try:
            temp_scale = Scale.from_prefix(value_str[-1])
            temp_value = float(value_str[:-1])
        except ValueError:
            try:
                temp_value = float(value_str)
                temp_scale = Scale.from_prefix('')
            except ValueError:
                raise ValueError(f"Can't convert {value_str} to PhysNum.")
        return cls(temp_value, temp_scale)
    
    def auto_scale(self):
        if self._value == 0:
            self._get_real_value()
            return
        current_index = self._scale.index
        while abs(self._value) >= 100:
            self._value /= 1000
            current_index += 1
        while abs(self._value) < 1:
            self._value *= 1000
            current_index -= 1
        self._scale = Scale(current_index)
        self._get_real_value()

    def rescale(self, new_scale):
        if not isinstance(new_scale, Scale):
            new_scale = Scale.from_prefix(new_scale)
        ratio_diff = new_scale - self._scale
        self._value /= ratio_diff.ratio
        self._scale = new_scale

    def output(self, new_scale=None, digits=None, prefix=None, suffix=None) -> str:
        output = PhysNum(self._value, self._scale)
        if new_scale is not None:
            output.rescale(new_scale)
        if digits is None:
            new_value = output.value
        else:
            if digits == 0:
                new_value = round(output.value)
            else:
                new_value = round(output.value, digits)
        if prefix is None:
            prefix = ''
        if suffix is None:
            suffix = ''
        return str(prefix)+str(new_value)+str(output.scale)+str(suffix)

    def _get_real_value(self):
        self._ratio = self._scale.ratio
        self._rvalue = self._value*self._ratio

    def __repr__(self) -> str:
        return str(self._value)+str(self._scale)

    def __str__(self) -> str:
        return str(self._value)+str(self._scale)

    def __float__(self) -> float:
        return self._rvalue

    def __gt__(self, other: object) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue > other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue > other:
                return True
            else:
                return False
    
    def __lt__(self, other: object) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue < other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue < other:
                return True
            else:
                return False

    def __ge__(self, other) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue >= other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue >= other:
                return True
            else:
                return False

    def __eq__(self, other) -> bool:
        if isinstance(other, PhysNum):
            if self._rvalue == other._rvalue:
                return True
            else:
                return False
        else:
            if self._rvalue == other:
                return True
            else:
                return False
    
    def __add__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue + other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue + other))
    
    def __sub__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue - other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue - other))
    
    def __truediv__(self, other):
        if isinstance(other, PhysNum):
            return PhysNum.from_str(str(self._rvalue / other._rvalue))
        elif isinstance(other, int|float):
            return PhysNum.from_str(str(self._rvalue / other))

    def __hash__(self) -> int:
        return hash(self._rvalue)
    
    def __abs__(self): 
        return abs(self._rvalue)

def align_scale(physnum: PhysNum, physunit: PhysUnit, new_scale) -> None:
    if isinstance(new_scale, str):
        new_scale = Scale.from_prefix(new_scale)
