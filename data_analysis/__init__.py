"""Measurement discovery and analysis with explicit, typed workflows.

Importing the package does not import Matplotlib or alter plotting defaults.
"""

from .catalog import Catalog
from .model import (
    Column,
    ColumnCondition,
    DomainError,
    Measurement,
    MeasurementRecord,
    ScalarCondition,
    Selection,
    Source,
)

__version__ = "0.2.0"
__all__ = [
    "Catalog",
    "Column",
    "ColumnCondition",
    "DomainError",
    "Measurement",
    "MeasurementRecord",
    "ScalarCondition",
    "Selection",
    "Source",
]
