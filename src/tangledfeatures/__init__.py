"""Feature selection in highly correlated spaces."""

from .cleaning import DataCleaning
from .correlation import GeneralCor
from .selection import TangledFeatures

__version__ = "0.2.0"

__all__ = ["DataCleaning", "GeneralCor", "TangledFeatures"]
