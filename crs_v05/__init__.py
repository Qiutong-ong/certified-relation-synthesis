"""Empirical tabular synthesis; v0.3 certification remains under crs_v03."""

from .synth import solve, Model
from .bank import Bank

__version__ = "0.5"
from .calibration import calibrate
