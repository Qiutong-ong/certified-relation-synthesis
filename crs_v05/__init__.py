"""Empirical tabular synthesis."""

from .synth import solve, Model
from .bank import Bank

__version__ = "0.5"
from .calibration import calibrate
from .precondition import solve_preconditioned, solve_residual
