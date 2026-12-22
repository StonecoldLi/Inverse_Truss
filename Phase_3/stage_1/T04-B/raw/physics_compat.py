"""Reusable T04-B operator including empty/full-list boundaries in SciPy 1.9.3.

The frozen physics.py is loaded in a separate namespace. Only its local
logsumexp binding is extended to define the log of an empty sum as -inf.
All nonempty inputs continue to call SciPy directly.
"""
from importlib import util
from pathlib import Path
from scipy.special import logsumexp
import numpy as np

def log_mass(x):
    return logsumexp(x) if x.size else -np.inf

_spec=util.spec_from_file_location('_frozen_t04b',Path(__file__).with_name('physics.py'))
_frozen=util.module_from_spec(_spec)
_spec.loader.exec_module(_frozen)
_frozen.logsumexp=log_mass
original=_frozen.original
Fitted=_frozen.Fitted
posterior=_frozen.posterior
