"""
Each pipeline stage's settings, read from its TOML file in paths.CONFIGS_PARENT into a frozen dataclass. See base.py for
the rules every stage follows.
"""
from .base import FrozenSettings, StageSettings
from .cosmology import CosmologySettings
from .pybdsf import PyBDSFSettings

__all__ = ["CosmologySettings", "FrozenSettings", "PyBDSFSettings", "StageSettings"]
