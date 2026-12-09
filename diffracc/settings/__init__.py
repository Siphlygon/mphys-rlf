"""
Each pipeline stage's settings, read from its TOML file in paths.CONFIGS_PARENT into a frozen dataclass. See base.py for
the rules every stage follows.
"""
from .base import StageSettings
from .cosmology import CosmologySettings

__all__ = ["CosmologySettings", "StageSettings"]
