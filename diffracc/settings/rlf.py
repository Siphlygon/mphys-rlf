"""
The RLF settings: the bins the radio luminosity function is measured in, how finely its volume integrals are sampled,
and how the sample's completeness and sky coverage are accounted for.

They are frozen into each RLF folder (``paths.rlf_dir``), beside the cosmology the RLF used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np

from ..utils import paths
from .base import StageSettings

# The whole sky, in square degrees
_WHOLE_SKY_DEG2 = 41253.0


@dataclass(frozen=True)
class RLFSettings(StageSettings):
    """
    How the radio luminosity function is measured.

    Attributes
    ----------
    z_edges : tuple[float, ...]
        The redshift bin edges, increasing. The first and last also bound the redshift interpolation grids.
    n_lum_bins : int
        How many luminosity bins there are.
    min_log_lum : float
        The lower edge of the lowest luminosity bin, as log10 of the luminosity in W/Hz.
    max_log_lum : float
        The upper edge of the highest luminosity bin, as log10 of the luminosity in W/Hz.
    n_interp_pts : int
        Points in the redshift grids that comoving volume and luminosity distance are interpolated on.
    n_mc_pts_pc : int
        Monte Carlo points per redshift-luminosity bin, for the Page & Carrera (2000) estimate.
    n_mc_pts_vmax : int
        Monte Carlo points per source, for the 1/Vmax estimate.
    unresolved_completeness : {"shimwell", "step"}
        The completeness of unresolved sources: Shimwell et al. (2022)'s point-source completeness, or complete above
        the flux limit and empty below it.
    survey_area_deg2 : float
        The sky area the sample covers, in square degrees.
    """
    TOP_LEVEL: ClassVar[Path] = paths.RLF_CONFIG
    z_edges: tuple[float, ...]
    n_lum_bins: int
    min_log_lum: float
    max_log_lum: float
    n_interp_pts: int
    n_mc_pts_pc: int
    n_mc_pts_vmax: int
    unresolved_completeness: Literal["shimwell", "step"]
    survey_area_deg2: float

    def validate(self) -> None:
        if len(self.z_edges) < 2:
            raise ValueError(f"z_edges must have at least two edges, got {list(self.z_edges)}")
        if self.z_edges[0] <= 0:
            raise ValueError(f"z_edges must start above 0, got {self.z_edges[0]}")
        if np.any(np.diff(self.z_edges) <= 0):
            raise ValueError(f"z_edges must increase, got {list(self.z_edges)}")
        if self.n_lum_bins < 1:
            raise ValueError(f"n_lum_bins must be >= 1, got {self.n_lum_bins}")
        if self.min_log_lum >= self.max_log_lum:
            raise ValueError(f"min_log_lum must be below max_log_lum, got {self.min_log_lum} and {self.max_log_lum}")
        if self.n_interp_pts < 2:
            raise ValueError(f"n_interp_pts must be >= 2, got {self.n_interp_pts}")
        for name in ("n_mc_pts_pc", "n_mc_pts_vmax"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if not 0 < self.survey_area_deg2 <= _WHOLE_SKY_DEG2:
            raise ValueError(f"survey_area_deg2 must be in (0, {_WHOLE_SKY_DEG2:g}], got {self.survey_area_deg2}")
