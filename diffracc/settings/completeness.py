"""
The completeness settings: how mock sources are made from model images and judged detected, and the flux and size bins
completeness is measured in.

They are frozen into each completeness folder (``paths.completeness_dir``), with the results they produced.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ..utils import paths
from .base import StageSettings


@dataclass(frozen=True)
class CompletenessSettings(StageSettings):
    """
    How completeness is estimated.

    Attributes
    ----------
    sigma_threshold : float
        The detection threshold, in multiples of the drawn RMS, applied to a mock source's brightest pixel.
    n_noise_patches : int
        How many noise patches each model image is given, all at one drawn RMS.
    rms_kept_fraction : float
        The fraction of the catalogue's RMS values the RMS is drawn from, dropping the highest first.
    n_flux_bins : int
        How many flux bins completeness is measured in.
    min_log_flux : float
        The lower edge of the lowest flux bin, as log10 of the flux in mJy.
    max_log_flux : float
        The upper edge of the highest flux bin, as log10 of the flux in mJy.
    size_bin_edges : tuple[float, ...]
        The edges of the angular size bins, in arcsec, for completeness binned by size as well as flux.
    """
    TOP_LEVEL: ClassVar[Path] = paths.COMPLETENESS_CONFIG
    sigma_threshold: float
    n_noise_patches: int
    rms_kept_fraction: float
    n_flux_bins: int
    min_log_flux: float
    max_log_flux: float
    size_bin_edges: tuple[float, ...]

    def validate(self) -> None:
        if self.sigma_threshold <= 0:
            raise ValueError(f"sigma_threshold must be > 0, got {self.sigma_threshold}")
        if self.n_noise_patches < 1:
            raise ValueError(f"n_noise_patches must be >= 1, got {self.n_noise_patches}")
        if not 0 < self.rms_kept_fraction <= 1:
            raise ValueError(f"rms_kept_fraction must be in (0, 1], got {self.rms_kept_fraction}")
        if self.n_flux_bins < 1:
            raise ValueError(f"n_flux_bins must be >= 1, got {self.n_flux_bins}")
        if self.min_log_flux >= self.max_log_flux:
            raise ValueError(f"min_log_flux must be below max_log_flux, got {self.min_log_flux} and "
                             f"{self.max_log_flux}")
        edges = self.size_bin_edges
        if len(edges) < 2 or edges[0] < 0 or any(low >= high for low, high in zip(edges, edges[1:])):
            raise ValueError(f"size_bin_edges must be at least two increasing sizes >= 0, got {edges}")
