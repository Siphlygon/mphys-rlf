"""
The sampling settings: which model a run's images are sampled from, how many there are, and the distributions their
prompts are drawn from: one for the peak flux, and one for the largest angular size, for a model conditioned on it.

They are frozen into each run's folder (``paths.run_dir``). The model is not in the top-level file, which many runs
share: it is given as an override when the run is first sampled, so the frozen copy records it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from ..utils import paths
from .base import StageSettings


def _check_bounds(prompt: str, lower: float, upper: float) -> None:
    """
    Refuse bounds a prompt cannot be drawn between. Each prompt's transform is a Box-Cox, defined only for positive
    values.

    Parameters
    ----------
    prompt : str
        The prompt's key prefix, e.g. "las", named in the error.
    lower : float
        The lower bound.
    upper : float
        The upper bound.

    Raises
    ------
    ValueError
        Unless 0 < lower < upper.
    """
    if not 0 < lower < upper:
        raise ValueError(f"{prompt}_lower_bound and {prompt}_upper_bound must satisfy 0 < lower < upper, got {lower} "
                         f"and {upper}")


@dataclass(frozen=True)
class SamplingSettings(StageSettings):
    """
    How a run's images are sampled.

    Attributes
    ----------
    model : str
        The model the images are sampled from, by its folder name (``paths.model_dir``).
    n_samples : int
        How many images the run has.
    timesteps : int
        How many diffusion timesteps each image is sampled with.
    peak_flux_distribution : {"loguniform", "uniform", "dataset"}
        The distribution the peak-flux prompts are drawn from: loguniform or uniform between the peak-flux bounds, or a
        histogram of the brightest pixels of the model's training images, read from the run's ``paths.maxvals_file``.
    peak_flux_lower_bound : float
        The lowest peak-flux prompt, in Jy/beam, for a loguniform or uniform distribution.
    peak_flux_upper_bound : float
        The highest peak-flux prompt, in Jy/beam, for a loguniform or uniform distribution.
    las_distribution : {"loguniform", "uniform"}
        The distribution the largest-angular-size prompts are drawn from, between the LAS bounds. Unused for a model
        not conditioned on LAS.
    las_lower_bound : float
        The smallest LAS prompt, in arcsec.
    las_upper_bound : float
        The largest LAS prompt, in arcsec.
    """
    TOP_LEVEL: ClassVar[Path] = paths.SAMPLING_CONFIG
    model: str
    n_samples: int
    timesteps: int
    peak_flux_distribution: Literal["loguniform", "uniform", "dataset"]
    peak_flux_lower_bound: float
    peak_flux_upper_bound: float
    las_distribution: Literal["loguniform", "uniform"]
    las_lower_bound: float
    las_upper_bound: float

    def validate(self) -> None:
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {self.n_samples}")
        if self.timesteps < 1:
            raise ValueError(f"timesteps must be >= 1, got {self.timesteps}")
        if self.peak_flux_distribution != "dataset":
            _check_bounds("peak_flux", self.peak_flux_lower_bound, self.peak_flux_upper_bound)
        _check_bounds("las", self.las_lower_bound, self.las_upper_bound)
