"""
The cosmology settings: the physics behind every distance, volume and luminosity calculation, i.e. a flat Lambda-CDM
model and the radio spectral index of the k-correction.

They are frozen into each folder whose results depend on them: a training dataset's, since its RLAGN selection converts
WISE magnitudes to absolute magnitudes and compares them with the catalogue's L_144, and each RLF's. The values must
match those behind the catalogue's L_144 (see cosmology.toml), or the selection mixes two cosmologies.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

from ..utils import paths
from .base import StageSettings


@dataclass(frozen=True)
class CosmologySettings(StageSettings):
    """
    A flat Lambda-CDM cosmology, and the radio spectral index of the k-correction.

    Attributes
    ----------
    h : float
        The dimensionless Hubble constant: H_0 = 100 h km/s/Mpc.
    Tcmb0 : float
        The CMB temperature today, in kelvin. 0 leaves out radiation.
    Om0 : float
        The matter density today, as a fraction of the critical density.
    alpha : float
        The radio spectral index, with S ∝ ν^(-alpha).
    """
    TOP_LEVEL: ClassVar[Path] = paths.COSMOLOGY_CONFIG
    h: float
    Tcmb0: float
    Om0: float
    alpha: float

    def validate(self) -> None:
        if self.h <= 0:
            raise ValueError(f"h must be > 0, got {self.h}")
        if self.Tcmb0 < 0:
            raise ValueError(f"Tcmb0 must be >= 0, got {self.Tcmb0}")
        if not 0 < self.Om0 <= 1:
            raise ValueError(f"Om0 must be in (0, 1], got {self.Om0}")
        if self.alpha < 0:
            raise ValueError("This program adopts the convention that S ∝ ν^(-α); "
                             f"alpha must be >= 0, got {self.alpha}")

    def to_astropy(self) -> FlatLambdaCDM:
        """
        The cosmology as an astropy object, for its distance and volume calculations.

        Returns
        -------
        FlatLambdaCDM
            The astropy cosmology with these parameters.
        """
        return FlatLambdaCDM(H0=self.h * 100 * u.km / u.s / u.Mpc, Tcmb0=self.Tcmb0 * u.K, Om0=self.Om0)
