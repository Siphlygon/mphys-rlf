"""
The preprocessing settings: which of DR2's resolved-source cutouts make a training dataset.

They are frozen into each dataset's folder (``paths.dataset_dir``), beside the cosmology its selection used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from ..utils import paths
from .base import StageSettings


@dataclass(frozen=True)
class PreprocessingSettings(StageSettings):
    """
    Which cutouts make a training dataset.

    Attributes
    ----------
    snr_threshold : float
        The lowest signal-to-noise ratio kept: the cutout's brightest pixel over its island's rms.
    peak_flux_threshold : float
        The highest peak flux kept, in mJy/beam: the cutout's brightest pixel.
    selection : {"rlagn_inclusive", "rlagn_exclusive", "non_contaminant"}
        Which sources are kept, by their WISE colours: those in the Hardcastle et al. (2025) RLAGN sample, including
        or excluding those with too little W3 data to classify, or every source not positively identified as a
        star-forming galaxy or radio-quiet quasar.
    drop_foreign_contaminated : bool
        Whether to drop cutouts holding a neighbouring source's component detected above foreign_sigma_threshold.
    foreign_sigma_threshold : float
        The detection threshold for a neighbouring source's component, in multiples of its local island rms.
    drop_cropped : bool
        Whether to drop cutouts in which the source's own fitted emission crosses the frame edge.
    """
    TOP_LEVEL: ClassVar[Path] = paths.PREPROCESSING_CONFIG
    snr_threshold: float
    peak_flux_threshold: float
    selection: Literal["rlagn_inclusive", "rlagn_exclusive", "non_contaminant"]
    drop_foreign_contaminated: bool
    foreign_sigma_threshold: float
    drop_cropped: bool

    def validate(self) -> None:
        if self.snr_threshold < 0:
            raise ValueError(f"snr_threshold must be >= 0, got {self.snr_threshold}")
        if self.peak_flux_threshold <= 0:
            raise ValueError(f"peak_flux_threshold must be > 0, got {self.peak_flux_threshold}")
        if self.foreign_sigma_threshold <= 0:
            raise ValueError(f"foreign_sigma_threshold must be > 0, got {self.foreign_sigma_threshold}")
