"""
The record of what a model was trained on, kept in the model's folder (``paths.model_training_file``): the dataset, the
effective batch size, and the transforms fitted to the dataset. Training writes it; sampling reads it to prompt the
model in the space it was trained in, and to return the model's images in physical units.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from ..utils import paths
from ..utils.power_transform import PowerTransform


@dataclasses.dataclass(frozen=True)
class TrainingRecord:
    """
    What a model was trained on, its effective batch size, and the transforms fitted to its dataset.

    Attributes
    ----------
    dataset : str
        The name of the training dataset (``paths.dataset_dir``).
    n_images : int
        How many of the dataset's images training used, validation included.
    effective_batch_size : int
        How many images each optimiser step averages over: the per-GPU batch size, times the number of GPUs, times the
        gradient accumulation steps. The config gives only the first and last.
    pixel_transform : dict | None
        The global pixel transform applied to every training image, as ``data.pixel_transforms`` writes it, or None if
        the model was trained on raw Jy/beam pixels.
    context_transforms : dict[str, PowerTransform]
        The transform fitted to each value the model is conditioned on, by its name in the model's context:
        "max_values_tr" for the images' peak fluxes (Jy/beam) and "las_values_tr" for the sources' largest angular sizes
        (arcsec). It maps a physical prompt to the standardised value the model takes. Empty for a model conditioned on
        nothing.
    """
    dataset: str
    n_images: int
    effective_batch_size: int
    pixel_transform: dict | None
    context_transforms: dict[str, PowerTransform]

    def save(self, model_name: str) -> Path:
        """
        Write the record into a model's folder, replacing any record already there.

        Parameters
        ----------
        model_name : str
            The model name.

        Returns
        -------
        Path
            The record's path, ``paths.model_training_file(model_name)``.
        """
        path = paths.model_training_file(model_name, create=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=4) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_name: str) -> TrainingRecord:
        """
        Read a model's training record.

        Parameters
        ----------
        model_name : str
            The model name.

        Returns
        -------
        TrainingRecord
            The record.

        Raises
        ------
        FileNotFoundError
            If the model has no training record.
        """
        path = paths.model_training_file(model_name)
        if not path.exists():
            raise FileNotFoundError(f"Model {model_name!r} has no training record at {path}; it is written when the "
                                    "model is trained.")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["context_transforms"] = {name: PowerTransform.from_dict(params)
                                     for name, params in raw["context_transforms"].items()}
        return cls(**raw)
