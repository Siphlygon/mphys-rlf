"""
The power transform that standardises a conditioning value, such as peak flux or LAS, for the model.

Context such as flux and LAS information is passed to the model with the training images in order to perform
classifier-free guidance. However, the absolute values of this context can vary, especially for flux, giving values
across several magnitudes. This especially harms the learned embedding representations of low-flux values which appear
to be very close together on this scale.

This module therefore allows for Box-Cox transformations to turn a set of context into a vaguely Gaussian shape.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.special
import scipy.stats


def _positive(values) -> np.ndarray:
    """
    Values as a float64 array, checked to be positive and finite, as Box-Cox requires and as physical conditioning
    values (fluxes, sizes) are.

    Raises
    ------
    ValueError
        If any value is not finite, or is zero or negative.
    """
    values = np.asarray(values, dtype=np.float64)
    bad = ~np.isfinite(values) | (values <= 0)
    if bad.any():
        raise ValueError(f"A power transform takes only positive, finite values; got {int(bad.sum())} of {values.size} "
                         f"that are not (e.g. {values[bad].ravel()[0]!r})")
    return values


@dataclasses.dataclass(frozen=True)
class PowerTransform:
    """
    A Box-Cox transform fitted to one conditioning value of a training set, such as its peak fluxes or LAS, that
    standardises it to roughly N(0, 1).

    Conditioning values are physical measurements, so only positive values are taken. Box-Cox is unchanged by a change
    of units up to the standardisation, so the transform is the same whether fluxes are given in Jy or mJy.

    A model is trained on the standardised values, so a physical prompt must go through the same fitted transform at
    sampling time, and a standardised value back through its inverse to be read in physical units.

    Attributes
    ----------
    lmbda : float
        The fitted Box-Cox power: the maximum-likelihood value for the training values.
    mean : float
        The mean of the Box-Cox-transformed training values.
    scale : float
        The standard deviation of the Box-Cox-transformed training values.
    """
    lmbda: float
    mean: floatfrom_dict
    scale: float

    @classmethod
    def fit(cls, values) -> PowerTransform:
        """
        Fit the transform to a training set's values.

        Parameters
        ----------
        values : array-like
            The values, in physical units, of any shape. Fitted in float64.

        Returns
        -------
        PowerTransform
            The fitted transform.

        Raises
        ------
        ValueError
            If any value is not finite, or is zero or negative.
        """
        powered, lmbda = scipy.stats.boxcox(_positive(values).ravel())
        return cls(float(lmbda), float(powered.mean()), float(powered.std()))

    def transform(self, values) -> np.ndarray:
        """
        Map values in physical units into the standardised space.

        Parameters
        ----------
        values : array-like
            The values, of any shape.

        Returns
        -------
        np.ndarray
            The standardised values, in float64, with the shape of the input.

        Raises
        ------
        ValueError
            If any value is not finite, or is zero or negative.
        """
        return (scipy.special.boxcox(_positive(values), self.lmbda) - self.mean) / self.scale

    def inverse_transform(self, values) -> np.ndarray:
        """
        Map standardised values back into physical units.

        Parameters
        ----------
        values : array-like
            The standardised values, of any shape.

        Returns
        -------
        np.ndarray
            The values in physical units, in float64, with the shape of the input.
        """
        powered = np.asarray(values, dtype=np.float64) * self.scale + self.mean
        return scipy.special.inv_boxcox(powered, self.lmbda)

    def to_dict(self) -> dict:
        """The transform's parameters, as a model's training record keeps them."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, params: dict) -> PowerTransform:
        """
        Rebuild a transform from its parameters, as ``to_dict`` gives them.

        Parameters
        ----------
        params : dict
            The parameters: lmbda, mean and scale.

        Returns
        -------
        PowerTransform
            The transform.
        """
        return cls(**params)
