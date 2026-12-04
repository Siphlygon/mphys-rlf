import numpy as np
from sklearn.preprocessing import PowerTransformer

from . import paths
from .distributed import DistributedUtils
from .logger import get_logger

# DEPENDENCIES
# make_folders_and_copy_config
# download_dataset
# maxvals


class PeakFluxPowerTransformer:
    """
    A utility class to easily power transform peak flux values based on the max values in the dataset, without having to
    constantly validate files exist
    """
    def __init__(self, subdir: str, maxvals: np.ndarray | None = None):
        """
        Initialises the PeakFluxPowerTransformer by loading the maxvals from a numpy file, fitting a PowerTransformer to
        them, and providing methods to transform and inverse transform peak flux values.

        Parameters
        ----------
        subdir : str
            The subdirectory to use for the maxvals file
        maxvals : np.ndarray | None, optional
            The maxvals to fit to if the file is not found, by default None. These are used in memory only and are
            never written to the maxvals file: that file must describe the training set, and caching whatever a caller
            happened to pass would make every later transform for this subdir silently fit the wrong distribution.

        Raises
        ------
        FileNotFoundError
            If the maxvals file is not found and no maxvals are provided
        """
        # Get a distribution of scaled max fluxes from the lofar data
        self.logger = get_logger(__name__)
        self.logger.info('Init PeakFluxPowerTransformer for subdir ' + subdir)
        self.du = DistributedUtils()

        self.subdir = subdir
        self.maxvals_path = paths.NP_ARRAY_PARENT / subdir / paths.MAXVALS

        if self.maxvals_path.exists():
            values = np.load(self.maxvals_path)
        elif maxvals is not None:
            self.logger.warning(f'Maxvals not found at {self.maxvals_path}; fitting to the maxvals argument in memory '
                                '(not saved)')
            values = np.asarray(maxvals)
        else:
            raise FileNotFoundError(
                f'Could not find {self.maxvals_path}. It must hold the peak fluxes of the training set the model was '
                'trained on; write it with `python -m diffracc.dataset_prep.save_dataset_maxvals --config <section>`.')

        # Method selection must mirror ImagePathDataset._power_transform exactly, or the standardised context space
        # here differs from the one the model was trained on and every peak-flux prompt is silently miscalibrated.
        # Box-Cox requires strictly-positive input, so both sides fall back to Yeo-Johnson when any value is <= 0.
        values = values.reshape(-1, 1)
        method = "yeo-johnson" if bool((values <= 0).any()) else "box-cox"
        self.pt = PowerTransformer(method=method)
        self.pt.fit(values)
        self.logger.info(f'PeakFluxPowerTransformer for subdir {subdir} fit successfully (method={method})')


    def transform(self, array: np.ndarray) -> np.ndarray:
        """
        Transforms the given array of peak flux values using the fitted PowerTransformer.

        Parameters
        ----------
        array : np.ndarray
            The array of peak flux values to transform

        Returns
        -------
        np.ndarray
            The transformed array of peak flux values
        """
        return self.pt.transform(array.reshape(-1, 1))[:, 0]


    def inverse_transform(self, array: np.ndarray) -> np.ndarray:
        """
        Inverse transforms the given array of transformed peak flux values back to the original scale using the fitted
        PowerTransformer.

        Parameters
        ----------
        array : np.ndarray
            The array of transformed peak flux values to inverse transform

        Returns
        -------
        np.ndarray
            The inverse transformed array of peak flux values
        """
        return self.pt.inverse_transform(array.reshape(-1, 1))[:, 0]
