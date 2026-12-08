import argparse
import logging
from dataclasses import dataclass, field
from functools import reduce
from pathlib import Path
from typing import Any, Literal, NamedTuple

import h5py
import numpy as np

from ..analysis.log_analyzer import (
    get_model_flux,
    get_rms,
    get_sigma_clipped_mean,
    get_sigma_clipped_rms,
)
from ..las.angular_size_estimator import AngularSizeEstimator
from ..utils import paths
from .distributed import DistributedUtils
from .logger import get_logger
from .power_transform import PeakFluxPowerTransformer
from .recursive_file_analyzer import (
    RecursiveFileAnalyzer,
    get_fits_primaryhdu_data,
    get_fits_primaryhdu_header,
)


def _empty_array() -> np.ndarray:
    return np.array([])


@dataclass
class SubdirData:
    """
    A class to hold the numpy arrays for a specific subdirectory. Each attribute corresponds to a specific array name
    extracted from the subdirectory.
    """
    images: np.ndarray = field(default_factory=_empty_array)
    residual_images: np.ndarray = field(default_factory=_empty_array)
    model_images: np.ndarray = field(default_factory=_empty_array)
    model_fluxes: np.ndarray = field(default_factory=_empty_array)
    peak_fluxes: np.ndarray = field(default_factory=_empty_array)
    sigma_clipped_means: np.ndarray = field(default_factory=_empty_array)
    sigma_clipped_rmsds: np.ndarray = field(default_factory=_empty_array)
    image_scale_factors: np.ndarray = field(default_factory=_empty_array)
    las_values: np.ndarray = field(default_factory=_empty_array)


    def get_array_names(self) -> list[str]:
        """
        Get the names of the numpy arrays in the SubdirData class.

        Returns
        -------
        list[str]
            A list of the names of the numpy arrays in the SubdirData class.
        """
        array_names = []
        for attr_name in self.__dict__:
            if isinstance(getattr(self, attr_name), np.ndarray):
                array_names.append(attr_name)
        return array_names


class NamedArrays(NamedTuple):
    """
    The not-yet-aligned output of a single data source (log analyzer, residual/model images, dataset, or catalog):
    its arrays keyed by name, and the per-array index each entry corresponds to. `_align_arrays` uses the indices to
    restrict every source to a common set of entries and merges the named arrays into one dict, so callers never have
    to track which position in a list belongs to which source. `name` labels the source in the dropped-image log.
    """
    arrays: dict[str, Any]
    indices: np.ndarray
    name: str = 'unnamed'


class ImageDataArrays:
    """
    A class to collect unscaled (physical units) image data arrays for images in subdirs from the original files and
    from the PyBDSF analysis, which is used for calculating the completeness correction.
    """

    def __init__(self,
                 config_name: str,
                 load_from_files: bool = True,
                 mmap_mode: Literal['r+', 'r', 'w+', 'c'] | None = None,
                 only: Literal['generated', 'dataset'] | None = None):
        """
        Initializes the ImageDataArrays class by loading or generating the necessary numpy arrays for the specified
        subdirectories based on the provided configuration. If load_from_files is True, it attempts to load the arrays
        from existing numpy files; otherwise, it generates the arrays from the original files and saves them to disk.

        Parameters
        ----------
        config_name : str
            The name of the configuration to use from the config.ini file, which will determine which subdir to use and
            where to save the numpy arrays. The config file is expected to be in the same directory as the program and
            named config.ini, and the subdir should be specified in the config file under the key 'generated_subdir' or
            'dataset_subdir' depending on which subdir is being used.
        load_from_files : bool, optional
            Whether to attempt loading from existing numpy files, by default True
        mmap_mode : Literal['r+', 'r', 'w+', 'c'] | None, optional
            The memory mapping mode for loading numpy arrays, by default None
        only : Literal['generated', 'dataset'] | None, optional
            Build or load only one side of the config, leaving the other side's attribute as None, by default None
            (both). Use it when a consumer needs one side only (e.g. completeness on the generated images), so the
            other side's PyBDSF outputs and dataset neither need to exist nor get loaded.
        """
        self.logger = get_logger(__name__, logging.DEBUG)
        self.du = DistributedUtils()
        self.config = paths.config[config_name]

        if only not in (None, 'generated', 'dataset'):
            raise ValueError(f"only must be None, 'generated' or 'dataset', got {only!r}")

        self.generated_data: SubdirData | None = None
        self.dataset_data: SubdirData | None = None

        sides = {'generated': self.config['generated_subdir'], 'dataset': self.config['dataset_subdir']}
        if only is not None:
            sides = {only: sides[only]}

        any_dirty = False

        for side, subdir in sides.items():
            self.logger.debug(f'Entering image data arrays for {side} subdir {subdir}')

            subdir_data = None
            if load_from_files:
                try:
                    subdir_data = self.load_from_cache(subdir, mmap_mode=mmap_mode)
                    self.logger.debug(f'Loaded from files for subdir {subdir}')
                except Exception:
                    self.logger.debug(f'Failed to load cache for {subdir}, regenerating from source files')

            if subdir_data is None:
                any_dirty = True
                use_dataset_h5 = self._uses_dataset_h5(subdir)

                # Gather the source arrays from the various data sources (log analyzer, residual/model images,
                # dataset, and catalog if not using HDF5), align them to a common set of indices, and build the
                # SubdirData object
                sources = self._gather_source_arrays(subdir, use_dataset_h5)
                aligned = self._align_arrays(sources, subdir=subdir)
                subdir_data = self._build_subdir_data(subdir, aligned, use_dataset_h5)
                self.save_arrays(subdir, **vars(subdir_data))

            setattr(self, f'{side}_data', subdir_data)

        if any_dirty:
            self.logger.debug('Done! Regenerated and saved image data arrays for subdirs missing a cache.')
        else:
            self.logger.debug('Done! All image data arrays loaded from cache; not re-saving.')


    # ---------- CACHE LOCATION ----------
    def _uses_dataset_h5(self, subdir: str) -> bool:
        """
        Whether a subdir's arrays come from the configured HDF5 dataset: true for the dataset subdir unless
        train_data_path is 'None' (the dr2 cutouts, which have no dataset h5 file).

        Parameters
        ----------
        subdir : str
            The subdirectory name.

        Returns
        -------
        bool
            Whether the subdir's dataset arrays are read from the configured HDF5 file.
        """
        return subdir == self.config['dataset_subdir'] and self.config['train_data_path'] != 'None'


    def _cache_dir(self, subdir: str) -> Path:
        """
        The directory a subdir's cached arrays are saved to and loaded from.

        Arrays read from an HDF5 dataset are cached per HDF5 file, in a folder named after the file's stem inside the
        dataset subdir's cache folder (`paths.cache_dir`). Configs share a dataset subdir but not a training set, so
        caching on the subdir alone handed every config the arrays of whichever h5 file happened to be cached first.
        Everything else is cached in the subdir's cache folder. This keys on the file name only: two different files
        saved under the same name still share a cache.

        Parameters
        ----------
        subdir : str
            The subdirectory name.

        Returns
        -------
        Path
            The cache directory for the subdir.
        """
        cache_dir = paths.cache_dir(subdir)
        if self._uses_dataset_h5(subdir):
            cache_dir = cache_dir / Path(self.config['train_data_path']).stem
        return cache_dir


    # ---------- DATA EXTRACTION ----------
    def load_from_cache(self,
                        subdir: str,
                        mmap_mode: Literal['r+', 'r', 'w+', 'c'] | None = None) -> SubdirData:
        """
        Load the numpy arrays from files for a specific subdirectory.

        Parameters
        ----------
        subdir : str
            The subdirectory name where the arrays will be loaded from.
        mmap_mode : Literal['r+', 'r', 'w+', 'c'] | None, optional
            The memory mapping mode for loading numpy arrays, by default None

        Returns
        -------
        SubdirData
            An instance of SubdirData containing the loaded numpy arrays.
        """
        cache_dir = self._cache_dir(subdir)
        self.logger.debug(f'Attempting to load from files in {cache_dir}')
        subdir_data = SubdirData()
        for array_name in subdir_data.get_array_names():
            try:
                array = np.load(
                    cache_dir / (array_name + '.npy'),
                    mmap_mode=mmap_mode,
                    allow_pickle=False,
                )
                setattr(subdir_data, array_name, array)
            except OSError as exc:
                self.logger.debug(f'{subdir}/{array_name} does not exist')
                raise FileNotFoundError(f"Array {array_name} not found in {subdir}.") from exc
        return subdir_data


    def _gather_source_arrays(self, subdir: str, use_dataset_h5: bool) -> list[NamedArrays]:
        """
        Fetch the raw arrays from every data source for a subdirectory (PyBDSF logs, residual/model FITS images, the
        training dataset, and, unless using the HDF5 dataset, the PyBDSF catalogs), fixing up any inhomogeneous
        PyBDSF images along the way. The returned sources are not yet aligned to a common set of indices.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory to gather arrays for.
        use_dataset_h5 : bool
            Whether to read dataset arrays from the configured HDF5 file rather than individual FITS files (and,
            correspondingly, skip the PyBDSF-catalog source, since it is only needed to estimate LAS for the
            non-HDF5 case).

        Returns
        -------
        list[NamedArrays]
            One NamedArrays per data source.
        """
        la_arrays = self._get_log_analyzer_arrays(subdir)
        self.logger.debug(f'Log analyzer length: {len(la_arrays.indices)}')

        resid_arrays = self.get_residual_arrays(subdir)
        self.logger.debug(f'Gaussian residual files length: {len(resid_arrays.indices)}')

        model_img_arrays = self.get_model_arrays(subdir)
        self.logger.debug(f'Gaussian model files length: {len(model_img_arrays.indices)}')

        # Note the difference in data source due to the fact that estimated angular sizes for non-DR2 cutouts requires
        # PyBDSF catalogs, which are not available for every image and so require a different set of indices
        if use_dataset_h5:
            dataset_arrays = self.get_dataset_arrays_from_h5()
        else:
            dataset_arrays = self.get_dataset_arrays_from_files(subdir)
        self.logger.debug(f'Data files length: {len(dataset_arrays.indices)}')

        sources = [la_arrays, dataset_arrays, resid_arrays, model_img_arrays]
        if not use_dataset_h5:
            catalog = self.get_catalog_arrays(subdir)
            self.logger.debug(f'Catalog files length: {len(catalog.indices)}')
            sources.append(catalog)

        return sources


    def _align_arrays(self, sources: list[NamedArrays], subdir: str | None = None) -> dict[str, np.ndarray]:
        """
        Restrict every source to the intersection of indices present in all sources, and merge their named arrays
        into a single dict keyed by array name, ordered consistently with that shared set of indices. Any image
        missing from at least one source (e.g. one PyBDSF failed on) is dropped, and the drop is logged per source.

        Parameters
        ----------
        sources : list[NamedArrays]
            The not-yet-aligned arrays from each data source, as returned by `_gather_source_arrays`.
        subdir : str | None, optional
            The subdirectory being aligned, used only to label the log message, by default None

        Returns
        -------
        dict[str, np.ndarray]
            Every named array from every source, restricted and reordered to the shared indices.
        """
        intersect = reduce(lambda x, y: np.intersect1d(x, y, assume_unique=True),
                           (source.indices for source in sources))
        self._log_dropped(sources, intersect, subdir)

        aligned: dict[str, np.ndarray] = {}
        for source in sources:
            indices = np.asarray(source.indices)
            sorter = np.argsort(indices)
            order = sorter[np.searchsorted(indices, intersect, sorter=sorter)]
            for name, values in source.arrays.items():
                aligned[name] = np.asarray(values)[order]
        return aligned


    def _log_dropped(self, sources: list[NamedArrays], kept: np.ndarray, subdir: str | None = None) -> None:
        """
        Log how many images alignment kept, and, when any were dropped, how many each source was missing. Dropped
        images never reach a downstream consumer (e.g. completeness), so this is the only record that they existed.

        Parameters
        ----------
        sources : list[NamedArrays]
            The not-yet-aligned arrays from each data source.
        kept : np.ndarray
            The indices present in every source.
        subdir : str | None, optional
            The subdirectory being aligned, used only to label the message, by default None
        """
        label = f' for {subdir}' if subdir else ''
        union = reduce(np.union1d, (np.asarray(source.indices) for source in sources))
        n_dropped = len(union) - len(kept)
        if n_dropped == 0:
            self.logger.info(f'Aligned all {len(kept)} images{label}; none dropped')
            return

        missing = ', '.join(f'{source.name} {len(np.setdiff1d(union, source.indices))}' for source in sources)
        self.logger.warning(f'Aligned {len(kept)} of {len(union)} images{label}; dropped {n_dropped} missing from at '
                            f'least one source (missing per source: {missing})')


    def _compute_peak_fluxes(self,
                             aligned: dict[str, np.ndarray],
                             use_dataset_h5: bool,
                             subdir: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the peak flux (mJy) for the aligned images, together with each image's raw maximum pixel value. The
        two data sources encode peak flux differently: HDF5 dataset images are already in physical units, so the
        peak flux is just the image max; images from individual FITS files store peak flux as a power-transformed,
        normalised value that must be inverted via PeakFluxPowerTransformer. That inversion needs the training set's
        maxvals file in the subdir's cache folder (see `diffracc.dataset_prep.save_dataset_maxvals`); without it this
        raises rather than fitting the transform to these images' own maxima, which would silently mis-scale every peak
        flux.

        Parameters
        ----------
        aligned : dict[str, np.ndarray]
            The aligned arrays from all sources, keyed by array name.
        use_dataset_h5 : bool
            Whether the dataset arrays were read from the configured HDF5 file rather than individual FITS files (and,
            correspondingly, whether the LAS values were read from the HDF5 file rather than estimated from the PyBDSF
            catalogs).
        subdir : str
            The name of the subdirectory being processed, for logging purposes.
            
        Returns
        -------
        peak_fluxes_mjy : np.ndarray
            The peak fluxes in mJy for each image.
        image_max : np.ndarray
            The raw maximum pixel value for each image.
        """
        images = aligned['images']
        image_max = np.max(images, axis=(1, 2))

        if use_dataset_h5:
            peak_fluxes_mjy = image_max * 1000
        else:
            pt = PeakFluxPowerTransformer(subdir)
            peak_fluxes_mjy = pt.inverse_transform(aligned['peak_fluxes_transformed']) * 1000

        return peak_fluxes_mjy, image_max


    def _build_subdir_data(self,
                           subdir: str,
                           aligned: dict[str, np.ndarray],
                           use_dataset_h5: bool) -> SubdirData:
        """
        Turn the aligned, still-normalised arrays into a SubdirData of physical units (mJy), applying the per-image
        scale factor recovered from the peak flux if do_unscaling is enabled for this config (e.g. for normalised
        Martinez data).
        
        Parameters
        ----------
        subdir : str
            The name of the subdirectory being processed, for logging purposes.
        aligned : dict[str, np.ndarray]
            The aligned arrays from all sources, keyed by array name.
        use_dataset_h5 : bool
            Whether the dataset arrays were read from the configured HDF5 file rather than individual FITS files (and,
            correspondingly, whether the LAS values were read from the HDF5 file rather than estimated from the PyBDSF
            catalogs).
        
        Returns
        -------
        SubdirData
            An instance of SubdirData containing the physical-unit numpy arrays for the subdirectory.
        """
        peak_fluxes_mjy, image_max = self._compute_peak_fluxes(aligned, use_dataset_h5, subdir)

        if self.config['do_unscaling'] == 'True':
            # Scale from current image maxes (~1) to what the values should be as per peak fluxes
            image_scale_factors = peak_fluxes_mjy / image_max
        else:
            image_scale_factors = np.ones(aligned['images'].shape[0])

        data = SubdirData()
        data.images = aligned['images'] * image_scale_factors[:, np.newaxis, np.newaxis]
        data.residual_images = aligned['residual_images'] * image_scale_factors[:, np.newaxis, np.newaxis]
        data.model_images = aligned['model_images'] * image_scale_factors[:, np.newaxis, np.newaxis]
        data.model_fluxes = aligned['normalized_model_fluxes'] * image_scale_factors
        data.peak_fluxes = peak_fluxes_mjy
        data.las_values = aligned['las_values']
        data.sigma_clipped_means = aligned['sigma_clipped_means'] * image_scale_factors
        data.sigma_clipped_rmsds = aligned['sigma_clipped_rmsds'] * image_scale_factors
        data.image_scale_factors = image_scale_factors
        return data


    def _get_log_analyzer_arrays(self, subdir: str) -> NamedArrays:
        """
        Get the log analyzer arrays for a specific subdirectory, notably:

        - normalized_model_fluxes: The normalized model fluxes obtained from the PyBDSF log file.
        - sigma_clipped_means: The sigma clipped means obtained from the PyBDSF log file.
        - sigma_clipped_rmsds: The sigma clipped RMSDs obtained from the PyBDSF log file.
        - unclipped_rmsds: The unclipped RMSs obtained from the PyBDSF log file.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory where the log analyzer arrays will be retrieved from.

        Returns
        -------
        NamedArrays
            The named log analyzer arrays and the indexes they correspond to.
        """
        la_pattern = r'.*?\D*(\d+)\.fits\.pybdsf\.log$'
        rfa = RecursiveFileAnalyzer(paths.pybdsf_dir(subdir, 'logs'))
        norm_model_fluxes, log_ana_inds = rfa.run_pipeline(function=get_model_flux,
                                                           pattern=la_pattern,
                                                           return_nums=True)

        sigma_clipped_means = rfa.run_pipeline(function=get_sigma_clipped_mean,
                                               pattern=la_pattern).results / 1000 #normalized Jy units
        sigma_clipped_rmsds = rfa.run_pipeline(function=get_sigma_clipped_rms,
                                               pattern=la_pattern).results / 1000 #normalized Jy units
        unclipped_rmsds = rfa.run_pipeline(function=get_rms, pattern=la_pattern).results

        arrays = {
            'normalized_model_fluxes': norm_model_fluxes,
            'sigma_clipped_means': sigma_clipped_means,
            'sigma_clipped_rmsds': sigma_clipped_rmsds,
            'unclipped_rmsds': unclipped_rmsds,
        }
        return NamedArrays(arrays, log_ana_inds, 'pybdsf_logs')


    def get_residual_arrays(self, subdir: str) -> NamedArrays:
        """
        Get the residual arrays for a specific subdirectory, notably:

        - residual_images: The residual images obtained from the Gaussian residual files.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory where the residual arrays will be retrieved from.

        Returns
        -------
        NamedArrays
            The named residual arrays and the indexes they correspond to.
        """
        rfa = RecursiveFileAnalyzer(paths.pybdsf_dir(subdir, 'gaus_resid'))
        residual_images, residual_indexes = rfa.run_pipeline(function=get_fits_primaryhdu_data,
                                                             pattern=r'.*?\D+(\d+)\.fits$',
                                                             return_nums=True,
                                                             expected_shape=(80, 80))
        return NamedArrays({'residual_images': residual_images}, residual_indexes, 'pybdsf_residual_images')  # type: ignore


    def get_model_arrays(self, subdir: str) -> NamedArrays:
        """
        Get the model arrays for a specific subdirectory, notably:

        - model_images: The model images obtained from the Gaussian model files.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory where the model arrays will be retrieved from.

        Returns
        -------
        NamedArrays
            The named model arrays and the indexes they correspond to.
        """
        rfa = RecursiveFileAnalyzer(paths.pybdsf_dir(subdir, 'gaus_model'))
        model_images, model_indexes = rfa.run_pipeline(function=get_fits_primaryhdu_data,
                                                       pattern=r'.*?\D+(\d+)\.fits$',
                                                       return_nums=True,
                                                       expected_shape=(80, 80))
        return NamedArrays({'model_images': model_images}, model_indexes, 'pybdsf_model_images')  # type: ignore


    def get_dataset_arrays_from_h5(self) -> NamedArrays:
        """
        Get the dataset arrays for a specific subdirectory, notably:

        - images: The images obtained from the HDF5 dataset.
        - las_values: The LAS values obtained from the HDF5 dataset.

        Returns
        -------
        NamedArrays
            The named dataset arrays and the indexes they correspond to.
        """
        self.logger.debug(f'Using h5 dataset {self.config["train_data_path"]}')
        with h5py.File(self.config['train_data_path'], 'r') as train_data:
            images = train_data['images'][:]
            data_inds = train_data['indices'][:]
            las_values = train_data['cat_info']['LAS'][:]
        return NamedArrays({'images': images, 'las_values': las_values}, data_inds, 'dataset_h5')  # type: ignore


    def get_dataset_arrays_from_files(self, subdir: str) -> NamedArrays:
        """
        Get the dataset arrays for a specific subdirectory from individual files, notably:

        - images: The images obtained from the individual files.
        - peak_fluxes_transformed: The transformed peak flux values obtained from the individual files.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory where the dataset arrays will be retrieved from.

        Returns
        -------
        NamedArrays
            The named dataset arrays and the indexes they correspond to.
        """
        self.logger.debug(f'Not using dataset h5 for {subdir}')
        rfa = RecursiveFileAnalyzer(paths.images_dir(subdir))
        images, data_inds = rfa.run_pipeline(function=get_fits_primaryhdu_data,
                                             pattern=r'.*?\D+(\d+)\.fits$',
                                             return_nums=True)

        peak_fluxes_tr = rfa.run_pipeline(function=get_fits_primaryhdu_header,
                                          pattern=r'.*?\D+(\d+)\.fits$',
                                          key='FXSCLD').results

        arrays = {'images': images, 'peak_fluxes_transformed': peak_fluxes_tr}
        return NamedArrays(arrays, data_inds, 'fits_files')


    def get_catalog_arrays(self, subdir: str) -> NamedArrays:
        """
        Get the catalog arrays for a specific subdirectory, notably:

        - las_values: The LAS values obtained from the PyBDSF catalogs.

        Parameters
        ----------
        subdir : str
            The name of the subdirectory where the catalog arrays will be retrieved from.

        Returns
        -------
        NamedArrays
            The named catalog arrays and the indexes they correspond to.
        """
        asf = AngularSizeEstimator()
        output_file = paths.cache_dir(subdir, create=True) / 'las_values.csv'
        # estimate_angular_sizes returns (indices, sizes), in that order
        catalog_indexes, las_values = asf.estimate_angular_sizes(output_file=output_file,
                                                                 fits_dir=paths.pybdsf_dir(subdir, 'catalogs'),
                                                                 pattern=r'.*?\D+(\d+)\.fits$')
        return NamedArrays({'las_values': las_values}, catalog_indexes, 'pybdsf_catalogs')


    # ---------- SAVING ----------
    def save_all_arrays(self, only_subdirs: set[str] | None = None):
        """
        Save all numpy arrays to files for ease of loading.

        Parameters
        ----------
        only_subdirs : set[str] | None, optional
            Which specific subdirectories to save arrays for, by default None
        """
        for subdir_data, subdir in zip([self.dataset_data, self.generated_data],
                                       [self.config['dataset_subdir'], self.config['generated_subdir']]):
            # A side that was not built (see `only` in __init__) has nothing to save
            if subdir_data is None:
                continue
            if only_subdirs is not None and subdir not in only_subdirs:
                continue
            self.save_arrays(subdir, **vars(subdir_data))


    def save_arrays(self, subdir: str, **arrays: np.ndarray):
        """
        Save specific arrays to a file for ease of loading

        Parameters
        ----------
        subdir : str
            The subdirectory name where the arrays will be saved.
        arrays : np.ndarray
            The numpy arrays to be saved, passed as keyword arguments where the key is the array name and the value is
            the numpy array itself.
        """
        cache_dir = self._cache_dir(subdir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for key, val in arrays.items():
            if isinstance(val, np.ndarray):
                np.save(cache_dir / ( key + '.npy' ), val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",
                        help=f"Which config to use for image data arrays, as defined in {paths.PROGRAM_CONFIG.name}",
                        type=str)
    parser.add_argument("--only",
                        help="Build only one side of the config, 'generated' or 'dataset' (default: both)",
                        choices=['generated', 'dataset'],
                        default=None)
    args = parser.parse_args()

    # constructing the object saves the numpy arrays if they don't exist
    ImageDataArrays(args.config, only=args.only)
    print("done")
