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
    A class to collect unscaled (physical units) image data arrays from the original files and from the PyBDSF
    analysis, which is used for calculating the completeness correction. There are two sides: a run's generated images
    (the 'generated' side), and the DR2 cutouts of a training dataset (the 'dataset' side), whose images and LAS come
    from the dataset's HDF5 file and whose PyBDSF outputs are DR2's.
    """

    def __init__(self,
                 run: str | None = None,
                 dataset: str | None = None,
                 load_from_files: bool = True,
                 mmap_mode: Literal['r+', 'r', 'w+', 'c'] | None = None):
        """
        Initializes the ImageDataArrays class by loading or generating the necessary numpy arrays for each side named.
        If load_from_files is True, it attempts to load the arrays from existing numpy files; otherwise, it generates
        the arrays from the original files and saves them to disk.

        Parameters
        ----------
        run : str | None, optional
            The run whose generated images make the 'generated' side, by default None (no generated side). Its arrays
            are cached in the run's cache folder (`paths.cache_dir`).
        dataset : str | None, optional
            The training dataset whose DR2 cutouts make the 'dataset' side, by default None (no dataset side). Its
            arrays are cached in the dataset's cache folder (`paths.dataset_cache_dir`).
        load_from_files : bool, optional
            Whether to attempt loading from existing numpy files, by default True
        mmap_mode : Literal['r+', 'r', 'w+', 'c'] | None, optional
            The memory mapping mode for loading numpy arrays, by default None

        Raises
        ------
        ValueError
            If neither a run nor a dataset is given.
        """
        self.logger = get_logger(__name__, logging.DEBUG)
        self.du = DistributedUtils()

        if run is None and dataset is None:
            raise ValueError("ImageDataArrays needs a run, a dataset, or both")
        self.run = run
        self.dataset = dataset

        self.generated_data: SubdirData | None = None
        self.dataset_data: SubdirData | None = None

        # Each side named, by the subdir its PyBDSF outputs are in. A side not named is neither built nor loaded, so its
        # PyBDSF outputs and files need not exist.
        sides = {}
        if run is not None:
            sides['generated'] = run
        if dataset is not None:
            sides['dataset'] = paths.DR2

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
        Whether a subdir's arrays come from the training dataset's HDF5 file: true for DR2, the dataset side, whose
        images and LAS are the dataset's, and false for a run.

        Parameters
        ----------
        subdir : str
            The subdirectory name: a run, or DR2.

        Returns
        -------
        bool
            Whether the subdir's dataset arrays are read from the dataset's HDF5 file.
        """
        return subdir == paths.DR2


    def _cache_dir(self, subdir: str) -> Path:
        """
        The directory a subdir's cached arrays are saved to and loaded from.

        Arrays read from an HDF5 dataset are cached per dataset, in the dataset's cache folder
        (`paths.dataset_cache_dir`). Datasets share DR2's PyBDSF outputs but not their images, so caching on DR2 alone
        would hand every dataset the arrays of whichever dataset happened to be cached first. A run's arrays are cached
        in the run's cache folder (`paths.cache_dir`).

        Parameters
        ----------
        subdir : str
            The subdirectory name: a run, or DR2.

        Returns
        -------
        Path
            The cache directory for the subdir.
        """
        if self._uses_dataset_h5(subdir):
            return paths.dataset_cache_dir(self.dataset)
        return paths.cache_dir(subdir)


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
            Whether to read dataset arrays from the dataset's HDF5 file rather than a run's FITS files (and,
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
        two data sources give peak flux differently: for HDF5 dataset images it is the image max, and a run's images
        each record the peak-flux prompt they were sampled with, in Jy/beam (their PEAKJY header).

        Parameters
        ----------
        aligned : dict[str, np.ndarray]
            The aligned arrays from all sources, keyed by array name.
        use_dataset_h5 : bool
            Whether the dataset arrays were read from the dataset's HDF5 file rather than a run's FITS files (and,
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
            peak_fluxes_mjy = aligned['peak_fluxes_jy'] * 1000

        return peak_fluxes_mjy, image_max


    def _build_subdir_data(self,
                           subdir: str,
                           aligned: dict[str, np.ndarray],
                           use_dataset_h5: bool) -> SubdirData:
        """
        Turn the aligned arrays into a SubdirData in mJy, scaling each image, and its PyBDSF arrays, by the factor that
        takes its brightest pixel to its peak flux. For a run's images the peak flux is the prompt each was sampled
        with, so each is scaled to match its prompt.
        
        Parameters
        ----------
        subdir : str
            The name of the subdirectory being processed, for logging purposes.
        aligned : dict[str, np.ndarray]
            The aligned arrays from all sources, keyed by array name.
        use_dataset_h5 : bool
            Whether the dataset arrays were read from the dataset's HDF5 file rather than a run's FITS files (and,
            correspondingly, whether the LAS values were read from the HDF5 file rather than estimated from the PyBDSF
            catalogs).
        
        Returns
        -------
        SubdirData
            An instance of SubdirData containing the physical-unit numpy arrays for the subdirectory.
        """
        peak_fluxes_mjy, image_max = self._compute_peak_fluxes(aligned, use_dataset_h5, subdir)

        # Scale from current image maxes to what the values should be as per peak fluxes
        image_scale_factors = peak_fluxes_mjy / image_max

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
        h5 = paths.dataset_h5(self.dataset)
        self.logger.debug(f'Using h5 dataset {h5}')
        with h5py.File(h5, 'r') as train_data:
            images = train_data['images'][:]
            data_inds = train_data['indices'][:]
            las_values = train_data['cat_info']['LAS'][:]
        return NamedArrays({'images': images, 'las_values': las_values}, data_inds, 'dataset_h5')  # type: ignore


    def get_dataset_arrays_from_files(self, subdir: str) -> NamedArrays:
        """
        Get the dataset arrays for a run from its generated FITS files, notably:

        - images: The images obtained from the individual files.
        - peak_fluxes_jy: The peak-flux prompt each image was sampled with, in Jy/beam (its PEAKJY header).

        Parameters
        ----------
        subdir : str
            The run whose generated images the dataset arrays will be retrieved from.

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

        peak_fluxes_jy = rfa.run_pipeline(function=get_fits_primaryhdu_header,
                                          pattern=r'.*?\D+(\d+)\.fits$',
                                          key='PEAKJY').results

        arrays = {'images': images, 'peak_fluxes_jy': peak_fluxes_jy}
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
        for subdir_data, subdir in zip([self.dataset_data, self.generated_data], [paths.DR2, self.run]):
            # A side that was not named (see __init__) has nothing to save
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
    parser = argparse.ArgumentParser(description="Build and cache the image data arrays of a run, a dataset, or both")
    parser.add_argument("--run", help="The run whose generated images make the 'generated' side")
    parser.add_argument("--dataset", help="The training dataset whose DR2 cutouts make the 'dataset' side")
    args = parser.parse_args()
    if args.run is None and args.dataset is None:
        parser.error("give --run, --dataset, or both")

    # constructing the object saves the numpy arrays if they don't exist
    ImageDataArrays(run=args.run, dataset=args.dataset)
    print("done")
