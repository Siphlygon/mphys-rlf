"""
The per-image arrays, in physical units, of a run's generated images and of a training dataset's DR2 cutouts, gathered
from the images and their PyBDSF outputs and cached as one .npy file per array.

Arrays are fetched as they are used: each is loaded from its cache the first time it is used, and built first if it is
not cached. A build reads each data source it needs (e.g. the PyBDSF logs) once, for every array that source gives,
opening each file once, and caches those arrays before reading the next source, so at most one source's arrays are in
memory at a time. Every cached array is aligned to the cached image numbers (indices.npy), which a complete build writes
last: a cache without them is incomplete, and is rebuilt.
"""
import argparse
import logging
import os
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple

import h5py
import numpy as np

from ..analysis.log_analyzer import get_sigma_clipped_mean_and_rms
from ..las.angular_size_estimator import AngularSizeEstimator
from ..las.component_loading import ComponentLoader
from ..utils import paths
from .logger import get_logger
from .recursive_file_analyzer import (
    RecursiveFileAnalyzer,
    get_fits_primaryhdu_data,
    get_fits_primaryhdu_data_and_header,
)

# Every image is 80x80 pixels. The image stacks are cached as float32, the precision of the FITS images they come from,
# and every other array as float64.
_IMAGE_SHAPE = (80, 80)
_STACKS = ('images', 'residual_images', 'model_images')
# Images, and PyBDSF's fluxes, are read in Jy (Jy/beam) and cached in mJy (mJy/beam)
_MJY_PER_JY = 1000
# The image number in a file's name: FITS images and catalogs are named <name><number>.fits, and PyBDSF logs
# <name><number>.fits.pybdsf.log
_FITS_PATTERN = r'.*?\D+(\d+)\.fits$'
_LOG_PATTERN = r'.*?\D*(\d+)\.fits\.pybdsf\.log$'
# The cached image numbers every other cached array is aligned to
_INDICES = 'indices'


class ImageSetArrays:
    """
    The per-image arrays of one set of images, a run's generated images or a training dataset's DR2 cutouts, aligned to
    the same images in the same order. An array is either given, or fetched the first time it is used, so only the
    arrays a caller uses are ever read.
    """
    indices: np.ndarray  # Each image's number
    images: np.ndarray  # mJy/beam
    residual_images: np.ndarray  # PyBDSF's Gaussian residual images, mJy/beam
    model_images: np.ndarray  # PyBDSF's Gaussian model images, mJy/beam
    # The total flux, mJy: a run's images', the summed fluxes of every Gaussian in their PyBDSF catalogs, wavelet ones
    # included, which is how DR2's Total_flux is made; a dataset's cutouts', their Total_flux in the DR2 catalogue
    model_fluxes: np.ndarray
    model_peak_fluxes: np.ndarray  # The brightest pixel of PyBDSF's Gaussian model image, mJy/beam
    peak_pixels: np.ndarray  # The brightest pixel of the image, mJy/beam
    # The peak flux the image was prompted with, mJy/beam: a run's images' PEAKJY headers, and for a dataset's cutouts,
    # the values the model was trained on, their brightest pixels
    peak_flux_prompts: np.ndarray
    sigma_clipped_means: np.ndarray  # PyBDSF's sigma-clipped mean of the image, mJy/beam
    sigma_clipped_rmsds: np.ndarray  # PyBDSF's sigma-clipped rms of the image, mJy/beam: the noise it detects against
    # The LAS, arcsec: a run's estimated from its PyBDSF catalogs, a dataset's cutouts' from the DR2 catalogue
    las_values: np.ndarray
    # The LAS the image was prompted with, arcsec: a run's images' LASIZE headers (NaN for a model not prompted with
    # LAS), and for a dataset's cutouts, the values the model was trained on, their catalogue LAS
    las_prompts: np.ndarray
    # The arrays' names, as annotated above. Annotating an array does not set it, so it is still fetched when first used
    NAMES = tuple(__annotations__)

    def __init__(self, fetch: Callable[[str], np.ndarray] | None = None, **arrays: np.ndarray):
        """
        Parameters
        ----------
        fetch : Callable[[str], np.ndarray] | None, optional
            Returns an array by name, for each array not given, by default None (only the arrays given exist).
        **arrays : np.ndarray
            Arrays given by name.

        Raises
        ------
        TypeError
            If an array is given under a name not in NAMES.
        """
        unknown = sorted(set(arrays) - set(self.NAMES))
        if unknown:
            raise TypeError(f'Not image set arrays: {unknown}')
        self._fetch = fetch
        for name, array in arrays.items():
            setattr(self, name, array)

    def __getattr__(self, name: str) -> np.ndarray:
        # Python calls this only for an attribute not set yet: here, an array neither given nor fetched yet. Setting
        # the array fetched as an attribute means every later use finds it directly, without coming back here.
        # (self.__dict__ is read directly because self._fetch, if it were missing, would come back here forever.)
        fetch = self.__dict__.get('_fetch')
        if name not in ImageSetArrays.NAMES:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        if fetch is None:
            raise AttributeError(f"The array '{name}' was not given, and there is no cache to fetch it from")
        array = fetch(name)
        setattr(self, name, array)
        return array


class _DataSource(NamedTuple):
    """
    One data source of an image set's arrays, such as its PyBDSF logs, read in one pass for every array it gives.
    """
    label: str  # Names the data source in the log
    array_labels: tuple[str, ...]  # The arrays it gives
    # Reads its arrays for the images numbered (sorted), returning them by label, and which of those images it read: it
    # reads none of an image it has no file for, or cannot read
    read: Callable[[np.ndarray], tuple[dict[str, np.ndarray], np.ndarray]]


def _find(numbers: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Find wanted numbers among sorted numbers.

    Parameters
    ----------
    numbers : np.ndarray
        The numbers to search, sorted.
    wanted : np.ndarray
        The numbers to find.

    Returns
    -------
    rows : np.ndarray
        The positions in `wanted` of the numbers found.
    positions : np.ndarray
        The positions in `numbers` of the numbers found.
    """
    positions = np.searchsorted(numbers, wanted)
    found = positions < len(numbers)
    found[found] = numbers[positions[found]] == wanted[found]
    return np.flatnonzero(found), positions[found]


def _new_array(label: str, n_images: int) -> np.ndarray:
    """
    A new array to read into, NaN until read: an image stack in float32, otherwise one float64 per image.

    Parameters
    ----------
    label : str
        The array's label.
    n_images : int
        The number of images.

    Returns
    -------
    np.ndarray
        The array.
    """
    if label in _STACKS:
        return np.full((n_images, *_IMAGE_SHAPE), np.nan, dtype=np.float32)
    return np.full(n_images, np.nan)


def _extract_image_and_prompts(path: Path) -> tuple[np.ndarray, float, float, float]:
    """
    Extract a generated image, its brightest pixel, and the prompts it was sampled with (its PEAKJY and LASIZE
    headers), opening its FITS file once.

    Parameters
    ----------
    path : Path
        The generated image's FITS file.

    Returns
    -------
    tuple[np.ndarray, float, float, float]
        The image, its brightest pixel and its peak-flux prompt, in mJy/beam, and its LAS prompt, in arcsec (NaN if
        it was not prompted with LAS).
    """
    image, header = get_fits_primaryhdu_data_and_header(path, expected_shape=_IMAGE_SHAPE)
    image = image * _MJY_PER_JY
    return image, np.max(image), header['PEAKJY'] * _MJY_PER_JY, header.get('LASIZE', np.nan)


def _extract_catalog_flux_and_las(path: Path, estimator: AngularSizeEstimator) -> tuple[float, float]:
    """
    Extract the total flux of a PyBDSF catalog, the sum of its components' fluxes, and the LAS estimated from its
    components, opening its FITS file once.

    Parameters
    ----------
    path : Path
        The PyBDSF catalog's FITS file, a table of the Gaussian components fitted to the image.
    estimator : AngularSizeEstimator
        Estimates the LAS.

    Returns
    -------
    tuple[float, float]
        The total flux, in mJy, and the LAS, in arcsec.
    """
    components = ComponentLoader.read_components(path)
    return sum(component[0] for component in components) * _MJY_PER_JY, estimator.estimate_angular_size(components)


def _extract_log(path: Path) -> tuple[float, float]:
    """
    Extract a PyBDSF log's sigma-clipped mean and rms, reading it once.

    Parameters
    ----------
    path : Path
        The PyBDSF log.

    Returns
    -------
    tuple[float, float]
        The sigma-clipped mean and rms of the image, in mJy/beam.
    """
    return get_sigma_clipped_mean_and_rms(path)


def _extract_residual_image(path: Path) -> tuple[np.ndarray]:
    """
    Extract a PyBDSF Gaussian residual image.

    Parameters
    ----------
    path : Path
        The residual image's FITS file.

    Returns
    -------
    tuple[np.ndarray]
        The residual image, in mJy/beam.
    """
    return (get_fits_primaryhdu_data(path, expected_shape=_IMAGE_SHAPE) * _MJY_PER_JY,)


def _extract_model_image(path: Path) -> tuple[np.ndarray, float]:
    """
    Extract a PyBDSF Gaussian model image and its brightest pixel, opening its FITS file once.

    Parameters
    ----------
    path : Path
        The model image's FITS file.

    Returns
    -------
    tuple[np.ndarray, float]
        The model image, and its brightest pixel, in mJy/beam.
    """
    model_image = get_fits_primaryhdu_data(path, expected_shape=_IMAGE_SHAPE) * _MJY_PER_JY
    return model_image, np.max(model_image)


class ImageDataArrays:
    """
    The per-image arrays, in physical units, used for calculating the completeness correction, of a run's generated
    images (the 'generated' side) and of a training dataset's DR2 cutouts (the 'dataset' side, whose images, total
    fluxes and LAS come from the dataset's HDF5 file and whose PyBDSF outputs are DR2's). Each side's arrays are fetched
    from its cache as they are used, and any not cached are built from their data sources and cached first.
    """

    def __init__(self,
                 run: str | None = None,
                 dataset: str | None = None,
                 mmap_mode: Literal['r+', 'r', 'w+', 'c'] | None = None):
        """
        Initializes the ImageDataArrays class for each side named. No array is read until it is used.

        Parameters
        ----------
        run : str | None, optional
            The run whose generated images make the 'generated' side, by default None (no generated side). Its arrays
            are cached in the run's cache folder (`paths.cache_dir`).
        dataset : str | None, optional
            The training dataset whose DR2 cutouts make the 'dataset' side, by default None (no dataset side). Its
            arrays are cached in the dataset's cache folder (`paths.dataset_cache_dir`).
        mmap_mode : Literal['r+', 'r', 'w+', 'c'] | None, optional
            The memory mapping mode cached arrays are loaded with, by default None (read into memory). With 'r', an
            array is read from its file only where it is used, and cannot be written to.

        Raises
        ------
        ValueError
            If neither a run nor a dataset is given.
        """
        self.logger = get_logger(__name__, logging.DEBUG)

        if run is None and dataset is None:
            raise ValueError("ImageDataArrays needs a run, a dataset, or both")
        self.run = run
        self.dataset = dataset
        self.mmap_mode = mmap_mode

        # A side not named has no arrays, so its PyBDSF outputs and files need not exist
        self._generated_data = ImageSetArrays(partial(self._fetch, run)) if run is not None else None
        self._dataset_data = ImageSetArrays(partial(self._fetch, paths.DR2)) if dataset is not None else None


    @property
    def generated_data(self) -> ImageSetArrays:
        """
        The arrays of the run's generated images.

        Raises
        ------
        ValueError
            If no run was given.
        """
        if self._generated_data is None:
            raise ValueError('There is no generated side: ImageDataArrays was not given a run')
        return self._generated_data


    @property
    def dataset_data(self) -> ImageSetArrays:
        """
        The arrays of the training dataset's DR2 cutouts.

        Raises
        ------
        ValueError
            If no dataset was given.
        """
        if self._dataset_data is None:
            raise ValueError('There is no dataset side: ImageDataArrays was not given a dataset')
        return self._dataset_data


    def cache_all(self) -> None:
        """
        Build and cache every array not cached yet, of each side named.
        """
        for name in ([self.run] if self.run is not None else []) + ([paths.DR2] if self.dataset is not None else []):
            self._ensure_cached(name, ImageSetArrays.NAMES)


    # ---------- CACHE ----------
    def _uses_dataset_h5(self, run: str) -> bool:
        """
        Whether the arrays of a run, or DR2, come from the training dataset's HDF5 file: true for DR2, the dataset
        side, whose images, total fluxes and LAS are the dataset's, and false for a run.

        Parameters
        ----------
        run : str
            A run name, or DR2.

        Returns
        -------
        bool
            Whether its images, total fluxes and LAS are read from the dataset's HDF5 file.
        """
        return run == paths.DR2


    def _cache_dir(self, run: str) -> Path:
        """
        The folder the cached arrays of a run, or DR2, are saved to and loaded from.

        DR2's arrays pair DR2's PyBDSF outputs with one training dataset's images, total fluxes and LAS, so they are
        cached per dataset: each dataset caches its own DR2 arrays, never shared with another dataset's.

        Parameters
        ----------
        run : str
            A run name, or DR2.

        Returns
        -------
        Path
            The cache folder for the run, or DR2.
        """
        if self._uses_dataset_h5(run):
            return paths.dataset_cache_dir(self.dataset)
        return paths.cache_dir(run)


    def _fetch(self, run: str, array: str) -> np.ndarray:
        """
        Load an array of a run, or DR2, from its cache, building and caching it first if it is not cached.

        Parameters
        ----------
        run : str
            A run name, or DR2.
        array : str
            The array's name, one of ImageSetArrays.NAMES.

        Returns
        -------
        np.ndarray
            The array, loaded with the memory mapping mode given.
        """
        self._ensure_cached(run, [array])
        return np.load(self._cache_dir(run) / f'{array}.npy', mmap_mode=self.mmap_mode, allow_pickle=False)


    def _ensure_cached(self, run: str, arrays: Iterable[str]) -> None:
        """
        Build and cache whichever of the arrays named are not cached for a run, or DR2. Without cached image numbers,
        every array is built. Otherwise only the data sources of the missing arrays are read, for the cached images.

        Parameters
        ----------
        run : str
            A run name, or DR2.
        arrays : Iterable[str]
            The names of the arrays that must be cached.
        """
        cache_dir = self._cache_dir(run)
        sources = self._data_sources(run)
        if not (cache_dir / f'{_INDICES}.npy').exists():
            self._build(run, sources, indices=None)
            return

        wanted = set(arrays)
        stale = [source for source in sources
                 if any(label in wanted and not (cache_dir / f'{label}.npy').exists() for label in source.array_labels)]
        if stale:
            self._build(run, stale, indices=np.load(cache_dir / f'{_INDICES}.npy'))


    def _build(self, run: str, sources: list[_DataSource], indices: np.ndarray | None) -> None:
        """
        Read each data source once, in turn, caching its arrays before reading the next.

        With `indices` None, the images are every image there is: a run's generated images, or the cutouts in the
        dataset's HDF5 file. Each data source is read only for the images every earlier source read, and an image a
        source has no file for, or cannot read, is dropped from every array. The numbers of the images kept are cached
        last, completing the cache. Otherwise the data sources are read for the cached images, every one of which they
        must read.

        Parameters
        ----------
        run : str
            A run name, or DR2.
        sources : list[_DataSource]
            The data sources to read, in the order to read them.
        indices : np.ndarray | None
            The cached image numbers, or None to build the whole cache.

        Raises
        ------
        ValueError
            If the run, or the dataset, has no images.
        RuntimeError
            If a data source cannot read every cached image: its files no longer match the cache.
        """
        cache_dir = self._cache_dir(run)
        cache_dir.mkdir(parents=True, exist_ok=True)
        complete_build = indices is None
        try:
            if complete_build:
                # Delete the cached image numbers, if any: until the new ones are written, the cache is incomplete,
                # whatever a failed build leaves in it
                (cache_dir / f'{_INDICES}.npy').unlink(missing_ok=True)
                indices = self._image_numbers(run)
            if len(indices) == 0:
                raise ValueError(f'{run} has no images')

            # Which images are still kept (every source read so far read them), and the images each array was built for
            kept = np.ones(len(indices), dtype=bool)
            built_for = {}
            for source in sources:
                arrays, read = source.read(indices[kept])
                for label, array in arrays.items():
                    np.save(cache_dir / f'{label}.partial.npy', array)
                    built_for[label] = kept.copy()
                # Free this source's arrays (an image stack can be several GB) before reading the next source
                del arrays

                if not read.all():
                    if not complete_build:
                        unread = indices[kept][~read]
                        raise RuntimeError(f'{source.label} could not read {len(unread)} of the {len(indices)} cached '
                                           f'images of {run} (first: image {unread[0]}), so its files no longer match '
                                           f'the cache: delete {cache_dir} to rebuild it')
                    self.logger.warning(f'{source.label}: no file for, or could not read, {np.count_nonzero(~read)} of '
                                        f'the {len(read)} images of {run} every earlier source read; dropping them')
                    # Of the images still kept (in order), stop keeping those this source did not read
                    kept[np.flatnonzero(kept)[~read]] = False

            # Each array was built for the images kept when its source was read; of those, keep the ones still kept
            for label, rows in built_for.items():
                self._commit(cache_dir, label, kept[rows])
            if complete_build:
                np.save(cache_dir / f'{_INDICES}.partial.npy', indices[kept])
                os.replace(cache_dir / f'{_INDICES}.partial.npy', cache_dir / f'{_INDICES}.npy')
                self.logger.info(f'Cached {np.count_nonzero(kept)} of the {len(kept)} images of {run}')
        finally:
            # Delete whatever a failed build left half made
            for unfinished in cache_dir.glob('*.partial.npy'):
                unfinished.unlink()


    @staticmethod
    def _commit(cache_dir: Path, label: str, keep: np.ndarray) -> None:
        """
        Move a built array into the cache, in place of any array cached before it, keeping only the images to keep.

        When every image is kept, the built file is renamed into place, without copying (and atomically: a reader sees
        either the old array or the new one). When a data source read after this array's dropped some images, the rows
        kept are read back from the built file, memory mapped so the rows dropped are never loaded, and saved in its
        place first: at most one array's kept rows are in memory.

        Parameters
        ----------
        cache_dir : Path
            The cache folder.
        label : str
            The array's label.
        keep : np.ndarray
            Which of the images the array was built for to keep.
        """
        built = cache_dir / f'{label}.partial.npy'
        if not keep.all():
            kept_rows = np.load(built, mmap_mode='r')[keep]
            built.unlink()
            np.save(built, kept_rows)
            del kept_rows
        os.replace(built, cache_dir / f'{label}.npy')


    # ---------- DATA SOURCES ----------
    def _image_numbers(self, run: str) -> np.ndarray:
        """
        The numbers of every image there is: a run's generated images, or the cutouts in the dataset's HDF5 file.

        Parameters
        ----------
        run : str
            A run name, or DR2.

        Returns
        -------
        np.ndarray
            The images' numbers, sorted.
        """
        if self._uses_dataset_h5(run):
            with h5py.File(paths.dataset_h5(self.dataset), 'r') as h5:
                return h5['indices'][:]
        return RecursiveFileAnalyzer(paths.images_dir(run)).get_unwrapped_list(pattern=_FITS_PATTERN,
                                                                              return_nums=True).numbers


    def _data_sources(self, run: str) -> list[_DataSource]:
        """
        The data sources of the arrays of a run, or DR2, in the order to read them: the cheap ones first, so the image
        stacks are read only for the images every other source read.

        Parameters
        ----------
        run : str
            A run name, or DR2.

        Returns
        -------
        list[_DataSource]
            Its data sources.
        """
        log_labels = ('sigma_clipped_means', 'sigma_clipped_rmsds')
        sources = [_DataSource('pybdsf_logs', log_labels,
                               partial(self._extract_from_files, paths.pybdsf_dir(run, 'logs'), _LOG_PATTERN,
                                       _extract_log, log_labels))]
        if self._uses_dataset_h5(run):
            sources.append(_DataSource('dataset_h5',
                                       ('images', 'model_fluxes', 'peak_pixels', 'peak_flux_prompts', 'las_values',
                                        'las_prompts'),
                                       self._read_dataset_h5))
        else:
            # A run's total fluxes and LAS come from its PyBDSF catalogs: unlike a dataset, it has no other record of
            # them. So an image PyBDSF found no source in, which has no catalog, is dropped
            catalog_labels = ('model_fluxes', 'las_values')
            sources.append(_DataSource('pybdsf_catalogs', catalog_labels,
                                       partial(self._extract_from_files, paths.pybdsf_dir(run, 'catalogs'),
                                               _FITS_PATTERN,
                                               partial(_extract_catalog_flux_and_las, estimator=AngularSizeEstimator()),
                                               catalog_labels)))
            image_labels = ('images', 'peak_pixels', 'peak_flux_prompts', 'las_prompts')
            sources.append(_DataSource('generated_images', image_labels,
                                       partial(self._extract_from_files, paths.images_dir(run), _FITS_PATTERN,
                                               _extract_image_and_prompts, image_labels)))
        sources.append(_DataSource('pybdsf_gaus_resid', ('residual_images',),
                                   partial(self._extract_from_files, paths.pybdsf_dir(run, 'gaus_resid'),
                                           _FITS_PATTERN, _extract_residual_image, ('residual_images',))))
        model_labels = ('model_images', 'model_peak_fluxes')
        sources.append(_DataSource('pybdsf_gaus_model', model_labels,
                                   partial(self._extract_from_files, paths.pybdsf_dir(run, 'gaus_model'),
                                           _FITS_PATTERN, _extract_model_image, model_labels)))
        return sources


    def _extract_from_files(self,
                            folder: Path,
                            pattern: str,
                            extract: Callable[[Path], tuple[Any, ...]],
                            labels: tuple[str, ...],
                            numbers: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """
        Apply an extraction function to the file of each image numbered, in a folder (searched recursively), opening
        each file once. The folder's files are listed only to find each image's file.

        Parameters
        ----------
        folder : Path
            The folder.
        pattern : str
            The pattern its files' names match, capturing their image number.
        extract : Callable[[Path], tuple[Any, ...]]
            Extracts one value per label from a file.
        labels : tuple[str, ...]
            The labels of the arrays the values make.
        numbers : np.ndarray
            The numbers of the images, sorted.

        Returns
        -------
        tuple[dict[str, np.ndarray], np.ndarray]
            The arrays, by label, and which images had a file that could be read.
        """
        arrays = {label: _new_array(label, len(numbers)) for label in labels}
        read = np.zeros(len(numbers), dtype=bool)
        listing = RecursiveFileAnalyzer(folder).get_unwrapped_list(pattern=pattern, return_nums=True)
        rows, positions = _find(listing.numbers, numbers)
        if len(rows) == 0:
            return arrays, read

        files = [listing.paths[position] for position in positions]
        extracted = RecursiveFileAnalyzer(folder).iter_pipeline(function=extract, file_paths_override=files,
                                                                progress_bar_desc=f'Reading {folder}')
        for row, values in zip(rows, extracted):
            if values is None:  # the file could not be read
                continue
            for label, value in zip(labels, values):
                arrays[label][row] = value
            read[row] = True
        return arrays, read


    def _read_dataset_h5(self, numbers: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """
        Read the cutouts numbered, with their brightest pixels and their total flux and LAS in the DR2 catalogue, from
        the training dataset's HDF5 file, whose cutouts are sorted by number. Their prompts are the values the model was
        trained on: their brightest pixels and catalogue LAS.

        The file's images are compressed in chunks of many cutouts by a few pixels, so one cutout is spread over many
        chunks, each shared with many other cutouts. Read one at a time, a chunk would be decompressed once per cutout
        in it, so they are read a block of whole chunks at a time, decompressing each chunk once.

        Parameters
        ----------
        numbers : np.ndarray
            The numbers of the cutouts, sorted.

        Returns
        -------
        tuple[dict[str, np.ndarray], np.ndarray]
            The images, brightest pixels and peak-flux prompts (mJy/beam), total fluxes (mJy), and LAS and LAS prompts
            (arcsec), by label, and which cutouts were read: all of them.

        Raises
        ------
        ValueError
            If the file does not have every cutout numbered.
        """
        h5_file = paths.dataset_h5(self.dataset)
        with h5py.File(h5_file, 'r') as h5:
            h5_numbers = h5['indices'][:]
            # The file's rows holding the cutouts, in order
            rows = np.minimum(np.searchsorted(h5_numbers, numbers), len(h5_numbers) - 1)
            if not np.array_equal(h5_numbers[rows], numbers):
                raise ValueError(f'{h5_file} does not have every cutout asked for, sorted by number')

            h5_images = h5['images']
            block = h5_images.chunks[0] if h5_images.chunks else len(h5_numbers)
            images = _new_array('images', len(numbers))
            for start in range(0, len(h5_numbers), block):
                # The cutouts wanted in this block of the file's rows, if any
                first, last = np.searchsorted(rows, [start, start + block])
                if first < last:
                    images[first:last] = h5_images[start:start + block][rows[first:last] - start]
            cat_info = h5['cat_info'][:]
            model_fluxes, las_values = cat_info['Total_flux'][rows], cat_info['LAS'][rows]

        images *= _MJY_PER_JY
        peak_pixels = np.max(images, axis=(1, 2)).astype(np.float64)
        return ({'images': images, 'model_fluxes': model_fluxes, 'peak_pixels': peak_pixels,
                 'peak_flux_prompts': peak_pixels, 'las_values': las_values, 'las_prompts': las_values},
                np.ones(len(numbers), dtype=bool))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and cache the image data arrays of a run, a dataset, or both")
    parser.add_argument("--run", help="The run whose generated images make the 'generated' side")
    parser.add_argument("--dataset", help="The training dataset whose DR2 cutouts make the 'dataset' side")
    args = parser.parse_args()
    if args.run is None and args.dataset is None:
        parser.error("give --run, --dataset, or both")

    ImageDataArrays(run=args.run, dataset=args.dataset).cache_all()
    print("done")
