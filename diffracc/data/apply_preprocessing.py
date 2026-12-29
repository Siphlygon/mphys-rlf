import argparse
import time
from pathlib import Path

import astropy.cosmology
import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

from ..rlf.agn_selection import sample_checks, select_non_contaminants, select_rlagn
from ..settings.cosmology import CosmologySettings
from ..settings.preprocessing import PreprocessingSettings
from ..utils import data_utils as du
from ..utils import paths
from ..utils.logger import LoggingLevels, get_logger
from ..utils.recursive_file_analyzer import RecursiveFileAnalyzer
from . import cutout_quality

_NUM_RES_SOURCES = 314969  # number of resolved sources in the Hardcastle 2023 catalogue


class CutoutPreprocessor:
    """
    A class that takes cutouts of resolved sources from the Hardcastle 2023 dataset and applies pre-processing steps to
    select images suitable for training the diffusion model on, building one named training dataset.
    """
    def __init__(self, dataset: str):
        """
        Prepare to build a training dataset, with the preprocessing settings (which cuts are made) and the cosmology
        (for the RLAGN selection) frozen into its folder. Rebuilding a dataset therefore makes the cuts it was first
        built with; see `PreprocessingSettings` for what they are.

        Parameters
        ----------
        dataset : str
            The name of the dataset to build, whose folder (`paths.dataset_dir`) holds the dataset, its cuts summary
            and its settings.
        """
        # change to DEBUG for more verbose output, INFO for normal operation, WARNING to suppress most messages
        self.logger = get_logger('CutoutPreprocessor', LoggingLevels.INFO.value)

        self.dataset = dataset
        self.settings = PreprocessingSettings.load(paths.dataset_dir(dataset))
        self.cosmology = CosmologySettings.load(paths.dataset_dir(dataset))

    # --------- DATA LOADING ----------
    def _load_catalogue_from_fits(self,
                                  memmap: bool=True,
                                  catalogue_path: Path = paths.RAW_CATALOGUE_PATH)-> tuple[fits.FITS_rec, fits.ColDefs]:
        """
        Loads the Hardcastle catalogue from a FITS file, extracting the relevant catalogue information.

        Parameters
        ----------
        memmap : bool, optional
            Whether to use memory mapping when loading the FITS file, by default True
        catalogue_path : Path, optional
            The path to the FITS file containing the Hardcastle catalogue, by default paths.RAW_CATALOGUE_PATH

        Returns
        -------
        cat_info : fits.FITS_rec
            The catalogue information for each source in the dataset.
        cat_columns : fits.ColDefs
            The column definitions of the Hardcastle catalogue FITS file.
        """
        self.logger.info("Loading Hardcastle catalogue from FITS file...")
        with fits.open(catalogue_path, memmap=memmap) as hdul:
            cat_info = hdul[1].data
            cat_columns = hdul[1].columns

            # Filter for resolved sources -- focus of this work, as the unresolved sources are not suitable for training the diffusion model.
            cat_info = cat_info[cat_info['Resolved']]
            self.logger.debug(f"Loaded {len(cat_info)} resolved sources from the catalogue.")

        return cat_info, cat_columns

    def _load_cutout_images(self, folder_path: Path = paths.CUTOUTS_PATH)-> np.ndarray:
        """
        Loads all cutout images from a specified folder, returning the pixel values as one index-aligned array.

        Each cutout is streamed from disk and copied straight into its slot in a single preallocated
        `(num_counts, 80, 80)` float32 array, so that array is the only large structure ever held. Cutouts whose files
        are missing, failed to load, or carry an out-of-range number are simply never written, and so are left as NaN.

        Parameters
        ----------
        folder_path : Path, optional
            The path to the folder containing the cutout FITS files, by default `paths.CUTOUTS_PATH`.

        Returns
        -------
        np.ndarray
            The loaded cutout images as an index-aligned `(num_counts, 80, 80)` float32 array, NaN where a cutout is
            missing.
        """
        rfa = RecursiveFileAnalyzer(folder_path)

        # The single large array; each cutout is copied into full[number] as it streams in and then dropped.
        full = np.full((_NUM_RES_SOURCES, 80, 80), np.nan, dtype=np.float32)
        present = np.zeros(_NUM_RES_SOURCES, dtype=bool)
        out_of_range = 0

        stream = rfa.iter_pipeline(function=du.load_single_cutout,
                                   pattern=r'.*?cutout(\d+)\.fits$',
                                   return_nums=True,
                                   progress_bar_desc="Loading cutout images",
                                   # kwargs for load_single_cutout
                                   logger=self.logger)
        for idx, image in stream:
            if not (0 <= idx < _NUM_RES_SOURCES):
                out_of_range += 1
                continue
            if image is None:  # load error, already logged by the pipeline; leave the slot as NaN
                continue
            # load_single_cutout returns f32; the assignment copies the 80x80 block into the slot (recasting if needed).
            full[idx] = image
            present[idx] = True

        found = int(present.sum())
        if out_of_range:
            self.logger.warning(f"{out_of_range} cutout indices fall outside [0, {_NUM_RES_SOURCES}); ignoring them.")
        self.logger.info(f"Total cutouts expected: {_NUM_RES_SOURCES}, found: {found}")

        missing_idx = np.flatnonzero(~present)
        if missing_idx.size:
            self.logger.warning(f"Missing {missing_idx.size} cutout images; those positions are left as NaNs.")
            self.logger.debug(f"Missing cutout indices: {missing_idx.tolist()}")

        return full

    def _build_dataframe(self, images: np.ndarray) -> pd.DataFrame:
        """
        Builds a pandas DataFrame from a list of images, extracting pixel values and initialising other columns to
        default values. Also identifies broken and incomplete images based on the presence of NaN values added by
        `du.load_single_cutout` at earlier stages.

        Parameters
        ----------
        images : np.ndarray
            A 3D numpy array representing the 2D pixel values of each image in the dataset.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the extracted pixel values and initialised columns.
        """
        n_images = images.shape[0]
        per_image = images.shape[1] * images.shape[2]

        # Count NaNs per image in chunks as to avoid large memory spikes.
        nan_counts = np.empty(n_images, dtype=np.int32)
        chunk = 20000
        for start in range(0, n_images, chunk):
            block = images[start:start + chunk]
            nan_counts[start:start + chunk] = np.isnan(block).reshape(block.shape[0], -1).sum(axis=1)

        # broken: every pixel NaN (a missing image). incomplete: some, but not all, pixels NaN.
        broken = nan_counts == per_image
        incomplete = (nan_counts > 0) & ~broken

        n_broken = int(broken.sum())
        n_incomplete = int(incomplete.sum())
        if n_broken:
            self.logger.warning(f"{n_broken} images are missing (all values NaN) and are marked broken.")
            self.logger.debug(f"Broken image indices: {np.flatnonzero(broken).tolist()}")
        if n_incomplete:
            self.logger.warning(f"{n_incomplete} images are incomplete (some values NaN) and are marked incomplete.")
            self.logger.debug(f"Incomplete image indices: {np.flatnonzero(incomplete).tolist()}")

        # Store each image as a view into the existing stack rather than a fresh per-image copy: list(images) yields
        # 2D views, so the object column costs ~n_images pointers instead of a second ~8 GB array held alongside the
        # source stack.
        dataset = pd.DataFrame({
            'index': np.arange(n_images, dtype=np.int32),
            'pixel_values': list(images),
            'broken': broken,
            'incomplete': incomplete,
            'size': -99.9,
            'foreign_contaminant': False,
            'cropped': False,
            'peak_flux': -99.9,
            'S/N': -99.9,
            'rlagn': False,
        })
        return dataset

    def _load_initial_dataset(self,
                              catalogue_path: Path = paths.STRIPPED_CATALOGUE_PATH) \
                            -> tuple[pd.DataFrame, fits.FITS_rec, fits.ColDefs]:
        """
        Loads the initial dataset with pixel values from a .fits file.
        
        Parameters
        ----------
        catalogue_path : Path, optional
            The path to the catalogue file, by default `paths.STRIPPED_CATALOGUE_PATH`.

        Returns
        -------
        dataset : pd.DataFrame
            The dataset containing the pixel values and other information for each source.
        cat_info : fits.FITS_rec
            The catalogue information for each source, as a FITS record (for .fits files).
        cat_columns : fits.ColDefs
            The column definitions of the Hardcastle catalogue FITS file.
        """
        # Memmap is much faster when it's available; on limited-memory nodes, loading the whole file may crash, and
        # so we can disable memmap
        try:
            cat_info, cat_columns = self._load_catalogue_from_fits(memmap=True, catalogue_path=catalogue_path)
        except Exception as e:
            self.logger.error(f"Error loading catalogue data with memmap: {e}. Retrying without memmap...")
            cat_info, cat_columns = self._load_catalogue_from_fits(memmap=False, catalogue_path=catalogue_path)

        # Now load the cutout images and build the dataset DataFrame
        images = self._load_cutout_images(folder_path=paths.CUTOUTS_PATH)
        return self._build_dataframe(images), cat_info, cat_columns

    # ---------- FLAGS ----------
    def _calculate_snr_vectorised(self,
                                  noise_levels: np.ndarray,
                                  peak_fluxes: np.ndarray) -> np.ndarray:
        """
        Calculates the S/N ratio for a given image based on the noise level and peak flux, vectorised for multiple
        images.

        Parameters
        ----------
        noise_levels : np.ndarray
            The noise levels of the images, typically represented by the RMS values.
        peak_fluxes : np.ndarray
            The peak fluxes of the sources in the images.

        Returns
        -------
        np.ndarray
            The S/N ratios for the images, or -1 where the noise level is zero.
        """
        # np.where evaluates both branches, so the zero-noise entries still divide before being discarded - suppress
        # the resulting warning rather than letting it surface as a spurious divide-by-zero from a handled case.
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(noise_levels != 0, peak_fluxes / noise_levels, -1)

    def _calculate_snr_single(self,
                              noise_level: float,
                              peak_flux: float) -> float:
        """
        Calculates the S/N ratio for a given image based on the noise level and peak flux.

        Parameters
        ----------
        noise_level : float
            The noise level of the image, typically represented by the RMS value.
        peak_flux : float
            The peak flux of the source in the image.

        Returns
        -------
        float
            The S/N ratio for the image, or -1 if the noise level is zero.
        """
        if noise_level == 0:
            self.logger.warning("Noise level is zero, cannot calculate S/N ratio. Returning -1.")
            return -1
        return peak_flux / noise_level

    def _select_sources(self,
                        wise1_mag: np.ndarray | float,
                        wise2_mag: np.ndarray | float,
                        wise3_mag: np.ndarray | float,
                        wise3_magerr: np.ndarray | float,
                        luminosities: np.ndarray | float,
                        redshifts: np.ndarray | float,
                        tot_fluxes: np.ndarray | float,
                        cosmo: astropy.cosmology.Cosmology) -> np.ndarray:
        """
        Apply the configured source selection, returning the boolean keep-mask written to the dataset's 'rlagn' column.

        Shared by both the vectorised and iterative flag paths so the two can never drift apart on which selection they
        apply. See `PreprocessingSettings.selection` for what the selections mean.

        Parameters
        ----------
        wise1_mag, wise2_mag, wise3_mag : np.ndarray or float
            The WISE W1/W2/W3 magnitudes.
        wise3_magerr : np.ndarray or float
            The errors in the WISE W3 magnitudes.
        luminosities : np.ndarray or float
            The luminosities of the sources, in W/Hz.
        redshifts : np.ndarray or float
            The redshifts of the sources.
        tot_fluxes : np.ndarray or float
            The total fluxes of the sources, in Jy.
        cosmo : astropy.cosmology.Cosmology
            The cosmology for the absolute-magnitude conversion.

        Returns
        -------
        np.ndarray
            A boolean mask of the sources to keep.
        """
        if self.settings.selection == "non_contaminant":
            return select_non_contaminants(wise1_mag, wise2_mag, wise3_mag, wise3_magerr,
                                           luminosities, redshifts, tot_fluxes, cosmo=cosmo)

        # select_rlagn handles missing WISE/luminosity/redshift data itself; the exclusive selection drops sources with
        # too little W3 data to classify, and the inclusive one keeps them
        return select_rlagn(wise1_mag, wise2_mag, wise3_mag, wise3_magerr,
                            luminosities, redshifts, tot_fluxes,
                            cosmo=cosmo, exclusive=self.settings.selection == "rlagn_exclusive")[0]

    def _count_selection_reasons(self,
                                 cat_info: fits.FITS_rec,
                                 cosmo: astropy.cosmology.Cosmology) -> dict[str, int]:
        """
        Count why the configured source selection removed each of the given sources: because it failed one of the
        sample checks, and so can't be classified, or because it is classified as an SFG or an RQQ.

        Each source is counted once, under the first reason that applies to it, so the counts add up to the number of
        sources removed. A source counted under the flux limit therefore has all the data needed to classify it.

        Parameters
        ----------
        cat_info : fits.FITS_rec
            The catalogue information for the sources that the selection removed.
        cosmo : astropy.cosmology.Cosmology
            The cosmology for the absolute-magnitude conversion.

        Returns
        -------
        dict[str, int]
            The number of sources removed for each reason, in the order the reasons are applied.
        """
        wise1_mag, wise2_mag, wise3_mag = cat_info['mag_w1'], cat_info['mag_w2'], cat_info['mag_w3']
        luminosities, redshifts = cat_info['L_144'], cat_info['z_best']
        tot_fluxes = cat_info['Total_flux'] / 1000  # convert from mJy to Jy

        counts = {}
        remaining = np.full(len(cat_info), True)
        checks = sample_checks(wise1_mag, wise2_mag, wise3_mag, luminosities, redshifts, tot_fluxes)
        for reason, passed in checks.items():
            counts[reason] = int((remaining & ~passed).sum())
            remaining &= passed

        # Only sources that pass every check can be in these two masks
        _, sfg_mask, rqq_mask = select_rlagn(wise1_mag, wise2_mag, wise3_mag, cat_info['magerr_w3'],
                                             luminosities, redshifts, tot_fluxes,
                                             cosmo=cosmo, exclusive=self.settings.selection == "rlagn_exclusive")
        counts["classified as SFG"] = int(sfg_mask.sum())
        counts["classified as RQQ"] = int(rqq_mask.sum())
        return counts


    # ---------- MAIN PROCESSING ----------
    def _compute_vectorised_flags(self,
                                  dataset: pd.DataFrame,
                                  cat_info: fits.FITS_rec,
                                  cosmo: astropy.cosmology.Cosmology):
        """
        Compute the flags for each image in the dataset and overwrite the dataset with the new flags. This will be used
        to filter the dataset in the next step.

        This is similar processing to `compute_iterative_flags`, except it's vectorised, which is expected to be better
        performing on high-memory nodes. It may crash on low-memory nodes due to the large size of the dataset.

        Parameters
        ----------
        dataset : pd.DataFrame
            The dataset containing the pixel values and other information for each source.
        cat_info : fits.FITS_rec
            The catalogue information for each source.
        cosmo : astropy.cosmology.Cosmology
            The cosmology for the RLAGN selection.
        """
        assert dataset.shape[0] == len(cat_info), (
            "Dataset and catalogue information must have the same number of entries.")

        # Before we can do vectorise check, need to filter out broken and incomplete images
        self.logger.info("Building image lists for vectorised computation...")
        valid_mask = (~dataset['broken']) & (~dataset['incomplete'])
        image_lists = dataset.loc[valid_mask, 'pixel_values'].values

        # Stack for numpy
        images = np.stack(image_lists, axis=0)
        del image_lists

        # Vectorised size flags
        self.logger.info("Creating vectorised flags for source size...")
        start_time = time.time()
        sizes = np.array([info['LAS'] for info in cat_info])[valid_mask]
        self.logger.info(f"Size flags created in {time.time() - start_time} seconds")

        # Vectorised SNR calculation and peak flux using catalogue information & pixel values
        self.logger.info("Creating vectorised flags for S/N ratio and peak flux...")
        start_time = time.time()
        noise_levels = np.array([info['Isl_rms'] for info in cat_info])[valid_mask]
        # peak_fluxes = np.array([info['Peak_flux'] for info in cat_info])[valid_mask]
        peak_fluxes = images.max(axis=(1, 2)) * 1000 # convert from Jy/beam to mJy/beam
        # No np.where(valid_mask, ...) here: every array in this block is already restricted to the valid rows, so
        # mixing in the full-length mask would broadcast a length-n_valid result against length-n_total and blow up
        # as soon as a single image is broken or incomplete.
        snr_list = self._calculate_snr_vectorised(noise_levels, peak_fluxes)
        self.logger.info(f"S/N ratio flags created in {time.time() - start_time} seconds")

        # Vectorised RLAGN selection using catalogue information
        self.logger.info("Creating vectorised flags for RLAGN selection...")
        start_time = time.time()
        total_fluxes = np.array([info['Total_flux'] for info in cat_info])[valid_mask] / 1000  # convert from mJy to Jy
        wise_1_mag = np.array([info['mag_w1'] for info in cat_info])[valid_mask]
        wise_2_mag = np.array([info['mag_w2'] for info in cat_info])[valid_mask]
        wise_3_mag = np.array([info['mag_w3'] for info in cat_info])[valid_mask]
        wise_3_magerr = np.array([info['magerr_w3'] for info in cat_info])[valid_mask]
        luminosities = np.array([info['L_144'] for info in cat_info])[valid_mask]
        redshifts = np.array([info['z_best'] for info in cat_info])[valid_mask]
        rlagn_mask = self._select_sources(wise_1_mag,
                                          wise_2_mag,
                                          wise_3_mag,
                                          wise_3_magerr,
                                          luminosities,
                                          redshifts,
                                          total_fluxes,  # wants Jy
                                          cosmo)
        self.logger.info(f"RLAGN selection flags created in {time.time() - start_time} seconds")

        # write back results
        dataset.loc[valid_mask, 'size'] = sizes
        dataset.loc[valid_mask, 'S/N'] = snr_list
        dataset.loc[valid_mask, 'peak_flux'] = peak_fluxes
        dataset.loc[valid_mask, 'rlagn'] = rlagn_mask

    def _compute_iterative_flags(self,
                                 dataset: pd.DataFrame,
                                 cat_info: fits.FITS_rec,
                                 cosmo: astropy.cosmology.Cosmology):
        """
        Computes the flags for each image in the dataset and overwrites the dataset with the new flags. This will be
        used to filter the dataset in the next step.

        This is similar processing to compute_vectorised_flags, but is expected to be faster on low-memory nodes.

        Parameters
        ----------
        dataset : pd.DataFrame
            The dataset containing the pixel values and other information for each source.
        cat_info : fits.FITS_rec
            The catalogue information for each source.
        cosmo : astropy.cosmology.Cosmology
            The cosmology for the RLAGN selection.
        """
        size_list = []
        snr_list = []
        peak_flux_list = []
        rlagn_list = []

        # Get indices to iterate over excluding broken and incomplete images
        valid_indices = dataset.index[~dataset['broken'] & ~dataset['incomplete']]

        for idx in tqdm(valid_indices, desc="Computing flags for each image in the dataset", mininterval=1.0):
            img: np.ndarray = dataset.at[idx, 'pixel_values']
            source = cat_info[idx]

            size_list.append(source['LAS'])
            noise = source['Isl_rms']
            peak_flux = img.max() * 1000
            snr_list.append(self._calculate_snr_single(noise, peak_flux))
            peak_flux_list.append(peak_flux)

            total_flux = source['Total_flux'] / 1000  # convert from mJy to Jy
            rlagn_list.append(self._select_sources(source['mag_w1'],
                                                   source['mag_w2'],
                                                   source['mag_w3'],
                                                   source['magerr_w3'],
                                                   source['L_144'],
                                                   source['z_best'],
                                                   total_flux,  # wants Jy
                                                   cosmo)[0])

        # Put the flags into the dataset
        dataset.loc[valid_indices, 'size'] = size_list
        dataset.loc[valid_indices, 'S/N'] = snr_list
        dataset.loc[valid_indices, 'rlagn'] = rlagn_list
        dataset.loc[valid_indices, 'peak_flux'] = peak_flux_list

    def _compute_contamination_flags(self, dataset: pd.DataFrame):
        """
        Compute the foreign-contamination and cropping flags from the value-added component catalogue and write them
        into the dataset's `foreign_contaminant` and `cropped` columns.

        Unlike the pixel-based flags these are pure catalogue geometry (no images), so they are computed once here for
        both the vectorised and iterative paths. The flags are derived over the full resolved catalogue in its native
        (row) order, which is the same order as `dataset` (one row per resolved source), so they align positionally;
        this is asserted. Skipped entirely when neither drop is enabled, to avoid loading the component catalogue.

        Parameters
        ----------
        dataset : pd.DataFrame
            The dataset whose `foreign_contaminant` and `cropped` columns are to be filled.
        """
        if not (self.settings.drop_foreign_contaminated or self.settings.drop_cropped):
            self.logger.info("Foreign-contamination and cropping drops both disabled; skipping their flags.")
            return

        self.logger.info("Computing foreign-contamination and cropping flags from the component catalogue...")
        flags = cutout_quality.compute_from_catalogues(sigma_threshold=self.settings.foreign_sigma_threshold)
        assert len(flags) == len(dataset), (
            f"Contamination flags ({len(flags)}) are not aligned with the dataset ({len(dataset)}); expected one "
            "resolved source per row in the same order.")
        dataset['foreign_contaminant'] = flags['foreign_contaminant'].to_numpy()
        dataset['cropped'] = flags['cropped'].to_numpy()


    # ---------- MAIN FUNCTION ----------
    def apply_preprocessing(self,
                            vectorised: bool = False,
                            catalogue_path: Path = paths.STRIPPED_CATALOGUE_PATH,
                            save_context: bool = True):
        """
        Applies the pre-processing steps to the Hardcastle dataset, filtering out images that do not meet the cuts in
        the dataset's settings and saving the cleaned dataset to its HDF5 file (`paths.dataset_h5`), with a summary of
        how many sources each cut removed (`paths.dataset_cuts`).

        Parameters
        ----------
        vectorised : bool, optional
            Whether to use the vectorised approach for computing flags, by default False,
        catalogue_path : Path, optional
            The path to the catalogue file, by default `paths.STRIPPED_CATALOGUE_PATH`.
        save_context : bool, optional
            Whether to save the summary of how many sources each cut removed, by default True.
        """
        output_file_path = paths.dataset_h5(self.dataset, create=True)
        context_file_path = paths.dataset_cuts(self.dataset, create=True)
        cosmo = self.cosmology.to_astropy()

        # Load the initial dataset with pixel values
        dataset, cat_info, cat_columns = self._load_initial_dataset(catalogue_path)

        # Compute the flags for each image in the dataset
        if vectorised:
            self.logger.info("Using vectorised flag computation...")
            self._compute_vectorised_flags(dataset, cat_info, cosmo)
        else:
            self.logger.info("Using iterative flag computation...")
            self._compute_iterative_flags(dataset, cat_info, cosmo)

        # Catalogue-based foreign-contamination and cropping flags (independent of the pixel flags above).
        self._compute_contamination_flags(dataset)

        # A flag-free "keep everything" condition, used when a drop is disabled so the bookkeeping below still lines up.
        keep_all = pd.Series(True, index=dataset.index)
        conditions = [
            ~dataset["broken"],
            ~dataset["incomplete"],
            (dataset["size"] <= 120), # max size of a cutout
            ~dataset["foreign_contaminant"] if self.settings.drop_foreign_contaminated else keep_all,
            ~dataset["cropped"] if self.settings.drop_cropped else keep_all,
            (dataset["peak_flux"] <= self.settings.peak_flux_threshold),
            (dataset["S/N"] >= self.settings.snr_threshold),
            dataset["rlagn"],
        ]

        # Log the number of sources removed at each step
        lengths = [len(dataset)]
        clean_dataset = dataset
        for condition in conditions:
            previous_dataset = clean_dataset
            clean_dataset = clean_dataset[condition]
            lengths.append(len(clean_dataset))

        # The source selection is the last cut, and removes sources for several different reasons
        unselected = previous_dataset.loc[~previous_dataset["rlagn"], "index"].array
        selection_reasons = self._count_selection_reasons(cat_info[unselected], cosmo)

        num_broken = lengths[0] - lengths[1]
        num_incomplete = lengths[1] - lengths[2]
        num_too_large = lengths[2] - lengths[3]
        num_foreign = lengths[3] - lengths[4]
        num_cropped = lengths[4] - lengths[5]
        num_peak_flux = lengths[5] - lengths[6]
        num_low_snr = lengths[6] - lengths[7]
        num_unselected = lengths[7] - lengths[8]
        total = (num_incomplete + num_broken + num_too_large + num_foreign + num_cropped + num_peak_flux + num_low_snr
                 + num_unselected)

        self.logger.info(f"Number of sources removed as broken/missing: {num_broken}")
        self.logger.info(f"Number of sources removed as incomplete: {num_incomplete}")
        self.logger.info(f"Number of sources removed as too large: {num_too_large}")
        self.logger.info(f"Number of sources removed as foreign-contaminated: {num_foreign}")
        self.logger.info(f"Number of sources removed as cropped: {num_cropped}")
        self.logger.info(f"Number of sources removed as high peak flux: {num_peak_flux}")
        self.logger.info(f"Number of sources removed as low S/N: {num_low_snr}")
        self.logger.info(f"Number of sources removed by the {self.settings.selection} selection: {num_unselected}")
        for reason, count in selection_reasons.items():
            self.logger.info(f"    {reason}: {count}")
        self.logger.info(f"Total number of sources removed: {total}")
        self.logger.info(f"Number of sources remaining in clean dataset: {len(clean_dataset)}")

        if save_context:
            # Save the number of sources removed at each step to a text file for reference
            with open(context_file_path, 'w', encoding='utf-8') as f:
                f.write(f"Number of sources removed as broken/missing: {num_broken}\n")
                f.write(f"Number of sources removed as incomplete: {num_incomplete}\n")
                f.write(f"Number of sources removed as too large: {num_too_large}\n")
                f.write(f"Number of sources removed as foreign-contaminated: {num_foreign}\n")
                f.write(f"Number of sources removed as cropped: {num_cropped}\n")
                f.write(f"Number of sources removed as high peak flux: {num_peak_flux}\n")
                f.write(f"Number of sources removed as low S/N: {num_low_snr}\n")
                f.write(f"Number of sources removed by the {self.settings.selection} selection: {num_unselected}\n")
                for reason, count in selection_reasons.items():
                    f.write(f"    {reason}: {count}\n")
                f.write(f"Total number of sources removed: {total}\n")
                f.write(f"Number of sources remaining in clean dataset: {len(clean_dataset)}\n")

        # Filter the catalogue information to only include the sources in the clean dataset
        indices = clean_dataset["index"].array
        clean_cat_info: fits.FITS_rec = cat_info[indices]
        clean_pixel_values = np.stack(clean_dataset["pixel_values"].to_numpy()).astype(np.float32)

        # Save the cleaned dataset as HDF5
        # todo: need columns / header
        du.save_to_hdf5(cat_info=clean_cat_info,
                        cat_columns=cat_columns,
                        pixel_values=clean_pixel_values,
                        indices=np.array(indices),
                        logger=self.logger,
                        save_path=output_file_path)


def _build_argument_parser() -> argparse.ArgumentParser:
    """
    Builds the argument parser for the command-line interface of the CutoutPreprocessor.

    Returns
    -------
    argparse.ArgumentParser
        The argument parser with the defined command-line arguments and their descriptions.
    """
    parser = argparse.ArgumentParser(description="Build a training dataset from the DR2 cutouts, with the cuts in its "
                                     "preprocessing settings (configs/preprocessing.toml, frozen into the dataset's "
                                     "folder on its first build).")
    parser.add_argument(
        "--dataset",
        help="The name of the dataset to build: its folder (paths.dataset_dir) holds the dataset, its cuts summary and "
        "its frozen settings.",
        required=True
    )
    parser.add_argument(
        "--vectorised",
        help="Whether to use vectorised flag computation, which is faster but more memory intensive. Default False.",
        action='store_true'
    )
    return parser


if __name__ == "__main__":
    parser = _build_argument_parser()
    args = parser.parse_args()

    preprocessor = CutoutPreprocessor(args.dataset)
    preprocessor.apply_preprocessing(vectorised=args.vectorised)
    preprocessor.logger.info('done')
