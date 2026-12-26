"""
A script to create a training dataset from scratch: it downloads the Hardcastle catalogue and the DR2 cutouts, verifies
the cutouts, and builds the named dataset from them. The downloading and verification steps can be skipped.

The dataset's cuts are its preprocessing settings (configs/preprocessing.toml), frozen into its folder when the script
starts. To build another dataset from cutouts already downloaded, run diffracc.data.apply_preprocessing alone.
"""
import argparse

from ..utils.logger import LoggingLevels, get_logger
from .apply_preprocessing import CutoutPreprocessor
from .catalogue_downloader import CatalogueDownloader
from .cutout_downloader import CutoutDownloader


def _build_argument_parser():
    """
    Builds the argument parser for command-line execution of the script.

    Returns
    -------
    argparse.ArgumentParser
        The argument parser with defined arguments.
    """
    parser = argparse.ArgumentParser(description="Create a training dataset from scratch: download the Hardcastle "
                                                 "catalogue and the DR2 cutouts, verify the cutouts, and build the "
                                                 "dataset from them.")
    parser.add_argument('--dataset', required=True,
                        help="The name of the dataset to build: its folder (paths.dataset_dir) holds the dataset, its "
                             "cuts summary and its frozen settings.")
    parser.add_argument('--no-download', action='store_true',
                        help="Skip the download of the Hardcastle catalogue and cutouts.")
    parser.add_argument('--no-verification', action='store_true',
                        help="Skip the verification of downloaded cutouts.")
    return parser


if __name__ == "__main__":
    parser = _build_argument_parser()
    args = parser.parse_args()
    logger = get_logger("InitialDatasetCreator", level=LoggingLevels.INFO.value)

    logger.info(f"Starting creation of the dataset {args.dataset!r}...")

    # Loading the dataset's settings first means a bad name or settings file fails here, not after the downloads
    preprocessor = CutoutPreprocessor(args.dataset)

    if not args.no_download:
        # Step 1: Download the Hardcastle catalogue
        logger.info("Starting download of Hardcastle catalogue.")
        CatalogueDownloader().download_hardcastle_catalogue()
        logger.info("Finished download of Hardcastle catalogue.")

        # Step 2: Download the cutouts based on the catalogue positions
        logger.info("Starting download of cutouts based on catalogue positions.")
        CutoutDownloader().download_all_cutouts()
        logger.info("Finished download of cutouts.")

    # Step 3: Run verification once on downloaded cutouts
    if not args.no_verification:
        logger.info("Starting download verification of cutouts.")
        CutoutDownloader().verify_downloads()
        logger.info("Finished download verification of cutouts.")

    # Step 4: Apply preprocessing to the cutout images
    logger.info("Starting preprocessing of the dataset.")
    preprocessor.apply_preprocessing()
    logger.info("Finished preprocessing of the dataset.")
