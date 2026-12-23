"""
Write the brightest pixel of each of a model's training images into a run's maxvals file, from which the run's 'dataset'
peak-flux distribution is drawn (see SamplingSettings).
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

from ..model.training_record import TrainingRecord
from ..utils import paths
from ..utils.logger import get_logger

logger = get_logger(__name__)

def write_maxvals_of_h5_to_file(outfile: Path, infile: Path):
    """
    A function to go through an input h5 file, select the 'images' category, and take the maximum over axes 1 and 2
    to get an array of the maximum pixel values of each image, then save the numpy array to an output file. This
    saves the maximum pixel values, from which a run's 'dataset' peak-flux distribution is drawn, in a much more
    portable format, shrinking the file size by 6400x and allowing it to be copied for access by multiple nodes.

    Parameters
    ----------
    outfile : Path
        The output to write the numpy max vals array to
    infile : Path
        The h5 file which contains images as file['images'][:].shape = (n_images, ndim, ndim)
    """
    logger.info(f"Writing maxvals of {infile} to {outfile}")
    # locking=False so a read-only open never blocks: on the cluster, HDF5's file lock can hang indefinitely - the same
    # failure the slurm wrappers dodge via HDF5_USE_FILE_LOCKING=FALSE, made independent of how the script is launched.
    with h5py.File(infile, "r", locking=False) as f:
        max_vals = np.max(f["images"][:], axis=(1, 2))
    np.save(outfile, max_vals)
    logger.info(f"Done writing maxvals of {infile} to {outfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the brightest pixels of a model's training images into a run's "
                                                 "maxvals file, for the run's 'dataset' peak-flux distribution")
    parser.add_argument("run", help="The run whose maxvals file is written, by its folder name (paths.run_dir)")
    parser.add_argument("--model", required=True,
                        help="The model the run is sampled from, by its folder name (paths.model_dir): the training "
                             "dataset named in its training record is read")
    args = parser.parse_args()

    dataset = TrainingRecord.load(args.model).dataset
    write_maxvals_of_h5_to_file(paths.maxvals_file(args.run, create=True), paths.dataset_h5(dataset))
