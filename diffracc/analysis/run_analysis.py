"""
This module provides a command-line interface for analyzing FITS files using the ImageAnalyzer class. It allows users to
specify runs and an optional folder holding their FITS files. The analysis results, including Gaussian model
and residual images, are exported in the specified catalog format. The module also includes logging for tracking the
analysis process.
"""
import argparse
from pathlib import Path

from ..analysis.image_analyzer import ImageAnalyzer
from ..utils import paths
from ..utils.logger import get_logger

logger = get_logger(__name__)


def analyze(runs: list[str],
            input_dir: str | Path | None = None,
            n_cpus: int | None = None,
            max_tasks_per_child: int | None = 50,
            pybdsf_ncores: int = 1):
    """
    A function to analyze the fits files of the given runs.

    Parameters
    ----------
    runs : list[str]
        The runs to analyze, by name (or `paths.DR2`).
    input_dir : str | Path | None, optional
        A folder holding each run's FITS files in a folder named after the run. By default None, which analyzes each
        run's images folder, `paths.images_dir(run)`.
    n_cpus : int | None, optional
        Number of worker processes. None resolves to the N_CPUS environment variable if set, else os.cpu_count().
    max_tasks_per_child : int | None, optional
        Recycle each worker after this many files to bound PyBDSF's per-image memory growth. None disables recycling
        (useful on 'spawn' platforms where each recycle re-imports bdsf). By default 50.
    pybdsf_ncores : int, optional
        How many cores PyBDSF uses within a single image, by default 1, since the worker processes already run one
        image each per CPU.
    """
    for run in runs:
        analyzer = ImageAnalyzer(run,
                                 input_dir=None if input_dir is None else Path(input_dir) / run,
                                 export_images=['gaus_model', 'gaus_resid'],
                                 pybdsf_ncores=pybdsf_ncores,
                                 catalog_format='fits')
        analyzer.analyze_all_fits_in_input(n_cpus=n_cpus, max_tasks_per_child=max_tasks_per_child)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='python run_analysis.py',
                                     description='A program to analyze fits files with PyBDSF')
    parser.add_argument("--input-dir",
                        help="Folder holding each run's FITS files in a folder named after the run. Default: each "
                             "run's images folder, utils.paths.images_dir(run).", type=str, default=None)
    parser.add_argument("-j", "--n-cpus", type=int, default=None,
                        help="Number of worker processes. Default: $N_CPUS if set, else os.cpu_count().")
    parser.add_argument("--max-tasks-per-child", type=int, default=50,
                        help="Recycle each worker after N files to bound PyBDSF memory growth. Pass 0 to disable "
                             "recycling (useful on 'spawn' platforms where each recycle re-imports bdsf). Default: 50.")
    parser.add_argument("--pybdsf-ncores", type=int, default=1,
                        help="Cores PyBDSF uses within a single image. Default: 1, since each worker process already "
                             "takes one CPU.")
    parser.add_argument("SUBDIRS",
                        help="Any number of run names, or 0 to use utils.paths.SUBDIRS", nargs='*')
    args = parser.parse_args()

    # argparse can't express "0 means None"; translate here so --max-tasks-per-child 0 disables recycling.
    max_tasks_per_child = args.max_tasks_per_child or None

    if len(args.SUBDIRS) > 0:
        logger.info(f"Analyzing {len(args.SUBDIRS)} custom subdirs")
        for subdir in args.SUBDIRS:
            logger.info(f"    {subdir}")
        logger.info(f"fits input directory {args.input_dir}")
        analyze(args.SUBDIRS, args.input_dir, n_cpus=args.n_cpus, max_tasks_per_child=max_tasks_per_child,
                pybdsf_ncores=args.pybdsf_ncores)
    else:
        logger.info("Analyzing default subdirectories from utils.paths.SUBDIRS")
        analyze(paths.SUBDIRS, n_cpus=args.n_cpus, max_tasks_per_child=max_tasks_per_child,
                pybdsf_ncores=args.pybdsf_ncores)
