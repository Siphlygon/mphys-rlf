"""
This file was created by Ashley and Luna. It provides a complete application that can be used to sample images according
to the LOFAR model with certain parameters, and it provides a function that can be used to access that application
through other files. This application can be distributed across multiple nodes.
"""

import argparse
import configparser
import dataclasses
import math
from collections.abc import Callable
from pathlib import Path, PurePath

import numpy as np
import scipy.stats
import torch

from ..analysis.image_analyzer import ImageAnalyzer
from ..model import model_utils, sampler
from ..model.training_record import TrainingRecord
from ..utils import device_utils, paths
from ..utils.distributed import DistributedUtils
from ..utils.logger import LoggingLevels, get_logger
from ..utils.power_transform import PowerTransform
from ..utils.recursive_file_analyzer import RecursiveFileAnalyzer

# scipy distribution used for each non-'dataset' value of SampleArgs.distribution
_FPEAK_DISTRIBUTIONS = {
    'uniform': scipy.stats.uniform,
    'loguniform': scipy.stats.loguniform,
}

# bounds (arcsec) for the largest-angular-size prompts, for a model conditioned on LAS
_LAS_LOWER_BOUND = 6
_LAS_UPPER_BOUND = 120

# The values a model can be conditioned on that sampling prompts, by their names in the model's context: the peak flux,
# always, and the largest angular size, if the model takes it
_PEAK_CONTEXT = "max_values_tr"
_LAS_CONTEXT = "las_values_tr"

# The FITS headers each generated image records its prompts in, with their comments
_HEADER_COMMENTS = {
    "FXSCLD": "Max pixel prompt, Box-Cox transformed",
    "PEAKJY": "Peak-flux prompt from sampling (Jy/beam)",
    "LASIZE": "Largest-angular-size prompt (arcsec)",
}


@dataclasses.dataclass(frozen=True)
class SampleArgs:
    """
    Typed, validated arguments for `sample`, loaded from a section of the program config (`paths.PROGRAM_CONFIG`).
    What the model was trained with, and so what it is prompted with, comes from its training record instead.
    """
    generated_subdir: str
    batch_size: int
    n_samples: int
    folder_size: int
    timesteps: int
    use_cpu: bool
    preserve_values: bool
    model_name: str
    upper_bound: float
    lower_bound: float
    distribution: str

    _INT_FIELDS = ('batch_size', 'n_samples', 'folder_size', 'timesteps')
    _FLOAT_FIELDS = ('upper_bound', 'lower_bound')
    _BOOL_FIELDS = ('use_cpu', 'preserve_values')
    _VALID_DISTRIBUTIONS = ('dataset', 'uniform', 'loguniform')

    def __post_init__(self) -> None:
        if self.distribution not in self._VALID_DISTRIBUTIONS:
            raise ValueError(
                f"Unknown distribution {self.distribution!r}, expected one of {self._VALID_DISTRIBUTIONS}")

    @classmethod
    def from_config(cls, config: configparser.ConfigParser, section: str) -> "SampleArgs":
        """
        Build a SampleArgs from a section of a ConfigParser.

        config.ini's [DEFAULT] section is shared by scripts across the project (dataset, completeness, RLF, ...),
        so section items are filtered down to just this class's fields before construction.

        Parameters
        ----------
        config : configparser.ConfigParser
            The parsed config file
        section : str
            The section to read arguments from

        Returns
        -------
        SampleArgs
            The parsed and validated arguments

        Raises
        ------
        ValueError
            If a required key is missing from the section, or 'distribution' is not a recognised value
        """
        field_names = {f.name for f in dataclasses.fields(cls)}
        raw = {k: v for k, v in config.items(section) if k in field_names}

        required = {f.name for f in dataclasses.fields(cls) if f.default is dataclasses.MISSING}
        missing = required - raw.keys()
        if missing:
            raise ValueError(f"Missing required config keys in section {section!r}: {sorted(missing)}")

        for field in cls._INT_FIELDS:
            raw[field] = int(raw[field])
        for field in cls._FLOAT_FIELDS:
            raw[field] = float(raw[field])
        for field in cls._BOOL_FIELDS:
            raw[field] = raw[field] == 'True'

        return cls(**raw)  # __post_init__ validates 'distribution'


def get_path_from_index(index: int,
                        subdir: str,
                        bin_size: int) -> tuple[Path, PurePath]:
    """
    Given an index, a subdirectory, and a bin size, this function returns the full path to the FITS file corresponding
    to that index, as well as the postfix path (the part of the path after the subdirectory).

    Parameters
    ----------
    index : int
        The index of the image
    subdir : str
        The subdirectory containing the FITS files
    bin_size : int
        The size of each bin

    Returns
    -------
    Path
        The full path to the FITS file corresponding to the given index
    PurePath
        The postfix path (the part of the path after the subdirectory)
    """
    lower_bound = int(math.floor((index) / bin_size) * bin_size)
    upper_bound = int(math.ceil((index + 1) / bin_size) * bin_size) - 1
    postfix = PurePath(*[f"{lower_bound}-{upper_bound}", f"image{index}.fits"])
    full_image_path = paths.images_dir(subdir) / postfix
    return full_image_path, postfix


def _existing_sample_indices(generated_subdir: str, n_samples: int) -> set[int]:
    """
    Return the set of sample indices in [0, n_samples) that already have a FITS file on disk, so a run can skip
    regenerating them.

    Parameters
    ----------
    generated_subdir : str
        The subdirectory containing the FITS files
    n_samples : int
        Total number of samples for this config; only indices in [0, n_samples) are considered

    Returns
    -------
    set[int]
        The indices in [0, n_samples) whose FITS file already exists
    """
    generated_images_dir = paths.images_dir(generated_subdir)
    if not generated_images_dir.exists():
        return set()
    analyzer = RecursiveFileAnalyzer(generated_images_dir)
    try:
        scan = analyzer.get_unwrapped_list(path=None,  # scan the whole subdir, not just a bin
                                           pattern=r'.*?image(\d+)\.fits$',
                                           numeric_range=(0, n_samples),  # only consider indices in [0, n_samples)
                                           return_nums=True)
    except ValueError:
        # get_unwrapped_list(return_nums=True) unpacks a zip of the matches, which raises when there are none (an
        # existing but empty/partial directory). That just means nothing has been generated here yet.
        return set()
    return {int(i) for i in scan.numbers}


def _get_fpeak_dist(args: SampleArgs,
                     model_sampler: sampler.Sampler,
                     pt: PowerTransform) -> Callable[[int], np.ndarray]:
    """
    Get the peak-flux sampling function for args.distribution, mapping raw values through the power transform.
    
    Parameters
    ----------
    args : SampleArgs
        The arguments controlling sampling
    model_sampler : sampler.Sampler
        The model sampler to use for 'dataset' distribution
    pt : PowerTransform
        The peak-flux transform the model was trained with, from its training record, mapping raw values to the
        transformed space
    
    Returns
    -------
    Callable[[int], np.ndarray]
        A function that takes an integer n and returns an array of n sampled peak fluxes in the transformed space
    """
    assert args.distribution in _FPEAK_DISTRIBUTIONS or args.distribution == 'dataset', \
        f"Unknown distribution {args.distribution!r}, expected one of {list(_FPEAK_DISTRIBUTIONS.keys()) + ['dataset']}"

    if args.distribution == 'dataset':
        return model_sampler.get_fpeak_model_dist(
            train_set_path=None,
            max_vals=paths.maxvals_file(args.generated_subdir))

    scipy_dist = _FPEAK_DISTRIBUTIONS[args.distribution]

    def fpeak_model_dist(n: int) -> np.ndarray:
        values = scipy_dist.rvs(args.lower_bound, args.upper_bound, size=n)
        return pt.transform(np.asarray(values))
    return fpeak_model_dist


def _context_names(record: TrainingRecord, model_name: str) -> list[str]:
    """
    The values a model is conditioned on, in the order it takes them, from its training record. Sampling prompts a
    peak flux, always, and a largest angular size, if the model takes one.

    Parameters
    ----------
    record : TrainingRecord
        The model's training record
    model_name : str
        The model's name, for the error message

    Returns
    -------
    list[str]
        The names of the values the model is conditioned on, in its context's order

    Raises
    ------
    ValueError
        If the model isn't conditioned on peak flux, or is conditioned on a value sampling doesn't prompt
    """
    names = list(record.context_transforms)
    if _PEAK_CONTEXT not in names or set(names) - {_PEAK_CONTEXT, _LAS_CONTEXT}:
        raise ValueError(f"Model {model_name!r} is conditioned on {names}, but sampling prompts {_PEAK_CONTEXT!r}, "
                         f"and {_LAS_CONTEXT!r} if the model takes it.")
    return names


def _load_sampling_model(args: SampleArgs, model_sampler: sampler.Sampler) -> torch.nn.Module:
    """
    Load the trained model once and place it on its device, so the sampling loop can reuse a single resident model.

    ``Sampler.quick_sample`` loads the model itself when passed ``model=None``, and moves it back to the CPU afterwards
    when it did the placement. Calling it per batch therefore repeats load_model -> torch.load -> ``.to(cuda)`` on every
    iteration - dozens of redundant reads of the parameter file for a single bin. This function loads the model once,
    and passes it to ``quick_sample`` with ``distribute_model=False`` so it doesn't move it back to the CPU after each
    batch.

    Parameters
    ----------
    args : SampleArgs
        The arguments controlling sampling; ``model_name`` selects the model and ``use_cpu`` suppresses GPU placement
    model_sampler : sampler.Sampler
        The sampler whose device settings the placement should match

    Returns
    -------
    torch.nn.Module
        The loaded model, placed and in eval mode, ready to be passed to ``quick_sample(model=...)``
    """
    model = model_utils.load_model(args.model_name)
    if not args.use_cpu:
        model, _ = device_utils.distribute_model(model, model_sampler.settings["n_devices"])
    model = model.eval()
    # Compile the resident model once here rather than in quick_sample: this entrypoint calls quick_sample once per batch
    # with distribute_model=False, so compiling inside quick_sample would re-trace every batch.
    if not args.use_cpu:
        model = model_utils.maybe_compile_model(model, enabled=model_sampler.settings.get("compile_model", False))
    return model


def _normalise_image(image: np.ndarray) -> np.ndarray:
    """
    Rescale image to [0, 1], clipping negative values to 0 first. Returns the image unchanged if it's constant,
    since min-max scaling is undefined (would divide by zero) in that case.
    
    Parameters
    ----------
    image : np.ndarray
        The image to normalise
    
    Returns
    -------
    np.ndarray
        The normalised image
    """
    im_max = np.max(image)
    im_min = np.min(image)
    if im_max == im_min:
        return image
    if im_min < 0:
        image = np.where(image > 0, image, 0)
    return (image - im_min) / (im_max - im_min)


def _save_generated_image(image_analyzer: ImageAnalyzer,
                          sample_index: int,
                          image: np.ndarray,
                          headers: dict[str, tuple[float, str]],
                          args: SampleArgs) -> None:
    """
    Normalise (if requested) and save a single generated image to the FITS path for exactly `sample_index`, skipping the
    write if that file already exists.

    Parameters
    ----------
    image_analyzer : ImageAnalyzer
        The image analyzer to use for saving the image
    sample_index : int
        The index to save the image at
    image : np.ndarray
        The image to save
    headers : dict[str, tuple[float, str]]
        The image's FITS headers, each a value and its comment: its prompts (see _HEADER_COMMENTS)
    args : SampleArgs
        The arguments controlling sampling, used to determine the subdirectory and bin size for saving
    """
    if not args.preserve_values:
        image = _normalise_image(image)

    # Write to exactly this index. Each worker owns a disjoint set of indices (index % total_workers == task_id), so
    # this slot belongs to this worker alone, even where two workers' indices fall in the same bin folder. 
    full_image_path, postfix = get_path_from_index(sample_index, args.generated_subdir, args.folder_size)
    
    # This check is a cheap idempotency guard: the to-do list already excludes indices present at startup, so this only
    # skips a slot a re-run of this same worker already refilled.
    if full_image_path.exists():
        return
    image_analyzer.save_image_to_fits(image, postfix, **headers)


def sample(args: SampleArgs):
    """
    A function to sample images according to the LOFAR model with certain parameters. This function can be distributed
    across multiple nodes, and it will save the generated images to disk as they are created.

    Parameters
    ----------
    args : SampleArgs
        The arguments controlling sampling
    """
    logger = get_logger(__name__, LoggingLevels.DEBUG.value)

    # What the model was trained with: the pixel transform the Sampler inverts so images are in Jy/beam, and the
    # transform fitted to each value it is conditioned on, which maps a physical prompt to the value the model takes
    record = TrainingRecord.load(args.model_name)
    context_names = _context_names(record, args.model_name)
    model_sampler = sampler.Sampler(n_samples=args.batch_size,
                                    timesteps=args.timesteps,
                                    pixel_transform=record.pixel_transform)

    # Split the work by INTERLEAVING indices rather than handing each worker a contiguous block. Worker w of W owns
    # every index i with i % W == w, then skips the ones already on disk. Any contiguous run of missing indices (e.g. a
    # whole bin left by a failed node) is spread evenly across all workers.
    du = DistributedUtils()
    n_workers = du.get_task_count()
    worker_num = du.get_task_id()
    existing = _existing_sample_indices(args.generated_subdir, args.n_samples)
    todo = [i for i in range(worker_num, args.n_samples, n_workers) if i not in existing]
    n_samples_to_generate = len(todo)
    logger.info(f'Worker {worker_num}/{n_workers}: {n_samples_to_generate} indices to generate')
    if n_samples_to_generate == 0:
        logger.info(f'Worker {worker_num}/{n_workers} has nothing to do')
        return

    # The distribution of peak-flux prompts, standardised as the model takes them
    peak_transform = record.context_transforms[_PEAK_CONTEXT]
    fpeak_model_dist = _get_fpeak_dist(args, model_sampler, peak_transform)

    # Loaded once, after the nothing-to-do early return above, and reused for every batch below
    model = _load_sampling_model(args, model_sampler)

    # Generate the samples, filling this worker's to-do indices in order
    generated = 0
    image_analyzer = ImageAnalyzer(args.generated_subdir)
    while generated < n_samples_to_generate:
        batch_size = min(args.batch_size, n_samples_to_generate - generated)
        # Each prompt, standardised as the model takes it, and the values the FITS headers record: the peak flux both
        # as the model takes it and in Jy/beam, and the LAS in arcsec
        peak_standardised = fpeak_model_dist(batch_size)
        standardised = {_PEAK_CONTEXT: peak_standardised}
        headers = {"FXSCLD": peak_standardised, "PEAKJY": peak_transform.inverse_transform(peak_standardised)}
        if _LAS_CONTEXT in context_names:
            las_physical = scipy.stats.uniform.rvs(
                _LAS_LOWER_BOUND, _LAS_UPPER_BOUND - _LAS_LOWER_BOUND, size=batch_size)
            standardised[_LAS_CONTEXT] = record.context_transforms[_LAS_CONTEXT].transform(las_physical)
            headers["LASIZE"] = las_physical
        context = np.stack([standardised[name] for name in context_names], axis=1)

        # distribute_model=False because the model is already loaded and placed - it also stops quick_sample
        # moving the model back to the CPU after each batch
        samples = model_sampler.quick_sample(f"{args.model_name}",
                                             model=model,
                                             context=torch.from_numpy(context),
                                             n_samples=batch_size,
                                             distribute_model=False)

        # Each generated image goes to its assigned index from the to-do list. generated is the base offset into todo
        # for this batch, so todo[generated + i] is index i's target slot.
        for i in range(samples.shape[0]):
            image_headers = {key: (float(values[i]), _HEADER_COMMENTS[key]) for key, values in headers.items()}
            _save_generated_image(image_analyzer, todo[generated + i], samples[i, -1, 0, :, :], image_headers, args)
        generated += batch_size
        logger.info(f'Worker {worker_num}/{n_workers} generated {generated}/{n_samples_to_generate}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",
                        help=f"Which config to use for image generation, as defined in {paths.PROGRAM_CONFIG.name}",
                        type=str)
    cli_args = parser.parse_args()

    config = configparser.ConfigParser()
    config.read(paths.PROGRAM_CONFIG)
    args = SampleArgs.from_config(config, cli_args.config)

    sample(args)
