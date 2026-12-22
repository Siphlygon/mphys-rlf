"""
This file was created by Ashley and Luna. It provides a complete application that can be used to sample images according
to the LOFAR model with certain parameters, and it provides a function that can be used to access that application
through other files. This application can be distributed across multiple nodes.
"""

import argparse
from collections.abc import Callable

import numpy as np
import scipy.stats
import torch
from astropy.io import fits

from ..model import model_utils, sampler
from ..model.training_record import TrainingRecord
from ..settings import SamplingSettings
from ..utils import device_utils, paths
from ..utils.distributed import DistributedUtils
from ..utils.logger import LoggingLevels, get_logger
from ..utils.power_transform import PowerTransform
from ..utils.recursive_file_analyzer import RecursiveFileAnalyzer

# The values a model can be conditioned on that sampling prompts, by their names in the model's context: the peak flux,
# always, and the largest angular size, if the model takes it
_PEAK_CONTEXT = "max_values_tr"
_LAS_CONTEXT = "las_values_tr"

# The sky grid each generated image is written on, as the PyBDSF stage reads it: LOFAR's 1.5 arcsec pixels
_GRID_HEADERS = {
    "CTYPE1": "RA---SIN",
    "CTYPE2": "DEC--SIN",
    "CDELT1": 1.5 * 0.00027778,
    "CDELT2": 1.5 * 0.00027778,
    "CUNIT1": "deg",
    "CUNIT2": "deg",
}

# The FITS headers each generated image records its prompts in, with their comments
_HEADER_COMMENTS = {
    "FXSCLD": "Max pixel prompt, Box-Cox transformed",
    "PEAKJY": "Peak-flux prompt from sampling (Jy/beam)",
    "LASIZE": "Largest-angular-size prompt (arcsec)",
}


def _existing_sample_indices(run: str, n_samples: int) -> set[int]:
    """
    Return the set of sample indices in [0, n_samples) that already have a FITS file on disk, so a run can skip
    regenerating them.

    Parameters
    ----------
    run : str
        The run whose images to look for
    n_samples : int
        Total number of samples in the run; only indices in [0, n_samples) are considered

    Returns
    -------
    set[int]
        The indices in [0, n_samples) whose FITS file already exists
    """
    generated_images_dir = paths.images_dir(run)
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


def _draw_between(distribution: str, lower: float, upper: float, n: int) -> np.ndarray:
    """
    Draw prompts from a distribution between two bounds.

    Parameters
    ----------
    distribution : str
        "uniform" or "loguniform"
    lower : float
        The lower bound
    upper : float
        The upper bound
    n : int
        How many prompts to draw

    Returns
    -------
    np.ndarray
        n values between lower and upper
    """
    if distribution == "uniform":
        # scipy's uniform takes the lower bound and the width
        return scipy.stats.uniform.rvs(loc=lower, scale=upper - lower, size=n)
    if distribution == "loguniform":
        return scipy.stats.loguniform.rvs(lower, upper, size=n)
    raise ValueError(f"Unknown distribution {distribution!r}, expected 'uniform' or 'loguniform'")


def _get_fpeak_dist(settings: SamplingSettings,
                    run: str,
                    model_sampler: sampler.Sampler,
                    pt: PowerTransform) -> Callable[[int], np.ndarray]:
    """
    Get the peak-flux sampling function for settings.peak_flux_distribution, mapping raw values through the power
    transform.
    
    Parameters
    ----------
    settings : SamplingSettings
        The run's sampling settings: the peak-flux distribution, and its bounds
    run : str
        The run being sampled, whose maxvals file the 'dataset' distribution reads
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
    if settings.peak_flux_distribution == 'dataset':
        return model_sampler.get_fpeak_model_dist(
            train_set_path=None,
            max_vals=paths.maxvals_file(run))

    def fpeak_model_dist(n: int) -> np.ndarray:
        values = _draw_between(settings.peak_flux_distribution, settings.peak_flux_lower_bound,
                               settings.peak_flux_upper_bound, n)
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


def _load_sampling_model(model_name: str, use_cpu: bool, model_sampler: sampler.Sampler) -> torch.nn.Module:
    """
    Load the trained model once and place it on its device, so the sampling loop can reuse a single resident model.

    ``Sampler.quick_sample`` loads the model itself when passed ``model=None``, and moves it back to the CPU afterwards
    when it did the placement. Calling it per batch therefore repeats load_model -> torch.load -> ``.to(cuda)`` on every
    iteration - dozens of redundant reads of the parameter file for a single bin. This function loads the model once,
    and passes it to ``quick_sample`` with ``distribute_model=False`` so it doesn't move it back to the CPU after each
    batch.

    Parameters
    ----------
    model_name : str
        The model to load
    use_cpu : bool
        Whether to keep the model on the CPU rather than place it on the GPUs
    model_sampler : sampler.Sampler
        The sampler whose device settings the placement should match

    Returns
    -------
    torch.nn.Module
        The loaded model, placed and in eval mode, ready to be passed to ``quick_sample(model=...)``
    """
    model = model_utils.load_model(model_name)
    if not use_cpu:
        model, _ = device_utils.distribute_model(model, model_sampler.settings["n_devices"])
    model = model.eval()
    # Compile the resident model once here rather than in quick_sample: this entrypoint calls quick_sample once per batch
    # with distribute_model=False, so compiling inside quick_sample would re-trace every batch.
    if not use_cpu:
        model = model_utils.maybe_compile_model(model, enabled=model_sampler.settings.get("compile_model", False))
    return model


def _save_generated_image(run: str,
                          sample_index: int,
                          image: np.ndarray,
                          headers: dict[str, tuple[float, str]]) -> None:
    """
    Save a single generated image, in Jy/beam, to the FITS path for exactly `sample_index` in the run, on the sky grid
    in _GRID_HEADERS, skipping the write if that file already exists.

    Parameters
    ----------
    run : str
        The run the image belongs to
    sample_index : int
        The index to save the image at
    image : np.ndarray
        The image to save
    headers : dict[str, tuple[float, str]]
        The image's FITS headers, each a value and its comment: its prompts (see _HEADER_COMMENTS)
    """
    # Write to exactly this index. Each worker owns a disjoint set of indices (index % total_workers == task_id), so
    # this slot belongs to this worker alone, even where two workers' indices fall in the same bin folder. 
    full_image_path = paths.generated_image_file(run, sample_index, create=True)
    
    # This check is a cheap idempotency guard: the to-do list already excludes indices present at startup, so this only
    # skips a slot a re-run of this same worker already refilled.
    if full_image_path.exists():
        return
    hdu = fits.PrimaryHDU(image)
    hdu.header.update(_GRID_HEADERS)
    hdu.header.update(headers)
    hdu.writeto(full_image_path)


def sample(run: str, model_name: str, batch_size: int, use_cpu: bool) -> None:
    """
    Sample a run's images from a model, with the sampling settings frozen into the run's folder, saving each image as it
    is made. It can be distributed across many nodes, each filling its share of the images the run doesn't have yet, so
    it also resumes a run that stopped partway.

    Parameters
    ----------
    run : str
        The run to sample
    model_name : str
        The model to sample from. It is recorded in the run's frozen settings when the run is first sampled, and must
        match them after that.
    batch_size : int
        How many images each device samples at once
    use_cpu : bool
        Whether to sample on the CPU rather than the GPUs
    """
    logger = get_logger(__name__, LoggingLevels.DEBUG.value)

    # What the model was trained with: the pixel transform the Sampler inverts so images are in Jy/beam, and the
    # transform fitted to each value it is conditioned on, which maps a physical prompt to the value the model takes.
    # Read before the run is frozen, so a model that can't be sampled is never recorded as the run's model.
    record = TrainingRecord.load(model_name)
    context_names = _context_names(record, model_name)
    settings = SamplingSettings.load(paths.run_dir(run), overrides={"model": model_name})
    model_sampler = sampler.Sampler(n_samples=batch_size,
                                    timesteps=settings.timesteps,
                                    pixel_transform=record.pixel_transform)

    # Split the work by INTERLEAVING indices rather than handing each worker a contiguous block. Worker w of W owns
    # every index i with i % W == w, then skips the ones already on disk. Any contiguous run of missing indices (e.g. a
    # whole bin left by a failed node) is spread evenly across all workers.
    du = DistributedUtils()
    n_workers = du.get_task_count()
    worker_num = du.get_task_id()
    existing = _existing_sample_indices(run, settings.n_samples)
    todo = [i for i in range(worker_num, settings.n_samples, n_workers) if i not in existing]
    n_samples_to_generate = len(todo)
    logger.info(f'Worker {worker_num}/{n_workers}: {n_samples_to_generate} indices to generate')
    if n_samples_to_generate == 0:
        logger.info(f'Worker {worker_num}/{n_workers} has nothing to do')
        return

    # The distribution of peak-flux prompts, standardised as the model takes them
    peak_transform = record.context_transforms[_PEAK_CONTEXT]
    fpeak_model_dist = _get_fpeak_dist(settings, run, model_sampler, peak_transform)

    # Loaded once, after the nothing-to-do early return above, and reused for every batch below
    model = _load_sampling_model(model_name, use_cpu, model_sampler)

    # Generate the samples, filling this worker's to-do indices in order
    generated = 0
    while generated < n_samples_to_generate:
        n_batch = min(batch_size, n_samples_to_generate - generated)
        # Each prompt, standardised as the model takes it, and the values the FITS headers record: the peak flux both
        # as the model takes it and in Jy/beam, and the LAS in arcsec
        peak_standardised = fpeak_model_dist(n_batch)
        standardised = {_PEAK_CONTEXT: peak_standardised}
        headers = {"FXSCLD": peak_standardised, "PEAKJY": peak_transform.inverse_transform(peak_standardised)}
        if _LAS_CONTEXT in context_names:
            las_physical = _draw_between(settings.las_distribution, settings.las_lower_bound, settings.las_upper_bound,
                                         n_batch)
            standardised[_LAS_CONTEXT] = record.context_transforms[_LAS_CONTEXT].transform(las_physical)
            headers["LASIZE"] = las_physical
        context = np.stack([standardised[name] for name in context_names], axis=1)

        # distribute_model=False because the model is already loaded and placed - it also stops quick_sample
        # moving the model back to the CPU after each batch
        samples = model_sampler.quick_sample(model_name,
                                             model=model,
                                             context=torch.from_numpy(context),
                                             n_samples=n_batch,
                                             distribute_model=False)

        # Each generated image goes to its assigned index from the to-do list. generated is the base offset into todo
        # for this batch, so todo[generated + i] is index i's target slot.
        for i in range(samples.shape[0]):
            image_headers = {key: (float(values[i]), _HEADER_COMMENTS[key]) for key, values in headers.items()}
            _save_generated_image(run, todo[generated + i], samples[i, -1, 0, :, :], image_headers)
        generated += n_batch
        logger.info(f'Worker {worker_num}/{n_workers} generated {generated}/{n_samples_to_generate}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=f"Sample a run's images from a model, with {paths.SAMPLING_CONFIG.name} frozen into the run's "
                    "folder")
    parser.add_argument("run", help="The run to sample, by its folder name (paths.run_dir)")
    parser.add_argument("--model", required=True,
                        help="The model to sample from, by its folder name (paths.model_dir). Recorded in the run when "
                             "it is first sampled; a run already sampled takes only that model.")
    parser.add_argument("--batch-size", type=int, default=80,
                        help="How many images each device samples at once (default: %(default)s)")
    parser.add_argument("--cpu", action="store_true", help="Sample on the CPU rather than the GPUs")
    cli_args = parser.parse_args()
    if cli_args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {cli_args.batch_size}")

    sample(cli_args.run, cli_args.model, cli_args.batch_size, cli_args.cpu)
