from pathlib import Path

from indexed import IndexedOrderedDict

# Base directories for code base & storage
BASE_PARENT = Path(__file__).parent.parent.parent

# The workspace: the one folder holding every file the pipeline reads or writes, kept apart from the code.
# CHANGE THIS IF DESIRED:
STORAGE_PARENT = BASE_PARENT / "workspace"  # Alternatively: Path("/your/desired/folder")

# Main storage folders: the surveys as downloaded, the training datasets built from them, the trained models, and the
# runs (one model sampled, with everything derived from its images)
SURVEY_PARENT = STORAGE_PARENT / "surveys"
DATASET_PARENT = STORAGE_PARENT / "datasets"
MODEL_PARENT = STORAGE_PARENT / "models"
RUN_PARENT = STORAGE_PARENT / "runs"
ANALYSIS_PARENT = STORAGE_PARENT / "analysis_results"

# The name of LoTSS DR2, which code passes in place of a run name to reach DR2's cutouts and their PyBDSF outputs, and
# the folder of DR2's files
DR2 = "dr2"
DR2_PARENT = SURVEY_PARENT / DR2

# The folder of every editable config file: the model presets, and each pipeline stage's top-level settings TOML
# (read by diffracc/settings/)
CONFIGS_PARENT = BASE_PARENT / "diffracc/configs"

# Model configuration presets
MODEL_CONFIG_PARENT = CONFIGS_PARENT / "models"
MODEL_CONFIGS = IndexedOrderedDict({f.stem: f for f in MODEL_CONFIG_PARENT.glob("*.json")})

# Each pipeline stage's top-level settings, read by diffracc/settings/. Each is frozen under the same file name into the
# folder of the work that uses it, which reads its frozen copy from then on.
COSMOLOGY_CONFIG = CONFIGS_PARENT / "cosmology.toml"
PYBDSF_CONFIG = CONFIGS_PARENT / "pybdsf.toml"
COMPLETENESS_CONFIG = CONFIGS_PARENT / "completeness.toml"
RLF_CONFIG = CONFIGS_PARENT / "rlf.toml"
PREPROCESSING_CONFIG = CONFIGS_PARENT / "preprocessing.toml"
SAMPLING_CONFIG = CONFIGS_PARENT / "sampling.toml"

COLOURS = ['b', 'g', 'm', 'k', 'y', 'c']


# Pretrained models
PRETRAINED_PARENT = MODEL_PARENT / "pretrained"

# Folders of the DR2 files: the catalogues as downloaded, the download bookkeeping, and the files derived from the
# downloads that training datasets are built from
CATALOGUE_PARENT = DR2_PARENT / "catalogues"
DOWNLOAD_PARENT = DR2_PARENT / "download"
PREPROCESSING_PARENT = DATASET_PARENT / "preprocessing" / DR2

# The DR2 catalogues, as downloaded
RAW_CATALOGUE_PATH = CATALOGUE_PARENT / "combined-release-v1.2-LM_opt_mass.fits"
# The LoTSS DR2 value-added component catalogue (Hardcastle et al. 2023). Its Parent_Source column names the source each
# radio component belongs to, used to flag foreign (neighbour) contamination.
COMPONENT_CATALOGUE_PATH = CATALOGUE_PARENT / "combined-components-v1.1.fits"

# DR2 download bookkeeping: the positions of the resolved sources to fetch cutouts for, and the cutout download errors
RESOLVED_POSITIONS_PATH = DOWNLOAD_PARENT / "resolved_positions.txt"
DOWNLOAD_ERRORS_PATH = DOWNLOAD_PARENT / "download_errors.log"

# Files derived from the DR2 downloads: the source catalogue stripped to the columns the project uses, and the
# per-source cutout quality (foreign contamination and cropping) flags
STRIPPED_CATALOGUE_PATH = PREPROCESSING_PARENT / "combined-release-v1.2-LM_opt_mass_stripped.fits"
CUTOUT_QUALITY_FLAGS_PATH = PREPROCESSING_PARENT / "cutout_quality_flags.csv"

# The folder of the plots made from the DR2 catalogues. Each plot names its own file in it.
DR2_PLOTS_PARENT = DR2_PARENT / "plots"

# CUTOUTS_PATH (the DR2 cutouts) is defined at the bottom of this file, through the location functions.


def cast_to_path(path: str | Path) -> Path:
    """
    Cast a string object to a Path object.
    
    If the input is already a Path object, return it as is. If not Path or str, raise a TypeError.

    Parameters
    ----------
    path : str or Path
        The path to be cast to a Path object.

    Returns
    -------
    Path
        The path as a Path object.

    Raises
    ------
    TypeError
        If the input is not a Path or a string.
    """
    match path:
        case Path():
            return path
        case str():
            return Path(path)
        case _:
            raise TypeError(f"Expected Path or str, got {type(path)}")


def rename_files(path: Path, model_name_new: str, model_name_old: str | None = None):
    """
    Rename all files in the given directory and its subdirectories that contain the old model name to the new model name.

    Parameters
    ----------
    path : Path
        The directory containing the files to be renamed.
    model_name_new : str
        The new model name to replace the old model name.
    model_name_old : str, optional
        The old model name to be replaced, by default None.
        If None, the directory name is used as the old model name.
    """
    if model_name_old is None:
        model_name_old = path.name

    for file in path.iterdir():
        if file.is_file():
            name = file.stem.replace(model_name_old, model_name_new)
            file.rename(path / f"{name}{file.suffix}")
        elif file.is_dir():
            rename_files(file, model_name_new, model_name_old)


# ======================================================================================================================
# LOCATIONS AS FUNCTIONS
# A location that depends on a name (a run, a dataset or a model) is a function, e.g. ``images_dir(run)`` or
# ``model_dir(name)``; a fixed location is a constant above. Code asks for a location instead of joining the constants
# itself, so files and folders can be moved by changing this file alone, without touching the code that uses them.
#
# Code that writes should pass create=True: the folder (or, for a file, its folder) is then made first, with any missing
# parents. Code that writes to a constant location makes the folder itself.
# ======================================================================================================================

# DR2's cutout folder name, which configs and scripts have used to name DR2 (as DATASET_SUBDIR). A run of that name
# would be DR2's cutouts mistaken for a run, so the run functions refuse it: DR2 is named by DR2 alone.
_REFUSED_RUN_NAME = "dr2_cutouts_download"


def _check_name(name: str, what: str) -> str:
    """
    Check that a name is a single plain folder name, not empty and not a path.

    Parameters
    ----------
    name : str
        The name to check.
    what : str
        What the name is of, for the error message.

    Returns
    -------
    str
        The name, unchanged.

    Raises
    ------
    ValueError
        If the name is empty, or contains a path separator or is a relative reference like "..".
    """
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"{what} must be a plain folder name, got {name!r}")
    return name


def _dir(path: Path, create: bool) -> Path:
    """Return a folder, making it (and any missing parents) first if create is set."""
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _file(path: Path, create: bool) -> Path:
    """Return a file path, making its folder (and any missing parents) first if create is set."""
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------- RUNS (or DR2, standing in for one) ----------
def _check_run(run: str) -> str:
    """
    Check that a name is a run name or DR2: a plain folder name, and not DR2's cutout folder name.

    Parameters
    ----------
    run : str
        The name to check.

    Returns
    -------
    str
        The name, unchanged.

    Raises
    ------
    ValueError
        If the name is not a plain folder name, or is DR2's cutout folder name.
    """
    _check_name(run, "run")
    if run == _REFUSED_RUN_NAME:
        raise ValueError(f"{run!r} is DR2's cutout folder name, not a run; name DR2 as paths.DR2 ({DR2!r})")
    return run


def _run_or_dr2_dir(run: str) -> Path:
    """The folder of a run's files, or for DR2, the folder of DR2's files."""
    return DR2_PARENT if _check_run(run) == DR2 else run_dir(run)


def run_dir(run: str, create: bool = False) -> Path:
    """
    A run's folder: the images sampled from one model, and everything derived from them.

    Parameters
    ----------
    run : str
        A run name. DR2 is not a run.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The run folder: ``RUN_PARENT/<run>``.

    Raises
    ------
    ValueError
        If run is DR2, DR2's cutout folder name, or not a plain folder name.
    """
    if _check_run(run) == DR2:
        raise ValueError(f"DR2 is not a run; its files are in DR2_PARENT ({DR2_PARENT})")
    return _dir(RUN_PARENT / run, create)


def images_dir(run: str, create: bool = False) -> Path:
    """
    The folder of a run's sampled FITS images, or for DR2, the DR2 cutouts.

    Parameters
    ----------
    run : str
        A run name, or DR2.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The images folder: ``RUN_PARENT/<run>/images``, or for DR2 ``DR2_PARENT/cutouts``.
    """
    folder = DR2_PARENT / "cutouts" if _check_run(run) == DR2 else run_dir(run) / "images"
    return _dir(folder, create)


# How many images each folder of an images folder holds, by index, so no one folder holds them all: a run's sampled
# images, and DR2's downloaded cutouts
IMAGE_BIN_SIZE = 10000


def _image_bin(index: int) -> str:
    """The name of the folder of an images folder that an image of this index sits in, e.g. "0-9999" for index 42."""
    first = index // IMAGE_BIN_SIZE * IMAGE_BIN_SIZE
    return f"{first}-{first + IMAGE_BIN_SIZE - 1}"


def generated_image_file(run: str, index: int, create: bool = False) -> Path:
    """
    One sampled image of a run, in the folder of the IMAGE_BIN_SIZE indices it falls among.

    Parameters
    ----------
    run : str
        A run name. DR2 is not a run: its images are downloaded cutouts, not sampled.
    index : int
        The image's index in the run, from 0.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The image path: ``RUN_PARENT/<run>/images/<first>-<last>/image<index>.fits``, where first and last are the
        indices the folder holds, e.g. ``0-9999/image42.fits``.

    Raises
    ------
    ValueError
        If run is DR2, DR2's cutout folder name, or not a plain folder name.
    """
    if _check_run(run) == DR2:
        raise ValueError(f"DR2's images are downloaded cutouts, not sampled; they are in {images_dir(DR2)}")
    return _file(images_dir(run) / _image_bin(index) / f"image{index}.fits", create)


def cutout_file(index: int, create: bool = False) -> Path:
    """
    One DR2 cutout, as downloaded, in the folder of the IMAGE_BIN_SIZE indices it falls among. A cutout's index is its
    source's order among the resolved sources of the DR2 catalogue.

    Parameters
    ----------
    index : int
        The cutout's index, from 0.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The cutout path: ``DR2_PARENT/cutouts/<first>-<last>/cutout<index>.fits``, where first and last are the indices
        the folder holds, e.g. ``0-9999/cutout42.fits``.
    """
    return _file(images_dir(DR2) / _image_bin(index) / f"cutout{index}.fits", create)


def pybdsf_root(run: str, create: bool = False) -> Path:
    """
    The folder of a run's PyBDSF files, or DR2's: the PyBDSF settings frozen for it, and a folder per kind of output.

    Parameters
    ----------
    run : str
        A run name, or DR2.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The PyBDSF folder: ``RUN_PARENT/<run>/pybdsf``, or for DR2 ``DR2_PARENT/pybdsf``.
    """
    return _dir(_run_or_dr2_dir(run) / "pybdsf", create)


def pybdsf_dir(run: str, kind: str, create: bool = False) -> Path:
    """
    The folder of one kind of PyBDSF output for a run, or for DR2.

    Parameters
    ----------
    run : str
        A run name, or DR2.
    kind : str
        "logs", "catalogs", or an exported PyBDSF image type such as "gaus_model" or "gaus_resid".
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The PyBDSF output folder: ``RUN_PARENT/<run>/pybdsf/<kind>``, or for DR2 ``DR2_PARENT/pybdsf/<kind>``.
    """
    _check_name(kind, "PyBDSF output kind")
    return _dir(pybdsf_root(run) / kind, create)


# The kinds of completeness estimated for a run: binned by flux alone, or by flux and size
COMPLETENESS_KINDS = ("flux", "size")


def completeness_dir(run: str, kind: str, create: bool = False) -> Path:
    """
    The folder of one kind of completeness estimated for a run: the completeness settings frozen for it, and the results
    they produced.

    Parameters
    ----------
    run : str
        A run name. DR2 is not a run: completeness is estimated from generated images only.
    kind : str
        "flux" (completeness binned by flux) or "size" (binned by flux and size).
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The completeness folder: ``RUN_PARENT/<run>/completeness/<kind>``.

    Raises
    ------
    ValueError
        If kind is not one of the kinds of completeness, or run is DR2, DR2's cutout folder name, or not a plain
        folder name.
    """
    if kind not in COMPLETENESS_KINDS:
        raise ValueError(f"completeness kind must be one of {COMPLETENESS_KINDS}, got {kind!r}")
    return _dir(run_dir(run) / "completeness" / kind, create)


def _completeness_results_dir(run: str, kind: str, size_bin: tuple[float, float] | None) -> Path:
    """The folder of one completeness curve's results: the completeness folder, or a size bin's folder inside it."""
    folder = completeness_dir(run, kind)
    return folder if size_bin is None else folder / f"{size_bin[0]:g}-{size_bin[1]:g}arcsec"


def completeness_fit_file(run: str, kind: str, create: bool = False,
                          size_bin: tuple[float, float] | None = None) -> Path:
    """
    The function fitted to a completeness curve, as a self-describing record (see ``completeness_io``), which the RLF
    reads.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        "flux" or "size" (see completeness_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.
    size_bin : tuple[float, float] | None, optional
        The size bin the file is for, by its lower and upper edges in arcsec, by default None (all sizes together).

    Returns
    -------
    Path
        ``<completeness folder>/fit.json``, or ``<completeness folder>/<low>-<high>arcsec/fit.json`` for a size bin.
    """
    return _file(_completeness_results_dir(run, kind, size_bin) / "fit.json", create)


def completeness_binned_file(run: str, kind: str, create: bool = False,
                             size_bin: tuple[float, float] | None = None) -> Path:
    """
    The completeness measured in each flux bin, with its error, as a tab-separated table.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        "flux" or "size" (see completeness_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.
    size_bin : tuple[float, float] | None, optional
        The size bin the file is for, by its lower and upper edges in arcsec, by default None (all sizes together).

    Returns
    -------
    Path
        ``<completeness folder>/binned.tsv``, or ``<completeness folder>/<low>-<high>arcsec/binned.tsv`` for a size bin.
    """
    return _file(_completeness_results_dir(run, kind, size_bin) / "binned.tsv", create)


def completeness_mocks_file(run: str, kind: str, create: bool = False,
                            size_bin: tuple[float, float] | None = None) -> Path:
    """
    Every mock source a completeness estimate made, by its flux and whether it was detected, as a tab-separated table.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        "flux" or "size" (see completeness_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.
    size_bin : tuple[float, float] | None, optional
        The size bin the file is for, by its lower and upper edges in arcsec, by default None (all sizes together).

    Returns
    -------
    Path
        ``<completeness folder>/mocks.tsv``, or ``<completeness folder>/<low>-<high>arcsec/mocks.tsv`` for a size bin.
    """
    return _file(_completeness_results_dir(run, kind, size_bin) / "mocks.tsv", create)


def completeness_plot_file(run: str, kind: str, create: bool = False) -> Path:
    """
    The plot of a completeness curve and the function fitted to it.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        "flux" or "size" (see completeness_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        ``<completeness folder>/plots/completeness.png``.
    """
    return _file(completeness_dir(run, kind) / "plots" / "completeness.png", create)


def rlf_dir(run: str, kind: str, create: bool = False) -> Path:
    """
    The folder of the RLF corrected by one kind of completeness estimated for a run: the RLF and cosmology settings
    frozen for it, and the results they produced.

    Parameters
    ----------
    run : str
        A run name. DR2 is not a run, and has no completeness to correct an RLF by.
    kind : str
        The kind of completeness the RLF is corrected by (see completeness_dir): "flux" or "size".
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The RLF folder: ``RUN_PARENT/<run>/rlf/<kind>``.

    Raises
    ------
    ValueError
        If kind is not one of the kinds of completeness, or run is DR2, DR2's cutout folder name, or not a plain
        folder name.
    """
    if kind not in COMPLETENESS_KINDS:
        raise ValueError(f"completeness kind must be one of {COMPLETENESS_KINDS}, got {kind!r}")
    return _dir(run_dir(run) / "rlf" / kind, create)


def rlf_file(run: str, kind: str, create: bool = False) -> Path:
    """
    The RLF itself: phi, its errors, the source counts and the fitted double power law, per redshift and luminosity
    bin, by each estimate made.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        The kind of completeness the RLF is corrected by (see rlf_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        ``<RLF folder>/rlf.json``.
    """
    return _file(rlf_dir(run, kind) / "rlf.json", create)


def rlf_plot_file(run: str, kind: str, create: bool = False) -> Path:
    """
    The plot of an RLF, by both the Page & Carrera (2000) and the 1/Vmax estimates.

    Parameters
    ----------
    run : str
        A run name.
    kind : str
        The kind of completeness the RLF is corrected by (see rlf_dir).
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        ``<RLF folder>/plots/rlfs.png``.
    """
    return _file(rlf_dir(run, kind) / "plots" / "rlfs.png", create)


def cache_dir(run: str, create: bool = False) -> Path:
    """
    The folder of a run's cached arrays, or DR2's (safe to delete; rebuilt on demand).

    Parameters
    ----------
    run : str
        A run name, or DR2.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The cache folder: ``RUN_PARENT/<run>/cache``, or for DR2 ``DR2_PARENT/cache``.
    """
    return _dir(_run_or_dr2_dir(run) / "cache", create)


def run_plots_dir(run: str, create: bool = False) -> Path:
    """
    The folder of the plots made from a run's images and their PyBDSF outputs, alone or beside a training dataset's
    DR2 cutouts. Each plot names its own file in it. The completeness and RLF plots are in their own folders
    (completeness_plot_file, rlf_plot_file).

    Parameters
    ----------
    run : str
        A run name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The plots folder: ``RUN_PARENT/<run>/plots``.
    """
    return _dir(run_dir(run) / "plots", create)


# ---------- DATASETS ----------
def dataset_dir(name: str, create: bool = False) -> Path:
    """
    A training dataset's folder: its HDF5 file, its cuts summary, the preprocessing and cosmology settings frozen for
    it, its pixel transform, its plots and its cache.

    Parameters
    ----------
    name : str
        The dataset name, e.g. "snr5_peak500_inclusive_clean".
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The dataset folder: ``DATASET_PARENT/<name>``.
    """
    return _dir(DATASET_PARENT / _check_name(name, "dataset"), create)


def dataset_h5(name: str, create: bool = False) -> Path:
    """
    A training dataset's HDF5 file.

    Parameters
    ----------
    name : str
        The dataset name, e.g. "snr5_peak500_inclusive_clean".
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The HDF5 file path: ``DATASET_PARENT/<name>/dataset.h5``.
    """
    return _file(dataset_dir(name) / "dataset.h5", create)


def dataset_name(h5: str | Path) -> str:
    """
    The name of the dataset an HDF5 file belongs to: the inverse of ``dataset_h5``, for code given a dataset's file
    rather than its name.

    Parameters
    ----------
    h5 : str or Path
        A dataset's HDF5 file, as ``dataset_h5`` gives it.

    Returns
    -------
    str
        The dataset name: the name of the file's folder.

    Raises
    ------
    ValueError
        If the file is not named as ``dataset_h5`` names it, so its folder does not name a dataset.
    """
    h5 = cast_to_path(h5)
    if h5.name != "dataset.h5":
        raise ValueError(f"{h5} is not a dataset's HDF5 file: a dataset's file is dataset.h5 in the dataset's folder, "
                         "paths.dataset_h5(name)")
    return _check_name(h5.parent.name, "dataset")


def dataset_cuts(name: str, create: bool = False) -> Path:
    """
    A training dataset's summary of how many sources each cut removed.

    Parameters
    ----------
    name : str
        The dataset name.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The cuts summary file path: ``DATASET_PARENT/<name>/cuts.txt``.
    """
    return _file(dataset_dir(name) / "cuts.txt", create)


def dataset_pixel_transform(name: str, create: bool = False) -> Path:
    """
    The pixel transform fitted on a training dataset.

    Parameters
    ----------
    name : str
        The dataset name.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The pixel transform JSON file path: ``DATASET_PARENT/<name>/pixel_transform.json``.
    """
    return _file(dataset_dir(name) / "pixel_transform.json", create)


def dataset_plots_dir(name: str, create: bool = False) -> Path:
    """
    The folder of the plots made from a training dataset alone. Each plot names its own file in it.

    Parameters
    ----------
    name : str
        The dataset name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The plots folder: ``DATASET_PARENT/<name>/plots``.
    """
    return _dir(dataset_dir(name) / "plots", create)


def dataset_cache_dir(name: str, create: bool = False) -> Path:
    """
    The folder of a training dataset's cached arrays: its images and catalogue values with the DR2 PyBDSF outputs of
    the same sources (safe to delete; rebuilt on demand).

    Parameters
    ----------
    name : str
        The dataset name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The cache folder: ``DATASET_PARENT/<name>/cache``.
    """
    return _dir(dataset_dir(name) / "cache", create)


# ---------- MODELS ----------
def model_dir(name: str, create: bool = False) -> Path:
    """
    A trained model's folder. Every file in it has a fixed name, so renaming the folder renames the model.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The model folder: ``MODEL_PARENT/<name>``.
    """
    return _dir(MODEL_PARENT / _check_name(name, "model"), create)


def model_config_file(name: str, create: bool = False) -> Path:
    """
    A trained model's config, as written by training.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The config file path: ``MODEL_PARENT/<name>/config.json``.
    """
    return _file(model_dir(name) / "config.json", create)


def model_parameters_file(name: str, create: bool = False) -> Path:
    """
    A trained model's main checkpoint: the latest model, EMA model and optimizer states, overwritten as training runs.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The checkpoint path: ``MODEL_PARENT/<name>/parameters.pt``.
    """
    return _file(model_dir(name) / "parameters.pt", create)


def model_snapshots_dir(name: str, create: bool = False) -> Path:
    """
    The folder of a trained model's snapshots, the checkpoints kept at fixed iterations.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The snapshots folder: ``MODEL_PARENT/<name>/snapshots``.
    """
    return _dir(model_dir(name) / "snapshots", create)


def model_convergence_dir(name: str, create: bool = False) -> Path:
    """
    The folder of a trained model's convergence check: its chosen snapshots sampled and evaluated against its held-out
    images (``scripts.snapshot_convergence_sweep``), which names its own files in it.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The convergence folder: ``MODEL_PARENT/<name>/convergence``.
    """
    return _dir(model_dir(name) / "convergence", create)


def model_split_file(name: str, create: bool = False) -> Path:
    """
    The train/validation split a model was trained on, recorded so evaluation can reuse the exact held-out set.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The split file path: ``MODEL_PARENT/<name>/split.npz``.
    """
    return _file(model_dir(name) / "split.npz", create)


def model_training_file(name: str, create: bool = False) -> Path:
    """
    The record of what a model was trained on and the transforms fitted to it (see ``model.training_record``), which
    sampling reads to prompt the model and to return its images in physical units.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The training record path: ``MODEL_PARENT/<name>/training.json``.
    """
    return _file(model_dir(name) / "training.json", create)


def model_train_losses_file(name: str, create: bool = False) -> Path:
    """
    A trained model's training losses, one row per logged iteration, appended to as training runs.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The training losses file path: ``MODEL_PARENT/<name>/losses_train.csv``.
    """
    return _file(model_dir(name) / "losses_train.csv", create)


def model_val_losses_file(name: str, create: bool = False) -> Path:
    """
    A trained model's validation losses (model and EMA model), one row per validation, appended to as training runs.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The validation losses file path: ``MODEL_PARENT/<name>/losses_val.csv``.
    """
    return _file(model_dir(name) / "losses_val.csv", create)


def model_training_log_file(name: str, create: bool = False) -> Path:
    """
    A trained model's training log, appended to by every run that trains or resumes the model.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The training log path: ``MODEL_PARENT/<name>/training_log.log``.
    """
    return _file(model_dir(name) / "training_log.log", create)


def model_power_ema_file(name: str, create: bool = False) -> Path:
    """
    A trained model's power-EMA checkpoint, one of the output files training checks for before it overwrites a model.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The power-EMA checkpoint path: ``MODEL_PARENT/<name>/power_ema.pt``.
    """
    return _file(model_dir(name) / "power_ema.pt", create)


def model_power_ema_dir(name: str, create: bool = False) -> Path:
    """
    The folder of a trained model's power-EMA snapshots, the power-EMA models kept at fixed iterations.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The power-EMA snapshots folder: ``MODEL_PARENT/<name>/power_ema``.
    """
    return _dir(model_dir(name) / "power_ema", create)


def model_wandb_run_id_file(name: str, create: bool = False) -> Path:
    """
    The record of a trained model's Weights & Biases run id, so that resuming the model's training reattaches to the
    same wandb run.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the model folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The run id file path: ``MODEL_PARENT/<name>/wandb_run_id.txt``.
    """
    return _file(model_dir(name) / "wandb_run_id.txt", create)


# ======================================================================================================================
# FIXED LOCATIONS DEFINED THROUGH THE FUNCTIONS ABOVE
# Each is one case of a function's rule, so that rule stays written in one place.
# ======================================================================================================================

# The DR2 cutouts, as downloaded
CUTOUTS_PATH = images_dir(DR2)
