import configparser
from pathlib import Path

from indexed import IndexedOrderedDict

# Base directories for code base & storage
BASE_PARENT = Path(__file__).parent.parent.parent

# CHANGE THIS IF DESIRED:
STORAGE_PARENT = BASE_PARENT  # Alternatively: Path("/your/desired/folder")

# Main storage folders.
MODEL_PARENT = STORAGE_PARENT / "model_results"
ANALYSIS_PARENT = STORAGE_PARENT / "analysis_results"
IMG_DATA_PARENT = STORAGE_PARENT / "image_data"
FITS_PARENT = STORAGE_PARENT / "fits_images"
PYBDSF_PARENT = STORAGE_PARENT / "pybdsf"
NP_ARRAY_PARENT = STORAGE_PARENT / "nparrays"
DATASET_PARENT = STORAGE_PARENT / "datasets"

# The folder of every editable config file: the program config, the PyBDSF options, the model presets, and each
# pipeline stage's top-level settings TOML (read by diffracc/settings/)
CONFIGS_PARENT = BASE_PARENT / "diffracc/configs"

# Model configuration presets
MODEL_CONFIG_PARENT = CONFIGS_PARENT / "models"
MODEL_CONFIGS = IndexedOrderedDict({f.stem: f for f in MODEL_CONFIG_PARENT.glob("*.json")})

# Config file
PROGRAM_CONFIG = CONFIGS_PARENT / "config.ini"
config = configparser.ConfigParser()
config.read( PROGRAM_CONFIG )

# PYBDSF config
PYBDSF_CONFIG = CONFIGS_PARENT / "pybdsf.toml"

# Model Names of models to download and copy
MODEL_NAMES = ["LOFAR_model", "FIRST_model"]

# Folders for different kinds of fits image data
SUBDIRS = [config['DEFAULT']['dataset_subdir']]
SUBDIRS.extend(config[section_name]['generated_subdir'] for section_name in config.sections())
SUBDIRS.append('dr2_cutouts_download')
COLOURS = ['b', 'g', 'm', 'k', 'y', 'c']
PYBDSF_EXPORT_IMAGE_PARENT = PYBDSF_PARENT / "images"
PYBDSF_LOG_PARENT = PYBDSF_PARENT / "logs"
PYBDSF_CATALOG_PARENT = PYBDSF_PARENT / "catalogs"


# Pretrained models
PRETRAINED_PARENT = MODEL_PARENT / "pretrained"

# Train data subsets
LOFAR_SUBSETS = IndexedOrderedDict(
    {
        k: IMG_DATA_PARENT / "LOFAR" / v
        for k, v in {
            "0-clip": "0-clip.hdf5",
        }.items()
    }
)

# Folders of the DR2 files: the catalogues as downloaded, the download bookkeeping, and the files derived from the
# downloads. Each role has its own name so it can move on its own; all three share one folder.
PREPROCESSING_PARENT = DATASET_PARENT / "preprocessing"
CATALOGUE_PARENT = PREPROCESSING_PARENT
DOWNLOAD_PARENT = PREPROCESSING_PARENT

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

# The completeness fit the RLF reads when it is given none
COMPLETENESS_FIT_PATH = NP_ARRAY_PARENT / "completeness_args.json"

# CUTOUTS_PATH (the DR2 cutouts) and DATASET_PATH_H5 (the default training dataset) are defined at the bottom of this
# file, through the location functions.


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

# The name under which the DR2 cutouts stand in for a run, and the folder their files are stored under. Either name
# refers to DR2, so config.ini's DATASET_SUBDIR (the folder name) works too.
DR2 = "dr2"
_DR2_FOLDER = "dr2_cutouts_download"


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
def _run_folder(run: str) -> str:
    """
    The folder name a run's files are stored under: the run name itself, or for DR2, its cutout folder name.

    Parameters
    ----------
    run : str
        A run name, or DR2 (or its old folder name).

    Returns
    -------
    str
        The folder name.
    """
    _check_name(run, "run")
    return _DR2_FOLDER if run in {DR2, _DR2_FOLDER} else run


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
        The images folder: ``FITS_PARENT/<run>``, or for DR2 ``FITS_PARENT/dr2_cutouts_download``.
    """
    return _dir(FITS_PARENT / _run_folder(run), create)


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
        The PyBDSF output folder: ``PYBDSF_LOG_PARENT/<run>`` for logs, ``PYBDSF_CATALOG_PARENT/<run>`` for catalogs, or
        ``PYBDSF_EXPORT_IMAGE_PARENT/<run>/<kind>`` for an image type. For DR2, ``<run>`` is ``dr2_cutouts_download``.
    """
    _check_name(kind, "PyBDSF output kind")
    folder = _run_folder(run)
    if kind == "logs":
        return _dir(PYBDSF_LOG_PARENT / folder, create)
    if kind == "catalogs":
        return _dir(PYBDSF_CATALOG_PARENT / folder, create)
    return _dir(PYBDSF_EXPORT_IMAGE_PARENT / folder / kind, create)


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
        The cache folder: ``NP_ARRAY_PARENT/<run>``, or for DR2 ``NP_ARRAY_PARENT/dr2_cutouts_download``.
    """
    return _dir(NP_ARRAY_PARENT / _run_folder(run), create)


def maxvals_file(run: str, create: bool = False) -> Path:
    """
    The peak fluxes of the training set behind a run's model, which the run's peak-flux transform is fitted to. They
    cannot be rebuilt from the run's own files: ``dataset_prep.save_dataset_maxvals`` writes them from the training set.

    Parameters
    ----------
    run : str
        A run name.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The maxvals file path: ``NP_ARRAY_PARENT/<run>/maxvals.npy``.
    """
    return _file(cache_dir(run) / "maxvals.npy", create)


# ---------- DATASETS ----------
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
        The HDF5 file path: ``DATASET_PARENT/<name>.h5``.
    """
    return _file(DATASET_PARENT / f"{_check_name(name, 'dataset')}.h5", create)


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
        The dataset name: the file name without ``.h5``.
    """
    return _check_name(cast_to_path(h5).stem, "dataset")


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
        The cuts summary file path: ``DATASET_PARENT/<name>.txt``.
    """
    return _file(DATASET_PARENT / f"{_check_name(name, 'dataset')}.txt", create)


def dataset_flux_transform(name: str, create: bool = False) -> Path:
    """
    The flux transform fitted on a training dataset.

    Parameters
    ----------
    name : str
        The dataset name.
    create : bool, optional
        Make the file's folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The flux transform JSON file path: ``DATASET_PARENT/<name>_flux_transform.json``.
    """
    return _file(DATASET_PARENT / f"{_check_name(name, 'dataset')}_flux_transform.json", create)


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
        The cache folder: ``NP_ARRAY_PARENT/dr2_cutouts_download/<name>``.
    """
    return _dir(cache_dir(DR2) / _check_name(name, "dataset"), create)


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

# The default training dataset
DATASET_PATH_H5 = dataset_h5("clean_hardcastle_catalogue")
