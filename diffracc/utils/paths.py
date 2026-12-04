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

MAXVALS = "maxvals.npy"

# Model configuration presets
MODEL_CONFIG_PARENT = BASE_PARENT / "diffracc/model/configs"
MODEL_CONFIGS = IndexedOrderedDict({f.stem: f for f in MODEL_CONFIG_PARENT.glob("*.json")})

# Config file
PROGRAM_CONFIG = BASE_PARENT / "diffracc/config.ini"
config = configparser.ConfigParser()
config.read( PROGRAM_CONFIG )

# PYBDSF config
PYBDSF_CONFIG = BASE_PARENT / "diffracc/analysis/pybdsf_config.toml"

# Each pipeline stage's top-level (editable) settings TOML, read by diffracc/settings/
CONFIGS_PARENT = BASE_PARENT / "diffracc/configs"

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

# Paths for the training datasets/processing
PREPROCESSING_PARENT = DATASET_PARENT / "preprocessing"

# Paths for the different catalogue files
STRIPPED_CATALOGUE_PATH = PREPROCESSING_PARENT / "combined-release-v1.2-LM_opt_mass_stripped.fits"
RAW_CATALOGUE_PATH = PREPROCESSING_PARENT / "combined-release-v1.2-LM_opt_mass.fits"
# The LoTSS DR2 value-added component catalogue (Hardcastle et al. 2023). Its Parent_Source column names the source each
# radio component belongs to, used to flag foreign (neighbour) contamination.
COMPONENT_CATALOGUE_PATH = PREPROCESSING_PARENT / "combined-components-v1.1.fits"

CUTOUTS_PATH = FITS_PARENT / "dr2_cutouts_download"

DATASET_PATH_H5 = DATASET_PARENT / "clean_hardcastle_catalogue.h5"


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
# Code asks for a location, e.g. ``images_dir(run)`` or ``model_dir(name)``, instead of joining the constants above
# itself. For now every function returns the location that data has today, so moving callers onto them changes nothing.
# Once every caller goes through here, switching to the new workspace layout (surveys/, datasets/, models/, runs/) is a
# change to these functions, plus moving the data.
#
# Code that writes should pass create=True: the folder (or, for a file, its folder) is then made first, with any missing
# parents.
# ======================================================================================================================

# The name under which the DR2 cutouts stand in for a run, and the folder name their files use today. Either name refers
# to DR2, so callers still passing config.ini's DATASET_SUBDIR keep working.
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
    The folder name a run's files use today: the run name itself, or for DR2, its cutout folder name.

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
        The images folder.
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
        The PyBDSF output folder.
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
        The cache folder.
    """
    return _dir(NP_ARRAY_PARENT / _run_folder(run), create)


# ---------- DR2 (the survey's downloads and the files made from them) ----------
def catalogue_dir(create: bool = False) -> Path:
    """
    The folder of the DR2 catalogues, as downloaded.

    Parameters
    ----------
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The catalogue folder.
    """
    return _dir(PREPROCESSING_PARENT, create)


def download_dir(create: bool = False) -> Path:
    """
    The folder of the DR2 download bookkeeping (positions to fetch, download errors).

    Parameters
    ----------
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The download folder.
    """
    return _dir(PREPROCESSING_PARENT, create)


def preprocessing_dir(create: bool = False) -> Path:
    """
    The folder of files derived from the DR2 downloads (e.g. the stripped catalogue, cutout quality flags).

    Parameters
    ----------
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The preprocessing folder.
    """
    return _dir(PREPROCESSING_PARENT, create)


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
        The HDF5 file path.
    """
    return _file(DATASET_PARENT / f"{_check_name(name, 'dataset')}.h5", create)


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
        The cuts summary file path.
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
        The flux transform JSON file path.
    """
    return _file(DATASET_PARENT / f"{_check_name(name, 'dataset')}_flux_transform.json", create)


# ---------- MODELS ----------
def model_dir(name: str, create: bool = False) -> Path:
    """
    A trained model's folder.

    Parameters
    ----------
    name : str
        The model name.
    create : bool, optional
        Make the folder first if it does not exist, by default False.

    Returns
    -------
    Path
        The model folder.
    """
    return _dir(MODEL_PARENT / _check_name(name, "model"), create)
