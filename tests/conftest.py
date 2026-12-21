"""
Shared pytest fixtures for the diffracc test suite.

Several classes in diffracc read a live config.ini and other on-disk files at construction time. Rather than depend on
the real program config, paths.PROGRAM_CONFIG (which is tuned for full-scale runs - e.g. N_MC_PTS = 100000 - and would
make unit tests slow), these fixtures write small temp files and monkeypatch diffracc.utils.paths so the code under test
believes it's reading the real thing.
"""
import dataclasses
import itertools

import astropy.cosmology
import matplotlib
import numpy as np
import pytest
import tomli_w

# Force a non-interactive backend before any test creates a figure. matplotlib's default backend resolution picks
# TkAgg whenever tkinter is importable, without verifying its Tcl/Tk data files actually work - on a broken Tcl/Tk
# install (as on this machine) that resolves "successfully" at import time but hard-crashes with TclError the
# moment a figure is actually created, rather than falling back gracefully.
matplotlib.use("Agg")

from diffracc.settings.completeness import CompletenessSettings
from diffracc.settings.cosmology import CosmologySettings
from diffracc.settings.preprocessing import PreprocessingSettings
from diffracc.settings.pybdsf import PyBDSFSettings
from diffracc.settings.rlf import RLFSettings
from diffracc.utils import paths


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    """
    Some plotting functions (e.g. diffracc.plotting.model_vs_peak) call plt.scatter()/plt.plot() directly rather
    than creating their own Figure, so they draw onto whatever pyplot considers the "current" figure - which, left
    unclosed, persists across tests via matplotlib's global figure stack. Force a clean canvas before and after
    every test so one test's plotted data can never leak into another's.
    """
    import matplotlib.pyplot as plt
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _reset_numpy_error_state():
    """
    numpy.seterr is global, process-wide, mutable state - some third-party import or call somewhere in the dependency
    chain (astropy/scipy internals are common offenders) can leave divide/invalid set to 'raise' instead of numpy's
    default 'warn', which then makes an unrelated test's ordinary `x / 0` raise FloatingPointError instead of just
    warning. This can happen as early as module collection (e.g. an `import astropy.stats` that runs once before any
    test), so snapshotting "current" state and restoring it isn't enough - that just preserves whatever bad state was
    already ambient. Force numpy's real default explicitly before and after every test instead.
    """
    np.seterr(all="warn")
    yield
    np.seterr(all="warn")


@pytest.fixture
def cosmology_settings() -> CosmologySettings:
    """
    A fixed cosmology for reuse across tests. Its non-zero Tcmb0 adds a radiation term, so astropy takes its numerically
    integrated distance path (see test_agn_selection).
    """
    return CosmologySettings(h=0.70, Tcmb0=2.725, Om0=0.3, alpha=0.7)


@pytest.fixture
def flat_lcdm_cosmo(cosmology_settings) -> astropy.cosmology.FlatLambdaCDM:
    """The test cosmology as an astropy object."""
    return cosmology_settings.to_astropy()


@pytest.fixture
def cosmology_toml(workspace, cosmology_settings, monkeypatch):
    """
    Write the test cosmology as the temporary repo's top-level cosmology.toml, point paths.COSMOLOGY_CONFIG and
    CosmologySettings (which keeps the path it was defined with) at it, and return its path.
    """
    path = paths.CONFIGS_PARENT / paths.COSMOLOGY_CONFIG.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(dataclasses.asdict(cosmology_settings)), encoding="utf-8")
    monkeypatch.setattr(paths, "COSMOLOGY_CONFIG", path)
    monkeypatch.setattr(CosmologySettings, "TOP_LEVEL", path)
    return path


@pytest.fixture
def pybdsf_options() -> dict:
    """A small set of valid PyBDSF options, including a switched group (atrous_do) with an option in it."""
    return {"thresh_isl": 4.0, "thresh_pix": 5.0, "atrous_do": True, "atrous_jmax": 4}


@pytest.fixture
def pybdsf_toml(workspace, pybdsf_options, monkeypatch):
    """
    Write the test PyBDSF options as the temporary repo's top-level pybdsf.toml, point paths.PYBDSF_CONFIG and
    PyBDSFSettings (which keeps the path it was defined with) at it, and return its path.
    """
    path = paths.CONFIGS_PARENT / paths.PYBDSF_CONFIG.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(pybdsf_options), encoding="utf-8")
    monkeypatch.setattr(paths, "PYBDSF_CONFIG", path)
    monkeypatch.setattr(PyBDSFSettings, "TOP_LEVEL", path)
    return path


@pytest.fixture
def rlf_settings() -> RLFSettings:
    """
    Small RLF settings for reuse across tests: two redshift bins over 0.01-1.0, 8 luminosity bins over 1e21-1e29 W/Hz,
    and few Monte Carlo points, so the estimates run fast.
    """
    return RLFSettings(z_edges=(0.01, 0.5, 1.0), n_lum_bins=8, min_log_lum=21.0, max_log_lum=29.0, n_interp_pts=1000,
                       n_mc_pts_pc=20000, n_mc_pts_vmax=2000, unresolved_completeness="shimwell",
                       survey_area_deg2=5700.0)


@pytest.fixture
def rlf_toml(workspace, rlf_settings, monkeypatch):
    """
    Write the test RLF settings as the temporary repo's top-level rlf.toml, point paths.RLF_CONFIG and RLFSettings
    (which keeps the path it was defined with) at it, and return its path.
    """
    path = paths.CONFIGS_PARENT / paths.RLF_CONFIG.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(dataclasses.asdict(rlf_settings)), encoding="utf-8")
    monkeypatch.setattr(paths, "RLF_CONFIG", path)
    monkeypatch.setattr(RLFSettings, "TOP_LEVEL", path)
    return path


@pytest.fixture
def completeness_args_path(tmp_path):
    """
    Write a temp self-describing completeness fit (JSON) and return its path.

    A 4-parameter `sigmoid` fitted against log10(mJy) with x0=0 (i.e. 1 mJy), k=5 (fairly sharp transition), a=1, b=0
    -> a completeness curve rising from 0 to 1 around 1 mJy, a realistic-shaped stand-in for the real fitted values.
    The function and x-axis are recorded alongside the parameters, matching the contract RLF now loads through
    completeness_io.read_completeness_fit.
    """
    from diffracc.completeness.completeness_io import CompletenessFit, write_completeness_fit

    args_path = tmp_path / "completeness_args_sigmoid.json"
    write_completeness_fit(args_path, CompletenessFit(
        function_name="sigmoid",
        x_space="log10_mJy",
        popt=np.array([0.0, 5.0, 1.0, 0.0]),
        param_names=["x0", "k", "a", "b"],
        provenance="test fixture",
    ))
    return args_path


@pytest.fixture
def rlf_factory(completeness_args_path, cosmology_settings, rlf_settings):
    """
    Returns a factory function that builds an RLF instance with the test cosmology, RLF settings and completeness fit,
    so tests only need to supply the source arrays (and any RLF.__init__ kwarg overrides) that matter for what they're
    checking.
    """
    from diffracc.rlf.rlf import RLF

    def _make_rlf(fluxes: np.ndarray,
                 redshifts: np.ndarray,
                 luminosities: np.ndarray,
                 resolved: np.ndarray,
                 **kwargs) -> RLF:
        kwargs.setdefault("completeness_path", completeness_args_path)
        kwargs.setdefault("cosmology", cosmology_settings)
        kwargs.setdefault("settings", rlf_settings)
        return RLF(fluxes, redshifts, luminosities, resolved, **kwargs)

    return _make_rlf


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """
    Point every location that the location functions in diffracc/utils/paths.py read at a fresh temporary repo folder,
    laid out the way paths.py lays out the real one (the storage root is the repo's workspace/ folder), and return the
    storage root. Code that reaches files through those functions then never touches real files.
    """
    repo = tmp_path / "repo"
    root = repo / "workspace"
    locations = {
        "BASE_PARENT": repo,
        "CONFIGS_PARENT": repo / "diffracc" / "configs",
        "STORAGE_PARENT": root,
        "SURVEY_PARENT": root / "surveys",
        "DR2_PARENT": root / "surveys" / "dr2",
        "DATASET_PARENT": root / "datasets",
        "PREPROCESSING_PARENT": root / "datasets" / "preprocessing" / "dr2",
        "MODEL_PARENT": root / "models",
        "RUN_PARENT": root / "runs",
    }
    for name, location in locations.items():
        monkeypatch.setattr(paths, name, location)
    return root


@pytest.fixture
def completeness_config_path(tmp_path):
    """
    Write a minimal config.ini [DEFAULT] section naming the run (GENERATED_SUBDIR, "completeness_run") and DR2
    (DATASET_SUBDIR) whose images CompletenessEstimator uses, and return its path.
    """
    config_path = tmp_path / "completeness_config.ini"
    config_path.write_text(
        "[DEFAULT]\n"
        "GENERATED_SUBDIR = completeness_run\n"
        f"DATASET_SUBDIR = {paths.DR2}\n",
        encoding="utf-8",
    )
    return config_path


@pytest.fixture
def completeness_settings() -> CompletenessSettings:
    """Small completeness settings for reuse across tests: 3 noise patches per image, and 5 flux bins over 0.1-10 mJy."""
    return CompletenessSettings(sigma_threshold=5.0, n_noise_patches=3, rms_kept_fraction=0.95, n_flux_bins=5,
                                min_log_flux=-1.0, max_log_flux=1.0)


@pytest.fixture
def completeness_toml(workspace, completeness_settings, monkeypatch):
    """
    Write the test completeness settings as the temporary repo's top-level completeness.toml, point
    paths.COMPLETENESS_CONFIG and CompletenessSettings (which keeps the path it was defined with) at it, and return its
    path.
    """
    path = paths.CONFIGS_PARENT / paths.COMPLETENESS_CONFIG.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(dataclasses.asdict(completeness_settings)), encoding="utf-8")
    monkeypatch.setattr(paths, "COMPLETENESS_CONFIG", path)
    monkeypatch.setattr(CompletenessSettings, "TOP_LEVEL", path)
    return path


class _FakeRMSDistribution:
    """
    Stand-in for diffracc.data.catalogue_distributions.RMSDistribution that skips loading the real Hardcastle
    catalogue entirely - CompletenessEstimator only ever calls .sample(), so that's all this needs to provide.
    """
    def __init__(self, rms: float = 95e-3):
        self.rms = rms

    def sample(self, size: int = 1) -> float:
        return self.rms


@pytest.fixture
def fake_rms_distribution(monkeypatch):
    """Returns a factory to monkeypatch RMSDistribution in a given module with a fixed-RMS fake."""
    def _patch(module, rms: float = 95e-3):
        monkeypatch.setattr(module, "RMSDistribution", lambda *args, **kwargs: _FakeRMSDistribution(rms))
    return _patch


@pytest.fixture
def completeness_estimator_factory(monkeypatch, completeness_config_path, completeness_toml, fake_rms_distribution):
    """
    Returns a factory function that builds a CompletenessEstimator with override_data=True (skipping
    ImageDataArrays entirely) against the temp config, the test completeness settings (frozen into the temporary
    workspace) and a fake RMSDistribution, so tests never touch the real dataset, catalogue or workspace.
    """
    from diffracc.completeness import completeness_estimator as ce_module

    monkeypatch.setattr(paths, "PROGRAM_CONFIG", completeness_config_path)
    fake_rms_distribution(ce_module)

    def _make(config_str: str = "DEFAULT", **kwargs) -> "ce_module.CompletenessEstimator":
        kwargs.setdefault("override_data", True)
        return ce_module.CompletenessEstimator(config_str, **kwargs)

    return _make


@pytest.fixture
def preprocessing_settings() -> PreprocessingSettings:
    """
    The default cuts for reuse across tests: S/N of at least 5, peak flux of at most 500 mJy/beam, the inclusive RLAGN
    selection, and both cutout-quality drops at 5 sigma.
    """
    return PreprocessingSettings(snr_threshold=5.0, peak_flux_threshold=500.0, selection="rlagn_inclusive",
                                 drop_foreign_contaminated=True, foreign_sigma_threshold=5.0, drop_cropped=True)


@pytest.fixture
def preprocessing_toml(workspace, preprocessing_settings, monkeypatch):
    """
    Write the test cuts as the temporary repo's top-level preprocessing.toml, point paths.PREPROCESSING_CONFIG and
    PreprocessingSettings (which keeps the path it was defined with) at it, and return its path.
    """
    path = paths.CONFIGS_PARENT / paths.PREPROCESSING_CONFIG.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(dataclasses.asdict(preprocessing_settings)), encoding="utf-8")
    monkeypatch.setattr(paths, "PREPROCESSING_CONFIG", path)
    monkeypatch.setattr(PreprocessingSettings, "TOP_LEVEL", path)
    return path


@pytest.fixture
def cutout_preprocessor_factory(workspace, cosmology_toml, preprocessing_toml):
    """
    Returns a factory function that builds a CutoutPreprocessor for a dataset in the temporary workspace, with the test
    cosmology and the test cuts, changing any cuts given. Changed cuts are frozen into the dataset's folder as
    overrides, as they would be on a dataset's first build, so each call without a dataset name gets a fresh dataset.
    """
    from diffracc.data.apply_preprocessing import CutoutPreprocessor

    names = (f"dataset{i}" for i in itertools.count())

    def _make(dataset: str | None = None, **changes) -> CutoutPreprocessor:
        dataset = next(names) if dataset is None else dataset
        if changes:
            PreprocessingSettings.load(paths.dataset_dir(dataset), overrides=changes)
        return CutoutPreprocessor(dataset)

    return _make


@pytest.fixture
def cutout_downloader_config_path(tmp_path):
    """Write a minimal config.ini [DEFAULT] section with only the FOLDER_SIZE key CutoutDownloader.__init__ reads."""
    config_path = tmp_path / "cutout_downloader_config.ini"
    config_path.write_text("[DEFAULT]\nFOLDER_SIZE = 100\n", encoding="utf-8")
    return config_path


@pytest.fixture
def cutout_downloader_factory(monkeypatch, cutout_downloader_config_path):
    """Returns a factory function that builds a CutoutDownloader against the temp FOLDER_SIZE-only config."""
    from diffracc.data.cutout_downloader import CutoutDownloader

    monkeypatch.setattr(paths, "PROGRAM_CONFIG", cutout_downloader_config_path)

    def _make() -> CutoutDownloader:
        return CutoutDownloader()

    return _make


@pytest.fixture
def make_tiny_model_dir(workspace):
    """
    Returns a factory that builds a real (but tiny) model folder in the workspace (paths.model_dir): its config file
    (paths.model_config_file), a training record holding the given pixel transform (paths.model_training_file), plus a
    real EDMPrecond+Unet instance ready to be saved as a snapshot checkpoint.
    init_channels=32/channel_mults=[1] is the smallest configuration that satisfies ResidualLinearAttention's hardcoded
    GroupNorm(32, ...) in the U-Net's (always-present) middle block, keeping a full forward pass fast enough for real
    end-to-end tests (~0.1-0.5s for a handful of images/timesteps) without needing to fake diffusion.edm_sampling or
    the network itself.
    """
    import json

    from diffracc.model.config import ModelConfig
    from diffracc.model.training_record import TrainingRecord
    from diffracc.model.unet import EDMPrecond

    def _make(model_name="tinymodel", context=None, pixel_transform=None, **extra_config):
        model_dir = paths.model_dir(model_name, create=True)

        config_dict = {
            "init_channels": 32, "channel_mults": [1], "image_channels": 1,
            "num_res_blocks": 1, "attention_levels": 1, "norm_groups": 1,
        }
        if context is not None:
            config_dict["context"] = context
        config_dict.update(extra_config)

        paths.model_config_file(model_name).write_text(json.dumps(config_dict), encoding="utf-8")
        TrainingRecord(dataset="tiny_dataset", n_images=10, effective_batch_size=4, pixel_transform=pixel_transform,
                       context_transforms={}).save(model_name)

        config = ModelConfig(**config_dict)
        model = EDMPrecond.from_config(config).eval()
        return model_dir, model

    return _make

    return _make
