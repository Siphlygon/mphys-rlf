"""
Unit tests for diffracc/settings/sampling.py: the checks on the sampling settings.

Reading, checking and freezing in general are tested in test_settings_base.py, and the run recording its model in
test_generate_fits_files.py.
"""
import pytest

from diffracc.settings.sampling import SamplingSettings
from diffracc.utils import paths

VALID = dict(model="m", n_samples=200000, timesteps=25, peak_flux_distribution="loguniform", peak_flux_lower_bound=1e-5,
             peak_flux_upper_bound=10.0, las_distribution="uniform", las_lower_bound=6.0, las_upper_bound=120.0)


def test_top_level_sampling_toml_is_valid_once_given_a_model(tmp_path):
    """
    Test that the top-level file is the sampling.toml paths.py names, and passes every check once a model is given, as
    it is when a run is first sampled.
    """
    assert SamplingSettings.TOP_LEVEL == paths.SAMPLING_CONFIG
    assert SamplingSettings.load(tmp_path, overrides={"model": "m"}).model == "m"


def test_top_level_sampling_toml_names_no_model():
    """Test that the top-level file, which many runs share, names no model: each run is given its own."""
    with pytest.raises(ValueError, match="missing model"):
        SamplingSettings.from_toml(paths.SAMPLING_CONFIG)


@pytest.mark.parametrize("field, value, problem", [
    ("n_samples", 0, "n_samples must be >= 1"),
    ("timesteps", 0, "timesteps must be >= 1"),
    ("peak_flux_lower_bound", 0.0, "peak_flux_lower_bound and peak_flux_upper_bound must satisfy"),
    ("peak_flux_lower_bound", -1.0, "peak_flux_lower_bound and peak_flux_upper_bound must satisfy"),
    ("peak_flux_lower_bound", 10.0, "peak_flux_lower_bound and peak_flux_upper_bound must satisfy"),
    ("peak_flux_upper_bound", 1e-6, "peak_flux_lower_bound and peak_flux_upper_bound must satisfy"),
    ("las_lower_bound", 0.0, "las_lower_bound and las_upper_bound must satisfy"),
    ("las_lower_bound", -6.0, "las_lower_bound and las_upper_bound must satisfy"),
    ("las_lower_bound", 120.0, "las_lower_bound and las_upper_bound must satisfy"),
    ("las_upper_bound", 5.0, "las_lower_bound and las_upper_bound must satisfy"),
])
def test_values_out_of_range_are_refused(field, value, problem):
    """
    Test that each check refuses a value outside its range: no images or timesteps, or bounds that are not positive, or
    empty or inverted.
    """
    with pytest.raises(ValueError, match=problem):
        SamplingSettings(**{**VALID, field: value})


@pytest.mark.parametrize("field, value", [
    ("peak_flux_distribution", "lognormal"),
    ("las_distribution", "dataset"),
])
def test_distributions_a_prompt_cannot_be_drawn_from_are_refused(field, value):
    """Test that an unknown distribution is refused, and that LAS prompts cannot be drawn from the training set."""
    with pytest.raises(ValueError, match=f"{field} must be one of"):
        SamplingSettings(**{**VALID, field: value})


def test_dataset_peak_flux_distribution_leaves_its_bounds_unchecked():
    """Test that the peak-flux bounds, which the 'dataset' distribution does not use, are not checked for it."""
    SamplingSettings(**{**VALID, "peak_flux_distribution": "dataset", "peak_flux_lower_bound": 0.0,
                        "peak_flux_upper_bound": 0.0})


def test_las_bounds_are_checked_whatever_the_peak_flux_distribution():
    """Test that the LAS bounds are checked even when the peak-flux prompts come from the training set."""
    with pytest.raises(ValueError, match="las_lower_bound and las_upper_bound must satisfy"):
        SamplingSettings(**{**VALID, "peak_flux_distribution": "dataset", "las_lower_bound": 0.0})


@pytest.mark.parametrize("field, value", [("n_samples", 1), ("timesteps", 1)])
def test_boundary_values_are_accepted(field, value):
    """Test that the edges of each allowed range are accepted."""
    SamplingSettings(**{**VALID, field: value})
