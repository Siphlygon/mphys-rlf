"""
Unit tests for diffracc/settings/preprocessing.py: the checks on the preprocessing settings.

Reading, checking and freezing in general are tested in test_settings_base.py.
"""
import pytest

from diffracc.settings.preprocessing import PreprocessingSettings
from diffracc.utils import paths

VALID = dict(snr_threshold=5.0, peak_flux_threshold=500.0, selection="rlagn_inclusive", drop_foreign_contaminated=True,
             foreign_sigma_threshold=5.0, drop_cropped=True)


def test_top_level_preprocessing_toml_is_valid():
    """Test that the top-level file is the preprocessing.toml paths.py names, and passes every check."""
    assert PreprocessingSettings.TOP_LEVEL == paths.PREPROCESSING_CONFIG
    PreprocessingSettings.from_toml(paths.PREPROCESSING_CONFIG)


@pytest.mark.parametrize("field, value, problem", [
    ("snr_threshold", -1.0, "snr_threshold must be >= 0"),
    ("peak_flux_threshold", 0.0, "peak_flux_threshold must be > 0"),
    ("peak_flux_threshold", -500.0, "peak_flux_threshold must be > 0"),
    ("foreign_sigma_threshold", 0.0, "foreign_sigma_threshold must be > 0"),
    ("foreign_sigma_threshold", -5.0, "foreign_sigma_threshold must be > 0"),
])
def test_values_out_of_range_are_refused(field, value, problem):
    """Test that each check refuses a value outside its range."""
    with pytest.raises(ValueError, match=problem):
        PreprocessingSettings(**{**VALID, field: value})


def test_no_snr_cut_is_accepted():
    """Test that an S/N threshold of 0, keeping every source with a positive peak, is accepted."""
    PreprocessingSettings(**{**VALID, "snr_threshold": 0.0})


@pytest.mark.parametrize("selection", ["rlagn_inclusive", "rlagn_exclusive", "non_contaminant"])
def test_each_selection_is_accepted(selection):
    """Test that each of the three selections can be chosen."""
    assert PreprocessingSettings(**{**VALID, "selection": selection}).selection == selection


@pytest.mark.parametrize("selection", ["inclusive", "rlagn", "noncontaminant"])
def test_other_selections_are_refused(selection):
    """Test that a selection other than the three, including the old dataset-name tags, is refused."""
    with pytest.raises(ValueError, match="selection"):
        PreprocessingSettings(**{**VALID, "selection": selection})
