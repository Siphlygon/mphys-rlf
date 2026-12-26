"""
Unit tests for diffracc/settings/completeness.py: the checks on the completeness settings.

Reading, checking and freezing in general are tested in test_settings_base.py.
"""
import pytest

from diffracc.settings.completeness import CompletenessSettings
from diffracc.utils import paths

VALID = dict(sigma_threshold=5.0, n_noise_patches=5, rms_kept_fraction=0.95, n_flux_bins=14, min_log_flux=-1.0,
             max_log_flux=1.0, size_bin_edges=(0.0, 20.0, 50.0))


def test_top_level_completeness_toml_is_valid():
    """Test that the top-level file is the completeness.toml paths.py names, and passes every check."""
    assert CompletenessSettings.TOP_LEVEL == paths.COMPLETENESS_CONFIG
    CompletenessSettings.from_toml(paths.COMPLETENESS_CONFIG)


@pytest.mark.parametrize("field, value, problem", [
    ("sigma_threshold", 0.0, "sigma_threshold must be > 0"),
    ("sigma_threshold", -5.0, "sigma_threshold must be > 0"),
    ("n_noise_patches", 0, "n_noise_patches must be >= 1"),
    ("rms_kept_fraction", 0.0, "rms_kept_fraction must be in"),
    ("rms_kept_fraction", 1.05, "rms_kept_fraction must be in"),
    ("n_flux_bins", 0, "n_flux_bins must be >= 1"),
    ("min_log_flux", 1.0, "min_log_flux must be below max_log_flux"),
    ("max_log_flux", -2.0, "min_log_flux must be below max_log_flux"),
    ("size_bin_edges", (), "size_bin_edges must be"),
    ("size_bin_edges", (20.0,), "size_bin_edges must be"),
    ("size_bin_edges", (-1.0, 20.0), "size_bin_edges must be"),
    ("size_bin_edges", (0.0, 20.0, 20.0), "size_bin_edges must be"),
    ("size_bin_edges", (0.0, 50.0, 20.0), "size_bin_edges must be"),
])
def test_values_out_of_range_are_refused(field, value, problem):
    """Test that each check refuses a value outside its range, including an empty or inverted flux range, and
    size bins that are missing, negative, empty or out of order."""
    with pytest.raises(ValueError, match=problem):
        CompletenessSettings(**{**VALID, field: value})


@pytest.mark.parametrize("field, value", [("n_noise_patches", 1), ("rms_kept_fraction", 1.0), ("n_flux_bins", 1),
                                          ("size_bin_edges", (0.0, 120.0))])
def test_boundary_values_are_accepted(field, value):
    """Test that the edges of each allowed range are accepted."""
    CompletenessSettings(**{**VALID, field: value})
