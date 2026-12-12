"""
Unit tests for diffracc/settings/rlf.py: the checks on the RLF settings.

Reading, checking and freezing in general are tested in test_settings_base.py.
"""
import pytest

from diffracc.settings.rlf import RLFSettings
from diffracc.utils import paths

VALID = dict(z_edges=(0.01, 0.5, 1.0), n_lum_bins=15, min_log_lum=21.0, max_log_lum=29.0, n_interp_pts=1000,
             n_mc_pts_pc=1000000, n_mc_pts_vmax=100000, unresolved_completeness="shimwell", survey_area_deg2=5700.0)


def test_top_level_rlf_toml_is_valid():
    """Test that the top-level file is the rlf.toml paths.py names, and passes every check."""
    assert RLFSettings.TOP_LEVEL == paths.RLF_CONFIG
    RLFSettings.from_toml(paths.RLF_CONFIG)


@pytest.mark.parametrize("field, value, problem", [
    ("z_edges", (), "z_edges must have at least two edges"),
    ("z_edges", (0.5,), "z_edges must have at least two edges"),
    ("z_edges", (0.0, 0.5), "z_edges must start above 0"),
    ("z_edges", (-0.1, 0.5), "z_edges must start above 0"),
    ("z_edges", (0.01, 0.5, 0.3), "z_edges must increase"),
    ("z_edges", (0.01, 0.5, 0.5), "z_edges must increase"),
    ("n_lum_bins", 0, "n_lum_bins must be >= 1"),
    ("min_log_lum", 29.0, "min_log_lum must be below max_log_lum"),
    ("max_log_lum", 20.0, "min_log_lum must be below max_log_lum"),
    ("n_interp_pts", 1, "n_interp_pts must be >= 2"),
    ("n_mc_pts_pc", 0, "n_mc_pts_pc must be >= 1"),
    ("n_mc_pts_vmax", 0, "n_mc_pts_vmax must be >= 1"),
    ("survey_area_deg2", 0.0, "survey_area_deg2 must be in"),
    ("survey_area_deg2", 41254.0, "survey_area_deg2 must be in"),
])
def test_values_out_of_range_are_refused(field, value, problem):
    """
    Test that each check refuses a value outside its range, including too few, non-positive or non-increasing redshift
    edges, an empty or inverted luminosity range, and an area larger than the sky.
    """
    with pytest.raises(ValueError, match=problem):
        RLFSettings(**{**VALID, field: value})


@pytest.mark.parametrize("field, value", [
    ("z_edges", (0.01, 0.3)),
    ("n_lum_bins", 1),
    ("n_interp_pts", 2),
    ("n_mc_pts_pc", 1),
    ("n_mc_pts_vmax", 1),
    ("survey_area_deg2", 41253.0),
])
def test_boundary_values_are_accepted(field, value):
    """Test that the edges of each allowed range are accepted, including a single redshift bin and the whole sky."""
    RLFSettings(**{**VALID, field: value})


@pytest.mark.parametrize("value", ["shimwell", "step"])
def test_both_unresolved_completeness_choices_are_accepted(value):
    """Test that the completeness of unresolved sources can be Shimwell et al.'s or a step."""
    assert RLFSettings(**{**VALID, "unresolved_completeness": value}).unresolved_completeness == value


def test_other_unresolved_completeness_choices_are_refused():
    """Test that a completeness of unresolved sources other than "shimwell" or "step" is refused."""
    with pytest.raises(ValueError, match="unresolved_completeness"):
        RLFSettings(**{**VALID, "unresolved_completeness": "gaussian"})
