"""
Unit tests for diffracc/settings/cosmology.py: the checks on the cosmology settings and their astropy cosmology.

Reading, checking and freezing in general are tested in test_settings_base.py.
"""
import astropy.units as u
import pytest

from diffracc.settings.cosmology import CosmologySettings
from diffracc.utils import paths

VALID = dict(h=0.70, Tcmb0=0.0, Om0=0.3, alpha=0.7)


def test_top_level_cosmology_toml_is_valid():
    """Test that the top-level file is the cosmology.toml paths.py names, and passes every check, so it can be frozen."""
    assert CosmologySettings.TOP_LEVEL == paths.COSMOLOGY_CONFIG
    CosmologySettings.from_toml(paths.COSMOLOGY_CONFIG)


@pytest.mark.parametrize("field, value", [
    ("h", 0.0),
    ("h", -0.7),
    ("Tcmb0", -1.0),
    ("Om0", 0.0),
    ("Om0", 1.1),
    ("alpha", -0.7),
])
def test_unphysical_values_are_refused(field, value):
    """Test that each check refuses a value outside its range, including a spectral index of the wrong sign."""
    with pytest.raises(ValueError, match=rf"\b{field} must be"):
        CosmologySettings(**{**VALID, field: value})


@pytest.mark.parametrize("field, value", [("Tcmb0", 0.0), ("Om0", 1.0), ("alpha", 0.0)])
def test_boundary_values_are_accepted(field, value):
    """Test that the edges of each allowed range are accepted."""
    CosmologySettings(**{**VALID, field: value})


class TestToAstropy:
    """Tests that to_astropy carries every parameter into the astropy cosmology."""

    def test_parameters_are_carried_over(self):
        """Test that H0 = 100 h km/s/Mpc, and that Om0 and Tcmb0 are carried over unchanged."""
        cosmo = CosmologySettings(**{**VALID, "Tcmb0": 2.725}).to_astropy()
        assert cosmo.H0.to_value(u.km / u.s / u.Mpc) == pytest.approx(70.0)
        assert cosmo.Om0 == pytest.approx(0.3)
        assert cosmo.Tcmb0.to_value(u.K) == pytest.approx(2.725)

    def test_zero_cmb_temperature_leaves_out_radiation(self):
        """Test that Tcmb0 = 0 gives Omega_Lambda = 1 - Om0 exactly, as "Om0 = 0.3, Omega_Lambda = 0.7" states."""
        cosmo = CosmologySettings(**VALID).to_astropy()
        assert cosmo.Ode0 == pytest.approx(1 - VALID["Om0"], abs=1e-12)
