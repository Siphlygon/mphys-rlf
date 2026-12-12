"""
Unit tests for diffracc/settings/pybdsf.py: the checks on PyBDSF's process_image options, and what freezing them records.

Reading and freezing in general are tested in test_settings_base.py. The checks use bdsf's own definitions of its
options, so this file needs the real `bdsf` package; see test_image_analyzer.py's docstring for how to run it under
WSL/conda.
"""
import pytest
import tomli_w

pytest.importorskip("bdsf", reason="bdsf (PyBDSF) is not installable on Windows; run this file under WSL/conda.")

import bdsf

from diffracc.settings import base
from diffracc.settings.pybdsf import PyBDSFSettings
from diffracc.utils import paths


def test_top_level_pybdsf_toml_is_valid():
    """Test that the top-level file is the pybdsf.toml paths.py names, and passes every check, so it can be frozen."""
    assert PyBDSFSettings.TOP_LEVEL == paths.PYBDSF_CONFIG
    PyBDSFSettings.from_toml(paths.PYBDSF_CONFIG)


def test_options_are_kept_and_read_only(pybdsf_options):
    """Test that valid options are kept as given, and cannot be changed afterwards."""
    settings = PyBDSFSettings(pybdsf_options)
    assert settings.options == pybdsf_options
    with pytest.raises(TypeError):
        settings.options["thresh_isl"] = 3.0


def test_options_in_a_group_without_a_switch_need_nothing_else():
    """Test that options in a group bdsf only uses to list its options (here advanced_opts) need no switch set."""
    PyBDSFSettings({"ini_method": "intensity", "group_by_isl": False, "group_tol": 10})


@pytest.mark.parametrize("options, problem", [
    ({"ncores": 4}, "ncores may not be set: it is set from the command line"),
    ({"quiet": True}, "quiet may not be set"),
    ({"outdir": "logs"}, "outdir may not be set"),
    ({"filename": "image.fits"}, "filename may not be set"),
    ({"thresh_i": 3.0}, "thresh_i is not a full PyBDSF option name (did you mean thresh_isl?)"),
    ({"no_such_option": 1}, "no_such_option is not a PyBDSF option"),
    ({"catalog_type": "srl"}, "catalog_type is not a process_image option"),
    ({"thresh": "soft"}, "thresh = 'soft' is not one of [None, 'hard', 'fdr']"),
    ({"thresh_isl": "four"}, f"thresh_isl = 'four' is not a value bdsf {bdsf.__version__} takes for it (its default is "
                             "3.0)"),
    ({"atrous_jmax": 4}, "atrous_jmax is set, but PyBDSF ignores it unless atrous_do is true"),
    ({"atrous_do": False, "atrous_jmax": 4}, "atrous_jmax is set, but PyBDSF ignores it unless atrous_do is true"),
], ids=["code-set ncores", "code-set quiet", "code-set outdir", "code-set filename", "abbreviated", "unknown",
        "not process_image's", "not a choice", "wrong type", "switch off by default", "switch turned off"])
def test_each_invalid_option_is_refused_by_name(options, problem):
    """Test that each kind of invalid option is refused, saying which option is wrong and why."""
    with pytest.raises(ValueError) as excinfo:
        PyBDSFSettings(options)
    assert problem in str(excinfo.value)


def test_every_problem_is_listed_at_once():
    """Test that all the invalid options are named in one error, so one pass over the file fixes them all."""
    with pytest.raises(ValueError) as excinfo:
        PyBDSFSettings({"ncores": 4, "thresh_i": 3.0, "thresh_pix": 5.0, "atrous_jmax": 4})
    message = str(excinfo.value)
    assert "ncores may not be set" in message and "thresh_i is not" in message and "atrous_jmax is set" in message
    assert "thresh_pix" not in message


class TestFromToml:
    """Tests for reading the options from a TOML file."""

    def test_options_in_sections_are_read_by_name(self, tmp_path, pybdsf_options):
        """Test that options grouped into sections are read as if the file were flat."""
        path = tmp_path / "pybdsf.toml"
        path.write_text(tomli_w.dumps({"thresh_isl": 4.0, "islands": {"thresh_pix": 5.0},
                                       "atrous": {"atrous_do": True, "atrous_jmax": 4}}))
        assert PyBDSFSettings.from_toml(path).options == pybdsf_options

    def test_an_invalid_file_is_named_in_the_error(self, tmp_path):
        """Test that the error for an invalid option starts with the file it is in."""
        path = tmp_path / "pybdsf.toml"
        path.write_text(tomli_w.dumps({"thresh_i": 3.0}))
        with pytest.raises(ValueError, match=f"^{path}: invalid PyBDSF options"):
            PyBDSFSettings.from_toml(path)


class TestLoad:
    """Tests for what freezing the PyBDSF options writes."""

    def test_the_frozen_copy_records_the_bdsf_version_and_what_a_missing_option_means(self, workspace, pybdsf_toml):
        """
        Test that the frozen copy records the bdsf version, whose defaults fill every option the file leaves out, and
        says so in its header, and that it reads back as the same options.
        """
        stage = workspace / "stage"
        settings = PyBDSFSettings.load(stage)
        frozen = stage / pybdsf_toml.name

        assert base._read_toml(frozen)[base._RECORD_TABLE] == {"bdsf": bdsf.__version__}
        assert "an option not listed takes PyBDSF's default for the bdsf version" in frozen.read_text()
        assert PyBDSFSettings.from_toml(frozen) == settings
