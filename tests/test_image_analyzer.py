"""
Unit tests for diffracc/analysis/image_analyzer.py.

Requires the real `bdsf` package to be importable (it's a top-level import in the module under test), which is not
installable on Windows - run this file via the WSL conda env `mphysrlf`, e.g.:
    wsl.exe -e bash -lc "cd '<repo>' && ~/miniconda3/envs/mphysrlf/bin/python -m pytest tests/test_image_analyzer.py"
bdsf.process_image itself is always monkeypatched out below - no real PyBDSF processing runs in these tests.

The importorskip below means this whole module is cleanly SKIPPED (not errored) wherever bdsf isn't installed -
without it, a bare `import bdsf` failure here would abort the entire pytest session's collection, not just this
file, since pytest treats a collection ImportError as fatal unless --continue-on-collection-errors is passed.
"""
import pickle
from pathlib import PurePath

import numpy as np
import pytest
import tomli_w
from astropy.io import fits

pytest.importorskip("bdsf", reason="bdsf (PyBDSF) is not installable on Windows; run this file under WSL/conda.")

from diffracc.analysis import image_analyzer as ia
from diffracc.settings.pybdsf import PyBDSFSettings
from diffracc.utils import paths
from diffracc.utils.logger import LoggingLevels

RUN = "myrun"


@pytest.fixture
def make_analyzer(workspace, pybdsf_toml):
    """
    A factory fixture that creates an ImageAnalyzer, by default for the run RUN, with every paths.py location pointed
    at a temporary workspace (see the workspace fixture) and the top-level PyBDSF settings at a small temporary
    pybdsf.toml (see the pybdsf_toml fixture), and allows overriding any kwargs.

    Returns
    -------
    _make : Callable[..., ia.ImageAnalyzer]
        A factory function that creates an ImageAnalyzer for a run (RUN unless given), passing on any other kwargs.
    """
    def _make(run: str = RUN, **kwargs) -> ia.ImageAnalyzer:
        return ia.ImageAnalyzer(run, **kwargs)
    return _make


class TestProcessImageArgs:
    """
    Tests for process_image_args: the run's PyBDSF settings, frozen into its PyBDSF folder on first use, plus how PyBDSF
    runs.
    """

    def test_making_an_analyzer_freezes_nothing(self, make_analyzer, pybdsf_toml):
        """Test that making an analyzer does not freeze the settings, since sampling makes one only to write images."""
        make_analyzer()
        assert not (paths.pybdsf_root(RUN) / pybdsf_toml.name).exists()

    @pytest.mark.parametrize("run", [RUN, paths.DR2])
    def test_the_settings_are_frozen_into_the_pybdsf_folder(self, make_analyzer, pybdsf_toml, pybdsf_options, run):
        """Test that the first call freezes the top-level settings into the run's (or DR2's) PyBDSF folder."""
        args = make_analyzer(run=run).process_image_args()

        frozen = paths.pybdsf_root(run) / pybdsf_toml.name
        assert PyBDSFSettings.from_toml(frozen).options == pybdsf_options
        assert {name: args[name] for name in pybdsf_options} == pybdsf_options

    def test_a_run_already_frozen_keeps_its_settings(self, make_analyzer, pybdsf_toml):
        """Test that a run whose settings are frozen keeps them after the top-level file changes."""
        make_analyzer().process_image_args()
        pybdsf_toml.write_text(tomli_w.dumps({"thresh_isl": 3.0}))

        assert make_analyzer().process_image_args()["thresh_isl"] == 4.0

    @pytest.mark.parametrize("kwargs, ncores, quiet", [
        ({}, 1, True),
        ({"pybdsf_ncores": 4}, 4, True),
        ({"log_level": LoggingLevels.DEBUG.value}, 1, False),
    ])
    def test_cores_and_console_output_follow_the_analyzer(self, make_analyzer, kwargs, ncores, quiet):
        """Test that PyBDSF uses the analyzer's cores per image, and prints to the console only at DEBUG."""
        args = make_analyzer(**kwargs).process_image_args()
        assert args["ncores"] == ncores and args["quiet"] is quiet

    def test_returns_a_copy(self, make_analyzer):
        """Test that changing the returned arguments does not change what the analyzer passes to later images."""
        analyzer = make_analyzer()
        analyzer.process_image_args()["thresh_isl"] = 0.0
        assert analyzer.process_image_args()["thresh_isl"] == 4.0

    def test_the_analyzer_can_be_pickled_once_its_settings_are_read(self, make_analyzer):
        """Test that the analyzer pickles after reading its settings, as the pool pickles it for every image."""
        analyzer = make_analyzer()
        analyzer.process_image_args()

        assert pickle.loads(pickle.dumps(analyzer)).process_image_args() == analyzer.process_image_args()

    def test_analysing_a_folder_freezes_the_settings_before_handing_out_images(self, make_analyzer, pybdsf_toml,
                                                                                monkeypatch):
        """Test that the settings are frozen before the pool starts, so every worker uses the same frozen copy."""
        frozen_when_handed_out = []

        class _FakePool:
            def __init__(self, processes, maxtasksperchild):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def imap_unordered(self, func, files, chunksize):
                frozen_when_handed_out.append((paths.pybdsf_root(RUN) / pybdsf_toml.name).exists())
                return iter(())

        monkeypatch.setattr(ia, "NonDaemonPool", _FakePool)
        paths.images_dir(RUN).mkdir(parents=True)

        make_analyzer().analyze_all_fits_in_input(n_cpus=1)

        assert frozen_when_handed_out == [True]


class TestInputFolder:
    """Tests for the folder of FITS images an ImageAnalyzer reads from."""

    def test_defaults_to_the_runs_images_folder(self, make_analyzer):
        """Test that with no input_dir, the input folder is the run's images folder."""
        assert make_analyzer().input_dir == paths.images_dir(RUN)

    def test_given_input_dir_is_used(self, make_analyzer, tmp_path):
        """Test that a given input_dir, as a str or a Path, is the input folder."""
        assert make_analyzer(input_dir=str(tmp_path / "elsewhere")).input_dir == tmp_path / "elsewhere"
        assert make_analyzer(input_dir=tmp_path / "elsewhere").input_dir == tmp_path / "elsewhere"


class TestGetPostfix:
    """
    Tests for the get_postfix() method of ImageAnalyzer, which returns the path of an image within the input folder.
    """

    def test_returns_path_within_the_input_folder(self, make_analyzer):
        """Test that get_postfix() returns the path of an image relative to the input folder."""
        analyzer = make_analyzer()
        path = paths.images_dir(RUN) / "bin1" / "image5.fits"
        assert analyzer.get_postfix(path) == PurePath("bin1", "image5.fits")

    def test_returns_path_within_a_given_input_folder(self, make_analyzer, tmp_path):
        """Test that get_postfix() is relative to a given input folder, whatever that folder is named."""
        analyzer = make_analyzer(input_dir=tmp_path / "elsewhere")
        assert analyzer.get_postfix(tmp_path / "elsewhere" / "bin1" / "image5.fits") == PurePath("bin1", "image5.fits")

    def test_works_for_dr2(self, make_analyzer):
        """Test that get_postfix() works for DR2, whose images folder is not named after paths.DR2."""
        analyzer = make_analyzer(run=paths.DR2)
        path = paths.images_dir(paths.DR2) / "0-99" / "cutout5.fits"
        assert analyzer.get_postfix(path) == PurePath("0-99", "cutout5.fits")

    def test_raises_for_a_path_outside_the_input_folder(self, make_analyzer, tmp_path):
        """Test that get_postfix() raises a ValueError for a path that is not inside the input folder."""
        analyzer = make_analyzer()
        with pytest.raises(ValueError):
            analyzer.get_postfix(tmp_path / "somewhere" / "else.fits")


class TestSaveImageToFits:
    """
    Tests for the save_image_to_fits() method of ImageAnalyzer, which saves a numpy array to a FITS file with a
    specified header.
    """

    def test_writes_image_with_expected_header_and_data(self, make_analyzer, tmp_path):
        """Test that save_image_to_fits() writes the image data and expected header to a FITS file."""
        analyzer = make_analyzer()
        image = np.arange(16, dtype=np.float32).reshape(4, 4)

        analyzer.save_image_to_fits(image, "example.fits", FXSCLD=0.42)

        out_path = paths.images_dir(RUN) / "example.fits"
        assert out_path.exists()
        with fits.open(out_path) as hdul:
            np.testing.assert_allclose(hdul[0].data, image)
            assert hdul[0].header["FXSCLD"] == pytest.approx(0.42)
            assert hdul[0].header["CTYPE1"] == "RA---SIN"
            assert hdul[0].header["CUNIT1"] == "deg"

    def test_creates_nested_postfix_directories(self, make_analyzer, tmp_path):
        """Test that save_image_to_fits() creates nested directories for the postfix if they do not exist."""
        analyzer = make_analyzer()
        image = np.zeros((4, 4), dtype=np.float32)

        analyzer.save_image_to_fits(image, "bin1/example.fits")

        assert (paths.images_dir(RUN) / "bin1" / "example.fits").exists()


class _FakeBdsfImage:
    """A fake image object for testing purposes."""

    def __init__(self):
        self.export_image_calls = []
        self.write_catalog_calls = []

    def export_image(self, outfile, **kwargs):
        """Record the call to export_image and create a flag file for testing purposes."""
        self.export_image_calls.append((outfile, kwargs))
        # PyBDSF actually writes the file; a fake stand-in needs to too, since the caller only touches the flag
        # file afterward regardless of whether the real output file exists.
        open(outfile, "w", encoding="utf-8").close()

    def write_catalog(self, outfile, **kwargs):
        """Record the call to write_catalog and create a flag file for testing purposes."""
        self.write_catalog_calls.append((outfile, kwargs))
        open(outfile, "w", encoding="utf-8").close()


class TestAnalyzeFitsAtPath:
    """Tests for the analyze_fits_at_path() method of ImageAnalyzer, which processes a FITS file and writes outputs."""

    def _make_fits_file(self, path):
        """Helper method to create a dummy FITS file at the specified path for testing purposes."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(data=np.zeros((4, 4), dtype=np.float32)).writeto(path)

    def test_raises_for_missing_path(self, make_analyzer, tmp_path):
        """Test that analyze_fits_at_path() raises an AssertionError when the specified FITS file does not exist."""
        analyzer = make_analyzer()
        with pytest.raises(AssertionError):
            analyzer.analyze_fits_at_path(tmp_path / "does_not_exist.fits")

    def test_raises_for_directory_path(self, make_analyzer, tmp_path):
        """Test that analyze_fits_at_path() raises a ValueError when the specified path is a directory."""
        analyzer = make_analyzer()
        directory = tmp_path / "a_directory.fits"
        directory.mkdir()
        with pytest.raises(ValueError):
            analyzer.analyze_fits_at_path(directory)

    def test_raises_for_non_fits_suffix(self, make_analyzer, tmp_path):
        """Test that analyze_fits_at_path() raises a ValueError when the specified path does not have a .fits suffix."""
        analyzer = make_analyzer()
        bad_file = tmp_path / "not_fits.txt"
        bad_file.write_text("hello")
        with pytest.raises(ValueError):
            analyzer.analyze_fits_at_path(bad_file)

    def test_skips_processing_when_nothing_to_do(self, make_analyzer, tmp_path, monkeypatch):
        """
        Test that analyze_fits_at_path() skips processing when the log file, image export flag, and catalog flag already
        exist, and does not call bdsf.process_image.
        """
        analyzer = make_analyzer(export_images=["gaus_model"])
        fits_path = paths.images_dir(RUN) / "image0.fits"
        self._make_fits_file(fits_path)

        # Pre-create everything analyze_fits_at_path checks for: the log file, the image export flag, and (since
        # write_catalog defaults True) the catalog flag.
        (paths.pybdsf_dir(RUN, "logs") / "image0.fits.pybdsf.log").parent.mkdir(parents=True, exist_ok=True)
        (paths.pybdsf_dir(RUN, "logs") / "image0.fits.pybdsf.log").touch()
        (paths.pybdsf_dir(RUN, "gaus_model") / "image0.fits.flag").parent.mkdir(parents=True, exist_ok=True)
        (paths.pybdsf_dir(RUN, "gaus_model") / "image0.fits.flag").touch()
        (paths.pybdsf_dir(RUN, "catalogs") / "image0.fits.flag").parent.mkdir(parents=True, exist_ok=True)
        (paths.pybdsf_dir(RUN, "catalogs") / "image0.fits.flag").touch()

        def _unexpected_process_image(*args, **kwargs):
            raise AssertionError("bdsf.process_image should not be called when there's no work to do")
        monkeypatch.setattr(ia.bdsf, "process_image", _unexpected_process_image)

        analyzer.analyze_fits_at_path(fits_path)  # must not raise

    def test_processes_and_writes_outputs_when_work_is_needed(self, make_analyzer, tmp_path, monkeypatch,
                                                              pybdsf_options):
        """
        Test that analyze_fits_at_path() calls bdsf.process_image and writes the expected outputs when work is needed.
        """
        analyzer = make_analyzer(export_images=["gaus_model"])
        fits_path = paths.images_dir(RUN) / "bin1" / "image0.fits"
        self._make_fits_file(fits_path)

        fake_image = _FakeBdsfImage()
        process_calls = []
        monkeypatch.setattr(ia.bdsf, "process_image",
                            lambda path, **kwargs: (process_calls.append((path, kwargs)), fake_image)[1])

        analyzer.analyze_fits_at_path(fits_path)

        # Each output lands in the run's PyBDSF folder for its kind, at the image's path within the input folder
        assert len(process_calls) == 1
        assert process_calls[0][1]["outdir"] == paths.pybdsf_dir(RUN, "logs") / "bin1"
        # PyBDSF is given the run's settings, plus how it runs
        assert ({name: value for name, value in process_calls[0][1].items() if name != "outdir"}
                == {**pybdsf_options, "ncores": 1, "quiet": True})
        # Each image is exported by type, and the catalog is the FITS table of Gaussians the catalog readers expect,
        # both overwriting anything an interrupted run left without its flag file
        assert fake_image.export_image_calls == [
            (str(paths.pybdsf_dir(RUN, "gaus_model") / "bin1" / "image0.fits"),
             {"img_type": "gaus_model", "clobber": True})]
        assert fake_image.write_catalog_calls == [
            (str(paths.pybdsf_dir(RUN, "catalogs") / "bin1" / "image0.fits"),
             {"format": "fits", "catalog_type": "gaul", "clobber": True})]
        assert (paths.pybdsf_dir(RUN, "gaus_model") / "bin1" / "image0.fits.flag").exists()
        assert (paths.pybdsf_dir(RUN, "catalogs") / "bin1" / "image0.fits.flag").exists()

    def test_outputs_from_a_given_input_dir_go_to_the_runs_folders(self, make_analyzer, tmp_path, monkeypatch):
        """
        Test that images read from a given input_dir still have their outputs written to the run's PyBDSF folders, at
        their path within that input_dir.
        """
        analyzer = make_analyzer(input_dir=tmp_path / "elsewhere", export_images=["gaus_model"])
        fits_path = tmp_path / "elsewhere" / "bin1" / "image0.fits"
        self._make_fits_file(fits_path)
        monkeypatch.setattr(ia.bdsf, "process_image", lambda path, **kwargs: _FakeBdsfImage())

        analyzer.analyze_fits_at_path(fits_path)

        assert (paths.pybdsf_dir(RUN, "gaus_model") / "bin1" / "image0.fits.flag").exists()
        assert (paths.pybdsf_dir(RUN, "catalogs") / "bin1" / "image0.fits.flag").exists()

    def test_still_writes_flag_files_when_processing_fails(self, make_analyzer, tmp_path, monkeypatch):
        """Test that analyze_fits_at_path() still writes flag files when bdsf.process_image raises an exception."""
        # A ValueError from bdsf.process_image is caught internally; flag files should still be written so a
        # permanently-unprocessable image isn't retried forever, but the (nonexistent) image/catalog aren't
        # written.
        analyzer = make_analyzer(export_images=["gaus_model"])
        fits_path = paths.images_dir(RUN) / "image0.fits"
        self._make_fits_file(fits_path)

        def _fail(*args, **kwargs):
            raise ValueError("PyBDSF could not process this image")
        monkeypatch.setattr(ia.bdsf, "process_image", _fail)

        analyzer.analyze_fits_at_path(fits_path)  # must not raise

        assert (paths.pybdsf_dir(RUN, "gaus_model") / "image0.fits.flag").exists()
        assert (paths.pybdsf_dir(RUN, "catalogs") / "image0.fits.flag").exists()
        assert not (paths.pybdsf_dir(RUN, "gaus_model") / "image0.fits").exists()

    def test_runtime_error_from_unphysical_rms_is_caught(self, make_analyzer, tmp_path, monkeypatch):
        """
        Test that analyze_fits_at_path() catches a RuntimeError from bdsf.process_image when the RMS is unphysical.
        """
        analyzer = make_analyzer(export_images=["gaus_model"])
        fits_path = paths.images_dir(RUN) / "image0.fits"
        self._make_fits_file(fits_path)

        def _fail(*args, **kwargs):
            raise RuntimeError("unphysical RMS")
        monkeypatch.setattr(ia.bdsf, "process_image", _fail)

        analyzer.analyze_fits_at_path(fits_path)  # must not raise

        assert (paths.pybdsf_dir(RUN, "gaus_model") / "image0.fits.flag").exists()

    def test_accepts_a_string_path(self, make_analyzer, tmp_path, monkeypatch):
        """Test that analyze_fits_at_path() accepts a string path as well as a Path object."""
        analyzer = make_analyzer()
        fits_path = paths.images_dir(RUN) / "image0.fits"
        self._make_fits_file(fits_path)
        monkeypatch.setattr(ia.bdsf, "process_image", lambda path, **kwargs: _FakeBdsfImage())

        analyzer.analyze_fits_at_path(str(fits_path))  # must not raise despite being a str, not a Path


class TestAnalyzeImage:
    """
    Tests for the analyze_image() method of ImageAnalyzer, which saves a numpy array to a FITS file and analyzes it.
    """

    def test_saves_and_analyzes_in_one_call(self, make_analyzer, tmp_path, monkeypatch):
        """Test that analyze_image() saves the image to a FITS file and then analyzes it in one call."""
        analyzer = make_analyzer()
        calls = []
        monkeypatch.setattr(analyzer, "analyze_fits_at_path", lambda path: calls.append(path))
        image = np.zeros((4, 4), dtype=np.float32)

        analyzer.analyze_image(image, fscaled=0.7, postfix="example.fits")

        saved_path = paths.images_dir(RUN) / "example.fits"
        assert saved_path.exists()
        with fits.open(saved_path) as hdul:
            assert hdul[0].header["FXSCLD"] == pytest.approx(0.7)
        assert calls == [saved_path]
