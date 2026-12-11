"""
Unit tests for diffracc/analysis/run_analysis.py's analyze() orchestration function.

run_analysis.py imports ImageAnalyzer (from image_analyzer.py) at module level, which itself imports the real
`bdsf` package - not installable on Windows, hence the same importorskip guard as test_image_analyzer.py. See that
file's docstring for how to run this one under WSL/conda.
"""
from pathlib import Path

import pytest

pytest.importorskip("bdsf", reason="bdsf (PyBDSF) is not installable on Windows; run this file under WSL/conda.")

from diffracc.analysis import run_analysis as ra


class _FakeAnalyzer:
    """
    Records the run and kwargs it was constructed with, and whether/with-what kwargs analyze_all_fits_in_input() ran.
    """
    instances = []

    def __init__(self, run, **kwargs):
        self.run = run
        self.kwargs = kwargs
        self.ran = False
        self.run_kwargs = None
        _FakeAnalyzer.instances.append(self)

    def analyze_all_fits_in_input(self, **kwargs):
        self.ran = True
        self.run_kwargs = kwargs


@pytest.fixture(autouse=True)
def _clear_fake_analyzer_instances():
    """Clear the _FakeAnalyzer.instances list before and after each test."""
    _FakeAnalyzer.instances = []
    yield
    _FakeAnalyzer.instances = []


class TestAnalyze:
    """Tests for the analyze() function in run_analysis.py."""

    def test_constructs_and_runs_one_analyzer_per_run(self, monkeypatch):
        """Test that analyze() constructs and runs one ImageAnalyzer per run."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze(["run1", "run2"])

        assert len(_FakeAnalyzer.instances) == 2
        first, second = _FakeAnalyzer.instances
        assert first.run == "run1"
        assert second.run == "run2"
        assert first.ran and second.ran

    def test_exports_the_gaussian_model_and_residual_images(self, monkeypatch):
        """Test that analyze() has ImageAnalyzer export each image's Gaussian model and residual."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze(["run1"])

        assert _FakeAnalyzer.instances[0].kwargs["export_images"] == ["gaus_model", "gaus_resid"]

    @pytest.mark.parametrize("given, passed", [({}, 1), ({"pybdsf_ncores": 4}, 4)])
    def test_passes_the_cores_pybdsf_uses_per_image(self, monkeypatch, given, passed):
        """Test that analyze() passes on how many cores PyBDSF uses within each image, by default 1."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze(["run1"], **given)

        assert _FakeAnalyzer.instances[0].kwargs["pybdsf_ncores"] == passed

    def test_given_input_dir_holds_a_folder_per_run(self, monkeypatch):
        """Test that a given input_dir is a folder holding each run's images, in a folder named after the run."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze(["run1", "run2"], input_dir="/some/dir")

        assert _FakeAnalyzer.instances[0].kwargs["input_dir"] == Path("/some/dir") / "run1"
        assert _FakeAnalyzer.instances[1].kwargs["input_dir"] == Path("/some/dir") / "run2"

    def test_no_input_dir_leaves_every_run_on_its_images_folder(self, monkeypatch):
        """Test that with no input_dir, no input folder is passed on, so each run reads from its images folder."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze(["run1", "run2"])

        assert _FakeAnalyzer.instances[0].kwargs["input_dir"] is None
        assert _FakeAnalyzer.instances[1].kwargs["input_dir"] is None

    def test_empty_run_list_constructs_nothing(self, monkeypatch):
        """Test that analyze() constructs nothing if the run list is empty."""
        monkeypatch.setattr(ra, "ImageAnalyzer", _FakeAnalyzer)

        ra.analyze([])

        assert _FakeAnalyzer.instances == []
