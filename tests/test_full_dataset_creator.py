"""
Unit tests for diffracc/data/full_dataset_creator.py, run as the script it is (runpy).

Every download, verification and build is replaced by a stub that records the step, so nothing here reaches the network
or builds a dataset. The test settings are loaded and frozen for real, in a temporary workspace.
"""
import runpy
import sys

import pytest

from diffracc.data.apply_preprocessing import CutoutPreprocessor
from diffracc.data.catalogue_downloader import CatalogueDownloader
from diffracc.data.cutout_downloader import CutoutDownloader
from diffracc.settings.preprocessing import PreprocessingSettings
from diffracc.utils import paths


@pytest.fixture
def run_script(workspace, cosmology_toml, preprocessing_toml, monkeypatch):
    """Fixture to run the script with the given command-line arguments, returning the list its steps are recorded in."""
    steps = []
    monkeypatch.setattr(CatalogueDownloader, "download_hardcastle_catalogue", lambda self: steps.append("catalogue"))
    monkeypatch.setattr(CutoutDownloader, "download_all_cutouts", lambda self: steps.append("cutouts"))
    monkeypatch.setattr(CutoutDownloader, "verify_downloads", lambda self: steps.append("verify"))
    monkeypatch.setattr(CutoutPreprocessor, "apply_preprocessing", lambda self: steps.append(f"build {self.dataset}"))

    def run(*args: str) -> list[str]:
        monkeypatch.setattr(sys, "argv", ["full_dataset_creator", *args])
        runpy.run_module("diffracc.data.full_dataset_creator", run_name="__main__")
        return steps

    run.steps = steps
    return run


class TestFullDatasetCreator:
    """Tests for the script's steps and command-line arguments."""

    def test_downloads_verifies_then_builds_the_named_dataset(self, run_script):
        """Test that every step runs in order by default, ending with a build of the dataset named."""
        assert run_script("--dataset", "tiny") == ["catalogue", "cutouts", "verify", "build tiny"]

    @pytest.mark.parametrize("flags, expected", [
        (["--no-download"], ["verify", "build tiny"]),
        (["--no-verification"], ["catalogue", "cutouts", "build tiny"]),
        (["--no-download", "--no-verification"], ["build tiny"]),
    ])
    def test_steps_can_be_skipped(self, run_script, flags, expected):
        """Test that each flag skips its own steps and nothing else."""
        assert run_script("--dataset", "tiny", *flags) == expected

    def test_settings_are_frozen_before_the_downloads(self, run_script, monkeypatch):
        """Test that the dataset's settings are already in its folder when the first download starts."""
        frozen = []
        settings_file = paths.dataset_dir("tiny") / PreprocessingSettings.TOP_LEVEL.name
        monkeypatch.setattr(CatalogueDownloader, "download_hardcastle_catalogue",
                            lambda self: frozen.append(settings_file.exists()))

        run_script("--dataset", "tiny")

        assert frozen == [True]

    def test_missing_dataset_name_raises_system_exit(self, run_script):
        """Test that the script exits before any step when no dataset is named."""
        with pytest.raises(SystemExit):
            run_script()
        assert run_script.steps == []

    def test_invalid_dataset_name_fails_before_the_downloads(self, run_script):
        """Test that a name that is not a plain folder name raises a ValueError before any step."""
        with pytest.raises(ValueError):
            run_script("--dataset", "folder/tiny")
        assert run_script.steps == []
