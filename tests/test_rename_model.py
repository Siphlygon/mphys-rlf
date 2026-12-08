"""
Unit tests for diffracc/scripts/rename_model.py.

All filesystem-only (no GPU/model), with paths.py's locations pointed at a temporary workspace (the workspace
fixture) so no real model_results/ folder is touched. Covers both
entry points the script is designed to handle; renaming a directory that hasn't moved yet, and fixing internal filenames
when the directory has already been moved (the exact scenario that motivated this script).
"""
import json

import pytest

from diffracc.scripts.rename_model import rename_model
from diffracc.utils import paths


def _make_model_dir(name, extra_files=(), model_name_in_json=None):
    """Helper to create a minimal model folder (paths.model_dir) with a config JSON and the given extra files."""
    model_dir = paths.model_dir(name)
    model_dir.mkdir(parents=True)
    paths.model_config_file(name).write_text(
        json.dumps({"model_name": model_name_in_json or name, "iterations": 5000}), encoding="utf-8")
    for fname in extra_files:
        (model_dir / fname).write_text("dummy", encoding="utf-8")
    return model_dir


class TestRenameModelDirectoryNotYetMoved:
    """Unit tests for the case where the old model folder still exists (the script performs the move itself)."""

    def test_directory_is_moved(self, workspace):
        """Test that the old-name directory is renamed to the new-name directory."""
        _make_model_dir("old")
        result = rename_model("old", "new")
        assert result == paths.model_dir("new")
        assert not paths.model_dir("old").exists()
        assert paths.model_dir("new").is_dir()

    def test_internal_files_are_renamed(self, workspace):
        """Test that templated files (parameters_, losses_train_, etc.) are renamed to the new name."""
        _make_model_dir("old", extra_files=[
            "parameters_old.pt", "losses_train_old.csv", "losses_val_old.csv",
            "training_log_old.log", "power_ema_old.pt",
        ])
        rename_model("old", "new")
        new_dir = paths.model_dir("new")
        for fname in ("config_new.json", "parameters_new.pt", "losses_train_new.csv",
                     "losses_val_new.csv", "training_log_new.log", "power_ema_new.pt"):
            assert (new_dir / fname).exists(), f"{fname} missing after rename"
        for fname in ("parameters_old.pt", "losses_train_old.csv"):
            assert not (new_dir / fname).exists(), f"{fname} should have been renamed away"

    def test_model_name_field_is_patched(self, workspace):
        """Test that the config JSON's model_name field is updated to the new name."""
        _make_model_dir("old")
        rename_model("old", "new")
        with open(paths.model_config_file("new"), encoding="utf-8") as f:
            assert json.load(f)["model_name"] == "new"

    def test_other_config_keys_are_preserved(self, workspace):
        """Test that non-model_name keys in the config JSON survive the patch untouched."""
        _make_model_dir("old")
        rename_model("old", "new")
        with open(paths.model_config_file("new"), encoding="utf-8") as f:
            assert json.load(f)["iterations"] == 5000

    def test_missing_optional_files_are_skipped(self, workspace):
        """Test that templated files that were never created (e.g. no power_ema) don't raise - they're just absent."""
        _make_model_dir("old")  # no extra_files
        result = rename_model("old", "new")  # should not raise
        assert not (result / "power_ema_new.pt").exists()

    def test_snapshot_files_are_left_untouched(self, workspace):
        """Test that snapshot files don't embed the model name and must not be touched by the rename."""
        _make_model_dir("old")
        snapshot = paths.model_snapshots_dir("old", create=True) / "snapshot_iter_00002000.pt"
        snapshot.write_text("dummy", encoding="utf-8")
        rename_model("old", "new")
        assert (paths.model_snapshots_dir("new") / "snapshot_iter_00002000.pt").exists()

    def test_wandb_run_id_file_is_left_untouched(self, workspace):
        """Test that wandb_run_id.txt doesn't embed the model name and must survive the rename unchanged."""
        model_dir = _make_model_dir("old")
        (model_dir / "wandb_run_id.txt").write_text("abc123", encoding="utf-8")
        rename_model("old", "new")
        assert (paths.model_dir("new") / "wandb_run_id.txt").read_text(encoding="utf-8") == "abc123"


class TestRenameModelDirectoryAlreadyMoved:
    """Unit tests for the exact scenario that motivated this script: the directory was already `mv`-ed by hand."""

    def test_only_internal_files_are_fixed(self, workspace):
        """
        Test that only internal files are fixed when the new model folder already exists (files still old-named inside).
        """
        _make_model_dir("new", extra_files=["parameters_old.pt"], model_name_in_json="old")
        (paths.model_dir("new") / f"config_old.json").write_text(
            json.dumps({"model_name": "old", "iterations": 100}), encoding="utf-8")
        paths.model_config_file("new").unlink()  # only the old-named config should exist pre-fix

        result = rename_model("old", "new")

        assert result == paths.model_dir("new")
        assert paths.model_config_file("new").exists()
        assert paths.model_parameters_file("new").exists()
        with open(paths.model_config_file("new"), encoding="utf-8") as f:
            assert json.load(f)["model_name"] == "new"


class TestRenameModelErrors:
    """Unit tests for rename_model's error handling."""

    def test_same_name_raises(self, workspace):
        """Test that renaming a model to its own name is a no-op request and should raise, not silently succeed."""
        _make_model_dir("same")
        with pytest.raises(ValueError):
            rename_model("same", "same")

    def test_neither_directory_existing_raises(self, workspace):
        """Test that if neither the old nor new directory exists, there is nothing to rename."""
        with pytest.raises(FileNotFoundError):
            rename_model("ghost_old", "ghost_new")

    def test_both_directories_existing_raises(self, workspace):
        """Test that both old and new directories existing is ambiguous and must not be silently resolved either way."""
        _make_model_dir("old")
        _make_model_dir("new")
        with pytest.raises(FileExistsError):
            rename_model("old", "new")

    def test_clobbering_an_existing_target_file_raises(self, workspace):
        """Test that if both the old- and new-named version of a templated file exist, refuse to silently overwrite."""
        _make_model_dir("old", extra_files=["parameters_old.pt", "parameters_new.pt"])
        with pytest.raises(FileExistsError):
            rename_model("old", "new")


class TestRenameModelDryRun:
    """Unit tests for the dry_run functionality."""

    def test_dry_run_makes_no_changes(self, workspace):
        """Test that with dry_run=True, no directory move, file rename, or JSON edit actually happens."""
        _make_model_dir("old", extra_files=["parameters_old.pt"])
        rename_model("old", "new", dry_run=True)

        assert paths.model_dir("old").is_dir()
        assert not paths.model_dir("new").exists()
        with open(paths.model_config_file("old"), encoding="utf-8") as f:
            assert json.load(f)["model_name"] == "old"
