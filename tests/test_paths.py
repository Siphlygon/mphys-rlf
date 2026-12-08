"""
Unit tests for diffracc/utils/paths.py: cast_to_path, rename_files, the location functions and the fixed locations.

These tests pin where each location points, so moving a caller onto paths.py cannot silently change where it reads or
writes. The workspace fixture points the location functions at a temporary folder; the fixed locations are constants,
set at import, so their tests check them directly.
"""
from pathlib import Path

import pytest

from diffracc.utils import paths
from diffracc.utils.paths import cast_to_path, rename_files


class TestCastToPath:
    """Tests for the cast_to_path function, which converts input to a Path object if necessary."""

    def test_path_input_is_returned_as_is(self):
        """Test that if the input is already a Path object, it is returned unchanged."""
        p = Path("some/path")
        assert cast_to_path(p) is p

    def test_string_input_is_converted_to_path(self):
        """Test that if the input is a string, it is converted to a Path object."""
        result = cast_to_path("some/path")
        assert isinstance(result, Path)
        assert result == Path("some/path")

    def test_other_types_raise_type_error(self):
        """Test that if the input is neither a Path nor a string, a TypeError is raised."""
        with pytest.raises(TypeError):
            cast_to_path(123)

    def test_none_raises_type_error(self):
        """Test that if the input is None, a TypeError is raised."""
        with pytest.raises(TypeError):
            cast_to_path(None)


class TestRenameFiles:
    """Tests for the rename_files function, which renames files in a directory based on a model name."""

    def test_renames_files_matching_directory_name_by_default(self, tmp_path):
        """Test that files containing the directory name are renamed to contain the new model name."""
        root = tmp_path / "old_model"
        root.mkdir()
        (root / "old_model_a.txt").touch()
        (root / "old_model_b.pt").touch()
        (root / "unrelated.txt").touch()

        rename_files(root, "new_model")

        names = {p.name for p in root.iterdir()}
        assert names == {"new_model_a.txt", "new_model_b.pt", "unrelated.txt"}

    def test_respects_explicit_old_model_name(self, tmp_path):
        """Test that the function respects an explicitly specified old model name."""
        root = tmp_path / "some_dir"
        root.mkdir()
        (root / "checkpoint_v1.pt").touch()

        rename_files(root, "v2", model_name_old="v1")

        names = {p.name for p in root.iterdir()}
        assert names == {"checkpoint_v2.pt"}

    def test_recurses_into_subdirectories_using_the_original_old_name(self, tmp_path):
        """Test that the function recurses into subdirectories and renames files using the original old model name."""
        root = tmp_path / "old_model"
        root.mkdir()
        (root / "old_model_top.txt").touch()
        sub = root / "subdir_with_different_name"
        sub.mkdir()
        (sub / "old_model_nested.txt").touch()

        rename_files(root, "new_model")

        assert (root / "new_model_top.txt").exists()
        assert (sub / "new_model_nested.txt").exists()

    def test_file_with_no_matching_substring_is_unchanged(self, tmp_path):
        """Test that files with no matching substring remain unchanged."""
        root = tmp_path / "old_model"
        root.mkdir()
        (root / "completely_different.txt").touch()

        rename_files(root, "new_model")

        assert (root / "completely_different.txt").exists()


class TestRuns:
    """Tests for the run functions: images_dir, pybdsf_dir, cache_dir and maxvals_file."""

    def test_run_locations(self, workspace):
        """Test that a run's images, PyBDSF outputs, cache and maxvals are under fits_images/, pybdsf/ and nparrays/."""
        run = "snr5_inclusive_las_tran_clean_loguniform"
        assert paths.images_dir(run) == workspace / "fits_images" / run
        assert paths.pybdsf_dir(run, "logs") == workspace / "pybdsf" / "logs" / run
        assert paths.pybdsf_dir(run, "catalogs") == workspace / "pybdsf" / "catalogs" / run
        assert paths.pybdsf_dir(run, "gaus_model") == workspace / "pybdsf" / "images" / run / "gaus_model"
        assert paths.pybdsf_dir(run, "gaus_resid") == workspace / "pybdsf" / "images" / run / "gaus_resid"
        assert paths.cache_dir(run) == workspace / "nparrays" / run
        assert paths.maxvals_file(run) == workspace / "nparrays" / run / "maxvals.npy"

    def test_dr2_stands_in_for_a_run_under_either_name(self, workspace):
        """
        Test that DR2 and its folder name give the same locations, so callers passing config.ini's
        DATASET_SUBDIR keep working.
        """
        folder = "dr2_cutouts_download"
        for name in (paths.DR2, folder):
            assert paths.images_dir(name) == workspace / "fits_images" / folder
            assert paths.pybdsf_dir(name, "logs") == workspace / "pybdsf" / "logs" / folder
            assert paths.pybdsf_dir(name, "gaus_resid") == workspace / "pybdsf" / "images" / folder / "gaus_resid"
            assert paths.cache_dir(name) == workspace / "nparrays" / folder

    @pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../escape", "a\\b"])
    def test_rejects_names_that_are_not_plain_folder_names(self, workspace, bad):
        """Test that empty names and paths are rejected rather than joined, so nothing can escape the workspace."""
        with pytest.raises(ValueError):
            paths.images_dir(bad)
        with pytest.raises(ValueError):
            paths.pybdsf_dir("run", bad)


class TestConfigs:
    """Tests for the config folder and the config files kept in it."""

    def test_configs_parent_is_diffracc_configs(self):
        """Test that the config files are read from diffracc/configs/ in the repo."""
        assert paths.CONFIGS_PARENT == paths.BASE_PARENT / "diffracc" / "configs"

    def test_every_config_file_is_in_the_configs_folder(self):
        """Test that the program config, the PyBDSF options and the model presets all sit in the config folder."""
        assert paths.PROGRAM_CONFIG == paths.CONFIGS_PARENT / "config.ini"
        assert paths.PYBDSF_CONFIG == paths.CONFIGS_PARENT / "pybdsf.toml"
        assert paths.MODEL_CONFIG_PARENT == paths.CONFIGS_PARENT / "models"

    def test_the_config_files_exist(self):
        """Test that the config files are where paths.py says, and that the model presets are found there."""
        assert paths.PROGRAM_CONFIG.is_file()
        assert paths.PYBDSF_CONFIG.is_file()
        assert len(paths.MODEL_CONFIGS) > 0
        assert all(f.parent == paths.MODEL_CONFIG_PARENT for f in paths.MODEL_CONFIGS.values())


class TestDR2:
    """Tests for the DR2 folder constants and the files placed in them."""

    def test_all_three_folders_are_the_preprocessing_folder(self):
        """Test that catalogues, download bookkeeping and derived files all live in datasets/preprocessing."""
        expected = paths.DATASET_PARENT / "preprocessing"
        assert paths.CATALOGUE_PARENT == expected
        assert paths.DOWNLOAD_PARENT == expected
        assert paths.PREPROCESSING_PARENT == expected

    def test_each_file_sits_in_the_folder_for_its_role(self):
        """Test that each fixed file is placed in the folder for its role, so it moves with that folder."""
        assert paths.RAW_CATALOGUE_PATH.parent == paths.CATALOGUE_PARENT
        assert paths.COMPONENT_CATALOGUE_PATH.parent == paths.CATALOGUE_PARENT
        assert paths.RESOLVED_POSITIONS_PATH.parent == paths.DOWNLOAD_PARENT
        assert paths.DOWNLOAD_ERRORS_PATH.parent == paths.DOWNLOAD_PARENT
        assert paths.STRIPPED_CATALOGUE_PATH.parent == paths.PREPROCESSING_PARENT
        assert paths.CUTOUT_QUALITY_FLAGS_PATH.parent == paths.PREPROCESSING_PARENT
        assert paths.COMPLETENESS_FIT_PATH.parent == paths.NP_ARRAY_PARENT


class TestFixedLocationsFromFunctions:
    """Tests for the constants defined through the location functions."""

    def test_cutouts_path_is_the_dr2_images_folder(self):
        """Test that the DR2 cutouts are the images folder of DR2 standing in for a run."""
        assert paths.CUTOUTS_PATH == paths.images_dir(paths.DR2)
        assert paths.CUTOUTS_PATH == paths.FITS_PARENT / "dr2_cutouts_download"

    def test_default_dataset_is_a_named_dataset(self):
        """Test that the default training dataset follows the same rule as every named dataset."""
        assert paths.DATASET_PATH_H5 == paths.dataset_h5("clean_hardcastle_catalogue")
        assert paths.DATASET_PATH_H5 == paths.DATASET_PARENT / "clean_hardcastle_catalogue.h5"


class TestDatasetsAndModels:
    """Tests for the dataset file functions and the model folder and file functions."""

    def test_dataset_files(self, workspace):
        """Test that a dataset's HDF5, cuts summary and flux transform sit side by side in datasets/."""
        name = "snr5_peak500_inclusive_clean"
        assert paths.dataset_h5(name) == workspace / "datasets" / f"{name}.h5"
        assert paths.dataset_cuts(name) == workspace / "datasets" / f"{name}.txt"
        assert paths.dataset_flux_transform(name) == workspace / "datasets" / f"{name}_flux_transform.json"

    def test_dataset_name_inverts_dataset_h5(self, workspace):
        """Test that a dataset's name is recovered from its HDF5 file, given as a Path or as a string (as config.ini
        gives it)."""
        name = "snr5_peak500_inclusive_clean"
        assert paths.dataset_name(paths.dataset_h5(name)) == name
        assert paths.dataset_name(str(paths.dataset_h5(name))) == name

    def test_dataset_cache_dir(self, workspace):
        """Test that a dataset's cache folder is named after the dataset, inside DR2's cache folder."""
        name = "snr5_peak500_inclusive_clean"
        assert paths.dataset_cache_dir(name) == workspace / "nparrays" / "dr2_cutouts_download" / name

    def test_model_dir(self, workspace):
        """Test that a model's folder is under model_results/."""
        assert paths.model_dir("snr5_inclusive_las_tran") == workspace / "model_results" / "snr5_inclusive_las_tran"

    def test_model_files(self, workspace):
        """Test that every file and folder of a model sits in the model's folder under a fixed name, so renaming the
        folder renames the model."""
        name = "snr5_inclusive_las_tran"
        folder = workspace / "model_results" / name
        assert paths.model_config_file(name) == folder / "config.json"
        assert paths.model_parameters_file(name) == folder / "parameters.pt"
        assert paths.model_snapshots_dir(name) == folder / "snapshots"
        assert paths.model_split_file(name) == folder / "split.npz"
        assert paths.model_train_losses_file(name) == folder / "losses_train.csv"
        assert paths.model_val_losses_file(name) == folder / "losses_val.csv"
        assert paths.model_training_log_file(name) == folder / "training_log.log"
        assert paths.model_power_ema_file(name) == folder / "power_ema.pt"
        assert paths.model_power_ema_dir(name) == folder / "power_ema"
        assert paths.model_wandb_run_id_file(name) == folder / "wandb_run_id.txt"


class TestCreate:
    """Tests for the create argument."""

    def test_create_makes_the_folder_and_its_parents(self, workspace):
        """Test that create=True makes a missing folder with every missing parent, as writers need."""
        folder = paths.pybdsf_dir("run", "gaus_model", create=True)
        assert folder.is_dir()

    def test_without_create_nothing_is_made(self, workspace):
        """Test that only asking for a location never touches the disk."""
        assert not paths.images_dir("run").exists()
        assert not workspace.exists()

    def test_create_for_a_file_makes_its_folder_only(self, workspace):
        """Test that create=True on a file function makes the folder the file goes in, not the file."""
        h5 = paths.dataset_h5("name", create=True)
        assert h5.parent.is_dir()
        assert not h5.exists()

    def test_create_for_a_model_file_makes_the_model_folder(self, workspace):
        """Test that create=True on a model file makes the model's folder, the parent every model file shares."""
        config = paths.model_config_file("m", create=True)
        assert paths.model_dir("m").is_dir()
        assert not config.exists()


def test_locations_follow_a_monkeypatched_constant(tmp_path, monkeypatch):
    """Test that the location functions read the constants when called, as the workspace fixture relies on."""
    monkeypatch.setattr(paths, "MODEL_PARENT", tmp_path / "elsewhere")
    assert paths.model_dir("m") == tmp_path / "elsewhere" / "m"
