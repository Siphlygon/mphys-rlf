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
    """
    Tests for the run functions: run_dir, images_dir, generated_image_file, pybdsf_root, pybdsf_dir, cache_dir and
    run_plots_dir.
    """

    def test_run_locations(self, workspace):
        """Test that a run's images, PyBDSF folder (its settings, and a folder per kind of output), cache and plots all
        sit in its folder under runs/."""
        run = "snr5_inclusive_las_tran_clean_loguniform"
        folder = workspace / "runs" / run
        assert paths.run_dir(run) == folder
        assert paths.images_dir(run) == folder / "images"
        assert paths.pybdsf_root(run) == folder / "pybdsf"
        for kind in ("logs", "catalogs", "gaus_model", "gaus_resid"):
            assert paths.pybdsf_dir(run, kind) == folder / "pybdsf" / kind
        assert paths.cache_dir(run) == folder / "cache"
        assert paths.run_plots_dir(run) == folder / "plots"

    def test_dr2_locations(self, workspace):
        """Test that DR2, standing in for a run, reaches its cutouts, PyBDSF folder and cache under surveys/dr2/."""
        folder = workspace / "surveys" / "dr2"
        assert paths.images_dir(paths.DR2) == folder / "cutouts"
        assert paths.pybdsf_root(paths.DR2) == folder / "pybdsf"
        for kind in ("logs", "catalogs", "gaus_model", "gaus_resid"):
            assert paths.pybdsf_dir(paths.DR2, kind) == folder / "pybdsf" / kind
        assert paths.cache_dir(paths.DR2) == folder / "cache"

    @pytest.mark.parametrize("index, folder", [(0, "0-9999"), (9999, "0-9999"), (10000, "10000-19999"),
                                               (199999, "190000-199999")])
    def test_generated_images_sit_in_folders_of_ten_thousand(self, workspace, index, folder):
        """
        Test that each sampled image sits in its run's images folder, in the folder named for the 10,000 indices it
        falls among, including at the edges of those folders.
        """
        expected = workspace / "runs" / "r" / "images" / folder / f"image{index}.fits"
        assert paths.generated_image_file("r", index) == expected

    @pytest.mark.parametrize("index, folder", [(0, "0-9999"), (9999, "0-9999"), (10000, "10000-19999"),
                                               (199999, "190000-199999")])
    def test_cutouts_sit_in_folders_of_ten_thousand(self, workspace, index, folder):
        """
        Test that each DR2 cutout sits in DR2's cutouts folder, in the folder named for the 10,000 indices it falls
        among, as a run's sampled images do.
        """
        expected = workspace / "surveys" / "dr2" / "cutouts" / folder / f"cutout{index}.fits"
        assert paths.cutout_file(index) == expected

    def test_cutout_folders_follow_the_bin_size(self, workspace, monkeypatch):
        """Test that the cutout folders are as large as IMAGE_BIN_SIZE says, as the image folders are."""
        monkeypatch.setattr(paths, "IMAGE_BIN_SIZE", 10)
        cutouts = paths.images_dir(paths.DR2)
        assert paths.cutout_file(9) == cutouts / "0-9" / "cutout9.fits"
        assert paths.cutout_file(10) == cutouts / "10-19" / "cutout10.fits"

    def test_generated_image_folders_follow_the_bin_size(self, workspace, monkeypatch):
        """Test that the image folders are as large as IMAGE_BIN_SIZE says, so the size is set in one place."""
        monkeypatch.setattr(paths, "IMAGE_BIN_SIZE", 10)
        images = paths.images_dir("r")
        assert paths.generated_image_file("r", 9) == images / "0-9" / "image9.fits"
        assert paths.generated_image_file("r", 10) == images / "10-19" / "image10.fits"

    def test_dr2_is_not_a_run(self, workspace):
        """Test that DR2 has no run folder, no sampled images and no run plots, so no runs/dr2 folder can be made."""
        with pytest.raises(ValueError):
            paths.run_dir(paths.DR2, create=True)
        with pytest.raises(ValueError):
            paths.run_plots_dir(paths.DR2, create=True)
        with pytest.raises(ValueError, match="downloaded cutouts"):
            paths.generated_image_file(paths.DR2, 0, create=True)
        assert not (workspace / "runs").exists()
        assert not (workspace / "surveys").exists()

    def test_dr2_cutout_folder_name_is_refused(self, workspace):
        """Test that DR2's cutout folder name is refused rather than taken as a run name, so no
        runs/dr2_cutouts_download folder can be made."""
        name = "dr2_cutouts_download"
        for location in (paths.run_dir, paths.images_dir, paths.cache_dir, paths.run_plots_dir):
            with pytest.raises(ValueError):
                location(name, create=True)
        with pytest.raises(ValueError):
            paths.pybdsf_dir(name, "logs", create=True)
        with pytest.raises(ValueError):
            paths.generated_image_file(name, 0, create=True)
        assert not (workspace / "runs").exists()

    @pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../escape", "a\\b"])
    def test_rejects_names_that_are_not_plain_folder_names(self, workspace, bad):
        """Test that empty names and paths are rejected rather than joined, so nothing can escape the workspace."""
        with pytest.raises(ValueError):
            paths.images_dir(bad)
        with pytest.raises(ValueError):
            paths.pybdsf_dir("run", bad)


class TestCompleteness:
    """Tests for the completeness locations: a folder per kind of completeness, for a run, and its files."""

    def test_completeness_folders(self, workspace):
        """Test that each kind of completeness has its own folder, in the run's folder."""
        assert paths.completeness_dir("run", "flux") == workspace / "runs" / "run" / "completeness" / "flux"
        assert paths.completeness_dir("run", "size") == workspace / "runs" / "run" / "completeness" / "size"

    @pytest.mark.parametrize("location", [paths.completeness_dir, paths.completeness_fit_file,
                                          paths.completeness_binned_file, paths.completeness_mocks_file,
                                          paths.completeness_plot_file])
    def test_dr2_has_no_completeness(self, workspace, location):
        """
        Test that DR2 has no completeness folder or files, since completeness is estimated from generated images only,
        so none can be made for it.
        """
        with pytest.raises(ValueError, match="DR2 is not a run"):
            location(paths.DR2, "flux", create=True)
        assert not workspace.exists()

    def test_results_sit_in_the_completeness_folder(self, workspace):
        """Test that the fit, the binned completeness, the mock sources and the plot sit in the completeness folder."""
        folder = paths.completeness_dir("run", "flux")
        assert paths.completeness_fit_file("run", "flux") == folder / "fit.json"
        assert paths.completeness_binned_file("run", "flux") == folder / "binned.tsv"
        assert paths.completeness_mocks_file("run", "flux") == folder / "mocks.tsv"
        assert paths.completeness_plot_file("run", "flux") == folder / "plots" / "completeness.png"

    @pytest.mark.parametrize("location, name", [(paths.completeness_fit_file, "fit.json"),
                                                (paths.completeness_binned_file, "binned.tsv"),
                                                (paths.completeness_mocks_file, "mocks.tsv")])
    def test_a_size_bins_results_sit_in_its_own_folder(self, workspace, location, name):
        """Test that a size bin's results sit in a folder named after its edges, made if create is given."""
        folder = paths.completeness_dir("run", "size")
        assert location("run", "size", size_bin=(0.0, 10.0)) == folder / "0-10arcsec" / name
        assert location("run", "size", size_bin=(12.5, 20.0), create=True) == folder / "12.5-20arcsec" / name
        assert (folder / "12.5-20arcsec").is_dir() and not (folder / "0-10arcsec").exists()

    @pytest.mark.parametrize("kind", ["peak", "", "flux/size", "Flux"])
    def test_unknown_kinds_are_refused(self, workspace, kind):
        """Test that a kind of completeness other than flux or size is refused."""
        with pytest.raises(ValueError, match="completeness kind"):
            paths.completeness_dir("run", kind)

    def test_create_for_the_plot_makes_the_plots_folder(self, workspace):
        """Test that create for the plot makes its plots folder, but not the plot."""
        plot = paths.completeness_plot_file("run", "flux", create=True)
        assert plot.parent.is_dir() and not plot.exists()


class TestRLF:
    """
    Tests for the RLF locations: a folder per kind of completeness the RLF is corrected by, for a run, and its plot.
    """

    def test_rlf_folders(self, workspace):
        """Test that the RLF corrected by each kind of completeness has its own folder, in the run's folder."""
        assert paths.rlf_dir("run", "flux") == workspace / "runs" / "run" / "rlf" / "flux"
        assert paths.rlf_dir("run", "size") == workspace / "runs" / "run" / "rlf" / "size"

    @pytest.mark.parametrize("location", [paths.rlf_dir, paths.rlf_file, paths.rlf_plot_file])
    def test_dr2_has_no_rlf_folder(self, workspace, location):
        """Test that DR2 has no RLF folder or files, since it has no completeness to correct an RLF by."""
        with pytest.raises(ValueError, match="DR2 is not a run"):
            location(paths.DR2, "flux", create=True)
        assert not workspace.exists()

    @pytest.mark.parametrize("kind", paths.COMPLETENESS_KINDS)
    def test_rlf_folder_sits_beside_the_completeness_it_uses(self, workspace, kind):
        """Test that an RLF's folder is in the same run as the completeness of the same kind that corrects it."""
        assert paths.rlf_dir("run", kind).parent.parent == paths.completeness_dir("run", kind).parent.parent

    def test_results_sit_in_the_rlf_folder(self, workspace):
        """Test that the RLF's file sits in its folder, and its plot in the plots folder there."""
        folder = paths.rlf_dir("run", "flux")
        assert paths.rlf_file("run", "flux") == folder / "rlf.json"
        assert paths.rlf_plot_file("run", "flux") == folder / "plots" / "rlfs.png"

    @pytest.mark.parametrize("kind", ["peak", "", "flux/size", "Flux"])
    def test_unknown_kinds_are_refused(self, workspace, kind):
        """Test that an RLF corrected by a kind of completeness other than flux or size is refused."""
        with pytest.raises(ValueError, match="completeness kind"):
            paths.rlf_dir("run", kind)

    def test_create_for_the_plot_makes_the_plots_folder(self, workspace):
        """Test that create for the plot makes its plots folder, but not the plot."""
        plot = paths.rlf_plot_file("run", "flux", create=True)
        assert plot.parent.is_dir() and not plot.exists()


class TestConfigs:
    """Tests for the config folder and the config files kept in it."""

    def test_configs_parent_is_diffracc_configs(self):
        """Test that the config files are read from diffracc/configs/ in the repo."""
        assert paths.CONFIGS_PARENT == paths.BASE_PARENT / "diffracc" / "configs"

    def test_every_config_file_is_in_the_configs_folder(self):
        """Test that each stage's top-level settings and the model presets all sit in the config folder."""
        assert paths.COSMOLOGY_CONFIG == paths.CONFIGS_PARENT / "cosmology.toml"
        assert paths.PYBDSF_CONFIG == paths.CONFIGS_PARENT / "pybdsf.toml"
        assert paths.COMPLETENESS_CONFIG == paths.CONFIGS_PARENT / "completeness.toml"
        assert paths.RLF_CONFIG == paths.CONFIGS_PARENT / "rlf.toml"
        assert paths.PREPROCESSING_CONFIG == paths.CONFIGS_PARENT / "preprocessing.toml"
        assert paths.SAMPLING_CONFIG == paths.CONFIGS_PARENT / "sampling.toml"
        assert paths.MODEL_CONFIG_PARENT == paths.CONFIGS_PARENT / "models"

    def test_the_config_files_exist(self):
        """Test that the config files are where paths.py says, and that the model presets are found there."""
        assert paths.COSMOLOGY_CONFIG.is_file()
        assert paths.PYBDSF_CONFIG.is_file()
        assert paths.COMPLETENESS_CONFIG.is_file()
        assert paths.RLF_CONFIG.is_file()
        assert paths.PREPROCESSING_CONFIG.is_file()
        assert paths.SAMPLING_CONFIG.is_file()
        assert len(paths.MODEL_CONFIGS) > 0
        assert all(f.parent == paths.MODEL_CONFIG_PARENT for f in paths.MODEL_CONFIGS.values())


class TestWorkspace:
    """Tests for the storage root and the main folders in it."""

    def test_storage_root_is_the_repos_workspace_folder(self):
        """Test that every data file is kept in one workspace/ folder in the repo, apart from the code."""
        assert paths.STORAGE_PARENT == paths.BASE_PARENT / "workspace"

    def test_main_folders_are_in_the_workspace(self):
        """Test that the surveys, datasets, models and runs each have their own folder in the workspace."""
        assert paths.SURVEY_PARENT == paths.STORAGE_PARENT / "surveys"
        assert paths.DATASET_PARENT == paths.STORAGE_PARENT / "datasets"
        assert paths.MODEL_PARENT == paths.STORAGE_PARENT / "models"
        assert paths.RUN_PARENT == paths.STORAGE_PARENT / "runs"


class TestDR2:
    """Tests for the DR2 folder constants and the files placed in them."""

    def test_dr2_folders(self):
        """Test that the catalogues, their plots and the download bookkeeping sit in surveys/dr2/, and the files derived
        from the downloads in datasets/preprocessing/dr2/."""
        assert paths.DR2_PARENT == paths.SURVEY_PARENT / paths.DR2
        assert paths.CATALOGUE_PARENT == paths.DR2_PARENT / "catalogues"
        assert paths.DOWNLOAD_PARENT == paths.DR2_PARENT / "download"
        assert paths.DR2_PLOTS_PARENT == paths.DR2_PARENT / "plots"
        assert paths.PREPROCESSING_PARENT == paths.DATASET_PARENT / "preprocessing" / paths.DR2

    def test_each_file_sits_in_the_folder_for_its_role(self):
        """Test that each fixed file is placed in the folder for its role, so it moves with that folder."""
        assert paths.RAW_CATALOGUE_PATH.parent == paths.CATALOGUE_PARENT
        assert paths.COMPONENT_CATALOGUE_PATH.parent == paths.CATALOGUE_PARENT
        assert paths.RESOLVED_POSITIONS_PATH.parent == paths.DOWNLOAD_PARENT
        assert paths.DOWNLOAD_ERRORS_PATH.parent == paths.DOWNLOAD_PARENT
        assert paths.STRIPPED_CATALOGUE_PATH.parent == paths.PREPROCESSING_PARENT
        assert paths.CUTOUT_QUALITY_FLAGS_PATH.parent == paths.PREPROCESSING_PARENT


class TestFixedLocationsFromFunctions:
    """Tests for the constants defined through the location functions."""

    def test_cutouts_path_is_the_dr2_images_folder(self):
        """Test that the DR2 cutouts are the images folder of DR2 standing in for a run."""
        assert paths.CUTOUTS_PATH == paths.images_dir(paths.DR2)
        assert paths.CUTOUTS_PATH == paths.DR2_PARENT / "cutouts"


class TestDatasetsAndModels:
    """Tests for the dataset file functions and the model folder and file functions."""

    def test_dataset_files(self, workspace):
        """Test that a dataset's HDF5, cuts summary, pixel transform, plots and cache all sit in its folder under
        datasets/."""
        name = "snr5_peak500_inclusive_clean"
        folder = workspace / "datasets" / name
        assert paths.dataset_dir(name) == folder
        assert paths.dataset_h5(name) == folder / "dataset.h5"
        assert paths.dataset_cuts(name) == folder / "cuts.txt"
        assert paths.dataset_pixel_transform(name) == folder / "pixel_transform.json"
        assert paths.dataset_plots_dir(name) == folder / "plots"
        assert paths.dataset_cache_dir(name) == folder / "cache"

    def test_dataset_name_inverts_dataset_h5(self, workspace):
        """Test that a dataset's name is recovered from its HDF5 file, given as a Path or as a string."""
        name = "snr5_peak500_inclusive_clean"
        assert paths.dataset_name(paths.dataset_h5(name)) == name
        assert paths.dataset_name(str(paths.dataset_h5(name))) == name

    @pytest.mark.parametrize("h5", ["/data/snr5_peak500_inclusive_clean.h5", "dataset.h5"])
    def test_dataset_name_refuses_a_file_that_is_not_a_datasets(self, workspace, h5):
        """Test that a file not named as dataset_h5 names it, or with no folder to name the dataset, is refused rather
        than given a wrong name (an HDF5 file in datasets/ itself would otherwise be named "datasets")."""
        with pytest.raises(ValueError):
            paths.dataset_name(h5)

    def test_model_dir(self, workspace):
        """Test that a model's folder is under models/."""
        assert paths.model_dir("snr5_inclusive_las_tran") == workspace / "models" / "snr5_inclusive_las_tran"

    def test_model_files(self, workspace):
        """Test that every file and folder of a model sits in the model's folder under a fixed name, so renaming the
        folder renames the model."""
        name = "snr5_inclusive_las_tran"
        folder = workspace / "models" / name
        assert paths.model_config_file(name) == folder / "config.json"
        assert paths.model_parameters_file(name) == folder / "parameters.pt"
        assert paths.model_snapshots_dir(name) == folder / "snapshots"
        assert paths.model_convergence_dir(name) == folder / "convergence"
        assert paths.model_split_file(name) == folder / "split.npz"
        assert paths.model_training_file(name) == folder / "training.json"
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

    def test_create_for_a_generated_image_makes_its_folder_only(self, workspace):
        """Test that create=True on a sampled image makes the folder of the indices it falls among, not the image."""
        image = paths.generated_image_file("r", 12345, create=True)
        assert image.parent == paths.images_dir("r") / "10000-19999"
        assert image.parent.is_dir()
        assert not image.exists()

    def test_create_for_a_cutout_makes_its_folder_only(self, workspace):
        """Test that create=True on a DR2 cutout makes the folder of the indices it falls among, not the cutout."""
        cutout = paths.cutout_file(12345, create=True)
        assert cutout.parent == paths.images_dir(paths.DR2) / "10000-19999"
        assert cutout.parent.is_dir()
        assert not cutout.exists()

    def test_create_for_a_model_file_makes_the_model_folder(self, workspace):
        """Test that create=True on a model file makes the model's folder, the parent every model file shares."""
        config = paths.model_config_file("m", create=True)
        assert paths.model_dir("m").is_dir()
        assert not config.exists()


def test_locations_follow_a_monkeypatched_constant(tmp_path, monkeypatch):
    """Test that the location functions read the constants when called, as the workspace fixture relies on."""
    monkeypatch.setattr(paths, "MODEL_PARENT", tmp_path / "elsewhere")
    assert paths.model_dir("m") == tmp_path / "elsewhere" / "m"
