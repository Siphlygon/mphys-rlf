"""
Unit tests for diffracc/utils/img_data_arrays.py.

ImageDataArrays.__init__ orchestrates a heavy pipeline (PyBDSF logs, residual/model FITS, dataset HDF5/FITS,
catalogs) that's out of scope for a unit test - these tests exercise its well-isolated helper methods directly,
via a bare instance built with object.__new__ (bypassing __init__) so only the attributes each method actually
touches need to be set up.
"""
import h5py
import numpy as np
import pytest
from astropy.io import fits

from diffracc.utils import img_data_arrays, paths
from diffracc.utils.img_data_arrays import ImageDataArrays, NamedArrays, ImageSetArrays
from diffracc.utils.logger import get_logger

def _bare_instance(**attrs):
    """
    Build an ImageDataArrays instance without running __init__, with only the given attributes set (plus a logger, and
    the run 'gen' and the dataset 'clean', unless given).
    """
    instance = object.__new__(ImageDataArrays)
    attrs.setdefault("logger", get_logger("test_img_data_arrays"))
    attrs.setdefault("run", "gen")
    attrs.setdefault("dataset", "clean")
    for key, value in attrs.items():
        setattr(instance, key, value)
    return instance


class _RecordingLogger:
    """A stand-in logger that records (level, message) pairs, so tests can check what was logged."""

    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda message, *args, **kwargs: self.records.append((level, message))


class TestImageSetArraysGetArrayNames:
    """Tests for the get_array_names method of the ImageSetArrays dataclass."""

    def test_returns_all_ndarray_field_names(self):
        """Test that get_array_names returns the names of all fields that are numpy ndarrays."""
        names = ImageSetArrays().get_array_names()
        assert set(names) == {
            "images", "residual_images", "model_images", "model_fluxes", "peak_fluxes",
            "sigma_clipped_means", "sigma_clipped_rmsds", "image_scale_factors", "las_values",
        }

    def test_defaults_are_independent_empty_arrays(self):
        """Test that the default values for the ndarray fields are independent empty arrays."""
        # dataclass mutable-default footgun check - two instances must not share the same underlying array
        a, b = ImageSetArrays(), ImageSetArrays()
        a.images = np.array([1.0])
        assert b.images.shape == (0,)


class TestAlignArrays:
    """Tests for the _align_arrays method of the ImageDataArrays class."""

    def test_restricts_to_intersection_of_indices(self):
        """Test that _align_arrays restricts the arrays to the intersection of their indices."""
        source1 = NamedArrays({"a": np.array([10, 20, 30, 50])}, np.array([1, 2, 3, 5]))
        source2 = NamedArrays({"b": np.array([200, 300, 400, 500])}, np.array([2, 3, 4, 5]))
        instance = _bare_instance()

        aligned = instance._align_arrays([source1, source2])

        # intersection of {1,2,3,5} and {2,3,4,5} is {2,3,5}
        np.testing.assert_array_equal(aligned["a"], [20, 30, 50])
        np.testing.assert_array_equal(aligned["b"], [200, 300, 500])

    def test_reorders_source_not_sorted_by_index(self):
        """Test that if a source's indices are not sorted, the arrays are reordered to match the sorted index order."""
        # source1's indices arrive out of order; alignment must still match by index value, not position
        source1 = NamedArrays({"a": np.array([30, 10, 20])}, np.array([3, 1, 2]))
        source2 = NamedArrays({"b": np.array([100, 200, 300])}, np.array([1, 2, 3]))
        instance = _bare_instance()

        aligned = instance._align_arrays([source1, source2])

        np.testing.assert_array_equal(aligned["a"], [10, 20, 30])
        np.testing.assert_array_equal(aligned["b"], [100, 200, 300])

    def test_single_source_returns_all_its_arrays_unfiltered(self):
        """Test that if only a single source is provided, all its arrays are returned unfiltered."""
        source = NamedArrays({"a": np.array([1, 2, 3])}, np.array([0, 1, 2]))
        instance = _bare_instance()
        aligned = instance._align_arrays([source])
        np.testing.assert_array_equal(aligned["a"], [1, 2, 3])

    def test_dropped_images_are_logged_per_source_as_a_warning(self):
        """
        Test that images missing from any source are reported as a warning, with how many each source was missing,
        since they never reach a downstream consumer.
        """
        logs = NamedArrays({"a": np.array([1, 2, 3, 4])}, np.array([1, 2, 3, 4]), "pybdsf_logs")
        catalogs = NamedArrays({"b": np.array([2, 3])}, np.array([2, 3]), "pybdsf_catalogs")
        logger = _RecordingLogger()
        instance = _bare_instance(logger=logger)

        instance._align_arrays([logs, catalogs], run="gen")

        assert len(logger.records) == 1
        level, message = logger.records[0]
        assert level == "warning"
        assert "Aligned 2 of 4 images for gen" in message
        assert "dropped 2" in message
        assert "pybdsf_logs 0" in message
        assert "pybdsf_catalogs 2" in message

    def test_no_drops_is_logged_as_info(self):
        """Test that when every source covers every image, alignment logs at info, not warning."""
        source1 = NamedArrays({"a": np.array([1, 2])}, np.array([1, 2]), "one")
        source2 = NamedArrays({"b": np.array([3, 4])}, np.array([1, 2]), "two")
        logger = _RecordingLogger()
        instance = _bare_instance(logger=logger)

        instance._align_arrays([source1, source2])

        assert [level for level, _ in logger.records] == ["info"]


class TestComputePeakFluxes:
    """Tests for the _compute_peak_fluxes method of the ImageDataArrays class."""

    def test_h5_dataset_path_uses_image_max_directly(self):#
        """Test that when use_dataset_h5=True, the peak fluxes are computed directly from the image max values."""
        images = np.stack([np.full((4, 4), 0.001), np.full((4, 4), 0.002)])  # Jy/beam
        aligned = {"images": images}
        instance = _bare_instance()

        peak_fluxes_mjy, image_max = instance._compute_peak_fluxes(aligned, use_dataset_h5=True, run="x")

        np.testing.assert_allclose(image_max, [0.001, 0.002])
        np.testing.assert_allclose(peak_fluxes_mjy, [1.0, 2.0])  # Jy -> mJy

    def test_run_images_take_their_peak_flux_from_their_prompt(self, workspace):
        """
        Test that when use_dataset_h5=False (a run's images), the peak fluxes are the prompts the images record in
        Jy/beam, converted to mJy, whatever the images' brightest pixels, and with no maxvals file needed.
        """
        images = np.stack([np.full((4, 4), 0.010), np.full((4, 4), 0.030)])  # Jy/beam
        aligned = {"images": images, "peak_fluxes_jy": np.array([0.004, 0.005])}
        instance = _bare_instance()

        peak_fluxes_mjy, image_max = instance._compute_peak_fluxes(aligned, use_dataset_h5=False, run="gen")

        np.testing.assert_allclose(peak_fluxes_mjy, [4.0, 5.0])
        np.testing.assert_allclose(image_max, [0.010, 0.030])
        assert not paths.maxvals_file("gen").exists()


class TestGetDatasetArraysFromFiles:
    """Tests for the get_dataset_arrays_from_files method, fed through alignment as __init__ does."""

    def test_output_feeds_the_prompts_through_to_the_peak_fluxes(self, workspace):
        """
        Test that the arrays read from a run's FITS files carry each image's PEAKJY prompt under the key
        _compute_peak_fluxes reads, so the run's peak fluxes are its prompts end to end (FITS -> align -> peak flux).
        """
        images_dir = paths.images_dir("gen", create=True)
        prompts_jy = np.array([0.004, 0.005, 0.006])
        for i, prompt in enumerate(prompts_jy):
            hdu = fits.PrimaryHDU(data=np.full((4, 4), 2 * prompt, dtype=np.float32))
            hdu.header["PEAKJY"] = float(prompt)
            hdu.writeto(images_dir / f"image{i}.fits")

        instance = _bare_instance()
        source = instance.get_dataset_arrays_from_files("gen")
        aligned = instance._align_arrays([source])
        peak_fluxes_mjy, _ = instance._compute_peak_fluxes(aligned, use_dataset_h5=False, run="gen")

        np.testing.assert_allclose(np.sort(peak_fluxes_mjy), prompts_jy * 1000)


class TestGetDatasetArraysFromH5:
    """Tests for the get_dataset_arrays_from_h5 method."""

    def test_reads_the_named_datasets_h5_file(self, workspace):
        """Test that the dataset side's images, indices and LAS are read from the HDF5 file of the dataset named."""
        images = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
        with h5py.File(paths.dataset_h5("clean", create=True), "w") as f:
            f["images"] = images
            f["indices"] = np.array([5, 9])
            f["cat_info"] = np.array([(12.0,), (30.0,)], dtype=[("LAS", "f8")])

        source = _bare_instance(dataset="clean").get_dataset_arrays_from_h5()

        np.testing.assert_array_equal(source.arrays["images"], images)
        np.testing.assert_array_equal(source.indices, [5, 9])
        np.testing.assert_array_equal(source.arrays["las_values"], [12.0, 30.0])


class TestGetCatalogArrays:
    """Tests for the get_catalog_arrays method."""

    def test_unpacks_indices_and_sizes_in_returned_order(self, workspace, monkeypatch):
        """
        Test that the (indices, sizes) returned by estimate_angular_sizes become the source's indices and las_values
        respectively, not the other way round.
        """
        indices = np.array([3, 7, 11])
        sizes = np.array([12.5, 40.25, 88.75])

        class FakeEstimator:
            def estimate_angular_sizes(self, **kwargs):
                return indices, sizes

        monkeypatch.setattr(img_data_arrays, "AngularSizeEstimator", FakeEstimator)
        instance = _bare_instance()

        source = instance.get_catalog_arrays("gen")

        np.testing.assert_array_equal(source.indices, indices)
        np.testing.assert_array_equal(source.arrays["las_values"], sizes)

    def test_sizes_pybdsf_catalogs_and_saves_las_values_in_the_cache_folder(self, workspace, monkeypatch):
        """
        Test that the sizes are estimated from the run's PyBDSF catalogs and saved to las_values.csv in its cache
        folder, which is made if it does not exist yet.
        """
        calls = []

        class FakeEstimator:
            def estimate_angular_sizes(self, **kwargs):
                calls.append(kwargs)
                return np.array([0]), np.array([1.0])

        monkeypatch.setattr(img_data_arrays, "AngularSizeEstimator", FakeEstimator)

        _bare_instance().get_catalog_arrays("gen")

        assert calls[0]["fits_dir"] == paths.pybdsf_dir("gen", "catalogs")
        assert calls[0]["output_file"] == paths.cache_dir("gen") / "las_values.csv"
        assert paths.cache_dir("gen").is_dir()


class TestCacheDir:
    """Tests for the _cache_dir method, which decides where each side's arrays are cached."""

    def test_a_run_caches_in_its_cache_folder(self, workspace):
        """Test that a run's arrays are cached in the run's cache folder, whichever dataset the other side uses."""
        assert _bare_instance(dataset="clean")._cache_dir("gen") == paths.cache_dir("gen")

    def test_the_dataset_side_caches_in_the_datasets_cache_folder(self, workspace):
        """Test that the dataset side, DR2's PyBDSF outputs with a dataset's images, caches in that dataset's folder."""
        assert _bare_instance(dataset="clean")._cache_dir(paths.DR2) == paths.dataset_cache_dir("clean")

    def test_datasets_do_not_share_their_arrays(self, workspace):
        """
        Test that the dataset-side arrays cached for one dataset are not loaded for another, though both sit on DR2's
        PyBDSF outputs: caching on DR2 alone would hand every dataset whichever arrays were cached first.
        """
        clean = _bare_instance(dataset="clean")
        dirty = _bare_instance(dataset="dirty")
        arrays = {name: np.arange(3).astype(np.float64) for name in ImageSetArrays().get_array_names()}

        clean.save_arrays(paths.DR2, **arrays)

        clean.load_from_cache(paths.DR2)
        with pytest.raises(FileNotFoundError):
            dirty.load_from_cache(paths.DR2)


class TestBuildImageSetArrays:
    """Tests for the _build_image_set_arrays method of the ImageDataArrays class."""

    def _aligned(self, n=3):
        """Helper to create a dict of aligned arrays for testing _build_image_set_arrays."""
        images = np.stack([np.full((4, 4), float(i + 1)) for i in range(n)])  # image max = i+1
        return {
            "images": images,
            "residual_images": np.ones((n, 4, 4)),
            "model_images": np.full((n, 4, 4), 2.0),
            "normalized_model_fluxes": np.full(n, 3.0),
            "las_values": np.arange(n),
            "sigma_clipped_means": np.full(n, 0.5),
            "sigma_clipped_rmsds": np.full(n, 0.1),
        }

    def test_dataset_images_are_converted_to_mjy(self):
        """
        Test that the dataset side's images, PyBDSF arrays and peak fluxes, whose peak flux is each image's brightest
        pixel, are converted from Jy to mJy.
        """
        aligned = self._aligned(n=2)
        data = _bare_instance()._build_image_set_arrays(paths.DR2, aligned, use_dataset_h5=True)

        np.testing.assert_allclose(data.image_scale_factors, [1000.0, 1000.0])
        np.testing.assert_allclose(data.images, aligned["images"] * 1000.0)
        np.testing.assert_allclose(data.model_fluxes, aligned["normalized_model_fluxes"] * 1000.0)
        np.testing.assert_allclose(data.peak_fluxes, [1000.0, 2000.0])

    def test_las_values_pass_through_unscaled(self):
        """Test that the LAS values are passed through unscaled."""
        aligned = self._aligned(n=3)
        data = _bare_instance()._build_image_set_arrays(paths.DR2, aligned, use_dataset_h5=True)
        np.testing.assert_array_equal(data.las_values, aligned["las_values"])


class TestLoadFromCacheAndSaveArrays:
    """Tests for the load_from_cache and save_arrays methods of the ImageDataArrays class."""

    def _instance(self):
        """
        Helper to create a bare ImageDataArrays instance with a logger for testing load_from_cache and save_arrays.
        """
        return _bare_instance(logger=get_logger("test_img_data_arrays"))

    def test_round_trips_all_arrays_through_save_and_load(self, workspace):
        """Test that saving arrays to disk and then loading them back returns the same data."""
        instance = self._instance()
        paths.cache_dir("gen", create=True)
        arrays = {name: np.arange(5).astype(np.float64) for name in ImageSetArrays().get_array_names()}

        instance.save_arrays("gen", **arrays)
        loaded = instance.load_from_cache("gen")

        for name, expected in arrays.items():
            np.testing.assert_array_equal(getattr(loaded, name), expected)

    def test_missing_array_file_raises_file_not_found(self, workspace):
        """Test that loading a non-existent array file raises a FileNotFoundError."""
        instance = self._instance()
        paths.cache_dir("gen", create=True)
        with pytest.raises(FileNotFoundError):
            instance.load_from_cache("gen")

    def test_save_arrays_ignores_non_ndarray_kwargs(self, workspace):
        """Test that save_arrays ignores any keyword arguments that are not numpy ndarrays."""
        instance = self._instance()
        paths.cache_dir("gen", create=True)
        instance.save_arrays("gen", images=np.array([1.0, 2.0]), not_an_array="hello")
        assert (paths.cache_dir("gen") / "images.npy").exists()
        assert not (paths.cache_dir("gen") / "not_an_array.npy").exists()

    def test_save_arrays_creates_a_missing_cache_dir(self, workspace):
        """Test that save_arrays creates the cache directory if it does not exist yet (e.g. a new h5 file's)."""
        instance = self._instance()
        instance.save_arrays("gen", images=np.array([1.0]))
        assert (paths.cache_dir("gen") / "images.npy").exists()


class TestSaveAllArrays:
    """Tests for the save_all_arrays method of the ImageDataArrays class."""

    def test_saves_arrays_for_both_sides(self, workspace):
        """Test that save_all_arrays saves each side's arrays: a run's to its folder, a dataset's to the dataset's."""
        instance = _bare_instance(
            dataset_data=ImageSetArrays(images=np.array([1.0])),
            generated_data=ImageSetArrays(images=np.array([2.0])),
        )

        instance.save_all_arrays()

        np.testing.assert_array_equal(np.load(paths.dataset_cache_dir("clean") / "images.npy"), [1.0])
        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])

    def test_only_runs_restricts_which_side_is_saved(self, workspace):
        """Test that specifying only_runs restricts the saving to the sides whose run (or DR2) is listed."""
        instance = _bare_instance(
            dataset_data=ImageSetArrays(images=np.array([1.0])),
            generated_data=ImageSetArrays(images=np.array([2.0])),
        )

        instance.save_all_arrays(only_runs={"gen"})

        assert not paths.dataset_cache_dir("clean").exists()
        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])

    def test_skips_a_side_that_was_not_named(self, workspace):
        """Test that a side left as None (its name not given) is skipped rather than crashing the save."""
        instance = _bare_instance(dataset=None, dataset_data=None,
                                  generated_data=ImageSetArrays(images=np.array([2.0])))

        instance.save_all_arrays()

        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])


class TestInitSides:
    """Tests for the sides ImageDataArrays.__init__ builds: one per name given."""

    def test_a_run_alone_loads_the_generated_side_and_leaves_the_other_none(self, workspace):
        """
        Test that giving only a run loads its cached arrays and never touches the dataset side, whose inputs here do
        not exist (building it would fail).
        """
        arrays = {name: np.arange(3).astype(np.float64) for name in ImageSetArrays().get_array_names()}
        _bare_instance().save_arrays("gen", **arrays)

        data_arrays = ImageDataArrays(run="gen")

        np.testing.assert_array_equal(data_arrays.generated_data.images, arrays["images"])
        assert data_arrays.dataset_data is None

    def test_a_dataset_alone_loads_the_dataset_side_and_leaves_the_other_none(self, workspace):
        """Test that giving only a dataset loads its cached arrays, from the dataset's cache folder, and no run's."""
        arrays = {name: np.arange(4).astype(np.float64) for name in ImageSetArrays().get_array_names()}
        _bare_instance(dataset="clean").save_arrays(paths.DR2, **arrays)

        data_arrays = ImageDataArrays(dataset="clean")

        np.testing.assert_array_equal(data_arrays.dataset_data.images, arrays["images"])
        assert data_arrays.generated_data is None

    def test_no_names_raises(self, workspace):
        """Test that giving neither a run nor a dataset raises rather than silently building nothing."""
        with pytest.raises(ValueError, match="needs a run, a dataset, or both"):
            ImageDataArrays()
