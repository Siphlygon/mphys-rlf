"""
Unit tests for diffracc/utils/img_data_arrays.py.

ImageDataArrays.__init__ orchestrates a heavy pipeline (PyBDSF logs, residual/model FITS, dataset HDF5/FITS,
catalogs) that's out of scope for a unit test - these tests exercise its well-isolated helper methods directly,
via a bare instance built with object.__new__ (bypassing __init__) so only the attributes each method actually
touches need to be set up.
"""
import numpy as np
import pytest
from astropy.io import fits

from diffracc.utils import img_data_arrays, paths
from diffracc.utils.img_data_arrays import ImageDataArrays, NamedArrays, SubdirData
from diffracc.utils.logger import get_logger

# A config with no HDF5 dataset, so every subdir caches directly in its cache folder (paths.cache_dir)
_NO_H5_CONFIG = {"dataset_subdir": "dset", "generated_subdir": "gen", "train_data_path": "None"}


def _bare_instance(**attrs):
    """
    Build an ImageDataArrays instance without running __init__, with only the given attributes set (plus a logger and
    a no-HDF5 config unless given).
    """
    instance = object.__new__(ImageDataArrays)
    attrs.setdefault("logger", get_logger("test_img_data_arrays"))
    attrs.setdefault("config", dict(_NO_H5_CONFIG))
    for key, value in attrs.items():
        setattr(instance, key, value)
    return instance


class _RecordingLogger:
    """A stand-in logger that records (level, message) pairs, so tests can check what was logged."""

    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda message, *args, **kwargs: self.records.append((level, message))


class TestSubdirDataGetArrayNames:
    """Tests for the get_array_names method of the SubdirData dataclass."""

    def test_returns_all_ndarray_field_names(self):
        """Test that get_array_names returns the names of all fields that are numpy ndarrays."""
        names = SubdirData().get_array_names()
        assert set(names) == {
            "images", "residual_images", "model_images", "model_fluxes", "peak_fluxes",
            "sigma_clipped_means", "sigma_clipped_rmsds", "image_scale_factors", "las_values",
        }

    def test_defaults_are_independent_empty_arrays(self):
        """Test that the default values for the ndarray fields are independent empty arrays."""
        # dataclass mutable-default footgun check - two instances must not share the same underlying array
        a, b = SubdirData(), SubdirData()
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

        instance._align_arrays([logs, catalogs], subdir="gen")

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

        peak_fluxes_mjy, image_max = instance._compute_peak_fluxes(aligned, use_dataset_h5=True, subdir="x")

        np.testing.assert_allclose(image_max, [0.001, 0.002])
        np.testing.assert_allclose(peak_fluxes_mjy, [1.0, 2.0])  # Jy -> mJy

    def test_fits_path_inverts_the_power_transform(self, workspace):
        """Test that when use_dataset_h5=False, the peak fluxes are computed by inverting the power transform."""
        from diffracc.utils.power_transform import PeakFluxPowerTransformer

        paths.cache_dir("gen", create=True)
        rng = np.random.default_rng(0)
        maxvals = np.abs(rng.normal(5, 1, 30)) + 1.0
        images = np.stack([np.full((4, 4), v) for v in maxvals])
        np.save(paths.maxvals_file("gen"), maxvals)
        pt = PeakFluxPowerTransformer("gen")
        true_peak_mjy = maxvals[:5]
        transformed = pt.transform(true_peak_mjy / 1000)
        aligned = {"images": images[:5], "peak_fluxes_transformed": transformed}
        instance = _bare_instance()

        peak_fluxes_mjy, image_max = instance._compute_peak_fluxes(aligned, use_dataset_h5=False, subdir="gen")

        np.testing.assert_allclose(peak_fluxes_mjy, true_peak_mjy, rtol=1e-4)
        np.testing.assert_allclose(image_max, maxvals[:5])

    def test_fits_path_without_maxvals_raises_and_writes_nothing(self, workspace):
        """
        Test that without the training set's maxvals file the FITS path raises, rather than fitting the transform to
        these images' own maxima and caching that as the subdir's maxvals.
        """
        paths.cache_dir("gen", create=True)
        aligned = {"images": np.ones((3, 4, 4)), "peak_fluxes_transformed": np.zeros(3)}
        instance = _bare_instance()

        with pytest.raises(FileNotFoundError):
            instance._compute_peak_fluxes(aligned, use_dataset_h5=False, subdir="gen")
        assert not (paths.maxvals_file("gen")).exists()


class TestGetDatasetArraysFromFiles:
    """Tests for the get_dataset_arrays_from_files method, fed through alignment as __init__ does."""

    def test_output_feeds_peak_flux_inversion(self, workspace):
        """
        Test that the arrays read from FITS files carry the key _compute_peak_fluxes reads, so the generated-images
        path recovers the prompted peak fluxes end to end (FITS -> align -> invert).
        """
        from diffracc.utils.power_transform import PeakFluxPowerTransformer

        images_dir = paths.images_dir("gen", create=True)

        paths.cache_dir("gen", create=True)
        maxvals = np.abs(np.random.default_rng(1).normal(5, 1, 30)) + 1.0
        np.save(paths.maxvals_file("gen"), maxvals)
        pt = PeakFluxPowerTransformer("gen")

        true_peak_mjy = np.array([4.0, 5.0, 6.0])
        for i, (peak, fxscld) in enumerate(zip(true_peak_mjy, pt.transform(true_peak_mjy / 1000))):
            hdu = fits.PrimaryHDU(data=np.full((4, 4), peak, dtype=np.float32))
            hdu.header["FXSCLD"] = float(fxscld)
            hdu.writeto(images_dir / f"image{i}.fits")

        instance = _bare_instance()
        source = instance.get_dataset_arrays_from_files("gen")
        aligned = instance._align_arrays([source])
        peak_fluxes_mjy, _ = instance._compute_peak_fluxes(aligned, use_dataset_h5=False, subdir="gen")

        np.testing.assert_allclose(np.sort(peak_fluxes_mjy), true_peak_mjy, rtol=1e-4)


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
        Test that the sizes are estimated from the subdir's PyBDSF catalogs and saved to las_values.csv in its cache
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
    """Tests for the _cache_dir method, which decides where each subdir's arrays are cached."""

    def _h5_config(self, train_data_path):
        return {"dataset_subdir": "dset", "generated_subdir": "gen", "train_data_path": train_data_path}

    def test_generated_subdir_caches_directly_under_its_name(self, workspace):
        """Test that the generated subdir caches in its cache folder even when a dataset h5 is configured."""
        instance = _bare_instance(config=self._h5_config(str(paths.dataset_h5("clean"))))
        assert instance._cache_dir("gen") == paths.cache_dir("gen")

    def test_dataset_subdir_with_h5_caches_in_the_datasets_cache_folder(self, workspace):
        """Test that the dataset subdir caches in the cache folder of the dataset the configured h5 file belongs to."""
        instance = _bare_instance(config=self._h5_config(str(paths.dataset_h5("clean"))))
        assert instance._cache_dir("dset") == paths.dataset_cache_dir("clean")

    def test_dataset_subdir_without_h5_caches_directly_under_its_name(self, workspace):
        """Test that with no dataset h5 configured, the dataset subdir caches in its cache folder."""
        instance = _bare_instance(config=self._h5_config("None"))
        assert instance._cache_dir("dset") == paths.cache_dir("dset")

    def test_configs_with_different_h5_files_do_not_share_dataset_arrays(self, workspace):
        """
        Test that dataset arrays cached for one h5 file are not loaded by a config using another - previously both
        cached to the dataset subdir's cache folder, so whichever ran first supplied the dataset arrays for every
        config.
        """
        clean = _bare_instance(config=self._h5_config(str(paths.dataset_h5("clean"))))
        dirty = _bare_instance(config=self._h5_config(str(paths.dataset_h5("dirty"))))
        arrays = {name: np.arange(3).astype(np.float64) for name in SubdirData().get_array_names()}

        clean.save_arrays("dset", **arrays)

        clean.load_from_cache("dset")
        with pytest.raises(FileNotFoundError):
            dirty.load_from_cache("dset")


class TestBuildSubdirData:
    """Tests for the _build_subdir_data method of the ImageDataArrays class."""

    def _aligned(self, n=3):
        """Helper to create a dict of aligned arrays for testing _build_subdir_data."""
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

    def test_do_unscaling_true_scales_by_recovered_peak_flux_ratio(self):
        """
        Test that when do_unscaling=True, the images and model fluxes are scaled by the ratio of recovered peak flux to
        image max.
        """
        instance = _bare_instance(config={"do_unscaling": "True"})
        aligned = self._aligned(n=2)
        # use_dataset_h5=True so peak_fluxes_mjy = image_max * 1000 directly, giving scale factor = 1000 always
        data = instance._build_subdir_data("gen", aligned, use_dataset_h5=True)

        np.testing.assert_allclose(data.image_scale_factors, [1000.0, 1000.0])
        np.testing.assert_allclose(data.images, aligned["images"] * 1000.0)
        np.testing.assert_allclose(data.model_fluxes, aligned["normalized_model_fluxes"] * 1000.0)
        np.testing.assert_allclose(data.peak_fluxes, [1000.0, 2000.0])

    def test_do_unscaling_false_leaves_scale_factors_as_ones(self):
        """Test that when do_unscaling=False, the image scale factors are left as ones."""
        instance = _bare_instance(config={"do_unscaling": "False"})
        aligned = self._aligned(n=2)

        data = instance._build_subdir_data("gen", aligned, use_dataset_h5=True)

        np.testing.assert_allclose(data.image_scale_factors, [1.0, 1.0])
        np.testing.assert_allclose(data.images, aligned["images"])
        np.testing.assert_allclose(data.model_fluxes, aligned["normalized_model_fluxes"])

    def test_las_values_pass_through_unscaled(self):
        """Test that the LAS values are passed through unscaled."""
        instance = _bare_instance(config={"do_unscaling": "True"})
        aligned = self._aligned(n=3)
        data = instance._build_subdir_data("gen", aligned, use_dataset_h5=True)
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
        arrays = {name: np.arange(5).astype(np.float64) for name in SubdirData().get_array_names()}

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

    def test_saves_arrays_for_both_subdirs(self, workspace):
        """Test that save_all_arrays saves the arrays for both the dataset and generated subdirectories."""
        instance = _bare_instance(
            logger=get_logger("test_img_data_arrays"),
            config={"dataset_subdir": "dset", "generated_subdir": "gen", "train_data_path": "None"},
            dataset_data=SubdirData(images=np.array([1.0])),
            generated_data=SubdirData(images=np.array([2.0])),
        )
        paths.cache_dir("dset", create=True)
        paths.cache_dir("gen", create=True)

        instance.save_all_arrays()

        np.testing.assert_array_equal(np.load(paths.cache_dir("dset") / "images.npy"), [1.0])
        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])

    def test_only_subdirs_restricts_which_subdir_is_saved(self, workspace):
        """Test that specifying only_subdirs restricts the saving to only those subdirectories."""
        instance = _bare_instance(
            logger=get_logger("test_img_data_arrays"),
            config={"dataset_subdir": "dset", "generated_subdir": "gen", "train_data_path": "None"},
            dataset_data=SubdirData(images=np.array([1.0])),
            generated_data=SubdirData(images=np.array([2.0])),
        )
        paths.cache_dir("dset", create=True)
        paths.cache_dir("gen", create=True)

        instance.save_all_arrays(only_subdirs={"gen"})

        assert not (paths.cache_dir("dset") / "images.npy").exists()
        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])

    def test_skips_a_side_that_was_not_built(self, workspace):
        """Test that a side left as None (built with `only`) is skipped rather than crashing the save."""
        instance = _bare_instance(
            config={"dataset_subdir": "dset", "generated_subdir": "gen", "train_data_path": "None"},
            dataset_data=None,
            generated_data=SubdirData(images=np.array([2.0])),
        )

        instance.save_all_arrays()

        assert not paths.cache_dir("dset").exists()
        np.testing.assert_array_equal(np.load(paths.cache_dir("gen") / "images.npy"), [2.0])


class TestInitOnly:
    """Tests for the `only` argument of ImageDataArrays.__init__."""

    @pytest.fixture
    def config_name(self, monkeypatch):
        """Point paths.config at a single no-HDF5 test section and return its name."""
        monkeypatch.setattr(paths, "config", {"cfg": dict(_NO_H5_CONFIG)})
        return "cfg"

    def test_only_generated_loads_that_side_and_leaves_the_other_none(self, workspace, config_name):
        """
        Test that only='generated' loads the generated cache and never touches the dataset side, whose inputs here do
        not exist (building it would fail).
        """
        arrays = {name: np.arange(3).astype(np.float64) for name in SubdirData().get_array_names()}
        _bare_instance().save_arrays("gen", **arrays)

        data_arrays = ImageDataArrays(config_name, only="generated")

        np.testing.assert_array_equal(data_arrays.generated_data.images, arrays["images"])
        assert data_arrays.dataset_data is None

    def test_invalid_only_raises(self, workspace, config_name):
        """Test that an unrecognised `only` value raises rather than silently building nothing."""
        with pytest.raises(ValueError):
            ImageDataArrays(config_name, only="generted")
