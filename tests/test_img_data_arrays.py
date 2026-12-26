"""
Unit tests for diffracc/utils/img_data_arrays.py.

Each test lays out a tiny run (generated images and their PyBDSF outputs) or training dataset (an HDF5 file of cutouts
with DR2's PyBDSF outputs) in a temporary workspace, with every value a known function of the image's number, and
checks what ImageDataArrays caches and returns.
"""
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.io import fits

from diffracc.utils import img_data_arrays, paths
from diffracc.utils.img_data_arrays import ImageDataArrays, ImageSetArrays

_SHAPE = (80, 80)
_ARRAY_FILES = {f"{name}.npy" for name in ImageSetArrays.NAMES}


def _image_jy(number: int) -> np.ndarray:
    """An image numbered `number`, in Jy/beam: `number` mJy/beam everywhere but its brightest pixel, 4 x `number`."""
    image = np.full(_SHAPE, number * 1e-3, dtype=np.float32)
    image[40, 40] = number * 4e-3
    return image


def _model_jy(number: int) -> np.ndarray:
    """
    The PyBDSF model image of the image numbered `number`, in Jy/beam: 10 x `number` mJy/beam everywhere but its
    brightest pixel, 30 x `number`.
    """
    model = np.full(_SHAPE, number * 1e-2, dtype=np.float32)
    model[20, 30] = number * 3e-2
    return model


def _expected(number: int, generated: bool) -> dict[str, np.ndarray | float]:
    """The value of each array for the image numbered `number`, in the units it is cached in."""
    return {
        "images": _image_jy(number) * 1000,
        "residual_images": np.full(_SHAPE, number * 0.1),
        "model_images": _model_jy(number) * 1000,
        # A generated image's total flux is summed from its PyBDSF catalog; a cutout's is the DR2 catalogue's
        "model_fluxes": number * 3.0 if generated else number * 7.0,
        "model_peak_fluxes": number * 30.0,
        "peak_pixels": number * 4.0,
        # A generated image's prompt is its PEAKJY header; a cutout's, the brightest pixel the model was trained on
        "peak_flux_prompts": number * 2.0 if generated else number * 4.0,
        "sigma_clipped_means": number * -0.01,
        "sigma_clipped_rmsds": number * 0.2,
        # A generated image's LAS is estimated from its PyBDSF catalog; a cutout's is the DR2 catalogue's
        "las_values": number * 1.5 if generated else number * 2.5,
        # A generated image's LAS prompt is its LASIZE header; a cutout's, the catalogue LAS the model was trained on
        "las_prompts": number * 0.5 if generated else number * 2.5,
    }


def _assert_arrays(image_set: ImageSetArrays, numbers: list[int], generated: bool) -> None:
    """Check that every array of an image set holds the expected values of the images numbered, in that order."""
    np.testing.assert_array_equal(image_set.indices, numbers)
    for name in ImageSetArrays.NAMES[1:]:
        expected = np.array([_expected(number, generated)[name] for number in numbers])
        np.testing.assert_allclose(getattr(image_set, name), expected, rtol=1e-6, err_msg=name)


def _write_fits(path: Path, data: np.ndarray, header: dict | None = None) -> None:
    """Write a FITS image, in float32 as PyBDSF and the sampler write them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32))
    hdu.header.update(header or {})
    hdu.writeto(path)


def _write_catalog(run: str, number: int) -> None:
    """
    Write the PyBDSF catalog of the image numbered `number`: three Gaussians whose fluxes sum to 3 x `number` mJy. The
    brightest alone reaches the share of the flux the LAS is estimated from, so the LAS is its size, 1.5 x `number`
    arcsec, though the dim ones lie a degree away.
    """
    flux, major_axis = number * 3e-3, number * 1.5 / 2 / 3600  # Jy, degrees
    columns = {"Total_flux": [flux * 0.01, flux * 0.97, flux * 0.02], "RA": [1.0, 0.0, 0.0], "DEC": [0.0, 0.0, 1.0],
               "DC_Maj": [major_axis] * 3, "DC_Min": [major_axis / 2] * 3, "PA": [0.0] * 3}
    fits.BinTableHDU.from_columns([fits.Column(name=name, format="D", array=values)
                                   for name, values in columns.items()]
                                  ).writeto(paths.pybdsf_dir(run, "catalogs", create=True) / f"image{number}.fits")


def _remove_catalog(run: str, number: int) -> None:
    """Leave an image with what PyBDSF writes when it finds no source: a flag file in place of its catalog."""
    catalog = paths.pybdsf_dir(run, "catalogs") / f"image{number}.fits"
    catalog.unlink()
    catalog.with_name(f"{catalog.name}.flag").touch()


def _write_pybdsf_outputs(run: str, numbers: list[int]) -> None:
    """Write the PyBDSF log, Gaussian residual image and Gaussian model image of each image numbered."""
    for number in numbers:
        log = paths.pybdsf_dir(run, "logs", create=True) / f"image{number}.fits.pybdsf.log"
        log.write_text(f"sigma clipped mean (Stokes I) =  {number * -0.01:.6f} mJy\n"
                       f"sigma clipped rms =  {number * 0.2:.6f} mJy\n", encoding="utf-8")
        _write_fits(paths.pybdsf_dir(run, "gaus_resid") / f"image{number}.fits", np.full(_SHAPE, number * 1e-4))
        _write_fits(paths.pybdsf_dir(run, "gaus_model") / f"image{number}.fits", _model_jy(number))


def _write_run(run: str, numbers: list[int], las_prompted: bool = True) -> None:
    """
    Write a run's generated images, each recording its peak-flux prompt (PEAKJY) and, if the model was prompted with
    LAS, its LAS prompt (LASIZE), and their PyBDSF outputs.
    """
    for number in numbers:
        prompts = {"PEAKJY": number * 2e-3, **({"LASIZE": number * 0.5} if las_prompted else {})}
        _write_fits(paths.images_dir(run, create=True) / f"image{number}.fits", _image_jy(number), prompts)
        _write_catalog(run, number)
    _write_pybdsf_outputs(run, numbers)


def _write_dataset(name: str, numbers: list[int], chunk_rows: int | None = 2, scale: float = 1.0) -> None:
    """
    Write a training dataset's HDF5 file of cutouts, sorted by number, compressed in chunks of `chunk_rows` cutouts by
    5x5 pixels as apply_preprocessing writes them (or not chunked, if None), with each cutout's total flux (mJy) and LAS
    in the DR2 catalogue.
    """
    with h5py.File(paths.dataset_h5(name, create=True), "w") as h5:
        images = np.stack([_image_jy(number) * scale for number in numbers])
        if chunk_rows is None:
            h5["images"] = images
        else:
            h5.create_dataset("images", data=images, compression="gzip", chunks=(chunk_rows, 5, 5))
        h5["indices"] = np.array(numbers)
        h5["cat_info"] = np.array([(number * 7.0, number * 2.5) for number in numbers],
                                  dtype=[("Total_flux", "f8"), ("LAS", "f8")])


def _numbers_in(files: list[Path], folder: str) -> list[int]:
    """The numbers of the files opened in a folder (named by its last part), sorted."""
    return sorted(int(re.search(r"(\d+)", file.name).group(1)) for file in files if file.parent.name == folder)


@pytest.fixture
def opened(monkeypatch):
    """Record each file the image, log, catalog and PyBDSF image readers open, returning the list they are added to."""
    files = []
    for name in ("_extract_image_and_prompts", "_extract_log", "_extract_catalog_flux_and_las",
                 "_extract_residual_image", "_extract_model_image"):
        def recording(path, extract=getattr(img_data_arrays, name), **kwargs):
            files.append(Path(path))
            return extract(path, **kwargs)
        monkeypatch.setattr(img_data_arrays, name, recording)
    return files


class _RecordingLogger:
    """A stand-in logger that records (level, message) pairs, so tests can check what was logged."""

    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda message, *args, **kwargs: self.records.append((level, message))


class TestImageSetArrays:
    """Tests for ImageSetArrays, which holds one image set's arrays, each given or fetched when first used."""

    def test_names_are_the_annotated_arrays(self):
        """Test that NAMES lists every array, the image numbers first."""
        assert ImageSetArrays.NAMES == ("indices", "images", "residual_images", "model_images", "model_fluxes",
                                        "model_peak_fluxes", "peak_pixels", "peak_flux_prompts", "sigma_clipped_means",
                                        "sigma_clipped_rmsds", "las_values", "las_prompts")

    def test_a_given_array_is_used_without_fetching(self):
        """Test that an array given is returned as given, never fetched."""
        def fetch(name):
            raise AssertionError(f"{name} was fetched")
        images = np.zeros((2, 4, 4))
        assert ImageSetArrays(fetch, images=images).images is images

    def test_an_array_not_given_is_fetched_once_and_kept(self):
        """Test that an array not given is fetched by name when first used, and the same array returned after."""
        fetched = []

        def fetch(name):
            fetched.append(name)
            return np.arange(3)
        image_set = ImageSetArrays(fetch)

        first = image_set.model_fluxes
        assert image_set.model_fluxes is first
        assert fetched == ["model_fluxes"]

    def test_an_unknown_array_name_given_raises(self):
        """Test that an array given under a name that is not one of the arrays raises, naming it."""
        with pytest.raises(TypeError, match="image_scale_factors"):
            ImageSetArrays(image_scale_factors=np.ones(2))

    def test_an_unknown_attribute_is_never_fetched(self):
        """Test that an attribute that is not one of the arrays raises AttributeError without being fetched."""
        def fetch(name):
            raise AssertionError(f"{name} was fetched")
        image_set = ImageSetArrays(fetch)
        with pytest.raises(AttributeError, match="no attribute 'not_an_array'"):
            image_set.not_an_array
        assert not hasattr(image_set, "image_scale_factors")

    def test_an_array_neither_given_nor_fetchable_raises(self):
        """Test that, with nothing to fetch from, an array not given raises AttributeError rather than None."""
        with pytest.raises(AttributeError, match="no cache to fetch it from"):
            ImageSetArrays(images=np.zeros((1, 4, 4))).model_fluxes


class TestFind:
    """Tests for the _find function, which finds wanted numbers among sorted numbers."""

    def test_finds_the_wanted_numbers_present_and_skips_the_rest(self):
        """
        Test that each wanted number present is found, giving its position among the wanted and among the numbers,
        and that one absent is skipped, whether it falls between the numbers or beyond the last.
        """
        rows, positions = img_data_arrays._find(np.array([2, 4, 6, 8]), np.array([1, 4, 5, 8, 9]))
        np.testing.assert_array_equal(rows, [1, 3])
        np.testing.assert_array_equal(positions, [1, 3])


class TestInit:
    """Tests for ImageDataArrays.__init__, which sets up a side for each name given and reads nothing."""

    def test_no_names_raises(self, workspace):
        """Test that giving neither a run nor a dataset raises rather than silently giving nothing."""
        with pytest.raises(ValueError, match="needs a run, a dataset, or both"):
            ImageDataArrays()

    @pytest.mark.parametrize("named, side, other_side, error", [
        ({"run": "gen"}, "generated_data", "dataset_data", "no dataset side: .* not given a dataset"),
        ({"dataset": "clean"}, "dataset_data", "generated_data", "no generated side: .* not given a run"),
    ])
    def test_only_the_side_named_can_be_used_and_nothing_is_read(self, workspace, named, side, other_side, error):
        """
        Test that giving only a run, or only a dataset, sets up its side, the same one each time it is used, while using
        the other raises, saying what was not given. Nothing is read or cached: neither name has any files here.
        """
        data = ImageDataArrays(**named)

        assert isinstance(getattr(data, side), ImageSetArrays)
        assert getattr(data, side) is getattr(data, side)
        with pytest.raises(ValueError, match=error):
            getattr(data, other_side)
        assert not paths.cache_dir("gen").exists()
        assert not paths.dataset_cache_dir("clean").exists()


class TestCacheDir:
    """Tests for the _cache_dir method, which decides where each side's arrays are cached."""

    def test_a_run_caches_in_its_cache_folder(self, workspace):
        """Test that a run's arrays are cached in the run's cache folder, whichever dataset the other side uses."""
        assert ImageDataArrays(run="gen", dataset="clean")._cache_dir("gen") == paths.cache_dir("gen")

    def test_the_dataset_side_caches_in_the_datasets_cache_folder(self, workspace):
        """Test that the dataset side, DR2's PyBDSF outputs with a dataset's images, caches in that dataset's folder."""
        assert ImageDataArrays(dataset="clean")._cache_dir(paths.DR2) == paths.dataset_cache_dir("clean")


class TestRunArrays:
    """Tests for building, caching and loading the arrays of a run's generated images."""

    def test_every_array_is_in_physical_units_and_aligned_to_the_image_numbers(self, workspace):
        """
        Test that each array holds each image's own values, in mJy (mJy/beam) and arcsec, sorted by image number: the
        brightest pixels are the image's and its model image's own, the prompts its own headers, the log values its own
        log's, and the model flux that of every Gaussian in its own catalog. Image 10's files are listed before image
        2's, so values placed in listing order would land on the wrong images.
        """
        _write_run("gen", [10, 2, 1])

        _assert_arrays(ImageDataArrays(run="gen").generated_data, [1, 2, 10], generated=True)

    def test_images_not_prompted_with_las_have_nan_las_prompts(self, workspace):
        """
        Test that the images of a model not prompted with LAS (no LASIZE headers) have NaN LAS prompts, and are kept
        with their other arrays as usual.
        """
        _write_run("gen", [1, 2], las_prompted=False)

        generated = ImageDataArrays(run="gen").generated_data

        assert np.isnan(generated.las_prompts).all()
        np.testing.assert_array_equal(generated.indices, [1, 2])
        np.testing.assert_allclose(generated.peak_flux_prompts, [2.0, 4.0])

    def test_the_cache_holds_one_file_per_array(self, workspace):
        """
        Test that a build caches one .npy file per array and nothing else, the image stacks in float32.
        """
        _write_run("gen", [1, 2, 3])

        ImageDataArrays(run="gen").cache_all()

        cache_dir = paths.cache_dir("gen")
        assert {file.name for file in cache_dir.iterdir()} == _ARRAY_FILES
        for name in ("images", "residual_images", "model_images"):
            array = np.load(cache_dir / f"{name}.npy")
            assert array.dtype == np.float32 and array.shape == (3, *_SHAPE)

    def test_using_an_array_caches_every_array_and_loads_only_that_one(self, workspace):
        """
        Test that using one array of a run with no cache builds the whole cache, but loads only the array used,
        and that using it again returns the same array without loading it again.
        """
        _write_run("gen", [1, 2, 3])
        generated = ImageDataArrays(run="gen").generated_data

        model_fluxes = generated.model_fluxes

        assert {file.name for file in paths.cache_dir("gen").iterdir()} == _ARRAY_FILES
        assert set(vars(generated)) == {"_fetch", "model_fluxes"}
        assert generated.model_fluxes is model_fluxes

    def test_cached_arrays_are_loaded_without_reading_any_file(self, workspace, opened):
        """Test that once cached, the arrays are loaded from the cache alone: the run's files may even be gone."""
        _write_run("gen", [1, 2, 3])
        ImageDataArrays(run="gen").cache_all()
        for folder in (paths.images_dir("gen"), paths.pybdsf_dir("gen", "logs"), paths.pybdsf_dir("gen", "catalogs")):
            for file in folder.iterdir():
                file.unlink()
        opened.clear()

        _assert_arrays(ImageDataArrays(run="gen").generated_data, [1, 2, 3], generated=True)
        assert opened == []

    def test_arrays_can_be_memory_mapped(self, workspace):
        """Test that with mmap_mode 'r', each array is a read-only memory map of its cached file."""
        _write_run("gen", [1, 2])

        images = ImageDataArrays(run="gen", mmap_mode="r").generated_data.images

        assert isinstance(images, np.memmap)
        assert not images.flags.writeable

    def test_an_image_a_source_cannot_read_is_dropped_from_every_array(self, workspace):
        """
        Test that an image with no log, one with no catalog (only PyBDSF's flag file), one whose catalog cannot be read,
        and one whose model image cannot be read are dropped from every array, which hold the other images' own values,
        and that each source's drops are warned of.
        """
        _write_run("gen", [1, 2, 3, 4, 5, 6])
        (paths.pybdsf_dir("gen", "logs") / "image2.fits.pybdsf.log").unlink()
        _remove_catalog("gen", 3)
        (paths.pybdsf_dir("gen", "catalogs") / "image6.fits").write_bytes(b"not a FITS file")
        (paths.pybdsf_dir("gen", "gaus_model") / "image4.fits").write_bytes(b"not a FITS file")
        data = ImageDataArrays(run="gen")
        data.logger = _RecordingLogger()

        _assert_arrays(data.generated_data, [1, 5], generated=True)
        warned = [message for level, message in data.logger.records if level == "warning"]
        assert [message.split(":")[0] for message in warned] == ["pybdsf_logs", "pybdsf_catalogs", "pybdsf_gaus_model"]

    def test_each_source_is_read_only_for_the_images_every_earlier_source_read(self, workspace, opened):
        """
        Test that the catalogs are not read for an image already dropped for having no log, nor the image stacks for one
        dropped for having no log or no catalog: each file is opened at most once, however many arrays it gives (a
        catalog gives both the model flux and the LAS), and only while its image is still kept.
        """
        _write_run("gen", [1, 2, 3, 4])
        (paths.pybdsf_dir("gen", "logs") / "image2.fits.pybdsf.log").unlink()
        _remove_catalog("gen", 3)

        ImageDataArrays(run="gen").cache_all()

        assert len(opened) == len(set(opened))
        assert _numbers_in(opened, "logs") == [1, 3, 4]
        for folder in ("catalogs", paths.images_dir("gen").name, "gaus_resid", "gaus_model"):
            assert _numbers_in(opened, folder) == [1, 4], folder

    @pytest.mark.parametrize("missing, folder, rebuilt", [
        ("model_images", "gaus_model", {"model_images", "model_peak_fluxes"}),
        ("model_fluxes", "catalogs", {"model_fluxes", "las_values"}),
        ("las_prompts", "images", {"images", "peak_pixels", "peak_flux_prompts", "las_prompts"}),
    ])
    def test_a_missing_array_is_rebuilt_from_its_source_alone(self, missing, folder, rebuilt, workspace, opened):
        """
        Test that an array missing from a cache (as from a cache made before the array existed) is rebuilt by reading
        only its own source, each cached image's file once, which rewrites that source's arrays and leaves every other
        cached array as it was.
        """
        _write_run("gen", [1, 2, 3])
        ImageDataArrays(run="gen").cache_all()
        cache_dir = paths.cache_dir("gen")
        (cache_dir / f"{missing}.npy").unlink()
        unchanged = {file.name: file.stat().st_mtime_ns for file in cache_dir.iterdir()
                     if file.stem not in rebuilt}
        opened.clear()

        _assert_arrays(ImageDataArrays(run="gen").generated_data, [1, 2, 3], generated=True)

        assert {file.parent.name for file in opened} == {folder}
        assert _numbers_in(opened, folder) == [1, 2, 3]
        assert {name: (cache_dir / name).stat().st_mtime_ns for name in unchanged} == unchanged

    def test_a_rebuild_that_cannot_read_a_cached_image_raises_and_keeps_the_cache(self, workspace):
        """
        Test that rebuilding a missing array raises, saying to delete the cache, when its source can no longer read
        every cached image (the files have changed since), and leaves the rest of the cache as it was.
        """
        _write_run("gen", [1, 2, 3])
        ImageDataArrays(run="gen").cache_all()
        (paths.cache_dir("gen") / "model_images.npy").unlink()
        (paths.pybdsf_dir("gen", "gaus_model") / "image2.fits").unlink()

        with pytest.raises(RuntimeError, match=r"could not read 1 of the 3 cached images .* delete .* to rebuild it"):
            ImageDataArrays(run="gen").generated_data.model_images

        assert {file.name for file in paths.cache_dir("gen").iterdir()} == _ARRAY_FILES - {"model_images.npy"}

    def test_a_cache_without_image_numbers_is_rebuilt(self, workspace):
        """Test that a cache with no cached image numbers is incomplete, so rebuilt whole rather than used."""
        _write_run("gen", [1, 2, 3])
        np.save(paths.cache_dir("gen", create=True) / "images.npy", np.zeros((1, *_SHAPE)))

        _assert_arrays(ImageDataArrays(run="gen").generated_data, [1, 2, 3], generated=True)

    def test_a_run_with_no_images_raises(self, workspace):
        """Test that a run whose images folder has no images raises rather than caching empty arrays."""
        paths.images_dir("gen", create=True)

        with pytest.raises(ValueError, match="gen has no images"):
            ImageDataArrays(run="gen").generated_data.images


class TestDatasetArrays:
    """Tests for building and caching the arrays of a training dataset's cutouts, with DR2's PyBDSF outputs."""

    def test_cutouts_come_from_the_dataset_file_and_their_pybdsf_outputs_from_dr2(self, workspace):
        """
        Test that the dataset side holds the dataset file's cutouts, their total fluxes in the DR2 catalogue, and their
        brightest pixels and catalogue LAS, also as their prompts (the values the model was trained on), with DR2's
        PyBDSF values for each (needing no PyBDSF catalogs), in mJy (mJy/beam) and arcsec, cached in the dataset's cache
        folder. The cutouts DR2 has no log for are dropped, so of the file's blocks of chunks (two cutouts each), one is
        read for its second cutout alone, one for none, and one for both.
        """
        _write_dataset("clean", [3, 5, 9, 12, 20, 30], chunk_rows=2)
        _write_pybdsf_outputs(paths.DR2, [3, 5, 9, 12, 20, 30])
        for number in (3, 9, 12):
            (paths.pybdsf_dir(paths.DR2, "logs") / f"image{number}.fits.pybdsf.log").unlink()

        _assert_arrays(ImageDataArrays(dataset="clean").dataset_data, [5, 20, 30], generated=False)
        assert {file.name for file in paths.dataset_cache_dir("clean").iterdir()} == _ARRAY_FILES
        assert not paths.cache_dir(paths.DR2).exists()

    def test_a_failed_build_leaves_nothing_cached(self, workspace):
        """
        Test that a build failing part-way, here for want of the dataset file's catalogue columns, leaves no array
        cached, not even those of the logs, read before the failure, so the next use builds the cache afresh.
        """
        _write_dataset("clean", [3, 5])
        _write_pybdsf_outputs(paths.DR2, [3, 5])
        with h5py.File(paths.dataset_h5("clean"), "a") as h5:
            del h5["cat_info"]

        with pytest.raises(KeyError, match="cat_info"):
            ImageDataArrays(dataset="clean").dataset_data.sigma_clipped_means
        assert list(paths.dataset_cache_dir("clean").iterdir()) == []

        _write_dataset("clean", [3, 5])
        _assert_arrays(ImageDataArrays(dataset="clean").dataset_data, [3, 5], generated=False)

    def test_an_unchunked_dataset_file_is_read(self, workspace):
        """Test that a dataset file whose images are stored whole, not in chunks, is read as one block."""
        _write_dataset("clean", [3, 5, 9], chunk_rows=None)
        _write_pybdsf_outputs(paths.DR2, [3, 5, 9])

        _assert_arrays(ImageDataArrays(dataset="clean").dataset_data, [3, 5, 9], generated=False)

    def test_each_dataset_caches_its_own_dr2_arrays(self, workspace):
        """
        Test that two datasets sharing DR2's PyBDSF outputs each get their own cutouts, cached in their own folders:
        caching DR2's arrays once would hand every dataset whichever dataset's cutouts were cached first.
        """
        _write_dataset("clean", [3, 5])
        _write_dataset("dirty", [3, 5], scale=2.0)
        _write_pybdsf_outputs(paths.DR2, [3, 5])

        clean = ImageDataArrays(dataset="clean").dataset_data.images
        dirty = ImageDataArrays(dataset="dirty").dataset_data.images

        np.testing.assert_allclose(dirty, 2 * clean)
        assert (paths.dataset_cache_dir("dirty") / "images.npy").exists()

    def test_a_dataset_file_missing_a_cached_cutout_raises(self, workspace):
        """Test that rebuilding the cutouts from a dataset file that no longer has every cached cutout raises."""
        _write_dataset("clean", [3, 5, 9])
        _write_pybdsf_outputs(paths.DR2, [3, 5, 9])
        ImageDataArrays(dataset="clean").cache_all()
        (paths.dataset_cache_dir("clean") / "images.npy").unlink()
        _write_dataset("clean", [3, 9])

        with pytest.raises(ValueError, match="does not have every cutout asked for"):
            ImageDataArrays(dataset="clean").dataset_data.images


class TestCacheAll:
    """Tests for the cache_all method."""

    def test_caches_every_array_of_each_side_named(self, workspace):
        """Test that cache_all caches every array of both sides: the run's in its folder, the dataset's in its own."""
        _write_run("gen", [1, 2])
        _write_dataset("clean", [3, 5])
        _write_pybdsf_outputs(paths.DR2, [3, 5])

        ImageDataArrays(run="gen", dataset="clean").cache_all()

        for cache_dir in (paths.cache_dir("gen"), paths.dataset_cache_dir("clean")):
            assert {file.name for file in cache_dir.iterdir()} == _ARRAY_FILES
