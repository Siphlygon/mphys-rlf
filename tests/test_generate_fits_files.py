"""
Unit tests for diffracc/sampling/generate_fits_files.py.

sample()'s heavy dependencies (the diffusion Sampler and the model load) are always monkeypatched out with fakes below
- no real model loading or diffusion sampling runs in these tests. The images are written for real, into a temporary
workspace, and read back. Only get_path_from_index's pure path logic and sample()'s own orchestration logic
(distribution selection, skip-if-nothing-to-do, image scaling, prompts and headers from the model's training record, the
FITS files written, index-collision avoidance) are under test.
"""
import numpy as np
import pytest
from astropy.io import fits

from diffracc.model.training_record import TrainingRecord
from diffracc.sampling import generate_fits_files as gff
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform

# The transforms a model's training record holds for its peak-flux and LAS context values: Box-Cox fits to values like
# the training set's, in Jy/beam and arcsec
_PEAK_TRANSFORM = PowerTransform(lmbda=-0.06, mean=-5.9, scale=2.6)
_LAS_TRANSFORM = PowerTransform(lmbda=0.2, mean=4.5, scale=1.3)


class TestGetPathFromIndex:
    """Tests for get_path_from_index()'s binning and path construction logic."""

    def test_bin_naming_matches_index_range(self):
        """Test that the bin naming in the path matches the expected range of indices for a given bin size."""
        expected = paths.images_dir("mysubdir") / "0-9" / "image5.fits"
        assert gff.get_path_from_index(5, "mysubdir", bin_size=10) == expected

    def test_bin_boundaries(self):
        """Test that the bin boundaries are calculated correctly for various indices and bin sizes."""
        images = paths.images_dir("s")
        assert gff.get_path_from_index(0, "s", bin_size=10) == images / "0-9" / "image0.fits"
        assert gff.get_path_from_index(9, "s", bin_size=10) == images / "0-9" / "image9.fits"
        assert gff.get_path_from_index(10, "s", bin_size=10) == images / "10-19" / "image10.fits"

    def test_respects_custom_bin_size(self):
        """Test that the function respects a custom bin size."""
        assert gff.get_path_from_index(4, "s", bin_size=2) == paths.images_dir("s") / "4-5" / "image4.fits"


class _FakeSampler:
    """Stand-in for diffracc.model.sampler.Sampler - no real model loading or diffusion sampling."""
    instances = []

    def __init__(self, n_samples, timesteps, pixel_transform=None):
        self.init_args = (n_samples, timesteps)
        self.pixel_transform = pixel_transform
        self.get_fpeak_calls = []
        self.quick_sample_calls = []
        # read by _load_sampling_model when placing the model on a GPU
        self.settings = {"n_devices": 1}
        _FakeSampler.instances.append(self)

    def get_fpeak_model_dist(self, train_set_path, max_vals=None):
        """Helper function to return a dummy function for the peak flux model distribution."""
        self.get_fpeak_calls.append((train_set_path, max_vals))
        return lambda n: np.full(n, 0.5)

    def quick_sample(self, model_name, model=None, context=None, n_samples=None, distribute_model=None):
        """
        Helper function to return a dummy array of samples with shape (batch, T, C, H, W), matching
        Sampler.quick_sample's real numpy.ndarray return type.
        """
        self.quick_sample_calls.append((model_name, model, context, n_samples, distribute_model))
        batch = context.shape[0]
        # shape (batch, T, C, H, W); sample() reads samples[i, -1, 0, :, :] - each image has internal variation
        # (0..63) offset per-sample so im_max != im_min for the 0-1 scaling branch, and images are distinguishable.
        return np.stack([np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8) + i * 1000 for i in range(batch)])


class _FakeModel:
    """
    Stand-in for the loaded torch model - sample() only loads it, calls .eval(), and hands it to quick_sample.
    `load_calls` records every load so the once-per-run hoist can be asserted.
    """
    load_calls = []

    @classmethod
    def load(cls, model_name, *args, **kwargs):
        """Stand-in for model_utils.load_model."""
        cls.load_calls.append(model_name)
        return cls()

    def eval(self):
        """nn.Module.eval() returns self, so mirror that - _load_sampling_model returns the result directly."""
        return self


@pytest.fixture(autouse=True)
def _clear_fake_instances():
    """Clear the recorded _FakeSampler instances and _FakeModel loads before and after each test to ensure isolation."""
    _FakeSampler.instances = []
    _FakeModel.load_calls = []
    yield
    _FakeSampler.instances = []
    _FakeModel.load_calls = []


@pytest.fixture
def patched_sample_deps(monkeypatch, tmp_path, workspace):
    """
    Monkeypatch out the heavy dependencies of sample() with fakes, point every paths.py location at a temporary
    workspace (see the workspace fixture), and give the model the training record of a model trained on raw pixels and
    conditioned on peak flux alone.
    """
    monkeypatch.setattr(gff.sampler, "Sampler", _FakeSampler)
    monkeypatch.setattr(gff.model_utils, "load_model", _FakeModel.load)
    _raw_pixel_record().save("LOFAR_model")
    return tmp_path


def _raw_pixel_record(**overrides) -> TrainingRecord:
    """
    The training record of a model trained on raw Jy/beam pixels and conditioned on peak flux alone, with any field
    overridden.
    """
    fields = dict(dataset="tiny_dataset", n_images=10, effective_batch_size=4, pixel_transform=None,
                  context_transforms={"max_values_tr": _PEAK_TRANSFORM})
    fields.update(overrides)
    return TrainingRecord(**fields)


def _las_record(**overrides) -> TrainingRecord:
    """The training record of a model trained on raw Jy/beam pixels and conditioned on peak flux and LAS."""
    return _raw_pixel_record(context_transforms={"max_values_tr": _PEAK_TRANSFORM, "las_values_tr": _LAS_TRANSFORM},
                             **overrides)


def _base_args(**overrides) -> gff.SampleArgs:
    """Return a base set of arguments for sample(), with optional overrides for specific tests."""
    defaults = dict(
        batch_size=4, timesteps=10, use_cpu=True, n_samples=3, generated_subdir="generated",
        distribution="dataset", lower_bound=0.0, upper_bound=1.0,
        preserve_values=True, model_name="LOFAR_model", folder_size=100,
    )
    defaults.update(overrides)
    return gff.SampleArgs(**defaults)


def _written_images() -> list[tuple[np.ndarray, fits.Header]]:
    """The images sample() wrote for the run 'generated', each with its FITS header, in index order."""
    files = sorted(paths.images_dir("generated").rglob("image*.fits"), key=lambda path: int(path.stem[len("image"):]))
    return [fits.getdata(path, header=True) for path in files]


def _saved_headers() -> list[fits.Header]:
    """The FITS headers of the images sample() wrote for the run 'generated', in index order."""
    return [header for _, header in _written_images()]


def _context() -> np.ndarray:
    """The context sample() prompted the model with in its first batch, one row per image."""
    _, _, context, _, _ = _FakeSampler.instances[0].quick_sample_calls[0]
    return context.numpy()


class TestSample:
    """Tests for the sample() function in generate_fits_files.py."""

    def test_skips_when_nothing_to_generate(self, patched_sample_deps):
        """Test that sample() logs and returns early when n_samples_to_generate <= 0, without calling quick_sample()."""
        gff.sample(_base_args(n_samples=0))
        assert _FakeSampler.instances[0].quick_sample_calls == []
        # the early return comes before the model load, so an already-full bin costs nothing
        assert _FakeModel.load_calls == []

    def test_model_is_loaded_once_and_reused_across_batches(self, patched_sample_deps):
        """
        Test that the model is loaded once and the same instance is passed to every quick_sample call. Passing
        model=None instead would make quick_sample re-read the parameter file from disk on every batch.
        """
        gff.sample(_base_args(n_samples=6, batch_size=2))

        assert _FakeModel.load_calls == ["LOFAR_model"]
        models = [model for _, model, _, _, _ in _FakeSampler.instances[0].quick_sample_calls]
        assert len(models) == 3
        assert all(model is models[0] for model in models)

    def test_does_not_ask_quick_sample_to_place_the_model(self, patched_sample_deps):
        """
        Test that quick_sample is called with distribute_model=False. sample() has already placed the model, and a
        truthy value here would make quick_sample move it back to the CPU after every batch.
        """
        gff.sample(_base_args(n_samples=2, batch_size=1))
        assert [call[-1] for call in _FakeSampler.instances[0].quick_sample_calls] == [False, False]

    def test_unknown_distribution_raises_value_error(self):
        """
        Test that constructing SampleArgs with an unknown distribution raises ValueError - sample() itself trusts
        args.distribution is already valid and no longer re-checks it.
        """
        with pytest.raises(ValueError):
            _base_args(distribution="not_a_real_distribution")

    def test_dataset_distribution_uses_get_fpeak_model_dist(self, patched_sample_deps):
        """Test that sample() calls get_fpeak_model_dist() with the correct path when distribution is 'dataset'."""
        gff.sample(_base_args(distribution="dataset"))
        calls = _FakeSampler.instances[0].get_fpeak_calls
        assert len(calls) == 1
        assert calls[0][1] == paths.maxvals_file("generated")

    def test_peak_prompts_are_standardised_with_the_recorded_transform(self, patched_sample_deps):
        """
        Test that each peak-flux prompt is drawn in Jy/beam, within the run's bounds, and given to the model through the
        peak-flux transform in the model's training record: the one it was trained with.
        """
        gff.sample(_base_args(n_samples=8, batch_size=8, distribution="loguniform", lower_bound=1e-4, upper_bound=1e-1))

        peak_jy = np.array([header["PEAKJY"] for header in _saved_headers()])
        assert ((peak_jy >= 1e-4) & (peak_jy <= 1e-1)).all()
        np.testing.assert_allclose(_context()[:, 0], _PEAK_TRANSFORM.transform(peak_jy))

    def test_headers_record_the_peak_prompt_both_as_the_model_takes_it_and_in_jy(self, patched_sample_deps):
        """
        Test that FXSCLD is the peak-flux prompt exactly as the model was given it, and PEAKJY the same prompt in
        Jy/beam through the recorded transform's inverse, here for the 'dataset' distribution, which draws standardised
        values.
        """
        gff.sample(_base_args(n_samples=1, batch_size=1, distribution="dataset"))

        header = _saved_headers()[0]
        assert header["FXSCLD"] == _context()[0, 0] == 0.5
        assert header["PEAKJY"] == pytest.approx(float(_PEAK_TRANSFORM.inverse_transform(0.5)))

    def test_headers_carry_their_comments_in_full(self, patched_sample_deps):
        """
        Test that every prompt header is written with its comment, in full. A FITS card leaves 47 characters for the
        comment beside a number, and astropy cuts a longer one short with only a warning.
        """
        _las_record().save("LOFAR_model")
        gff.sample(_base_args(n_samples=1, batch_size=1))

        header = _saved_headers()[0]
        for key, comment in gff._HEADER_COMMENTS.items():
            assert header.comments[key] == comment

    def test_images_are_written_on_the_lofar_pixel_grid(self, patched_sample_deps):
        """
        Test that each image is written on the sky grid the PyBDSF stage reads: sine-projected RA and Dec axes, with
        LOFAR's 1.5 arcsec pixels.
        """
        gff.sample(_base_args(n_samples=1, batch_size=1))

        header = _saved_headers()[0]
        assert (header["CTYPE1"], header["CTYPE2"]) == ("RA---SIN", "DEC--SIN")
        assert (header["CUNIT1"], header["CUNIT2"]) == ("deg", "deg")
        assert header["CDELT1"] * 3600 == pytest.approx(1.5, rel=1e-4)
        assert header["CDELT2"] * 3600 == pytest.approx(1.5, rel=1e-4)

    def test_generates_and_saves_expected_number_of_samples(self, patched_sample_deps):
        """
        Test that sample() generates and saves the expected number of samples, respecting batch_size, each at its own
        index.
        """
        gff.sample(_base_args(n_samples=3, batch_size=4))
        assert len(_written_images()) == 3
        assert all(gff.get_path_from_index(index, "generated", 100).exists() for index in range(3))

    def test_preserve_values_true_leaves_image_unscaled(self, patched_sample_deps):
        """Test that sample() leaves the image values unscaled when preserve_values is True."""
        gff.sample(_base_args(n_samples=1, batch_size=1, preserve_values=True))
        image, _ = _written_images()[0]
        np.testing.assert_allclose(image, np.arange(64).reshape(8, 8))

    def test_preserve_values_false_scales_image_to_zero_one(self, patched_sample_deps):
        """Test that sample() scales the image values to the range [0, 1] when preserve_values is False."""
        gff.sample(_base_args(n_samples=1, batch_size=1, preserve_values=False))
        image, _ = _written_images()[0]
        assert image.min() == pytest.approx(0.0)
        assert image.max() == pytest.approx(1.0)

    def test_model_conditioned_on_las_is_prompted_with_it(self, patched_sample_deps):
        """
        Test that a model whose training record has a LAS transform is prompted with a LAS: drawn in arcsec within the
        LAS bounds, recorded as such in LASIZE, and given to the model through the recorded LAS transform.
        """
        _las_record().save("LOFAR_model")
        gff.sample(_base_args(n_samples=8, batch_size=8))

        las_arcsec = np.array([header["LASIZE"] for header in _saved_headers()])
        assert ((las_arcsec >= 6) & (las_arcsec <= 120)).all()
        assert _context().shape == (8, 2)
        np.testing.assert_allclose(_context()[:, 1], _LAS_TRANSFORM.transform(las_arcsec))

    def test_context_follows_the_order_of_the_training_record(self, patched_sample_deps):
        """Test that the context's columns follow the order of the model's context, as its training record lists it."""
        _raw_pixel_record(context_transforms={"las_values_tr": _LAS_TRANSFORM,
                                              "max_values_tr": _PEAK_TRANSFORM}).save("LOFAR_model")
        gff.sample(_base_args(n_samples=4, batch_size=4))

        headers = _saved_headers()
        las_arcsec = np.array([header["LASIZE"] for header in headers])
        np.testing.assert_allclose(_context()[:, 0], _LAS_TRANSFORM.transform(las_arcsec))
        np.testing.assert_allclose(_context()[:, 1], [header["FXSCLD"] for header in headers])

    @pytest.mark.parametrize("context_transforms", [
        {"las_values_tr": _LAS_TRANSFORM},
        {"max_values_tr": _PEAK_TRANSFORM, "redshift_tr": _LAS_TRANSFORM},
    ], ids=["no_peak_flux", "unknown_value"])
    def test_model_with_context_sampling_cannot_prompt_is_refused(self, patched_sample_deps, context_transforms):
        """
        Test that a model not conditioned on peak flux, or conditioned on a value sampling has no prompt for, is refused
        before it is loaded.
        """
        _raw_pixel_record(context_transforms=context_transforms).save("LOFAR_model")
        with pytest.raises(ValueError, match="sampling prompts"):
            gff.sample(_base_args(n_samples=1, batch_size=1))
        assert _FakeModel.load_calls == []

    def test_pixel_transform_from_training_record_reaches_sampler(self, patched_sample_deps):
        """
        Test that the pixel transform in the model's training record is passed to the Sampler, so samples are inverted
        back to physical Jy/beam.
        """
        transform_dict = {"name": "asinh", "beta": 3.36e-4, "k": 0.658}
        _raw_pixel_record(pixel_transform=transform_dict).save("LOFAR_model")

        gff.sample(_base_args(n_samples=1, batch_size=1))
        assert _FakeSampler.instances[0].pixel_transform == transform_dict

    def test_raw_pixel_model_passes_no_pixel_transform(self, patched_sample_deps):
        """Test that a model trained on raw Jy/beam pixels gives the Sampler no pixel transform to invert."""
        gff.sample(_base_args(n_samples=1, batch_size=1))
        assert _FakeSampler.instances[0].pixel_transform is None

    def test_model_without_training_record_is_refused(self, patched_sample_deps):
        """
        Test that a model with no training record is refused, rather than its samples being saved untransformed as if
        it had been trained on raw pixels.
        """
        paths.model_training_file("LOFAR_model").unlink()

        with pytest.raises(FileNotFoundError, match="no training record"):
            gff.sample(_base_args(n_samples=1, batch_size=1))

    def test_model_not_conditioned_on_las_is_prompted_with_peak_flux_alone(self, patched_sample_deps):
        """Test that a model whose training record has no LAS transform gets no LAS prompt, and no LASIZE header."""
        gff.sample(_base_args(n_samples=1, batch_size=1))
        assert _context().shape == (1, 1)
        assert "LASIZE" not in _saved_headers()[0]

    def test_skips_index_collision_with_existing_file(self, patched_sample_deps):
        """
        Test that sample() skips over an existing file at the starting index and saves to the next available index.
        """
        # Pre-create the file that would normally be assigned to sample_index=0 (bin_start), forcing the loop to
        # advance to the next index instead of overwriting it. n_samples=2 so one new sample is still needed after
        # the pre-existing one is counted (n_samples=1 here would mean the bin is already full and nothing runs).
        existing_path = gff.get_path_from_index(0, "generated", 100)
        existing_path.parent.mkdir(parents=True, exist_ok=True)
        existing_path.touch()

        gff.sample(_base_args(n_samples=2, batch_size=1))

        assert len(_FakeSampler.instances[0].quick_sample_calls) == 1
        assert existing_path.stat().st_size == 0
        assert gff.get_path_from_index(1, "generated", 100).exists()


class TestSaveGeneratedImage:
    """Tests for _save_generated_image(), which writes one generated image to the FITS file for its index."""

    def test_an_existing_file_is_left_alone(self, workspace):
        """
        Test that an image whose file already exists is not written, so a re-run of a worker never replaces an image a
        previous run of it saved.
        """
        path = gff.get_path_from_index(0, "generated", 100)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"saved by a previous run")

        gff._save_generated_image(0, np.zeros((8, 8), dtype=np.float32), {}, _base_args())

        assert path.read_bytes() == b"saved by a previous run"
