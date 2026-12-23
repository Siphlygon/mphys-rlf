"""
Unit tests for diffracc/sampling/generate_fits_files.py.

sample()'s heavy dependencies (the diffusion Sampler and the model load) are always monkeypatched out with fakes below
- no real model loading or diffusion sampling runs in these tests. The sampling settings are read from a top-level
sampling.toml written into a temporary workspace and frozen into the run there, and the images are written for real into
that workspace and read back. Only sample()'s own orchestration logic (the run's frozen settings and model, the prompt
distributions, skip-if-nothing-to-do, prompts and headers from the model's training record, the FITS files written,
index-collision avoidance) and the prompt draws are under test.
"""
import numpy as np
import pytest
import tomli_w
from astropy.io import fits

from diffracc.model.training_record import TrainingRecord
from diffracc.sampling import generate_fits_files as gff
from diffracc.settings import SamplingSettings
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform

# The transforms a model's training record holds for its peak-flux and LAS context values: Box-Cox fits to values like
# the training set's, in Jy/beam and arcsec
_PEAK_TRANSFORM = PowerTransform(lmbda=-0.06, mean=-5.9, scale=2.6)
_LAS_TRANSFORM = PowerTransform(lmbda=0.2, mean=4.5, scale=1.3)

# The run every test samples, and the settings its top-level sampling.toml holds unless a test changes them
_RUN = "generated"
_SETTINGS = dict(n_samples=3, timesteps=10, peak_flux_distribution="dataset", peak_flux_lower_bound=1e-4,
                 peak_flux_upper_bound=1e-1, las_distribution="uniform", las_lower_bound=6.0, las_upper_bound=120.0)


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
        # (0..63), offset per-sample so images are distinguishable.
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
    workspace (see the workspace fixture), point the top-level sampling.toml into that workspace's configs folder (see
    _sample, which writes it), and give the model the training record of a model trained on raw pixels and conditioned
    on peak flux alone.
    """
    monkeypatch.setattr(gff.sampler, "Sampler", _FakeSampler)
    monkeypatch.setattr(gff.model_utils, "load_model", _FakeModel.load)
    top_level = paths.CONFIGS_PARENT / paths.SAMPLING_CONFIG.name
    top_level.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "SAMPLING_CONFIG", top_level)
    monkeypatch.setattr(SamplingSettings, "TOP_LEVEL", top_level)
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


def _sample(batch_size: int = 4, model_name: str = "LOFAR_model", **settings) -> None:
    """
    Write the top-level sampling.toml with _SETTINGS, any of them changed, then sample the run from the model on the
    CPU. The run freezes the settings the first time it is sampled, and keeps them after that.
    """
    paths.SAMPLING_CONFIG.write_text(tomli_w.dumps({**_SETTINGS, **settings}), encoding="utf-8")
    gff.sample(_RUN, model_name, batch_size, use_cpu=True)


def _frozen_settings_file():
    """The run's frozen copy of sampling.toml."""
    return paths.run_dir(_RUN) / paths.SAMPLING_CONFIG.name


def _written_images() -> list[tuple[np.ndarray, fits.Header]]:
    """The images sample() wrote for the run, each with its FITS header, in index order."""
    files = sorted(paths.images_dir(_RUN).rglob("image*.fits"), key=lambda path: int(path.stem[len("image"):]))
    return [fits.getdata(path, header=True) for path in files]


def _saved_headers() -> list[fits.Header]:
    """The FITS headers of the images sample() wrote for the run, in index order."""
    return [header for _, header in _written_images()]


def _context() -> np.ndarray:
    """The context sample() prompted the model with in its first batch, one row per image."""
    _, _, context, _, _ = _FakeSampler.instances[0].quick_sample_calls[0]
    return context.numpy()


class TestSample:
    """Tests for the sample() function in generate_fits_files.py."""

    def test_skips_when_nothing_to_generate(self, patched_sample_deps):
        """
        Test that sample() returns early, without calling quick_sample(), when every image the run should have is
        already on disk.
        """
        existing_path = paths.generated_image_file(_RUN, 0, create=True)
        existing_path.touch()

        _sample(n_samples=1)

        assert _FakeSampler.instances[0].quick_sample_calls == []
        # the early return comes before the model load, so an already-full run costs nothing
        assert _FakeModel.load_calls == []

    def test_model_is_loaded_once_and_reused_across_batches(self, patched_sample_deps):
        """
        Test that the model is loaded once and the same instance is passed to every quick_sample call. Passing
        model=None instead would make quick_sample re-read the parameter file from disk on every batch.
        """
        _sample(n_samples=6, batch_size=2)

        assert _FakeModel.load_calls == ["LOFAR_model"]
        models = [model for _, model, _, _, _ in _FakeSampler.instances[0].quick_sample_calls]
        assert len(models) == 3
        assert all(model is models[0] for model in models)

    def test_does_not_ask_quick_sample_to_place_the_model(self, patched_sample_deps):
        """
        Test that quick_sample is called with distribute_model=False. sample() has already placed the model, and a
        truthy value here would make quick_sample move it back to the CPU after every batch.
        """
        _sample(n_samples=2, batch_size=1)
        assert [call[-1] for call in _FakeSampler.instances[0].quick_sample_calls] == [False, False]

    def test_sampler_takes_the_batch_size_given_and_the_runs_timesteps(self, patched_sample_deps):
        """Test that the Sampler is made with the batch size given to sample() and the timesteps of the run."""
        _sample(n_samples=1, batch_size=3, timesteps=7)
        assert _FakeSampler.instances[0].init_args == (3, 7)

    def test_the_run_records_the_model_it_is_sampled_from(self, patched_sample_deps):
        """Test that the run's frozen settings name the model its images are sampled from."""
        _sample(n_samples=1, batch_size=1)
        assert SamplingSettings.from_toml(_frozen_settings_file()).model == "LOFAR_model"

    def test_a_run_refuses_a_model_other_than_its_own(self, patched_sample_deps):
        """
        Test that a run sampled from one model refuses to be sampled from another, naming both, before the other model
        is loaded, so one run never mixes two models' images.
        """
        _sample(n_samples=1, batch_size=1)
        _raw_pixel_record().save("other_model")

        with pytest.raises(ValueError, match="model is 'LOFAR_model' there, 'other_model' given"):
            _sample(n_samples=2, batch_size=1, model_name="other_model")

        assert _FakeModel.load_calls == ["LOFAR_model"]
        assert len(_written_images()) == 1

    def test_a_run_resumed_with_its_model_fills_only_the_missing_images(self, patched_sample_deps):
        """
        Test that sampling a run again from its own model, as each job of a SLURM array or a resumed run does, is
        accepted and fills only the images missing from it.
        """
        _sample(n_samples=3, batch_size=4)
        paths.generated_image_file(_RUN, 1).unlink()
        _FakeSampler.instances.clear()

        _sample(n_samples=3, batch_size=4)

        assert [n_samples for _, _, _, n_samples, _ in _FakeSampler.instances[0].quick_sample_calls] == [1]
        assert paths.generated_image_file(_RUN, 1).exists()

    def test_dataset_distribution_uses_get_fpeak_model_dist(self, patched_sample_deps):
        """Test that the 'dataset' distribution calls get_fpeak_model_dist() with the run's maxvals file."""
        _sample(peak_flux_distribution="dataset")
        calls = _FakeSampler.instances[0].get_fpeak_calls
        assert len(calls) == 1
        assert calls[0][1] == paths.maxvals_file(_RUN)

    @pytest.mark.parametrize("distribution", ["uniform", "loguniform"])
    def test_peak_prompts_are_standardised_with_the_recorded_transform(self, patched_sample_deps, distribution):
        """
        Test that each peak-flux prompt is drawn in Jy/beam, within the run's peak-flux bounds, and given to the model
        through the peak-flux transform in the model's training record: the one it was trained with. The bounds are
        narrow, so a uniform draw that took the upper bound as a width would fall outside them.
        """
        _sample(n_samples=8, batch_size=8, peak_flux_distribution=distribution, peak_flux_lower_bound=1e-2,
                peak_flux_upper_bound=1.01e-2)

        peak_jy = np.array([header["PEAKJY"] for header in _saved_headers()])
        assert ((peak_jy >= 1e-2) & (peak_jy <= 1.01e-2)).all()
        np.testing.assert_allclose(_context()[:, 0], _PEAK_TRANSFORM.transform(peak_jy))

    def test_headers_record_the_peak_prompt_in_jy_alone(self, patched_sample_deps):
        """
        Test that PEAKJY is the peak-flux prompt the model was given, in Jy/beam through the recorded transform's
        inverse, here for the 'dataset' distribution, which draws standardised values. The standardised value is not
        recorded: the model's training record gives it from PEAKJY.
        """
        _sample(n_samples=1, batch_size=1, peak_flux_distribution="dataset")

        header = _saved_headers()[0]
        assert _context()[0, 0] == 0.5
        assert header["PEAKJY"] == pytest.approx(float(_PEAK_TRANSFORM.inverse_transform(0.5)))
        assert "FXSCLD" not in header

    def test_headers_carry_their_comments_in_full(self, patched_sample_deps):
        """
        Test that every prompt header is written with its comment, in full. A FITS card leaves 47 characters for the
        comment beside a number, and astropy cuts a longer one short with only a warning.
        """
        _las_record().save("LOFAR_model")
        _sample(n_samples=1, batch_size=1)

        header = _saved_headers()[0]
        for key, comment in gff._HEADER_COMMENTS.items():
            assert header.comments[key] == comment

    def test_images_are_written_on_the_lofar_pixel_grid(self, patched_sample_deps):
        """
        Test that each image is written on the sky grid the PyBDSF stage reads: sine-projected RA and Dec axes, with
        LOFAR's 1.5 arcsec pixels.
        """
        _sample(n_samples=1, batch_size=1)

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
        _sample(n_samples=3, batch_size=4)
        assert len(_written_images()) == 3
        assert all(paths.generated_image_file(_RUN, index).exists() for index in range(3))

    def test_images_are_saved_as_sampled(self, patched_sample_deps):
        """Test that each image is saved as the Sampler returned it, in Jy/beam, without being rescaled."""
        _sample(n_samples=1, batch_size=1)
        image, _ = _written_images()[0]
        np.testing.assert_allclose(image, np.arange(64).reshape(8, 8))

    @pytest.mark.parametrize("distribution", ["uniform", "loguniform"])
    def test_model_conditioned_on_las_is_prompted_with_it(self, patched_sample_deps, distribution):
        """
        Test that a model whose training record has a LAS transform is prompted with a LAS: drawn in arcsec within the
        run's LAS bounds, recorded as such in LASIZE, and given to the model through the recorded LAS transform.
        """
        _las_record().save("LOFAR_model")
        _sample(n_samples=8, batch_size=8, las_distribution=distribution, las_lower_bound=10.0, las_upper_bound=10.1)

        las_arcsec = np.array([header["LASIZE"] for header in _saved_headers()])
        assert ((las_arcsec >= 10.0) & (las_arcsec <= 10.1)).all()
        assert _context().shape == (8, 2)
        np.testing.assert_allclose(_context()[:, 1], _LAS_TRANSFORM.transform(las_arcsec))

    def test_context_follows_the_order_of_the_training_record(self, patched_sample_deps):
        """Test that the context's columns follow the order of the model's context, as its training record lists it."""
        _raw_pixel_record(context_transforms={"las_values_tr": _LAS_TRANSFORM,
                                              "max_values_tr": _PEAK_TRANSFORM}).save("LOFAR_model")
        _sample(n_samples=4, batch_size=4)

        headers = _saved_headers()
        las_arcsec = np.array([header["LASIZE"] for header in headers])
        np.testing.assert_allclose(_context()[:, 0], _LAS_TRANSFORM.transform(las_arcsec))
        np.testing.assert_allclose(_context()[:, 1],
                                   _PEAK_TRANSFORM.transform(np.array([header["PEAKJY"] for header in headers])))

    @pytest.mark.parametrize("context_transforms", [
        {"las_values_tr": _LAS_TRANSFORM},
        {"max_values_tr": _PEAK_TRANSFORM, "redshift_tr": _LAS_TRANSFORM},
    ], ids=["no_peak_flux", "unknown_value"])
    def test_model_with_context_sampling_cannot_prompt_is_refused(self, patched_sample_deps, context_transforms):
        """
        Test that a model not conditioned on peak flux, or conditioned on a value sampling has no prompt for, is refused
        before it is loaded, and before the run is frozen, so it is never recorded as the run's model.
        """
        _raw_pixel_record(context_transforms=context_transforms).save("LOFAR_model")
        with pytest.raises(ValueError, match="sampling prompts"):
            _sample(n_samples=1, batch_size=1)
        assert _FakeModel.load_calls == []
        assert not _frozen_settings_file().exists()

    def test_pixel_transform_from_training_record_reaches_sampler(self, patched_sample_deps):
        """
        Test that the pixel transform in the model's training record is passed to the Sampler, so samples are inverted
        back to physical Jy/beam.
        """
        transform_dict = {"name": "asinh", "beta": 3.36e-4, "k": 0.658}
        _raw_pixel_record(pixel_transform=transform_dict).save("LOFAR_model")

        _sample(n_samples=1, batch_size=1)
        assert _FakeSampler.instances[0].pixel_transform == transform_dict

    def test_raw_pixel_model_passes_no_pixel_transform(self, patched_sample_deps):
        """Test that a model trained on raw Jy/beam pixels gives the Sampler no pixel transform to invert."""
        _sample(n_samples=1, batch_size=1)
        assert _FakeSampler.instances[0].pixel_transform is None

    def test_model_without_training_record_is_refused(self, patched_sample_deps):
        """
        Test that a model with no training record is refused, rather than its samples being saved untransformed as if
        it had been trained on raw pixels, and before the run is frozen, so it is never recorded as the run's model.
        """
        paths.model_training_file("LOFAR_model").unlink()

        with pytest.raises(FileNotFoundError, match="no training record"):
            _sample(n_samples=1, batch_size=1)
        assert not _frozen_settings_file().exists()

    def test_model_not_conditioned_on_las_is_prompted_with_peak_flux_alone(self, patched_sample_deps):
        """Test that a model whose training record has no LAS transform gets no LAS prompt, and no LASIZE header."""
        _sample(n_samples=1, batch_size=1)
        assert _context().shape == (1, 1)
        assert "LASIZE" not in _saved_headers()[0]

    def test_skips_index_collision_with_existing_file(self, patched_sample_deps):
        """
        Test that sample() skips over an existing file at the starting index and saves to the next available index.
        """
        # Pre-create the file that would normally be assigned to index 0, forcing the loop to advance to the next index
        # instead of overwriting it. n_samples=2 so one new sample is still needed after the pre-existing one is
        # counted (n_samples=1 here would mean the run is already full and nothing runs).
        existing_path = paths.generated_image_file(_RUN, 0, create=True)
        existing_path.touch()

        _sample(n_samples=2, batch_size=1)

        assert len(_FakeSampler.instances[0].quick_sample_calls) == 1
        assert existing_path.stat().st_size == 0
        assert paths.generated_image_file(_RUN, 1).exists()


class TestDrawBetween:
    """Tests for _draw_between(), which draws the prompts given between two bounds."""

    @pytest.mark.parametrize("distribution", ["uniform", "loguniform"])
    def test_draws_span_the_bounds_and_stay_within_them(self, distribution):
        """
        Test that draws fall between the bounds and reach close to both. The bounds are far from 0, so a uniform draw
        that took the upper bound as a width would fall far outside them.
        """
        values = gff._draw_between(distribution, 100.0, 101.0, 1000)
        assert values.shape == (1000,)
        assert ((values >= 100.0) & (values <= 101.0)).all()
        assert values.min() < 100.1 and values.max() > 100.9

    @pytest.mark.parametrize("distribution, median", [("uniform", 5000.5), ("loguniform", 100.0)])
    def test_each_distribution_has_its_shape(self, distribution, median):
        """
        Test that uniform draws centre on the midpoint of the bounds, and loguniform draws on their geometric mean.
        """
        np.random.seed(0)
        values = gff._draw_between(distribution, 1.0, 1e4, 20000)
        assert np.median(values) == pytest.approx(median, rel=0.1)

    def test_unknown_distribution_is_refused(self):
        """Test that a distribution other than uniform or loguniform is refused."""
        with pytest.raises(ValueError, match="Unknown distribution 'dataset'"):
            gff._draw_between("dataset", 1.0, 2.0, 3)


class TestSaveGeneratedImage:
    """Tests for _save_generated_image(), which writes one generated image to the FITS file for its index."""

    def test_an_existing_file_is_left_alone(self, workspace):
        """
        Test that an image whose file already exists is not written, so a re-run of a worker never replaces an image a
        previous run of it saved.
        """
        path = paths.generated_image_file(_RUN, 0, create=True)
        path.write_bytes(b"saved by a previous run")

        gff._save_generated_image(_RUN, 0, np.zeros((8, 8), dtype=np.float32), {})

        assert path.read_bytes() == b"saved by a previous run"
