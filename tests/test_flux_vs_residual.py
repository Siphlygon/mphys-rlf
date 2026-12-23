"""Unit tests for diffracc/plotting/flux_vs_residual.py."""
import numpy as np

from diffracc.plotting import flux_vs_residual as fvr
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform

# The peak-flux prompts (mJy/beam) of the two sides, one of each below the 0.5 mJy cut. They differ, so a transform
# fitted to one side's can be told from a transform fitted to the other's.
_GENERATED_PEAKS = np.array([0.1, 0.6, 1.0, 5.0, 10.0])
_DATASET_PEAKS = np.array([0.2, 0.8, 3.0, 40.0, 200.0])


class _FakeImageSetArrays:
    """A fake object to simulate the arrays of one set of images (a run's, or a dataset's)."""

    def __init__(self, images, peak_flux_prompts, residual_images):
        self.images = images
        self.peak_flux_prompts = peak_flux_prompts
        self.residual_images = residual_images


def _make_image_set_arrays(peak_flux_prompts, seed=0):
    """
    Helper function to create a _FakeImageSetArrays instance with synthetic data and given peak-flux prompts
    (mJy/beam).
    """
    n = len(peak_flux_prompts)
    rng = np.random.default_rng(seed)
    images = rng.uniform(1.0, 10.0, size=(n, 4, 4)).astype(np.float64)
    residual_images = rng.normal(0.5, 0.2, size=(n, 4, 4))  # mostly positive, so delta isn't degenerately zero
    return _FakeImageSetArrays(images, peak_flux_prompts, residual_images)


class _FakeImageDataArrays:
    """A fake object to simulate the ImageDataArrays class, recording the names it is given in `given`."""
    given = []

    def __init__(self, run: str, dataset: str):
        _FakeImageDataArrays.given.append((run, dataset))
        self.generated_data = _make_image_set_arrays(_GENERATED_PEAKS.copy(), seed=0)
        self.dataset_data = _make_image_set_arrays(_DATASET_PEAKS.copy(), seed=1)


class TestPlotFluxVsResiduals:
    """Tests for the plot_flux_vs_residuals function."""

    def test_runs_without_error_and_saves_a_figure(self, monkeypatch, tmp_path, workspace):
        """
        Test that the function runs without error and saves a figure, from the run and the dataset given, with no
        maxvals file anywhere.
        """
        monkeypatch.setattr(_FakeImageDataArrays, "given", [])
        monkeypatch.setattr(fvr, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.chdir(tmp_path)

        fvr.plot_flux_vs_residuals("generated", "clean")

        assert (tmp_path / "scatter.png").exists()
        assert _FakeImageDataArrays.given == [("generated", "clean")]

    def test_both_sides_share_the_transform_fitted_to_the_datasets_peak_flux_prompts(self, monkeypatch, tmp_path,
                                                                                     workspace):
        """
        Test that both sides' peak-flux prompts are put on the x-axis by one transform, fitted to the dataset side's
        prompts in Jy/beam: the training images' brightest pixels.
        """
        monkeypatch.setattr(fvr, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.chdir(tmp_path)

        fvr.plot_flux_vs_residuals("generated", "clean")

        import matplotlib.pyplot as plt
        scatter_by_label = {c.get_label(): c for c in plt.gca().collections}
        pt = PowerTransform.fit(_DATASET_PEAKS / 1000)
        for label, peaks in (("generated", _GENERATED_PEAKS), (paths.DR2, _DATASET_PEAKS)):
            kept = peaks[peaks > 0.5]
            np.testing.assert_allclose(scatter_by_label[label].get_offsets()[:, 0], pt.transform(kept / 1000))

    def test_filters_out_peak_flux_prompts_at_or_below_half_mjy(self, monkeypatch, tmp_path, workspace):
        """Test that the function filters out images whose peak-flux prompt is at or below 0.5 mJy/beam."""
        monkeypatch.setattr(fvr, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.chdir(tmp_path)

        fvr.plot_flux_vs_residuals("generated", "clean")

        import matplotlib.pyplot as plt
        ax = plt.gca()
        scatter_by_label = {c.get_label(): c for c in ax.collections}
        # 5 fake images per side, one with a peak flux of at most 0.5 mJy filtered out -> 4 points plotted
        assert len(scatter_by_label["generated"].get_offsets()) == 4
        assert len(scatter_by_label[paths.DR2].get_offsets()) == 4

    def test_plots_each_images_summed_positive_residuals_as_cached(self, monkeypatch, tmp_path, workspace):
        """
        Test that each image's y value is the sum of its positive residual pixels, in the mJy/beam they are cached in,
        with no rescaling.
        """
        monkeypatch.setattr(fvr, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.chdir(tmp_path)

        fvr.plot_flux_vs_residuals("generated", "clean")

        import matplotlib.pyplot as plt
        scatter_by_label = {c.get_label(): c for c in plt.gca().collections}
        for label, peaks, seed in (("generated", _GENERATED_PEAKS, 0), (paths.DR2, _DATASET_PEAKS, 1)):
            residuals = _make_image_set_arrays(peaks, seed=seed).residual_images[peaks > 0.5]
            expected = np.where(residuals > 0, residuals, 0).sum(axis=(1, 2))
            np.testing.assert_allclose(scatter_by_label[label].get_offsets()[:, 1], expected)
