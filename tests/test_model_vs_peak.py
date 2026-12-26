"""Unit tests for diffracc/plotting/model_vs_peak.py."""
import numpy as np

from diffracc.plotting import model_vs_peak as mvp
from diffracc.utils import paths


class _FakeImageSetArrays:
    """A fake object to simulate the arrays of one set of images (a run's, or a dataset's)."""
    def __init__(self, peak_flux_prompts: np.ndarray, model_fluxes: np.ndarray):
        self.peak_flux_prompts = peak_flux_prompts
        self.model_fluxes = model_fluxes


class _FakeImageDataArrays:
    """A fake object to simulate the ImageDataArrays class, recording the names it is given in `given`."""
    given = []

    def __init__(self, run: str, dataset: str):
        _FakeImageDataArrays.given.append((run, dataset))
        self.generated_data = _FakeImageSetArrays(peak_flux_prompts=np.array([1.0, 2.0]),
                                                  model_fluxes=np.array([1.1, 2.1]))
        self.dataset_data = _FakeImageSetArrays(peak_flux_prompts=np.array([3.0, 4.0]),
                                                model_fluxes=np.array([3.1, 4.1]))


class TestPlotPeakVsModelFlux:
    """Unit tests for the plot_peak_vs_model_flux function."""

    def test_runs_without_error_and_saves_a_figure(self, monkeypatch, tmp_path, workspace):
        """
        Test that the function runs without error and saves a figure, named for the dataset, in the run's plots folder,
        and nothing in the current directory.
        """
        monkeypatch.setattr(mvp, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.chdir(tmp_path)

        mvp.plot_peak_vs_model_flux("gen", "clean")

        assert (paths.run_plots_dir("gen") / "peak_vs_model_flux_clean.png").exists()
        assert not list(tmp_path.glob("*.png"))

    def test_loads_the_run_and_the_dataset_named(self, monkeypatch, workspace):
        """Test that the arrays loaded are those of the run and the dataset the function is given."""
        monkeypatch.setattr(_FakeImageDataArrays, "given", [])
        monkeypatch.setattr(mvp, "ImageDataArrays", _FakeImageDataArrays)

        mvp.plot_peak_vs_model_flux("gen", "clean")

        assert _FakeImageDataArrays.given == [("gen", "clean")]

    def test_legend_labels_match_their_data_source(self, monkeypatch, workspace):
        """Test that the legend labels in the plot, the run and DR2, match their corresponding data source."""
        monkeypatch.setattr(mvp, "ImageDataArrays", _FakeImageDataArrays)

        mvp.plot_peak_vs_model_flux("gen", "clean")

        import matplotlib.pyplot as plt
        ax = plt.gca()
        scatter_by_label = {c.get_label(): c for c in ax.collections}
        np.testing.assert_allclose(scatter_by_label["gen"].get_offsets(), [[1.0, 1.1], [2.0, 2.1]])
        np.testing.assert_allclose(scatter_by_label[paths.DR2].get_offsets(), [[3.0, 3.1], [4.0, 4.1]])
