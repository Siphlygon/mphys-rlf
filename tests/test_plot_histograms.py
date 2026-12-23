"""Unit tests for diffracc/plotting/plot_histograms.py."""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffracc.plotting import plot_histograms
from diffracc.plotting.plot_histograms import HistogramErrorDrawer, HistogramPlotter
from diffracc.utils import paths


@pytest.fixture
def hist_data():
    """3 samples in [0,1), 5 in [1,2), 2 in [2,3) - deliberately hand-countable bin populations."""
    return np.array([0.5] * 3 + [1.5] * 5 + [2.5] * 2, dtype=float)


class TestHistogramErrorDrawer:
    """
    Unit tests for the HistogramErrorDrawer class, which draws histograms with error bars on a given matplotlib Axes.
    """

    def test_raises_when_density_and_relative_both_true(self, hist_data):
        """Test that a RuntimeError is raised when both density and relative are set to True, as this is not allowed."""
        fig, ax = plt.subplots()
        drawer = HistogramErrorDrawer()
        with pytest.raises(RuntimeError):
            drawer.draw(hist_data, ax, bins=3, range=(0, 3), label="x", color="b", density=True, relative=True)

    def test_raw_counts_plotted_when_neither_density_nor_relative(self, hist_data):
        """Test that raw counts are plotted when both density and relative are set to False."""
        fig, ax = plt.subplots()
        HistogramErrorDrawer().draw(hist_data, ax, bins=3, range=(0, 3), label="x", color="b",
                                    density=False, relative=False)
        step_line = ax.lines[0]
        # np.histogram bin edges plus a trailing zero appended for the step plot's final "post" segment
        np.testing.assert_allclose(step_line.get_xdata(), [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(step_line.get_ydata(), [3.0, 5.0, 2.0, 0.0])

        errorbar_line = ax.containers[0][0]
        np.testing.assert_allclose(errorbar_line.get_xdata(), [0.5, 1.5, 2.5])
        np.testing.assert_allclose(errorbar_line.get_ydata(), [3.0, 5.0, 2.0])

    def test_relative_frequency_divides_counts_by_sample_count(self, hist_data):
        """Test that relative frequency is computed by dividing counts by the total number of samples."""
        fig, ax = plt.subplots()
        HistogramErrorDrawer().draw(hist_data, ax, bins=3, range=(0, 3), label="x", color="b",
                                    density=False, relative=True)
        step_line = ax.lines[0]
        np.testing.assert_allclose(step_line.get_ydata(), [0.3, 0.5, 0.2, 0.0])

        errorbar_line = ax.containers[0][0]
        np.testing.assert_allclose(errorbar_line.get_ydata(), [0.3, 0.5, 0.2])

    def test_density_matches_numpy_histogram_density(self, hist_data):
        """Test that the density option produces a histogram matching numpy's density=True output."""
        fig, ax = plt.subplots()
        HistogramErrorDrawer().draw(hist_data, ax, bins=3, range=(0, 3), label="x", color="b",
                                    density=True, relative=False)
        step_line = ax.lines[0]
        expected_density = np.histogram(hist_data, bins=3, range=(0, 3), density=True)[0]
        np.testing.assert_allclose(step_line.get_ydata()[:-1], expected_density)

    def test_yerr_bars_are_centred_on_the_plotted_value(self, hist_data):
        """Test that the error bars are centred on the plotted histogram values."""
        fig, ax = plt.subplots()
        HistogramErrorDrawer().draw(hist_data, ax, bins=3, range=(0, 3), label="x", color="b",
                                    density=False, relative=False)
        errorbar_line = ax.containers[0][0]
        yerr_segments = ax.containers[0][2][0].get_segments()
        plotted_y = errorbar_line.get_ydata()
        for (seg, y) in zip(yerr_segments, plotted_y):
            lower, upper = seg[0][1], seg[1][1]
            assert lower < y < upper


class TestHistogramPlotterSetUpFigure:
    """Tests for the set_up_figure method of the HistogramPlotter class."""

    def test_returns_four_axes_matching_titles_and_labels(self):
        """Test that set_up_figure returns four axes with titles and labels matching the provided arguments."""
        plotter = HistogramPlotter("gen", "clean")
        titles = ["A", "B", "C", "D"]
        ranges = [(0, 1), (0, 2), (0, 3), (0, 4)]
        xlabels = ["xa", "xb", "xc", "xd"]
        ylabels = ["ya", "yb", "yc", "yd"]

        fig, axes = plotter.set_up_figure(titles, ranges, xlabels, ylabels)

        assert len(axes) == 4
        for ax, title, xlabel, ylabel in zip(axes, titles, xlabels, ylabels):
            assert ax.get_title() == title
            assert ax.get_xlabel() == xlabel
            assert ax.get_ylabel() == ylabel
            assert ax.get_yscale() == "log"

    def test_init_stores_its_two_sides(self):
        """
        Test that the plotter's two sides are the run given and DR2, whose images are the HDF5 file of the dataset
        given.
        """
        plotter = HistogramPlotter("gen", "clean", bin_count=10)
        assert plotter.run == "gen"
        assert plotter.dataset == "clean"
        assert plotter.train_data_path == paths.dataset_h5("clean")
        assert plotter.bin_count == 10


@pytest.mark.slow
class TestHistogramPlotterPlotHistograms:
    """Tests for the plot_histograms method of the HistogramPlotter class."""

    def test_runs_without_error_and_saves_a_figure_named_for_the_dataset(self, monkeypatch, tmp_path, workspace):
        """
        Test that the plot_histograms method runs without error and saves a figure, named for the dataset, in the run's
        plots folder, and nothing in the current directory.
        """
        rng = np.random.default_rng(0)
        for name in ("generated", paths.DR2):
            cache = paths.cache_dir(name, create=True)
            np.save(cache / "integrated_fluxes_normalized.npy", rng.uniform(1, 10, 20))
            np.save(cache / "histogram_data.npy", rng.normal(0, 0.05, size=(20, 4, 4)))

        monkeypatch.chdir(tmp_path)

        HistogramPlotter("generated", "clean").plot_histograms()

        assert (paths.run_plots_dir("generated") / "histograms_clean.png").exists()
        assert not list(tmp_path.glob("*.png"))

    def test_computes_missing_arrays_from_each_sides_own_images(self, monkeypatch, tmp_path, workspace):
        """
        Test that with nothing cached yet, each side's fluxes are read from its PyBDSF logs and cached in its cache
        folder, which is made if it does not exist yet. The run's images are read from its images folder and cached;
        DR2's are the dataset's HDF5 images, which are not copied into a cache. The run's histograms must show the run's
        own images, not the dataset's.
        """
        rng = np.random.default_rng(0)
        run_images = rng.normal(0, 0.05, size=(20, 4, 4))
        with h5py.File(paths.dataset_h5("clean", create=True), "w") as f:
            f["images"] = rng.normal(1, 0.05, size=(20, 4, 4))
        read_from = []

        class FakeResults:
            def __init__(self, results):
                self.results = results

        class FakeRecursiveFileAnalyzer:
            """Stands in for RecursiveFileAnalyzer: returns fluxes for a PyBDSF log folder, else the run's images."""
            def __init__(self, path):
                self.path = path
                read_from.append(path)

            def run_pipeline(self, **kwargs):
                if self.path in {paths.pybdsf_dir(name, "logs") for name in ("generated", paths.DR2)}:
                    return FakeResults(rng.uniform(1, 10, 20))
                return FakeResults(run_images)

        monkeypatch.setattr(plot_histograms, "RecursiveFileAnalyzer", FakeRecursiveFileAnalyzer)
        monkeypatch.chdir(tmp_path)

        HistogramPlotter("generated", "clean").plot_histograms()

        for name in ("generated", paths.DR2):
            assert paths.pybdsf_dir(name, "logs") in read_from
            assert (paths.cache_dir(name) / "integrated_fluxes_normalized.npy").exists()
        assert paths.images_dir("generated") in read_from
        np.testing.assert_array_equal(np.load(paths.cache_dir("generated") / "histogram_data.npy"), run_images)
        assert paths.images_dir(paths.DR2) not in read_from
        assert not (paths.cache_dir(paths.DR2) / "histogram_data.npy").exists()
