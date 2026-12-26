"""
Unit tests for diffracc/completeness/size_binned_completeness.py.

Built on small synthetic images with the test completeness settings (size bins of 0-20, 20-50 and 50-120 arcsec) and a
fake RMSDistribution, in a temporary workspace, so nothing here touches the real catalogue or runs.
"""
import runpy
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffracc.completeness import completeness_estimator as ce_module
from diffracc.completeness.completeness_io import read_completeness_fit
from diffracc.completeness.size_binned_completeness import SizeBinnedCompleteness
from diffracc.utils import paths
from diffracc.utils.img_data_arrays import ImageSetArrays

RUN = "size_run"
# The images made at each size: 5 in each of the 5 flux bins
N_IMAGES = 25


def _arrays(sizes) -> ImageSetArrays:
    """
    The arrays of N_IMAGES images at each size given. Of the 5 in each flux bin, 0, 1, 3, 4 and 5 are detected from the
    faintest bin to the brightest: those images are far above the noise, and the others far below it.
    """
    fluxes = np.repeat(10 ** np.array([-0.8, -0.4, 0.0, 0.4, 0.8]), 5)
    levels = np.concatenate([np.where(np.arange(5) < n, 1000.0, -1000.0) for n in (0, 1, 3, 4, 5)])
    return ImageSetArrays(las_values=np.repeat(np.asarray(sizes, dtype=float), N_IMAGES),
                          model_fluxes=np.tile(fluxes, len(sizes)),
                          model_images=np.stack([np.full((80, 80), level) for level in np.tile(levels, len(sizes))]))


def _n_mocks(size_bin) -> int:
    """How many mock sources were saved for a size bin."""
    return len(paths.completeness_mocks_file(RUN, "size", size_bin=size_bin).read_text().splitlines()) - 1


@pytest.fixture
def make_estimator(completeness_toml, fake_rms_distribution):
    """Returns a factory function that builds a SizeBinnedCompleteness over the arrays given."""
    fake_rms_distribution(ce_module)

    def _make(arrays: ImageSetArrays) -> SizeBinnedCompleteness:
        np.random.seed(0)
        estimator = SizeBinnedCompleteness(RUN, override_data=True)
        estimator.data = arrays
        return estimator

    return _make


class TestEstimate:
    """Tests for estimate_size_binned_completeness(), which estimates a curve for each size bin."""

    def test_settings_are_frozen_into_the_size_folder(self, make_estimator):
        """Test that the settings are frozen into the run's size completeness folder, and not its flux one."""
        make_estimator(_arrays([10]))
        assert (paths.completeness_dir(RUN, "size") / paths.COMPLETENESS_CONFIG.name).exists()
        assert not paths.completeness_dir(RUN, "flux").exists()

    def test_each_size_bin_writes_its_own_results(self, make_estimator):
        """Test that every size bin has its own fit, binned completeness and mock sources, none overwriting another."""
        results = make_estimator(_arrays([10, 30, 30, 100])).estimate_size_binned_completeness(show_progress=False)

        assert list(results) == [(0.0, 20.0), (20.0, 50.0), (50.0, 120.0)]
        for size_bin, n_sizes in zip(results, (1, 2, 1)):
            assert _n_mocks(size_bin) == n_sizes * N_IMAGES * 3
            np.testing.assert_allclose(results[size_bin][1], [0.0, 0.2, 0.6, 0.8, 1.0])
            assert paths.completeness_binned_file(RUN, "size", size_bin=size_bin).exists()
            fit = read_completeness_fit(paths.completeness_fit_file(RUN, "size", size_bin=size_bin))
            np.testing.assert_allclose(fit.popt, results[size_bin][3])

    def test_a_size_on_an_edge_is_in_the_upper_bin(self, make_estimator):
        """Test that a size bin holds its lower edge and not its upper one."""
        results = make_estimator(_arrays([20])).estimate_size_binned_completeness(show_progress=False)
        assert list(results) == [(20.0, 50.0)]

    def test_sizes_outside_the_bins_are_left_out(self, make_estimator):
        """Test that sources at or above the last edge, or with no size, are in no size bin."""
        results = make_estimator(_arrays([10, 120, 500, np.nan])).estimate_size_binned_completeness(show_progress=False)
        assert list(results) == [(0.0, 20.0)]
        assert _n_mocks((0.0, 20.0)) == N_IMAGES * 3

    def test_an_empty_size_bin_is_skipped(self, make_estimator):
        """Test that a size bin with no sources gives no result and makes no folder."""
        results = make_estimator(_arrays([10, 100])).estimate_size_binned_completeness(show_progress=False)
        assert list(results) == [(0.0, 20.0), (50.0, 120.0)]
        assert not paths.completeness_fit_file(RUN, "size", size_bin=(20.0, 50.0)).parent.exists()


class TestPlot:
    """Tests for plot_size_binned_completeness(), which draws every size bin's curve in one figure."""

    CENTERS = np.log10([0.2, 1.0, 5.0])
    FIT = np.array([0.0, 5.0, 1.0, 0.0])

    def test_draws_a_curve_for_each_size_bin_and_saves_the_plot(self, make_estimator):
        """Test that each size bin has a labelled curve, and the figure is saved as the size completeness plot."""
        estimate = (self.CENTERS, np.array([0.1, 0.5, 0.9]), np.full(3, 0.1), self.FIT, np.eye(4))
        make_estimator(_arrays([10])).plot_size_binned_completeness({(0.0, 20.0): estimate, (20.0, 50.0): estimate})

        labels = [text.get_text() for text in plt.gca().get_legend().get_texts()]
        assert labels == ["0 - 20 arcsec", "20 - 50 arcsec"]
        assert paths.completeness_plot_file(RUN, "size").exists()

    def test_flux_bins_without_sources_are_not_drawn(self, make_estimator):
        """Test that a flux bin with no sources, whose completeness and error are both 0, has no point."""
        estimate = (self.CENTERS, np.array([0.0, 0.5, 0.9]), np.array([0.0, 0.1, 0.1]), self.FIT, np.eye(4))
        make_estimator(_arrays([10])).plot_size_binned_completeness({(0.0, 20.0): estimate})

        points = plt.gca().containers[0].lines[0].get_xdata()
        np.testing.assert_allclose(points, [1.0, 5.0])

    def test_a_failed_fit_still_shows_its_points(self, make_estimator):
        """Test that a size bin whose fit failed has its points drawn and labelled, and no curve."""
        estimate = (self.CENTERS, np.array([0.1, 0.5, 0.9]), np.full(3, 0.1), np.array([]), np.array([]))
        make_estimator(_arrays([10])).plot_size_binned_completeness({(0.0, 20.0): estimate})

        assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == ["0 - 20 arcsec"]
        assert len(plt.gca().lines) == 1  # the points alone


class TestCommandLine:
    """Tests for running the module from the command line."""

    def test_writes_every_size_bin_and_the_plot_for_the_run_given(self, make_estimator, monkeypatch):
        """Test that the command line uses the named run's generated images, and writes its curves and plot."""
        loaded_for = []

        class _FakeImageDataArrays:
            def __init__(self, run):
                loaded_for.append(run)
                self.generated_data = _arrays([10, 30])

        monkeypatch.setattr(ce_module, "ImageDataArrays", _FakeImageDataArrays)
        monkeypatch.setattr(sys, "argv", ["size_binned_completeness", RUN])
        # Run afresh, as the command line does; the estimator it builds on keeps the fakes above
        monkeypatch.delitem(sys.modules, "diffracc.completeness.size_binned_completeness")
        np.random.seed(0)
        runpy.run_module("diffracc.completeness.size_binned_completeness", run_name="__main__")

        assert loaded_for == [RUN]
        for size_bin in ((0.0, 20.0), (20.0, 50.0)):
            assert paths.completeness_binned_file(RUN, "size", size_bin=size_bin).exists()
        assert paths.completeness_plot_file(RUN, "size").exists()
