"""
Unit tests for diffracc/data/catalogue_distributions.py, built on small datasets in a temporary workspace, so nothing
here touches the real Hardcastle catalogue or datasets.
"""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from diffracc.data.catalogue_distributions import PeakPixDistribution, _build_argument_parser
from diffracc.utils import paths


def _write_dataset(name: str, peaks: np.ndarray):
    """Write a training dataset of 4x4 images, each zero but for one pixel at the peak given (Jy/beam)."""
    images = np.zeros((len(peaks), 4, 4), dtype=np.float32)
    images[:, 1, 2] = peaks
    with h5py.File(paths.dataset_h5(name, create=True), "w") as f:
        f.create_dataset("images", data=images)
        f.create_dataset("cat_info", data=np.zeros(len(peaks), dtype=[("LAS", "f8")]))


class TestPeakPixDistribution:
    """Tests for PeakPixDistribution, which reads the images of a named training dataset."""

    def test_takes_the_peaks_of_the_named_dataset_in_mjy(self, workspace):
        """Test that the values are the named dataset's image peaks, converted to mJy/beam, and no other dataset's."""
        _write_dataset("faint", np.linspace(0.001, 0.010, 10))
        _write_dataset("bright", np.linspace(0.1, 1.0, 10))

        dist = PeakPixDistribution("faint", percentage_threshold=1.0)

        # The threshold keeps the values below the percentile it names, so the largest is dropped
        np.testing.assert_allclose(np.sort(dist.values), np.arange(1.0, 10.0), rtol=1e-5)

    def test_threshold_drops_the_brightest_peaks(self, workspace):
        """Test that percentage_threshold keeps that fraction of the peaks, dropping the highest."""
        _write_dataset("tiny", np.linspace(0.001, 0.100, 100))

        dist = PeakPixDistribution("tiny", percentage_threshold=0.80)

        np.testing.assert_allclose(np.sort(dist.values), np.arange(1.0, 81.0), rtol=1e-5)

    def test_missing_dataset_raises(self, workspace):
        """Test that naming a dataset that has not been built raises a FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            PeakPixDistribution("not_built")


class TestPlot:
    """Tests for CatalogueDistribution.plot(), through PeakPixDistribution, which needs no catalogue."""

    @pytest.fixture
    def saved(self, workspace, monkeypatch):
        """
        Fixture to record each figure saved, as its file and its axes' title and histogram total, while still saving it.
        """
        figures = []
        savefig = Figure.savefig

        def record(fig, path, *args, **kwargs):
            (ax,) = fig.axes
            figures.append((path, ax.get_title(), sum(bar.get_height() for bar in ax.patches)))
            savefig(fig, path, *args, **kwargs)

        monkeypatch.setattr(Figure, "savefig", record)
        monkeypatch.setattr(plt, "show", lambda: None)
        return figures

    def test_saves_a_file_named_after_the_value_in_the_folder(self, saved, tmp_path):
        """Test that the plot is saved in the folder given, under the value's name."""
        _write_dataset("tiny", np.linspace(0.001, 0.100, 100))

        PeakPixDistribution("tiny").plot(tmp_path)

        assert (tmp_path / "peak_pixel_distribution.png").exists()

    def test_title_names_the_dataset(self, saved, tmp_path):
        """Test that the title names the dataset the values came from."""
        _write_dataset("tiny", np.linspace(0.001, 0.100, 100))

        PeakPixDistribution("tiny").plot(tmp_path)

        assert "tiny" in saved[0][1]

    def test_each_plot_holds_only_its_own_values(self, saved, tmp_path):
        """Test that plots made one after another with no window opened do not draw onto each other's figures."""
        _write_dataset("small", np.linspace(0.001, 0.010, 10))
        _write_dataset("large", np.linspace(0.001, 0.100, 100))
        small, large = PeakPixDistribution("small"), PeakPixDistribution("large")
        figures_before = plt.get_fignums()

        small.plot(tmp_path)
        large.plot(tmp_path)

        assert [total for _, _, total in saved] == [len(small.values), len(large.values)]
        assert plt.get_fignums() == figures_before


class TestBuildArgumentParser:
    """Tests for the _build_argument_parser() function in catalogue_distributions.py."""

    def test_takes_a_dataset_name(self):
        """Test that --dataset is kept as the name given."""
        assert _build_argument_parser().parse_args(["--dataset", "tiny"]).dataset == "tiny"

    def test_missing_dataset_raises_system_exit(self):
        """Test that the parser raises SystemExit when no dataset is named."""
        with pytest.raises(SystemExit):
            _build_argument_parser().parse_args([])
