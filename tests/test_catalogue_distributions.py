"""
Unit tests for diffracc/data/catalogue_distributions.py, built on small datasets in a temporary workspace, so nothing
here touches the real Hardcastle catalogue or datasets.
"""
import h5py
import numpy as np
import pytest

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


class TestBuildArgumentParser:
    """Tests for the _build_argument_parser() function in catalogue_distributions.py."""

    def test_takes_a_dataset_name(self):
        """Test that --dataset is kept as the name given."""
        assert _build_argument_parser().parse_args(["--dataset", "tiny"]).dataset == "tiny"

    def test_missing_dataset_raises_system_exit(self):
        """Test that the parser raises SystemExit when no dataset is named."""
        with pytest.raises(SystemExit):
            _build_argument_parser().parse_args([])
