"""
Unit tests for diffracc/data/datasets.py's context standardisation: the power transforms training fits to a dataset's
peak fluxes and LAS. Datasets are tiny synthetic HDF5 files.
"""
import h5py
import numpy as np
import pytest
import torch

from diffracc.data.datasets import ImagePathDataset
from diffracc.utils.power_transform import PowerTransform

_N_IMAGES = 20


@pytest.fixture
def dataset(tmp_path):
    """An ImagePathDataset of small positive images, with peaks spread like fluxes in Jy/beam."""
    images = np.random.default_rng(0).lognormal(-6, 1, (_N_IMAGES, 8, 8)).astype(np.float32)
    path = tmp_path / "dataset.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("images", data=images)
    return ImagePathDataset(path)


class TestPowerTransform:
    """Tests for ImagePathDataset._power_transform, which every context value is standardised by."""

    def test_returns_the_fitted_transform_and_the_values_it_standardises(self):
        """Test that the result is the PowerTransform fitted to the values, and those values through it."""
        values = torch.tensor(np.random.default_rng(1).lognormal(2, 0.5, 50), dtype=torch.float32)

        standardised, transform = ImagePathDataset._power_transform(values)

        assert transform == PowerTransform.fit(values)
        np.testing.assert_array_equal(standardised, transform.transform(values))
        assert standardised.shape == tuple(values.shape)


class TestTransformMaxVals:
    """Tests for ImagePathDataset.transform_max_vals, the peak-flux context."""

    def test_the_context_is_each_images_peak_standardised(self, dataset):
        """Test that the transform is fitted to each image's peak pixel, and max_values_tr is those peaks through it."""
        dataset.transform_max_vals()

        peaks = dataset.data.amax(dim=(1, 2))
        assert dataset.max_power_transformer == PowerTransform.fit(peaks)
        np.testing.assert_allclose(dataset.max_values_tr, dataset.max_power_transformer.transform(peaks))


class TestTransformLasVals:
    """Tests for ImagePathDataset.transform_las_vals, the LAS context."""

    def test_the_context_is_each_sources_las_standardised(self, dataset):
        """Test that the transform is fitted to the LAS values as the dataset holds them (float32)."""
        las = np.random.default_rng(2).uniform(6, 120, _N_IMAGES)
        dataset.set_las_values(las)

        dataset.transform_las_vals()

        assert dataset.las_power_transformer == PowerTransform.fit(las.astype(np.float32))
        np.testing.assert_allclose(dataset.las_values_tr,
                                   dataset.las_power_transformer.transform(las.astype(np.float32)))

    def test_a_las_of_zero_is_refused(self, dataset):
        """Test that a source with a LAS of zero, which no physical size has, stops the LAS context being fitted."""
        las = np.full(_N_IMAGES, 10.0)
        las[3] = 0.0
        dataset.set_las_values(las)

        with pytest.raises(ValueError, match="positive, finite values"):
            dataset.transform_las_vals()
