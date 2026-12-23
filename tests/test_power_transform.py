"""
Unit tests for diffracc/utils/power_transform.py's PowerTransform, the Box-Cox transform that standardises a
conditioning value (peak flux, LAS) for the model. Only small synthetic arrays are used.
"""
import json

import numpy as np
import pytest
from sklearn.preprocessing import PowerTransformer

from diffracc.utils.power_transform import PowerTransform


@pytest.fixture
def values():
    """Positive values spread over several orders of magnitude, like peak fluxes in Jy/beam."""
    return np.random.default_rng(0).lognormal(-5, 1.5, 2000)


@pytest.fixture
def transform(values):
    """A PowerTransform fitted to the values."""
    return PowerTransform.fit(values)


class TestFit:
    """Tests for PowerTransform.fit."""

    def test_matches_sklearns_box_cox(self, values, transform):
        """
        Test that the fit matches sklearn's standardising Box-Cox PowerTransformer: the same power, and the same
        standardised values.
        """
        reference = PowerTransformer(method="box-cox").fit(values.reshape(-1, 1))

        assert transform.lmbda == pytest.approx(reference.lambdas_[0], rel=1e-12)
        np.testing.assert_allclose(transform.transform(values), reference.transform(values.reshape(-1, 1))[:, 0],
                                   atol=1e-12)

    def test_standardises_the_training_values(self, values, transform):
        """Test that the training values come out with mean 0 and standard deviation 1."""
        standardised = transform.transform(values)

        assert standardised.mean() == pytest.approx(0, abs=1e-12)
        assert standardised.std() == pytest.approx(1, rel=1e-12)

    def test_values_of_any_shape_are_fitted_as_one_sample(self, values, transform):
        """Test that a column (as sklearn takes) or a 2-D array is fitted the same as the flat values."""
        assert PowerTransform.fit(values.reshape(-1, 1)) == transform
        assert PowerTransform.fit(values.reshape(40, 50)) == transform

    def test_float32_values_are_fitted_in_float64(self, values):
        """Test that float32 values (as training holds them) give the fit of the same values cast to float64."""
        single = values.astype(np.float32)

        assert PowerTransform.fit(single) == PowerTransform.fit(single.astype(np.float64))

    def test_the_unit_does_not_change_the_standardised_values(self, values, transform):
        """
        Test that fitting the values in other units (Jy and mJy) gives the same standardised values, to the precision of
        the fitted power: Box-Cox of a rescaled value is a linear function of Box-Cox of the value, which the
        standardisation removes.
        """
        in_mjy = PowerTransform.fit(values * 1e3)

        np.testing.assert_allclose(in_mjy.transform(values * 1e3), transform.transform(values), atol=1e-5)

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
    def test_refuses_values_that_are_not_positive_and_finite(self, values, bad):
        """Test that a single zero, negative or non-finite value is refused, naming how many there are."""
        with pytest.raises(ValueError, match="positive, finite values; got 1 of"):
            PowerTransform.fit(np.append(values, bad))


class TestTransform:
    """Tests for PowerTransform.transform and inverse_transform."""

    def test_inverse_transform_undoes_transform(self, values, transform):
        """Test that inverse_transform(transform(x)) == x across the values' range."""
        np.testing.assert_allclose(transform.inverse_transform(transform.transform(values)), values, rtol=1e-10)

    def test_transform_undoes_inverse_transform(self, transform):
        """Test that transform(inverse_transform(y)) == y for standardised values either side of the mean."""
        standardised = np.linspace(-3, 3, 13)

        np.testing.assert_allclose(transform.transform(transform.inverse_transform(standardised)), standardised,
                                   atol=1e-10)

    def test_both_directions_keep_the_input_shape(self, transform):
        """Test that both directions return the shape they are given: a scalar, a column or a 2-D array."""
        for shape in [(), (5, 1), (2, 3)]:
            physical = np.full(shape, 0.01)
            assert transform.transform(physical).shape == shape
            assert transform.inverse_transform(np.zeros(shape)).shape == shape

    def test_transform_is_monotonic(self, transform):
        """Test that larger physical values map to larger standardised values, so prompts keep their order."""
        assert np.all(np.diff(transform.transform(np.geomspace(1e-5, 10, 50))) > 0)

    @pytest.mark.parametrize("bad", [0.0, -0.01, np.nan])
    def test_transform_refuses_values_that_are_not_positive_and_finite(self, transform, bad):
        """Test that a prompt of zero, a negative value or NaN is refused rather than mapped to NaN or a wrong value."""
        with pytest.raises(ValueError, match="positive, finite values"):
            transform.transform(np.array([0.01, bad]))


class TestToFromDict:
    """Tests for writing a transform out as its parameters, as a model's training record keeps it, and back."""

    def test_to_dict_gives_the_parameters_as_json_numbers(self, transform):
        """Test that to_dict gives exactly lmbda, mean and scale, as plain numbers JSON can hold."""
        params = transform.to_dict()

        assert params == {"lmbda": transform.lmbda, "mean": transform.mean, "scale": transform.scale}
        assert json.loads(json.dumps(params)) == params

    def test_round_trips(self, transform, values):
        """Test that a transform rebuilt from its parameters is the same transform and maps values identically."""
        rebuilt = PowerTransform.from_dict(json.loads(json.dumps(transform.to_dict())))

        assert rebuilt == transform
        np.testing.assert_array_equal(rebuilt.transform(values), transform.transform(values))

    def test_from_dict_refuses_unknown_parameters(self, transform):
        """Test that a parameter PowerTransform doesn't have is refused rather than ignored."""
        with pytest.raises(TypeError, match="shift"):
            PowerTransform.from_dict({**transform.to_dict(), "shift": 1.0})
