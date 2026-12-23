"""
Unit tests for diffracc/model/training_record.py. Every paths.py location points at a temporary workspace (the workspace
fixture), so records are written into a throwaway models folder.
"""
import json

import numpy as np
import pytest

from diffracc.model.training_record import TrainingRecord
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform


@pytest.fixture
def record():
    """The record of a model trained on asinh-transformed pixels and conditioned on peak flux and LAS."""
    rng = np.random.default_rng(0)
    return TrainingRecord(
        dataset="snr5_clean",
        n_images=100,
        effective_batch_size=256,
        pixel_transform={"name": "asinh", "beta": 3.36e-4, "k": 0.658},
        context_transforms={"max_values_tr": PowerTransform.fit(rng.lognormal(-5, 1, 100)),
                            "las_values_tr": PowerTransform.fit(rng.uniform(6, 120, 100))},
    )


class TestSaveLoad:
    """Tests for writing a training record into a model's folder and reading it back."""

    def test_saves_as_the_model_training_file(self, workspace, record):
        """Test that the record is written to paths.model_training_file, making the model's folder if needed."""
        path = record.save("mymodel")

        assert path == paths.model_training_file("mymodel")
        assert path.exists()

    def test_round_trips(self, workspace, record):
        """Test that loading a saved record gives back the same record, context transforms rebuilt as transforms."""
        record.save("mymodel")

        loaded = TrainingRecord.load("mymodel")

        assert loaded == record
        assert all(isinstance(transform, PowerTransform) for transform in loaded.context_transforms.values())

    def test_keeps_the_order_of_context_transforms(self, workspace, record):
        """Test that the context transforms come back in the order they were recorded, which is the preset's."""
        record.save("mymodel")
        assert list(TrainingRecord.load("mymodel").context_transforms) == ["max_values_tr", "las_values_tr"]

    def test_round_trips_a_raw_pixel_unconditional_model(self, workspace):
        """Test that a model with no pixel transform and no context keeps None and an empty mapping."""
        record = TrainingRecord(dataset="snr5_clean", n_images=10, effective_batch_size=4, pixel_transform=None,
                                context_transforms={})
        record.save("mymodel")

        assert TrainingRecord.load("mymodel") == record

    def test_save_replaces_an_existing_record(self, workspace, record):
        """Test that saving over an existing record replaces it."""
        TrainingRecord(dataset="other", n_images=1, effective_batch_size=1, pixel_transform=None,
                       context_transforms={}).save("mymodel")
        record.save("mymodel")

        assert TrainingRecord.load("mymodel") == record

    def test_missing_record_raises(self, workspace):
        """Test that loading the record of a model that has none raises a FileNotFoundError naming the model."""
        with pytest.raises(FileNotFoundError, match="'mymodel' has no training record"):
            TrainingRecord.load("mymodel")

    def test_unknown_key_is_refused(self, workspace, record):
        """Test that a record holding a key TrainingRecord doesn't know is refused rather than silently dropped."""
        path = record.save("mymodel")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["learning_rate"] = 1e-4
        path.write_text(json.dumps(raw), encoding="utf-8")

        with pytest.raises(TypeError, match="learning_rate"):
            TrainingRecord.load("mymodel")
