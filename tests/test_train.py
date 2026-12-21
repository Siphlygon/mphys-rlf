"""
Unit tests for diffracc/training/train.py, the training entry point. It is a script, so each test runs its __main__
block (runpy) with a stub in place of DiffusionTrainer, which keeps the config and dataset it is handed instead of
training. Every paths.py location points at a temporary workspace (the workspace fixture), and DDP is never set up, so
the script runs in single-GPU mode.
"""
import json
import runpy
import sys

import h5py
import numpy as np
import pytest
import torch.distributed

from diffracc.data import pixel_transforms as pxt
from diffracc.data.datasets import TrainDatasetNoScale, TrainDatasetScaled
from diffracc.training import trainer as trainer_module
from diffracc.utils import paths

# The catalogue LAS of the test dataset's 12 sources, in arcsec
_LAS = np.linspace(6.0, 120.0, 12)

# The pixel transform fitted to the test dataset
_TRANSFORM = pxt.GlobalAsinhScale(beta=3.36e-4, k=0.658)


class _StubTrainer:
    """Stands in for DiffusionTrainer, keeping what train.py hands it instead of training."""

    made = []

    def __init__(self, *, config, dataset, pickup):
        self.config = config
        self.dataset = dataset
        self.pickup = pickup
        _StubTrainer.made.append(self)

    def training_loop(self):
        pass


@pytest.fixture
def run_train(workspace, monkeypatch, tmp_path):
    """
    Returns a function that runs train.py with the given environment variables and returns the stub trainer it made.

    Two presets are available: "asinh_las" (asinh-scaled pixels, conditioned on peak flux and LAS) and "raw_peak" (raw
    pixels, conditioned on peak flux). So is a dataset "tiny" of 12 noise images, with its sources' catalogue LAS and a
    fitted asinh transform.
    """
    presets = {}
    for name, pixel_transform, context in [("asinh_las", "asinh", ["max_values_tr", "las_values_tr"]),
                                           ("raw_peak", None, ["max_values_tr"])]:
        presets[name] = tmp_path / f"{name}.json"
        presets[name].write_text(json.dumps({"model_name": name, "pixel_transform": pixel_transform,
                                             "context": context, "iterations": 100}), encoding="utf-8")
    monkeypatch.setattr(paths, "MODEL_CONFIGS", presets)

    with h5py.File(paths.dataset_h5("tiny", create=True), "w") as f:
        f.create_dataset("images", data=np.random.default_rng(0).normal(0, 0.01, (12, 80, 80)).astype(np.float32))
        f.create_dataset("cat_info", data=np.array([(las,) for las in _LAS], dtype=[("LAS", "f8")]))
    _TRANSFORM.save(paths.dataset_pixel_transform("tiny"))

    monkeypatch.setattr(trainer_module, "DiffusionTrainer", _StubTrainer)
    # Without DDP there is no process group for the script's final cleanup to destroy
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    for variable in ["MODEL_PRESET", "MODEL_NAME", "DATASET", "RESUME", "WANDB_API_PATH", "LOCAL_RANK", "RANK"]:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.delitem(sys.modules, "diffracc.training.train", raising=False)
    _StubTrainer.made.clear()

    def _run(**environment):
        for variable, value in environment.items():
            monkeypatch.setenv(variable, value)
        runpy.run_module("diffracc.training.train", run_name="__main__")
        return _StubTrainer.made[-1]

    return _run


class TestDataset:
    """Tests that the model is trained on the named dataset, as its preset says."""

    def test_reads_the_named_dataset(self, run_train):
        """Testing DATASET names the dataset whose file in the workspace is trained on."""
        trainer = run_train(MODEL_PRESET="raw_peak", DATASET="tiny")
        assert trainer.dataset.path == paths.dataset_h5("tiny")

    def test_dataset_must_be_named(self, run_train):
        """Testing training refuses to start without a dataset, rather than falling back to one."""
        with pytest.raises(KeyError, match="DATASET"):
            run_train(MODEL_PRESET="raw_peak")

    def test_preset_must_be_named(self, run_train):
        """Testing a new model refuses to start without a preset."""
        with pytest.raises(KeyError, match="MODEL_PRESET"):
            run_train(DATASET="tiny")


class TestPixelTransform:
    """Tests that the preset's pixel_transform decides the pixels trained on, with the dataset's fitted parameters."""

    def test_asinh_preset_trains_on_the_datasets_fitted_transform(self, run_train):
        """Testing a preset naming asinh trains on the dataset's images through the asinh transform fitted to it."""
        dataset = run_train(MODEL_PRESET="asinh_las", DATASET="tiny").dataset

        assert isinstance(dataset, TrainDatasetScaled)
        assert dataset.pixel_transform.to_dict() == _TRANSFORM.to_dict()

    def test_raw_preset_trains_on_raw_pixels(self, run_train):
        """Testing a preset with a null pixel_transform trains on raw Jy/beam pixels, though the dataset has one."""
        dataset = run_train(MODEL_PRESET="raw_peak", DATASET="tiny").dataset

        assert isinstance(dataset, TrainDatasetNoScale)
        assert getattr(dataset, "pixel_transform", None) is None

    def test_transform_of_another_kind_is_refused(self, run_train):
        """Testing a dataset whose fitted transform isn't the kind the preset names is refused, naming both."""
        pxt.GlobalLinearScale(k=2.0).save(paths.dataset_pixel_transform("tiny"))

        with pytest.raises(ValueError, match="asinh-scaled pixels.*'tiny' is linear"):
            run_train(MODEL_PRESET="asinh_las", DATASET="tiny")

    def test_dataset_without_a_fitted_transform_is_refused(self, run_train):
        """Testing a preset naming a pixel transform refuses a dataset that has none fitted."""
        paths.dataset_pixel_transform("tiny").unlink()

        with pytest.raises(FileNotFoundError, match="pixel transform"):
            run_train(MODEL_PRESET="asinh_las", DATASET="tiny")


class TestLAS:
    """Tests that the sources' LAS is loaded exactly when the preset conditions the model on it."""

    def test_las_context_loads_the_catalogue_las(self, run_train):
        """Testing a model conditioned on LAS gets each image's catalogue LAS, in order."""
        dataset = run_train(MODEL_PRESET="asinh_las", DATASET="tiny").dataset
        np.testing.assert_allclose(dataset.las_values.numpy(), _LAS, rtol=1e-6)

    def test_no_las_context_loads_no_las(self, run_train):
        """Testing a model not conditioned on LAS is given none."""
        dataset = run_train(MODEL_PRESET="raw_peak", DATASET="tiny").dataset
        assert not hasattr(dataset, "las_values")


class TestModelName:
    """Tests for the name a new model is given."""

    def test_named_after_the_preset_by_default(self, run_train):
        """Testing a model is named after its preset when no MODEL_NAME is given."""
        assert run_train(MODEL_PRESET="raw_peak", DATASET="tiny").config.model_name == "raw_peak"

    def test_model_name_names_the_model(self, run_train):
        """Testing MODEL_NAME names the model."""
        assert run_train(MODEL_PRESET="raw_peak", DATASET="tiny", MODEL_NAME="mine").config.model_name == "mine"


class TestResume:
    """Tests for resuming a model's training."""

    def test_new_model_is_not_resumed(self, run_train):
        """Testing a model is trained from scratch unless RESUME is "true"."""
        assert run_train(MODEL_PRESET="raw_peak", DATASET="tiny").pickup is False

    def test_resumed_model_keeps_its_own_config(self, run_train):
        """
        Testing a resumed model is trained with the config saved in its folder, not its preset's: here it trains on
        asinh-scaled pixels for 5,000 iterations, though the preset named now says raw pixels and 100.
        """
        paths.model_config_file("mine", create=True).write_text(json.dumps(
            {"model_name": "mine", "pixel_transform": "asinh", "context": ["max_values_tr"], "iterations": 5000}),
            encoding="utf-8")

        trainer = run_train(RESUME="true", MODEL_NAME="mine", MODEL_PRESET="raw_peak", DATASET="tiny")

        assert trainer.pickup is True
        assert trainer.config.iterations == 5000
        assert isinstance(trainer.dataset, TrainDatasetScaled)

    def test_resumed_model_takes_its_folders_name(self, run_train):
        """
        Testing a resumed model is named by MODEL_NAME, its folder, even when its saved config holds the name it was
        first asked for (a model renamed "mine_1" because "mine" was taken).
        """
        paths.model_config_file("mine_1", create=True).write_text(json.dumps(
            {"model_name": "mine", "pixel_transform": None, "context": ["max_values_tr"], "iterations": 100}),
            encoding="utf-8")

        assert run_train(RESUME="true", MODEL_NAME="mine_1", DATASET="tiny").config.model_name == "mine_1"

    def test_resume_needs_the_model_name(self, run_train):
        """Testing resuming refuses to start without MODEL_NAME, rather than guessing which model to resume."""
        with pytest.raises(KeyError, match="MODEL_NAME"):
            run_train(RESUME="true", MODEL_PRESET="raw_peak", DATASET="tiny")
