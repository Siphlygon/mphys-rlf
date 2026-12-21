"""
Unit tests for the pure, CPU-testable logic of diffracc/training/trainer.py.

A full DiffusionTrainer.__init__ builds a UNet, picks CUDA devices and (under DDP) joins a process group, none of
which is available on a CPU-only box. So these tests target the self-contained methods - effective-batch-size
arithmetic, batch unpacking, the primary-process flag, the split and training record, and the module-level EMA update
function - by instantiating a bare trainer via __new__ and setting only the attributes each method reads. The training
loop itself (training_step, validation_loss, batch_loss) needs a GPU/DDP and is verified on the cluster, not here.
"""
import logging
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from diffracc.data.pixel_transforms import GlobalAsinhScale
from diffracc.data.splits import load_split
from diffracc.model.config import ModelConfig
from diffracc.model.training_record import TrainingRecord
from diffracc.training.trainer import DiffusionTrainer, get_ema_avg_fn
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform


def _fake_om(**attrs):
    """A stand-in for OutputManager exposing just the attributes the wandb-resume helpers read."""
    defaults = dict(pickup=False, ready_to_write=True, model_name="m")
    defaults.update(attrs)
    return types.SimpleNamespace(**defaults)


def _bare_trainer(**attrs) -> DiffusionTrainer:
    """Create a DiffusionTrainer without running __init__, then set the attributes a given method needs."""
    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    for key, value in attrs.items():
        setattr(trainer, key, value)
    return trainer


class TestComputeEffectiveBatchSize:
    """Tests for compute_effective_batch_size() = batch_size * n_gpus * accumulation_steps."""

    def test_product_of_all_three_factors(self):
        """Testing 64 per-GPU x 2 GPUs x 2 accumulation steps = 256 (the Martínez-comparable effective batch)."""
        trainer = _bare_trainer(n_gpus=2, config=ModelConfig(batch_size=64, accumulation_steps=2))
        assert trainer.compute_effective_batch_size() == 256

    def test_defaults_accumulation_to_one_when_absent(self):
        """Testing with no accumulation_steps in the config it defaults to 1, so effective = batch_size * n_gpus."""
        trainer = _bare_trainer(n_gpus=2, config=ModelConfig(batch_size=64))
        assert trainer.compute_effective_batch_size() == 128

    def test_single_gpu_no_accumulation(self):
        """Testing one GPU, no accumulation: effective batch equals the per-GPU batch."""
        trainer = _bare_trainer(n_gpus=1, config=ModelConfig(batch_size=32))
        assert trainer.compute_effective_batch_size() == 32

    def test_string_batch_size_is_coerced(self):
        """Testing batch_size read from a config file can be a string; it is coerced to int before multiplying."""
        trainer = _bare_trainer(n_gpus=2, config=ModelConfig(batch_size="64", accumulation_steps=2))
        assert trainer.compute_effective_batch_size() == 256


class TestUnpackBatch:
    """Tests for unpack_batch()'s (img, context, labels) disambiguation by batch shape."""

    @staticmethod
    def _trainer_with_context_dim(context_dim):
        """Create a bare trainer with a model that has the given context_dim, so unpack_batch can read it."""
        # unpack_batch reads self.inner_model.model.context_dim to decide whether a length-2 batch is (img, context)
        # or (img, labels).
        inner_model = types.SimpleNamespace(model=types.SimpleNamespace(context_dim=context_dim))
        return _bare_trainer(inner_model=inner_model)

    def test_bare_tensor_is_image_only(self):
        """Testing a plain tensor batch is the image, with no context or labels."""
        trainer = self._trainer_with_context_dim(1)
        img = torch.zeros(4, 1, 8, 8)
        assert trainer.unpack_batch(img) == (img, None, None)

    def test_length_two_with_context_dim_is_context(self):
        """Testing when the model has context, a length-2 batch is (image, context)."""
        trainer = self._trainer_with_context_dim(2)
        img, ctx = torch.zeros(4, 1, 8, 8), torch.zeros(4, 2)
        assert trainer.unpack_batch([img, ctx]) == (img, ctx, None)

    def test_length_two_without_context_dim_is_labels(self):
        """Testing with no context configured, a length-2 batch is (image, labels)."""
        trainer = self._trainer_with_context_dim(0)
        img, labels = torch.zeros(4, 1, 8, 8), torch.zeros(4)
        assert trainer.unpack_batch([img, labels]) == (img, None, labels)

    def test_length_three_is_image_context_labels(self):
        """Testing a length-3 batch is unpacked as (image, context, labels) regardless of context_dim."""
        trainer = self._trainer_with_context_dim(1)
        img, ctx, labels = torch.zeros(2, 1, 4, 4), torch.zeros(2, 1), torch.zeros(2)
        assert trainer.unpack_batch([img, ctx, labels]) == (img, ctx, labels)

    def test_bad_length_raises(self):
        """Testing a list that is neither length 2 nor 3 is malformed and raises."""
        trainer = self._trainer_with_context_dim(1)
        with pytest.raises(ValueError):
            trainer.unpack_batch([torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1)])


class TestIsPrimary:
    """Tests for the is_primary() flag used to gate logging/output to one rank."""

    def test_reflects_primary_attribute(self):
        """Testing the bare trainer's primary attribute is reflected in is_primary()."""
        assert _bare_trainer(primary=True).is_primary() is True
        assert _bare_trainer(primary=False).is_primary() is False


class TestGetEmaAvgFn:
    """Tests for the module-level get_ema_avg_fn() EMA update (decay*ema + (1-decay)*current)."""

    def test_update_matches_closed_form(self):
        """Testing the update is a straight convex blend of the EMA and current parameters at the given decay."""
        fn = get_ema_avg_fn(0.9)
        ema, cur = torch.tensor(2.0), torch.tensor(1.0)
        # 0.9*2 + 0.1*1 = 1.9
        assert fn(ema, cur, 5).item() == pytest.approx(1.9)

    def test_decay_out_of_range_raises(self):
        """Testing a decay outside [0, 1] is invalid and rejected at construction."""
        with pytest.raises(ValueError):
            get_ema_avg_fn(1.5)
        with pytest.raises(ValueError):
            get_ema_avg_fn(-0.1)


class TestWandbRunIdFile:
    """Tests for _wandb_run_id_file()'s path."""

    def test_path_is_the_models_wandb_run_id_file(self, workspace):
        """Testing the marker file is the model's run id file in paths.py, found from the model name."""
        trainer = _bare_trainer(OM=_fake_om(model_name="m"))
        assert trainer._wandb_run_id_file() == paths.model_wandb_run_id_file("m")


class TestWandbJobMetadata:
    """Tests for _wandb_job_metadata()'s SLURM/file-path collection."""

    def test_collects_slurm_env_vars(self, monkeypatch, tmp_path):
        """Testing SLURM_JOB_ID/SLURMD_NODENAME/SLURM_JOB_NODELIST are read straight from the environment."""
        monkeypatch.setenv("SLURM_JOB_ID", "12345")
        monkeypatch.setenv("SLURMD_NODENAME", "compute-0-9")
        monkeypatch.setenv("SLURM_JOB_NODELIST", "compute-0-9")
        trainer = _bare_trainer(OM=_fake_om(results_folder=tmp_path, config_file=tmp_path / "config_x.json"))

        metadata = trainer._wandb_job_metadata()

        assert metadata["slurm_job_id"] == "12345"
        assert metadata["slurm_node"] == "compute-0-9"
        assert metadata["slurm_nodelist"] == "compute-0-9"

    def test_missing_slurm_env_vars_are_none(self, monkeypatch, tmp_path):
        """Testing that outside SLURM (e.g. local runs), the SLURM fields are None rather than raising."""
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.delenv("SLURMD_NODENAME", raising=False)
        monkeypatch.delenv("SLURM_JOB_NODELIST", raising=False)
        trainer = _bare_trainer(OM=_fake_om(results_folder=tmp_path, config_file=tmp_path / "config_x.json"))

        metadata = trainer._wandb_job_metadata()

        assert metadata["slurm_job_id"] is None
        assert metadata["slurm_node"] is None
        assert metadata["slurm_nodelist"] is None

    def test_includes_paths_when_ready_to_write(self, tmp_path):
        """Testing config_file/results_folder are included (as strings) when output writing is set up."""
        config_file = tmp_path / "config_x.json"
        trainer = _bare_trainer(OM=_fake_om(ready_to_write=True, results_folder=tmp_path, config_file=config_file))

        metadata = trainer._wandb_job_metadata()

        assert metadata["config_file"] == str(config_file)
        assert metadata["results_folder"] == str(tmp_path)

    def test_paths_are_none_when_not_ready_to_write(self, tmp_path):
        """Testing config_file/results_folder are None when output writing was never set up (e.g. non-primary rank)."""
        trainer = _bare_trainer(
            OM=_fake_om(ready_to_write=False, results_folder=tmp_path, config_file=tmp_path / "config_x.json"))

        metadata = trainer._wandb_job_metadata()

        assert metadata["config_file"] is None
        assert metadata["results_folder"] is None


class TestResolveWandbResume:
    """Tests for _resolve_wandb_resume()'s decision between a fresh wandb run and reattaching to a saved one."""

    def test_fresh_run_when_not_pickup(self, workspace):
        """Testing a non-pickup run always starts fresh, even if a stale run-id file happens to exist."""
        paths.model_wandb_run_id_file("m", create=True).write_text("stale-id", encoding="utf-8")
        trainer = _bare_trainer(OM=_fake_om(pickup=False, ready_to_write=True, model_name="m"))
        assert trainer._resolve_wandb_resume(write_output=True) == (None, None)

    def test_fresh_run_when_write_output_false(self, workspace):
        """Testing that without output writing, there's nowhere to read a saved id from, so it's always fresh."""
        paths.model_wandb_run_id_file("m", create=True).write_text("some-id", encoding="utf-8")
        trainer = _bare_trainer(OM=_fake_om(pickup=True, ready_to_write=True, model_name="m"))
        assert trainer._resolve_wandb_resume(write_output=False) == (None, None)

    def test_fresh_run_when_pickup_but_no_saved_id_yet(self, workspace):
        """Testing a pickup of a model trained before this feature existed (no run-id file) starts fresh, not error."""
        trainer = _bare_trainer(OM=_fake_om(pickup=True, ready_to_write=True, model_name="m"))
        assert trainer._resolve_wandb_resume(write_output=True) == (None, None)

    def test_resumes_saved_run_id_on_pickup(self, workspace):
        """Testing a pickup with a saved run-id file reattaches to that exact run with resume='allow'."""
        paths.model_wandb_run_id_file("m", create=True).write_text("saved-run-id\n", encoding="utf-8")
        trainer = _bare_trainer(OM=_fake_om(pickup=True, ready_to_write=True, model_name="m"))
        assert trainer._resolve_wandb_resume(write_output=True) == ("saved-run-id", "allow")


class TestLoadState:
    """
    Tests for load_state(), which reads model/EMA/optimizer weights back from a checkpoint on pickup.
    """

    def test_loads_model_ema_and_optimizer_from_checkpoint(self, tmp_path):
        """
        Testing load_state() restores model/ema_model/optimizer state from the checkpoint expected_parameters_file
        points at, without ever touching self.OM.parameters_file.
        """
        model = torch.nn.Linear(2, 2)
        ema_model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with torch.no_grad():
            ema_model.weight.fill_(9.0)  # distinct from model's random init, so we can confirm the right dict loaded

        # Populate optimizer.state (step counters, running moment estimates) - an unstepped optimizer's state dict
        # is just empty tensors/lists, which doesn't exercise the same checkpoint shape a real crash left behind.
        loss = model(torch.randn(1, 2)).sum()
        loss.backward()
        optimizer.step()

        checkpoint_path = tmp_path / "parameters_mymodel.pt"
        torch.save(
            {"model": model.state_dict(), "ema_model": ema_model.state_dict(), "optimizer": optimizer.state_dict(),
             "iteration": 100},
            checkpoint_path,
        )

        fresh_model = torch.nn.Linear(2, 2)
        fresh_ema = torch.nn.Linear(2, 2)
        fresh_optimizer = torch.optim.Adam(fresh_model.parameters(), lr=1e-3)
        trainer = _bare_trainer(
            OM=types.SimpleNamespace(expected_parameters_file=lambda: checkpoint_path),
            inner_model=fresh_model, ema_model=fresh_ema, optimizer=fresh_optimizer, power_ema=False,
        )

        trainer.load_state()

        assert torch.allclose(fresh_model.weight, model.weight)
        assert torch.allclose(fresh_ema.weight, torch.full_like(fresh_ema.weight, 9.0))
        assert fresh_optimizer.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()

    def _checkpoint_with(self, tmp_path, model, **extra) -> Path:
        """
        Write a minimal pickup checkpoint, 100 iterations in, with extra keys (e.g. a saved scaler state) added or
        replacing the defaults.
        """
        checkpoint_path = tmp_path / "parameters_mymodel.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "ema_model": model.state_dict(),
                "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
                "iteration": 100,
                **extra,
            },
            checkpoint_path,
        )
        return checkpoint_path

    def _trainer_for(self, checkpoint_path, scaler) -> DiffusionTrainer:
        """Build a bare trainer wired to read the given checkpoint, using the given (stub) scaler."""
        fresh_model = torch.nn.Linear(2, 2)
        return _bare_trainer(
            OM=types.SimpleNamespace(expected_parameters_file=lambda: checkpoint_path),
            inner_model=fresh_model, ema_model=torch.nn.Linear(2, 2),
            optimizer=torch.optim.Adam(fresh_model.parameters()), power_ema=False, scaler=scaler,
        )

    def test_restores_saved_gradscaler_state(self, tmp_path):
        """
        Testing load_state() feeds a checkpoint's saved scaler state back into the trainer's GradScaler, so a resumed
        run continues at the loss scale it had already converged on instead of restarting at init_scale and skipping
        optimizer steps while it overflows its way back down.

        A stub stands in for the real GradScaler: a genuine one is a no-op with an empty state dict unless CUDA is
        available, which would make this test silently vacuous on a CPU-only machine.
        """
        scaler_state = {"scale": 128.0, "growth_tracker": 3}
        checkpoint_path = self._checkpoint_with(tmp_path, torch.nn.Linear(2, 2), scaler=scaler_state)

        loaded = []
        stub_scaler = types.SimpleNamespace(load_state_dict=loaded.append)

        self._trainer_for(checkpoint_path, stub_scaler).load_state()

        assert loaded == [scaler_state]

    def test_legacy_checkpoint_without_scaler_leaves_scaler_untouched(self, tmp_path):
        """
        Testing a checkpoint written before the scaler was persisted still resumes: the missing key falls back to the
        freshly-constructed scaler (the old behaviour) rather than raising a KeyError and failing the pickup.
        """
        checkpoint_path = self._checkpoint_with(tmp_path, torch.nn.Linear(2, 2))

        loaded = []
        stub_scaler = types.SimpleNamespace(load_state_dict=loaded.append)

        self._trainer_for(checkpoint_path, stub_scaler).load_state()

        assert loaded == []

    def test_resumes_from_the_checkpoints_iteration_count(self, tmp_path):
        """Testing a resumed run starts at the iteration count saved with the checkpoint it resumes from."""
        checkpoint_path = self._checkpoint_with(tmp_path, torch.nn.Linear(2, 2), iteration=34_000)
        trainer = self._trainer_for(checkpoint_path, types.SimpleNamespace(load_state_dict=lambda state: None))

        trainer.load_state()

        assert trainer.iter_start == 34_000

    def test_checkpoint_without_an_iteration_count_is_refused(self, tmp_path):
        """
        Testing a checkpoint holding no iteration count stops the resume, rather than restarting the count (and the
        learning-rate and EMA schedules keyed to it) at zero on trained weights.
        """
        checkpoint_path = tmp_path / "parameters_mymodel.pt"
        model = torch.nn.Linear(2, 2)
        torch.save({"model": model.state_dict(), "ema_model": model.state_dict(),
                    "optimizer": torch.optim.Adam(model.parameters()).state_dict()}, checkpoint_path)

        with pytest.raises(KeyError, match="iteration"):
            self._trainer_for(checkpoint_path, types.SimpleNamespace(load_state_dict=lambda state: None)).load_state()


class _TinyDataset(torch.utils.data.Dataset):
    """A dataset of n scalar items carrying the `path` attribute init_data_sets records in the split."""

    def __init__(self, n: int, path: str):
        self.n = n
        self.path = path

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor(float(i))


class TestSplitFile:
    """
    Tests for where init_data_sets() records the train/val split. Every paths.py location points at a temporary
    workspace (the workspace fixture).
    """

    def _trainer(self, model_name, primary=True):
        """A bare trainer holding just what init_data_sets() reads, for a 20-item dataset."""
        return _bare_trainer(
            dataset=_TinyDataset(20, "datasets/tiny.h5"),
            config=types.SimpleNamespace(batch_size=2),
            OM=types.SimpleNamespace(model_name=model_name),
            primary=primary,
            distributed=False,
        )

    def test_split_is_saved_as_the_model_split_file(self, workspace):
        """Testing the split is written to paths.model_split_file for the model's name, holding the 18/2 partition
        and the dataset path."""
        self._trainer("mymodel").init_data_sets()

        train_idx, val_idx, dataset_path = load_split(paths.model_split_file("mymodel"))
        assert len(train_idx) == 18 and len(val_idx) == 2
        assert sorted([*train_idx, *val_idx]) == list(range(20))
        assert dataset_path == "datasets/tiny.h5"

    def test_split_follows_a_renamed_model(self, workspace):
        """Testing the split goes in the folder of the name OutputManager settled on (e.g. after a collision rename to
        "mymodel_1"), not the requested one."""
        self._trainer("mymodel_1").init_data_sets()
        assert paths.model_split_file("mymodel_1").exists()
        assert not paths.model_dir("mymodel").exists()

    def test_non_primary_rank_writes_no_split(self, workspace):
        """Testing only the primary rank writes the split file."""
        self._trainer("mymodel", primary=False).init_data_sets()
        assert not paths.model_split_file("mymodel").exists()


class _ContextDataset:
    """A stand-in for a training dataset holding what save_training_record() reads: its path, its length, its pixel
    transform, and the transforms fitted to its peak fluxes and LAS."""

    def __init__(self, pixel_transform=None):
        rng = np.random.default_rng(0)
        self.path = paths.dataset_h5("tiny")
        self.pixel_transform = pixel_transform
        self.max_power_transformer = PowerTransform.fit(rng.lognormal(-5, 1, 20))
        self.las_power_transformer = PowerTransform.fit(rng.uniform(6, 120, 20))

    def __len__(self):
        return 20


class TestSaveTrainingRecord:
    """
    Tests for save_training_record(), which records what a model is trained on in its training record. Every paths.py
    location points at a temporary workspace (the workspace fixture).
    """

    def _trainer(self, context=("max_values_tr", "las_values_tr"), primary=True, dataset=None,
                 effective_batch_size=256):
        """A bare trainer holding just what save_training_record() reads."""
        return _bare_trainer(
            dataset=dataset or _ContextDataset(),
            effective_batch_size=effective_batch_size,
            config=types.SimpleNamespace(context=list(context)),
            OM=types.SimpleNamespace(model_name="mymodel"),
            primary=primary,
            logger=logging.getLogger(__name__),
        )

    def test_records_the_dataset_and_its_context_transforms(self, workspace):
        """
        Testing the record names the dataset, counts its images, holds the effective batch size, and keeps the
        dataset's fitted transform for each context value under its name in the preset, in the preset's order.
        """
        dataset = _ContextDataset()
        self._trainer(context=["las_values_tr", "max_values_tr"], dataset=dataset).save_training_record()

        record = TrainingRecord.load("mymodel")
        assert record.dataset == "tiny"
        assert record.n_images == 20
        assert record.effective_batch_size == 256
        assert record.pixel_transform is None
        assert record.context_transforms == {"las_values_tr": dataset.las_power_transformer,
                                             "max_values_tr": dataset.max_power_transformer}
        assert list(record.context_transforms) == ["las_values_tr", "max_values_tr"]

    def test_records_only_the_context_the_model_takes(self, workspace):
        """Testing a model conditioned on peak flux alone records no LAS transform, and an unconditional one none."""
        self._trainer(context=["max_values_tr"]).save_training_record()
        assert list(TrainingRecord.load("mymodel").context_transforms) == ["max_values_tr"]

        self._trainer(context=[]).save_training_record()
        assert TrainingRecord.load("mymodel").context_transforms == {}

    def test_records_the_pixel_transform(self, workspace):
        """Testing the dataset's pixel transform is recorded as its parameters, for sampling to invert."""
        transform = GlobalAsinhScale(beta=3.36e-4, k=0.658)
        self._trainer(dataset=_ContextDataset(pixel_transform=transform)).save_training_record()

        assert TrainingRecord.load("mymodel").pixel_transform == transform.to_dict()

    def test_non_primary_rank_writes_no_record(self, workspace):
        """Testing only the primary rank writes the training record."""
        self._trainer(primary=False).save_training_record()
        assert not paths.model_training_file("mymodel").exists()

    def test_context_without_a_transform_is_refused(self, workspace):
        """Testing a preset conditioning on a value with no fitted transform stops training before any record is
        written, rather than recording a model whose prompt can't be mapped."""
        with pytest.raises(ValueError, match="int_flux_tr"):
            self._trainer(context=["max_values_tr", "int_flux_tr"]).save_training_record()
        assert not paths.model_training_file("mymodel").exists()

    def test_pickup_with_the_same_record_continues(self, workspace):
        """Testing a resumed model trained on what it was trained on before keeps its record."""
        self._trainer().save_training_record()
        self._trainer().save_training_record(pickup=True)

        assert TrainingRecord.load("mymodel").dataset == "tiny"

    def test_pickup_that_changes_the_record_is_refused(self, workspace):
        """Testing resuming a model on different terms stops training, names what changed, and keeps the old record."""
        self._trainer().save_training_record()
        before = paths.model_training_file("mymodel").read_text(encoding="utf-8")

        transform = GlobalAsinhScale(beta=3.36e-4, k=0.658)
        trainer = self._trainer(context=["max_values_tr"], dataset=_ContextDataset(pixel_transform=transform))
        with pytest.raises(ValueError, match="pixel_transform, context_transforms"):
            trainer.save_training_record(pickup=True)
        assert paths.model_training_file("mymodel").read_text(encoding="utf-8") == before

    def test_pickup_on_a_different_effective_batch_size_is_refused(self, workspace):
        """
        Testing resuming a model on a number of GPUs that changes its effective batch size stops training, since the
        optimisation would no longer be the one the model was trained with.
        """
        self._trainer(effective_batch_size=256).save_training_record()

        with pytest.raises(ValueError, match="effective_batch_size"):
            self._trainer(effective_batch_size=128).save_training_record(pickup=True)
        assert TrainingRecord.load("mymodel").effective_batch_size == 256

    def test_pickup_without_a_record_writes_one(self, workspace):
        """Testing a resumed model that has no record yet gets one, with nothing to compare against."""
        self._trainer().save_training_record(pickup=True)
        assert paths.model_training_file("mymodel").exists()
