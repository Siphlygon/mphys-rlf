"""
A script to train a diffusion model for generating radio galaxy images. The script sets up the training environment,
loads the model configuration and dataset, initializes wandb logging, and launches the training loop. It also handles
distributed training using PyTorch's Distributed Data Parallel (DDP) framework.

What a model is trained on comes from its preset and its dataset. The environment gives only names, and settings that
don't change the model:

- MODEL_PRESET: the preset, a json file in paths.MODEL_CONFIG_PARENT
- MODEL_NAME: the model's name, if it isn't to be named after the preset (required to resume)
- DATASET: the training dataset's name (paths.dataset_dir)
- RESUME: "true" to resume the model's training from its last checkpoint
- WANDB_API_PATH: a file holding the wandb API key, if WANDB_API_KEY isn't set
- DATALOADER_WORKERS, CUDNN_BENCHMARK: see DiffusionTrainer
"""
import os

import h5py
import torch
import torch.distributed as dist

from ..data import datasets, pixel_transforms
from ..model.config import ModelConfig
from ..utils import paths
from .trainer import DiffusionTrainer


def ddp_setup():
    """
    Set up Distributed Data Parallel (DDP) for multi-GPU training.
    """
    local_rank = os.environ["LOCAL_RANK"]
    rank = os.environ["RANK"]
    print(f"Local rank/Global rank: {local_rank}/{rank}")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")


def ddp_cleanup():
    """
    Clean up the DDP process group after training is complete.
    """
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        ddp_setup()
    except KeyError as e:
        print(f"Error occurred while setting up DDP: {e}")
        print("Using single GPU mode instead.")

    # Limit visible GPUs if you want:
    #device_utils.set_visible_devices(1)

    # Whether to resume ("pick up") a crashed/interrupted run instead of starting fresh, continuing from
    # paths.model_parameters_file(MODEL_NAME) (the rolling main checkpoint, not a specific snapshot).
    pickup = os.environ.get("RESUME", "").lower() == "true"

    if pickup:
        # A resumed model keeps the config it was first trained with, saved in its folder, whatever its preset now says
        model_name = os.environ["MODEL_NAME"]
        conf = ModelConfig.from_preset(paths.model_config_file(model_name))
        conf.model_name = model_name
    else:
        # The model preset: the name of a json file in paths.MODEL_CONFIG_PARENT. MODEL_NAME names the model, if it
        # isn't to be named after the preset.
        conf = ModelConfig.from_preset(os.environ["MODEL_PRESET"])
        if "MODEL_NAME" in os.environ:
            conf.model_name = os.environ["MODEL_NAME"]

    # Load dataset:
    dataset_name = os.environ["DATASET"]
    dataset_path = paths.dataset_h5(dataset_name)

    # The config's pixel_transform names the kind of global pixel transform the model trains on ("asinh" or "linear"),
    # or is null for raw Jy/beam pixels. The transform's parameters are the ones fitted to the dataset, by
    # `python -m diffracc.dataset_prep.fit_pixel_transform`.
    if conf.pixel_transform is None:
        dataset = datasets.TrainDatasetNoScale(dataset_path)
    else:
        pixel_transform_file = paths.dataset_pixel_transform(dataset_name)
        pixel_transform = pixel_transforms.load(pixel_transform_file)
        if pixel_transform.name != conf.pixel_transform:
            raise ValueError(f"The model trains on {conf.pixel_transform}-scaled pixels, but the transform fitted to "
                             f"dataset {dataset_name!r} is {pixel_transform.name}: {pixel_transform_file}.")
        dataset = datasets.TrainDatasetScaled(dataset_path, pixel_transform=pixel_transform)

    # A model conditioned on LAS takes its sources' catalogue LAS
    if "las_values_tr" in getattr(conf, "context", []):
        with h5py.File(dataset_path, "r") as f:
            dataset.set_las_values(f["cat_info"][:]["LAS"])

    # Initialize wandb logging:
    if "WANDB_API_PATH" in os.environ and os.environ["WANDB_API_PATH"]:
        wandb_api_path = os.environ["WANDB_API_PATH"]
        if os.path.isfile(wandb_api_path):
            with open(wandb_api_path, "r", encoding="utf-8") as f:
                wandb_api_key = f.read().strip()
            os.environ["WANDB_API_KEY"] = wandb_api_key

    # Training
    trainer = DiffusionTrainer(config=conf, dataset=dataset, pickup=pickup)
    trainer.training_loop()

    # Clean up DDP
    ddp_cleanup()
