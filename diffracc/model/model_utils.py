from pathlib import Path

import torch
import torch.nn as nn

from ..utils import paths
from ..utils.logger import get_logger
from . import unet
from .config import ModelConfig

logger = get_logger(__name__)


def maybe_compile_model(model: nn.Module, enabled: bool = True, recompile_limit: int = 64) -> nn.Module:
    """
    Optionally wrap a model with `torch.compile` for faster inference.

    `torch.compile` traces the forward pass into a fused graph, cutting Python/launch overhead. It pays a one-time
    tracing cost on the first forward call (slowing the first batch), then reuses the compiled graph - worthwhile for
    the many-batch sampling runs but not for a handful of images. If compilation is unavailable or fails for any reason,
    the original eager model is returned so sampling still proceeds.

    The UNet uses many distinct channel widths across its down/up blocks, so Dynamo traces a separate graph per width.
    That exceeds the default recompile limit of 8 (after which Dynamo silently falls back to eager for the remaining
    blocks - "hit config.recompile_limit"), so we raise it. These recompilations are keyed on the static per-block
    channel dims, not the batch, so they happen once during the first batch and are then reused.

    Parameters
    ----------
    model : nn.Module
        The model to compile.
    enabled : bool, optional
        Whether to attempt compilation. If False the model is returned unchanged. Defaults to True.
    recompile_limit : int, optional
        Maximum number of distinct traced graphs Dynamo may cache before falling back to eager. Raised above the default
        8 so every UNet block width gets compiled. Defaults to 64.

    Returns
    -------
    nn.Module
        The compiled model, or the original model if compilation is disabled or fails.
    """
    if not enabled:
        return model
    try:
        import torch._dynamo  # noqa: PLC0415 - imported lazily so a torch without dynamo still loads the module
        logger.warning(
            "torch.compile is enabled: the FIRST batch will appear to hang at 'Sampling... 0%' for a few minutes "
            "while the graph is traced and compiled. This is expected, happens only once, and every batch after it is "
            "faster. Set compile_model=False to disable."
        )
        # Attribute name differs across torch versions (recompile_limit in >=2.x recent, cache_size_limit earlier).
        for attr in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, attr):
                setattr(torch._dynamo.config, attr, max(getattr(torch._dynamo.config, attr), recompile_limit))
        return torch.compile(model)
    except Exception as exc:  # noqa: BLE001 - compilation is best-effort; never let it break sampling
        logger.warning(f"torch.compile failed ({exc}); continuing with eager execution.")
        return model


def load_model(
    source: str | Path,
    load_weights: bool = True,
    key: str = "ema_model",
    return_config: bool = False,
    snapshot_iter: int | None = None,
    from_pretrained: bool = False,
) -> nn.Module | tuple[nn.Module, ModelConfig]:
    """
    Load a model from a given source.

    Parameters:
    ----------
    source : str or Path
        The source of the model config. It can be a file or a directory if Path,
        or a model name if str.
    load_weights : bool, optional
        Whether to load the model weights. Defaults to True.
    key : str, optional
        The dict key to use when loading the model weights. Defaults to "ema_model".
    return_config : bool, optional
        Whether to return the model configuration. Defaults to False.
    snapshot_iter : int, optional
        The iteration number of the snapshot to load. Defaults to None.
    from_pretrained : bool, optional
        Whether to load the model from the PRETRAINED_PARENT. Will be used if
        model name is passed as 'source'. If False, the model's folder in paths.py
        (`paths.model_dir`) is used. Set this to False if you want to use your own
        trained model. Defaults to False.

    Returns:
    ----------
    model : nn.Module
        The loaded model.
    config : modelConfig, optional
        The model configuration, if `return_config` is True.

    Raises:
    ----------
    ValueError
        If 'source' is an invalid model identifier.
    FileNotFoundError
        If the specified snapshot file is not found.

    """

    # Set paths according to source, which can be a file, a directory, or a model name.
    match source:

        # If source is a file, it is assumed to be the config file.
        case Path() if source.is_file():
            assert (
                source.suffix == ".json"
            ), f"This does not look like a config file: {source}"
            model_dir = source.parent
            config_file = source

        # If source is a directory, it is assumed to be the model directory.
        case Path() if source.is_dir():
            model_name = source.name
            model_dir = source
            model_file = source / f"parameters_{model_name}.pt"
            config_file = source / f"config_{model_name}.json"

        # If source is a string, it is assumed to be the model name.
        case str():
            model_name = source
            if from_pretrained:
                # Unused inherited code (see docs/inherited_dead_code.md), so it keeps its own path
                model_dir = paths.PRETRAINED_PARENT / model_name
                model_file = model_dir / f"parameters_{model_name}.pt"
                config_file = model_dir / f"config_{model_name}.json"
            else:
                model_dir = paths.model_dir(model_name)
                model_file = paths.model_parameters_file(model_name)
                config_file = paths.model_config_file(model_name)

        # Anything else is invalid.
        case _:
            raise ValueError(f"Invalid model identifier: {source}")

    # Load config and construct model
    logger.info(f"Loading model from {config_file}")
    config = ModelConfig.from_preset(config_file)
    model = unet.EDMPrecond.from_config(config)

    # Load model weights
    if load_weights:

        # Load snapshot, if specified
        if snapshot_iter is not None:
            snapshot_file = model_dir / f"snapshots/snapshot_iter_{snapshot_iter:08d}.pt"
            if not snapshot_file.exists():
                raise FileNotFoundError(f"Snapshot file {snapshot_file} not found.")
            logger.info(f"Loading snapshot from {snapshot_file}")
            model = load_parameters(model, snapshot_file, key=key)

        # Otherwise, load final model
        else:
            model = load_parameters(model, model_file, key=key)

    # Return desired output
    if return_config:
        return model, config
    else:
        return model


def load_parameters(
    model: nn.Module, path: str | Path, key: str = "ema_model"
) -> nn.Module:
    """
    Load model parameters from a file.

    Parameters
    ----------
    model : nn.Module
        Model to load parameters into.
    path : str or Path
        Path to the file containing the model parameters.
    key : str, optional
        The key to load the state_dict from parameters file. Defaults to "ema_model".

    Returns
    -------
    model: nn.Module
        Model with loaded parameters.
    """
    logger.info(f"Loading model parameters from {path}")

    # Import model weights from file
    state_dict = torch.load(path, map_location="cpu")[key]

    # If necessary, remove 'module.' from keys (e.g. for ema model). An AveragedModel (or a DataParallel/DDP-
    # wrapped model) prefixes every key with 'module.' and, in the AveragedModel case, adds its own 'n_averaged'
    # step counter that the bare model has no slot for; strip the prefix and drop the counter. State dicts saved
    # unwrapped have no prefix, so strip only where present rather than filtering to just the prefixed keys -
    # the latter would silently drop every key of an unwrapped state dict.
    if key != "model":
        state_dict = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
            if k != "n_averaged"
        }

    # Load weights into model
    model.load_state_dict(state_dict)

    return model


def isModel(model: nn.Module, modelClass: type) -> bool:
    """
    Check whether a model is an instance of a given class.

    Parameters
    ----------
    model : nn.Module
        The model to check.
    modelClass : type
        The class to check against.

    Returns
    -------
    bool
        True if model is an instance of modelClass, False otherwise.
    """
    if isinstance(model, nn.DataParallel):
        return isinstance(model.module, modelClass)
    return isinstance(model, modelClass)
