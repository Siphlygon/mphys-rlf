"""
The PyBDSF settings: the options passed to ``bdsf.process_image`` for every image of a run, or of a survey.

``bdsf`` has 158 options as of version 1.14.1, 39 of which aren't relevant to ``process_image``. Most of these options
are not enabled unlesss the group switch is enabled - e.g., no atrous option will do anything if ``atrous_do==False``.
We therefore do not plan to have every single setting in a config file (unique among our configs), but want to support
users changing not just the value of the settings we pick, but for them to add/remove any valid ``bdsf`` setting.

The options are checked against bdsf's own definitions, which are imported only when settings are checked, so this
module can be imported where bdsf is not installed. bdsf is also not static; it has active updates which change
functionality more than what may be expected for a wide-spread product like e.g., matplotlib, so the version is also
frozen and users must take care to ensure their implemented functionaliy is identical between bdsf version changes.

Finally, some additional ``process_image`` options we do not want to make configurable, like ``ncores`` (a CLI argument)
or ``filename`` and ``outdir``, which are provided by the code. These will be automatically rejected if present in the
config file.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from typing_extensions import Self

from ..utils import paths
from .base import FrozenSettings, _flatten

# Options that ImageAnalyzer sets itself, so the file may not: the image, where PyBDSF writes its log, and how PyBDSF
# runs (cores per image, and console output), which do not change results
_SET_BY_CODE = {
    "filename": "the image is given by ImageAnalyzer",
    "outdir": "ImageAnalyzer writes PyBDSF's log to the run's PyBDSF folder",
    "ncores": "it is set from the command line (run_analysis --pybdsf-ncores)",
    "quiet": "it follows ImageAnalyzer's log level",
}

# The option groups that only take effect when their switch is on: an option in one of these groups is ignored by
# PyBDSF while the switch of the same name is off. (bdsf's other groups, such as advanced_opts, only choose which
# options its interactive shell lists.)
_SWITCHES = ("adaptive_rms_box", "atrous_do", "psf_vary_do", "spectralindex_do", "polarisation_do", "shapelet_do")

# bdsf's group for options that are not process_image's (write_catalog's and export_image's, and internal ones)
_HIDDEN_GROUP = "hidden"

_DOCS = "https://pybdsf.readthedocs.io/en/latest/process_image.html"


def _refusal(definition: Any, name: str, value: Any, version: str) -> str:
    """
    Why bdsf refused a value, in our own words: bdsf's message for a value of the wrong type is a bug of its own
    ("module 'types' has no attribute 'InstanceType'"), and its message for a value not among an option's choices
    repeats itself. bdsf keeps an option's choices and default on private attributes, so they are read defensively.
    """
    choices = getattr(getattr(definition, "_type", None), "values", None)
    if choices is not None:
        return f"{name} = {value!r} is not one of {list(choices)}"
    default = getattr(definition, "_default", None)
    hint = f" (its default is {default!r})" if default is not None else ""
    return f"{name} = {value!r} is not a value bdsf {version} takes for it{hint}"


def _check_options(options: Mapping[str, Any]) -> None:
    """
    Check that every option is a process_image option, named in full, with a value bdsf accepts, and that every option
    in a switched group has its switch on.

    bdsf itself accepts abbreviated names (process_image) and stores unknown ones without complaint (Opts), and its
    message for a value of the wrong type does not name the option, so each check here is made explicitly.

    Parameters
    ----------
    options : Mapping[str, Any]
        The options, by full name.

    Raises
    ------
    ValueError
        Listing every problem found.
    """
    import bdsf
    import bdsf.opts

    definitions = vars(bdsf.opts.Opts)
    names = set(bdsf.opts.Opts().get_names())
    problems = []
    valid = {}
    for name, value in options.items():
        if name in _SET_BY_CODE:
            problems.append(f"{name} may not be set: {_SET_BY_CODE[name]}")
        elif name not in names:
            completions = sorted(option for option in names if option.startswith(name))
            if completions:
                problems.append(f"{name} is not a full PyBDSF option name (did you mean {' or '.join(completions)}?)")
            else:
                problems.append(f"{name} is not a PyBDSF option")
        elif definitions[name].group() == _HIDDEN_GROUP:
            problems.append(f"{name} is not a process_image option")
        else:
            try:
                bdsf.opts.Opts({name: value})
            except Exception:  # bdsf raises several types, some from its own bugs, so its message is not used
                problems.append(_refusal(definitions[name], name, value, bdsf.__version__))
            else:
                valid[name] = value

    # With the valid options set, find any whose switch is off, by default or explicitly
    resolved = bdsf.opts.Opts(valid)
    for name in valid:
        switch = definitions[name].group()
        if switch in _SWITCHES and not getattr(resolved, switch):
            problems.append(f"{name} is set, but PyBDSF ignores it unless {switch} is true")

    if problems:
        raise ValueError(f"invalid PyBDSF options ({_DOCS}): " + "; ".join(problems))


@dataclass(frozen=True)
class PyBDSFSettings(FrozenSettings):
    """
    The options passed to ``bdsf.process_image``.

    Attributes
    ----------
    options : Mapping[str, Any]
        The options, by full name, read-only. Any option not listed takes PyBDSF's default.
    """
    TOP_LEVEL: ClassVar[Path] = paths.PYBDSF_CONFIG
    options: Mapping[str, Any]

    def __post_init__(self) -> None:
        options = dict(self.options)
        _check_options(options)
        object.__setattr__(self, "options", MappingProxyType(options))

    @classmethod
    def _from_raw(cls, raw: Mapping[str, Any], source: Path) -> Self:
        """
        Build the settings from a TOML file's contents, with sections flattened.

        Parameters
        ----------
        raw : Mapping[str, Any]
            The TOML contents.
        source : Path
            Where the contents came from, named in error messages.

        Returns
        -------
        Self
            The checked settings.

        Raises
        ------
        ValueError
            If any option is invalid; the message names the source and lists every problem.
        """
        flat = _flatten(raw, source)
        try:
            return cls(flat)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from exc

    @classmethod
    def _record(cls) -> dict[str, Any]:
        """The bdsf version, which decides the defaults of every option the file leaves out."""
        import bdsf
        return {"bdsf": bdsf.__version__}

    @classmethod
    def _header(cls) -> str:
        """The disclaimer: which options these are, and what a missing one means."""
        return ("These are the options chosen for LoTSS DR2. Any other process_image option may be added, by its full\n"
                "name, in any section; an option not listed takes PyBDSF's default for the bdsf version recorded below.\n"
                "Options in a switched group (e.g. atrous_jmax, in atrous_do) need their switch on.\n"
                f"See {_DOCS}")
