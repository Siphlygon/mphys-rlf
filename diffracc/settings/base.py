"""
The base classes for a pipeline stage's settings, read from the stage's TOML file in ``paths.CONFIGS_PARENT``.

Each stage (e.g. cosmology, pybdsf, completeness) has one TOML file and one frozen dataclass that holds its settings. All
reading and freezing goes through this module, so every stage handles its files the same way.

``FrozenSettings`` handles the files, whatever a stage's settings are:
* ``[sections]`` may group keys for the reader, but keys are read as if the file were flat: which section a key sits in
  does not matter, and each key may appear only once.
* Settings are frozen on first use into a separate, "local" file in the stage's folder. Reading from there is the
  priority; otherwise, the top-level file is read and frozen into the local file.

``StageSettings`` adds the rules for a stage whose settings are a fixed set of fields:
* Every field must be specified in the TOML; there are no defaults.
* Unknown keys raise errors.
* Values are checked against each field's type: float, int, bool, str, a tuple of these, or a ``Literal`` of allowed
  values. TOML arrays become tuples, and integers are accepted for float fields.

A subclass adds its own checks by overriding ``validate``. That runs after the type checks every time a settings object
is made, so an invalid settings object can never exist.
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

import tomli_w
from typing_extensions import Self

from ..utils import paths
from ..utils.logger import get_logger

logger = get_logger("diffracc.settings.base")

# The table of a frozen copy that records what its settings were frozen with (see FrozenSettings._record)
_RECORD_TABLE = "frozen_with"


def _check(name: str, value: Any, annotation: Any) -> Any:
    """
    Check a value against a field's type, converting TOML arrays to tuples and integers to floats where the type asks.

    This current supports the following data types:
    - primitive types: float, int, bool, str
    - tuples of the above, e.g. tuple[float, int] or tuple[float, ...]
    - Literal types, e.g. Literal["option1", "option2"]
    
    Parameters
    ----------
    name : str
        The field name (or element, e.g. "box[1]"), for error messages.
    value : Any
        The value to check.
    annotation : Any
        The field's type: float, int, bool, str, a tuple of these, or a Literal.

    Returns
    -------
    Any
        The value, converted where needed.

    Raises
    ------
    TypeError
        If the value has the wrong type, or the field's type is not one of those above.
    ValueError
        If the value is not one of a Literal's options, or an array has the wrong length.
    """
    origin, args = get_origin(annotation), get_args(annotation)

    if origin is Literal:
        if value not in args:
            raise ValueError(f"{name} must be one of {list(args)}, got {value!r}")
        return value

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name} must be an array, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:  # tuple[float, ...]: any length
            args = (args[0],) * len(value)
        elif len(value) != len(args):
            raise ValueError(f"{name} must have {len(args)} elements, got {len(value)}")
        return tuple(_check(f"{name}[{i}]", item, arg) for i, (item, arg) in enumerate(zip(value, args)))

    if annotation in (float, int, bool, str):
        # bool is a subclass of int in Python, so True must not pass as a number
        if isinstance(value, bool) and annotation is not bool:
            raise TypeError(f"{name} must be {annotation.__name__}, got {value!r}")
        if annotation is float and isinstance(value, int):
            return float(value)
        if not isinstance(value, annotation):
            raise TypeError(f"{name} must be {annotation.__name__}, got {value!r}")
        return value

    raise TypeError(f"{name} has type {annotation}; settings must be float, int, bool, str, a tuple of these, or a "
                    "Literal")


def _read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file into a dictionary."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def _flatten(raw: Mapping[str, Any], source: Path) -> dict[str, Any]:
    """
    Lift the keys of every ``[section]`` to the top level, since sections only group keys for the reader.

    Parameters
    ----------
    raw : Mapping[str, Any]
        A TOML file's contents.
    source : Path
        Where the contents came from, named in error messages.

    Returns
    -------
    dict[str, Any]
        Every key and its value, whichever section it was in.

    Raises
    ------
    ValueError
        If a key appears more than once, at the top level or in different sections.
    """
    flat: dict[str, Any] = {}
    places: dict[str, list[str]] = {}
    for key, value in raw.items():
        if isinstance(value, Mapping):
            items, where = value.items(), f"[{key}]"
        else:
            items, where = [(key, value)], "the top level"
        for name, item in items:
            flat[name] = item
            places.setdefault(name, []).append(where)

    repeated = sorted((name, where) for name, where in places.items() if len(where) > 1)
    if repeated:
        listed = "; ".join(f"{name} in {', '.join(where)}" for name, where in repeated)
        raise ValueError(f"{source}: each key may appear only once, but found {listed}")
    return flat


def _apply_overrides(raw: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """
    A copy of a TOML file's contents with some values replaced, each where its key sits: at the top level or in its
    section. A key the file does not have is added at the top level, where it is then refused as unknown.

    Parameters
    ----------
    raw : Mapping[str, Any]
        A TOML file's contents.
    overrides : Mapping[str, Any]
        The keys to replace and their new values.

    Returns
    -------
    dict[str, Any]
        The contents with the overrides applied.
    """
    result = {key: dict(value) if isinstance(value, Mapping) else value for key, value in raw.items()}
    for name, value in overrides.items():
        section = next((table for table in result.values() if isinstance(table, dict) and name in table), None)
        (section if section is not None else result)[name] = value
    return result


def _check_overrides_held(frozen_flat: Mapping[str, Any], overrides: Mapping[str, Any], frozen: Path) -> None:
    """
    Refuse overrides that a frozen copy does not already hold.

    A frozen copy records exactly what its stage used, so an override given to a stage that is already frozen can only
    repeat a value the copy holds. That lets every run of the stage give the same overrides: each job of a SLURM array,
    whichever froze the stage first, and any later run that picks the stage up again.

    Parameters
    ----------
    frozen_flat : Mapping[str, Any]
        The frozen copy's keys and values, with sections flattened.
    overrides : Mapping[str, Any]
        The overrides given.
    frozen : Path
        The frozen copy's path, named in the error.

    Raises
    ------
    ValueError
        If any override is not in the frozen copy, or differs from its value there.
    """
    # Each override as freezing would have written it, so e.g. a tuple compares equal to the array it was written as
    as_frozen = tomllib.loads(tomli_w.dumps(dict(overrides)))
    differing = sorted(name for name, value in as_frozen.items()
                       if name not in frozen_flat or frozen_flat[name] != value)
    if differing:
        listed = "; ".join(f"{name} is {frozen_flat[name]!r} there, {overrides[name]!r} given" if name in frozen_flat
                           else f"{name} is not set there, {overrides[name]!r} given" for name in differing)
        raise ValueError(f"{frozen} is already frozen with different values, so it cannot record these overrides: "
                         f"{listed}. Delete it to freeze again with them.")


def _write_toml(path: Path, raw: Mapping[str, Any], header: str) -> None:
    """
    Write a dictionary to a TOML file under a comment header, making its folder if needed.

    The file is written to a temporary file first and then renamed into place, so another process reading it (e.g.
    another job of the same SLURM array) never sees a half-written file.
    """
    text = "".join(f"# {line}".rstrip() + "\n" for line in header.splitlines()) + "\n" + tomli_w.dumps(dict(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _warn_on_record(stored: Mapping[str, Any], current: Mapping[str, Any], frozen: Path) -> None:
    """
    Log a warning naming what a frozen copy was frozen with that differs from what is in use now, if anything does.

    Parameters
    ----------
    stored : Mapping[str, Any]
        The frozen copy's record, from its [frozen_with] table.
    current : Mapping[str, Any]
        The record a copy frozen now would carry.
    frozen : Path
        The frozen copy's path.
    """
    changed = sorted(key for key in stored.keys() | current.keys() if stored.get(key) != current.get(key))
    if changed:
        listed = "; ".join(f"{key} {stored.get(key, 'not recorded')} then, {current.get(key, 'none')} now"
                           for key in changed)
        logger.warning(f"{frozen} was frozen with different software: {listed}")


def _log_drift(frozen_flat: Mapping[str, Any], overridden: Collection[str], frozen: Path, top_level: Path) -> None:
    """
    Log one line naming the keys where a frozen copy differs from the current top-level file, if it does.

    Freezing lets the top-level settings change without changing a stage that already ran, so the stage can be re-run
    with the settings it used before. That can be confusing when the top-level file has changed and the frozen copy has
    not, so this names the keys that differ. Keys given as overrides are left out: they differ from the top-level file
    by design, not because it changed.

    Parameters
    ----------
    frozen_flat : Mapping[str, Any]
        The frozen copy's keys and values, with sections flattened.
    overridden : Collection[str]
        The keys given as overrides, which are not compared.
    frozen : Path
        The frozen copy's path.
    top_level : Path
        The top-level file's path.
    """
    if not top_level.exists():
        return
    try:
        current = _flatten(_read_toml(top_level), top_level)
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        logger.debug(f"Could not compare {frozen} with {top_level}: {exc}")
        return
    compared = (frozen_flat.keys() | current.keys()) - set(overridden)
    changed = sorted(key for key in compared if frozen_flat.get(key) != current.get(key))
    if changed:
        logger.info(f"Using frozen {frozen}; it differs from {top_level} in: {', '.join(changed)}")


class FrozenSettings:
    """
    Base class for a stage's settings, handling its files: reading them, and freezing the top-level file into the
    stage's folder. Subclass it as a ``@dataclass(frozen=True)``, set ``TOP_LEVEL``, and define ``_from_raw``, which
    decides what a valid file is. ``StageSettings`` defines it for a stage whose settings are a fixed set of fields.
    """
    # The top-level settings file, as paths.py names it. Its frozen copy in a stage folder has the same file name.
    TOP_LEVEL: ClassVar[Path]

    @classmethod
    def _from_raw(cls, raw: Mapping[str, Any], source: Path) -> Self:
        """
        Check a TOML file's contents and build the settings from them.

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
        """
        raise NotImplementedError(f"{cls.__name__} must define _from_raw")

    @classmethod
    def _record(cls) -> dict[str, Any]:
        """
        What the settings are frozen with beyond the file itself, such as the version of a library that fills in what
        the file leaves out. It is written into the frozen copy's [frozen_with] table, and a frozen copy whose record
        differs from this one is still used, with a warning. The base records nothing.
        """
        return {}

    @classmethod
    def _header(cls) -> str:
        """Text added to the frozen copy's header, after the lines every frozen copy has. The base adds none."""
        return ""

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        """
        Read and check settings from a TOML file. A frozen copy's [frozen_with] table is checked against what is in
        use now, and is not part of the settings.

        Parameters
        ----------
        path : str | Path
            The TOML file.

        Returns
        -------
        Self
            The checked settings.
        """
        path = Path(path)
        raw = _read_toml(path)
        record = raw.pop(_RECORD_TABLE, None)
        if record is not None:
            _warn_on_record(record, cls._record(), path)
        return cls._from_raw(raw, path)

    @classmethod
    def load(cls, stage_dir: str | Path, overrides: Mapping[str, Any] | None = None) -> Self:
        """
        The settings a stage should use, frozen into its folder on first use.

        If the frozen copy, ``stage_dir`` / the top-level file's name, exists, it is used as it is, and any overrides
        must be values it already holds. Otherwise the top-level file is read, any overrides are applied, and the result
        is checked and written to the frozen copy before being returned. To apply a changed top-level file to a stage
        that is already frozen, delete its frozen copy.

        Parameters
        ----------
        stage_dir : str | Path
            The folder the stage writes its outputs to, which holds the frozen copy. Made if needed.
        overrides : Mapping[str, Any] | None, optional
            Values replacing the top-level file's, recorded in the frozen copy, by default None. A stage that is already
            frozen takes only the values its frozen copy holds, so the copy always records exactly what was used, and
            every run of the stage can give the same overrides.

        Returns
        -------
        Self
            The settings to use.

        Raises
        ------
        ValueError
            If overrides differ from what a stage that is already frozen holds, or the top-level file has a
            [frozen_with] table.
        FileNotFoundError
            If there is neither a frozen copy nor a top-level file.
        """
        top_level = cls.TOP_LEVEL
        frozen = Path(stage_dir) / top_level.name

        if frozen.exists():
            raw = _read_toml(frozen)
            _warn_on_record(raw.pop(_RECORD_TABLE, {}), cls._record(), frozen)
            frozen_flat = _flatten(raw, frozen)
            if overrides:
                _check_overrides_held(frozen_flat, overrides, frozen)
            settings = cls._from_raw(raw, frozen)
            _log_drift(frozen_flat, overrides or {}, frozen, top_level)
            return settings

        raw = _read_toml(top_level)
        if _RECORD_TABLE in raw:
            raise ValueError(f"{top_level}: [{_RECORD_TABLE}] is written into a frozen copy when it is frozen, and is "
                             "not a setting")
        raw = _apply_overrides(raw, overrides or {})
        settings = cls._from_raw(raw, top_level)

        # Name a top-level file in the repo by its repo path, so records copied between machines carry no machine paths
        in_repo = top_level.is_relative_to(paths.BASE_PARENT)
        shown = top_level.relative_to(paths.BASE_PARENT).as_posix() if in_repo else str(top_level)
        header = (f"Frozen copy of {top_level.name}: what this stage used, and what it uses if run again.\n"
                  f"Edit {shown} to change future work; delete this file to apply it here.")
        if overrides:
            header += f"\nOverridden when frozen: {', '.join(sorted(overrides))}"
        if cls._header():
            header += f"\n\n{cls._header()}"
        record = cls._record()
        _write_toml(frozen, {**raw, _RECORD_TABLE: record} if record else raw, header)
        logger.info(f"Froze {top_level.name} into {frozen.parent}")
        return settings


class StageSettings(FrozenSettings):
    """
    Base class for a stage whose settings are a fixed set of fields. Subclass it as a ``@dataclass(frozen=True)``, set
    ``TOP_LEVEL``, and declare one field per TOML key.
    """

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for field in dataclasses.fields(self):  # type: ignore[arg-type]
            object.__setattr__(self, field.name, _check(field.name, getattr(self, field.name), hints[field.name]))
        self.validate()

    def validate(self) -> None:
        """
        Stage-specific checks, run every time a settings object is made, after the type checks. Override to add them,
        raising ValueError for a bad value. The base implementation checks nothing.
        """

    @classmethod
    def _from_raw(cls, raw: Mapping[str, Any], source: Path) -> Self:
        """
        Build settings from a TOML file's contents, with sections flattened, refusing unknown and missing keys.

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
        ValueError, TypeError
            If the contents are invalid; the message names the source and lists every unknown and missing key.
        """
        flat = _flatten(raw, source)
        names = {field.name for field in dataclasses.fields(cls)}  # type: ignore[arg-type]
        unknown = sorted(set(flat) - names)
        missing = sorted(names - set(flat))
        problems = []
        if unknown:
            problems.append(f"unknown {', '.join(unknown)}")
        if missing:
            problems.append(f"missing {', '.join(missing)}")
        if problems:
            raise ValueError(f"{source}: invalid {cls.__name__}: {'; '.join(problems)}")

        try:
            return cls(**flat)
        except (ValueError, TypeError) as exc:
            raise type(exc)(f"{source}: {exc}") from exc
