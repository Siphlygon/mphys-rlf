"""
Unit tests for diffracc/settings/base.py: reading, checking and freezing a stage's settings.

FlatSettings stands in for a real stage. Its top-level file is pointed into the temporary workspace's configs folder
(see the top_level fixture), since a stage's top-level file is fixed when its class is defined.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import pytest
import tomli_w

from diffracc.settings import base
from diffracc.settings.base import StageSettings
from diffracc.utils import paths


@dataclass(frozen=True)
class FlatSettings(StageSettings):
    """A stage with one field of each supported type."""
    TOP_LEVEL: ClassVar[Path] = paths.CONFIGS_PARENT / "flat.toml"
    n_bins: int
    threshold: float
    label: str
    enabled: bool
    mode: Literal["a", "b"]
    edges: tuple[float, ...]
    box: tuple[int, int]

    def validate(self):
        if self.n_bins <= 0:
            raise ValueError("n_bins must be > 0")


@dataclass(frozen=True)
class RecordedSettings(FlatSettings):
    """FlatSettings for a stage whose results depend on a tool's version, frozen with a header of its own."""
    tool_version: ClassVar[str] = "1.0"

    @classmethod
    def _record(cls):
        return {"tool": cls.tool_version}

    @classmethod
    def _header(cls):
        return "Notes on these settings,\nover two lines."


FLAT = {"n_bins": 15, "threshold": 5, "label": "x", "enabled": True, "mode": "a", "edges": [0.1, 1.0], "box": [60, 15]}
# The same settings, with most keys grouped into sections
SECTIONED = {"n_bins": 15, "binning": {"threshold": 5, "edges": [0.1, 1.0], "box": [60, 15]},
             "text": {"label": "x", "enabled": True, "mode": "a"}}


def from_raw(tmp_path, raw, cls=FlatSettings):
    """Write raw to a TOML file and read it back as settings."""
    path = tmp_path / "settings.toml"
    path.write_text(tomli_w.dumps(raw))
    return cls.from_toml(path)


class _RecordingLogger:
    """A stand-in logger that records (level, message) pairs."""

    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        return lambda message, *args, **kwargs: self.records.append((level, message))


@pytest.fixture
def recorded(monkeypatch):
    """Replace the settings module's logger with one that records what it logs."""
    logger = _RecordingLogger()
    monkeypatch.setattr(base, "logger", logger)
    return logger.records


@pytest.fixture
def top_level(workspace, monkeypatch):
    """FlatSettings' top-level file, flat.toml, written into the workspace's configs folder."""
    path = paths.CONFIGS_PARENT / "flat.toml"
    path.parent.mkdir(parents=True)
    path.write_text(tomli_w.dumps(FLAT))
    monkeypatch.setattr(FlatSettings, "TOP_LEVEL", path)
    return path


class TestFromToml:
    """Tests for reading and checking settings from a TOML file."""

    def test_converts_arrays_to_tuples_and_integers_to_floats(self, tmp_path):
        """Test that TOML arrays become tuples (the dataclass is frozen) and an int is accepted for a float field."""
        settings = from_raw(tmp_path, FLAT)
        assert settings.edges == (0.1, 1.0)
        assert settings.box == (60, 15)
        assert settings.threshold == 5.0 and isinstance(settings.threshold, float)

    def test_lists_every_problem_at_once_and_names_the_file(self, tmp_path):
        """Test that unknown and missing keys are reported in one error naming the file, so one fix pass suffices."""
        raw = {k: v for k, v in FLAT.items() if k != "label"} | {"n_bin": 3}
        with pytest.raises(ValueError) as excinfo:
            from_raw(tmp_path, raw)
        message = str(excinfo.value)
        assert "settings.toml" in message and "unknown n_bin" in message and "missing label" in message

    def test_unknown_key_in_a_section_is_refused(self, tmp_path):
        """Test that a key inside a [section] is read like a top-level one, so an unknown one is refused by name."""
        with pytest.raises(ValueError, match="unknown x"):
            from_raw(tmp_path, FLAT | {"extras": {"x": 1}})

    @pytest.mark.parametrize("key,value", [
        ("n_bins", "15"),     # a string is not an integer
        ("n_bins", True),     # bool is a subclass of int in Python, but not an integer setting
        ("n_bins", 15.0),     # a float is not an integer
        ("threshold", True),  # nor a number
        ("enabled", 1),       # an integer is not a bool
        ("edges", 0.1),       # a single number is not an array
        ("edges", [0.1, "x"]),
    ])
    def test_wrong_types_are_errors(self, tmp_path, key, value):
        """Test that values of the wrong type are refused rather than converted."""
        with pytest.raises(TypeError):
            from_raw(tmp_path, FLAT | {key: value})

    def test_literal_and_fixed_length_arrays_are_checked(self, tmp_path):
        """Test that a value outside a Literal's options, or an array of the wrong length, is refused."""
        with pytest.raises(ValueError):
            from_raw(tmp_path, FLAT | {"mode": "c"})
        with pytest.raises(ValueError):
            from_raw(tmp_path, FLAT | {"box": [60, 15, 1]})

    def test_stage_validation_runs(self, tmp_path):
        """Test that the subclass's validate hook runs when settings are made."""
        with pytest.raises(ValueError, match="n_bins"):
            from_raw(tmp_path, FLAT | {"n_bins": 0})

    def test_unsupported_field_type_is_an_error(self, tmp_path):
        """Test that a field of a type settings do not support is an error, not silently accepted."""
        @dataclass(frozen=True)
        class ListSettings(StageSettings):
            TOP_LEVEL: ClassVar[Path] = paths.CONFIGS_PARENT / "list.toml"
            values: list

        with pytest.raises(TypeError, match="settings must be"):
            from_raw(tmp_path, {"values": [1, 2]}, cls=ListSettings)


class TestSections:
    """Tests for [sections], which group keys for the reader but are read as if the file were flat."""

    def test_keys_in_sections_are_read_like_top_level_keys(self, tmp_path):
        """Test that grouping keys into sections gives the same settings as the flat file."""
        assert from_raw(tmp_path, SECTIONED) == from_raw(tmp_path, FLAT)

    def test_a_key_appearing_twice_is_an_error_naming_both_places(self, tmp_path):
        """Test that a key at the top level and in a section is refused, saying where each copy is."""
        with pytest.raises(ValueError, match=r"n_bins in the top level, \[extra\]"):
            from_raw(tmp_path, FLAT | {"extra": {"n_bins": 3}})


class TestLoad:
    """Tests for load: freezing on first use, then using the frozen copy."""

    def test_first_use_freezes_a_copy_into_the_stage_folder(self, workspace, top_level):
        """Test that the first load writes the top-level settings into the stage folder and returns them."""
        stage = workspace / "runs" / "r" / "completeness" / "flux"
        settings = FlatSettings.load(stage)
        assert FlatSettings.from_toml(stage / "flat.toml") == settings == FlatSettings.from_toml(top_level)

    def test_frozen_copy_wins_and_the_difference_is_logged(self, workspace, top_level, recorded):
        """Test that after the top-level file changes, a frozen stage keeps its settings and says what differs."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        top_level.write_text(tomli_w.dumps(FLAT | {"n_bins": 30}))
        recorded.clear()

        settings = FlatSettings.load(stage)

        assert settings.n_bins == 15
        assert len(recorded) == 1 and "differs" in recorded[0][1] and "n_bins" in recorded[0][1]

    def test_no_message_when_nothing_differs(self, workspace, top_level, recorded):
        """Test that loading a frozen copy that matches the top-level file logs nothing."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        recorded.clear()
        FlatSettings.load(stage)
        assert recorded == []

    def test_deleting_the_frozen_copy_picks_up_the_current_top_level_file(self, workspace, top_level):
        """Test that a stage whose frozen copy is deleted freezes the top-level file as it is now."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        top_level.write_text(tomli_w.dumps(FLAT | {"n_bins": 30}))
        (stage / "flat.toml").unlink()

        assert FlatSettings.load(stage).n_bins == 30

    def test_overrides_are_recorded_in_the_frozen_copy(self, workspace, top_level):
        """Test that overrides given when freezing end up in the frozen file, so it records what was used."""
        stage = workspace / "stage"
        FlatSettings.load(stage, overrides={"n_bins": 3})
        assert FlatSettings.from_toml(stage / "flat.toml").n_bins == 3
        assert "Overridden when frozen: n_bins" in (stage / "flat.toml").read_text()

    def test_overrides_replace_a_key_inside_its_section(self, workspace, top_level):
        """Test that an override is written where its key sits, so the frozen copy keeps the file's sections."""
        top_level.write_text(tomli_w.dumps(SECTIONED))
        stage = workspace / "stage"

        assert FlatSettings.load(stage, overrides={"threshold": 3.0}).threshold == 3.0

        frozen = base._read_toml(stage / "flat.toml")
        assert frozen["binning"]["threshold"] == 3.0
        assert "threshold" not in frozen

    def test_moving_a_key_to_another_section_is_not_logged_as_a_difference(self, workspace, top_level, recorded):
        """Test that a frozen copy is compared with the top-level file key by key, whichever section each key is in."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        top_level.write_text(tomli_w.dumps(SECTIONED))
        recorded.clear()

        FlatSettings.load(stage)

        assert recorded == []

    def test_an_override_is_not_logged_as_a_difference(self, workspace, top_level, recorded):
        """
        Test that a frozen stage loaded with the override it was frozen with logs nothing, here for a key the top-level
        file leaves out, as sampling's model is: the key differs from the top-level file by design, not because the file
        changed.
        """
        top_level.write_text(tomli_w.dumps({key: value for key, value in FLAT.items() if key != "label"}))
        stage = workspace / "stage"
        FlatSettings.load(stage, overrides={"label": "y"})
        recorded.clear()

        FlatSettings.load(stage, overrides={"label": "y"})

        assert recorded == []

    def test_a_changed_key_is_logged_beside_an_override(self, workspace, top_level, recorded):
        """Test that a key changed in the top-level file is still logged when the stage is loaded with an override."""
        stage = workspace / "stage"
        FlatSettings.load(stage, overrides={"n_bins": 3})
        top_level.write_text(tomli_w.dumps(FLAT | {"threshold": 7.0}))
        recorded.clear()

        FlatSettings.load(stage, overrides={"n_bins": 3})

        assert len(recorded) == 1 and recorded[0][1].endswith("in: threshold")

    def test_an_override_differing_from_a_frozen_stage_is_refused(self, workspace, top_level):
        """
        Test that an override differing from what a frozen stage holds is refused, naming both values, since the frozen
        copy could not record it.
        """
        stage = workspace / "stage"
        FlatSettings.load(stage)
        with pytest.raises(ValueError, match="already frozen.*n_bins is 15 there, 3 given"):
            FlatSettings.load(stage, overrides={"n_bins": 3})

    def test_an_override_a_frozen_stage_holds_is_accepted(self, workspace, top_level):
        """
        Test that an override a frozen stage already holds is accepted, wherever its key sits in the file, and leaves
        the frozen copy as it was. Every run of a stage can then give the same overrides: each job of a SLURM array that
        finds the stage frozen by another, and any later run that picks it up again.
        """
        top_level.write_text(tomli_w.dumps(SECTIONED))
        stage = workspace / "stage"
        FlatSettings.load(stage, overrides={"threshold": 3.0})
        frozen_text = (stage / "flat.toml").read_text()

        assert FlatSettings.load(stage, overrides={"threshold": 3.0}).threshold == 3.0
        assert (stage / "flat.toml").read_text() == frozen_text

    def test_an_override_for_a_key_a_frozen_copy_lacks_is_refused(self, workspace, top_level):
        """Test that an override for a key the frozen copy does not have is refused, since it could not record it."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        with pytest.raises(ValueError, match="colour is not set there, 'red' given"):
            FlatSettings.load(stage, overrides={"colour": "red"})

    def test_a_tuple_override_matches_the_array_it_was_frozen_as(self, workspace, top_level):
        """Test that a tuple override is accepted by a stage frozen with it, where it was written as a TOML array."""
        stage = workspace / "stage"
        FlatSettings.load(stage, overrides={"box": (30, 10)})
        assert FlatSettings.load(stage, overrides={"box": (30, 10)}).box == (30, 10)

    def test_invalid_settings_are_not_frozen(self, workspace, top_level):
        """Test that settings failing their checks raise before anything is written to the stage folder."""
        stage = workspace / "stage"
        with pytest.raises(ValueError):
            FlatSettings.load(stage, overrides={"n_bins": 0})
        assert not (stage / "flat.toml").exists()

    def test_nothing_to_load_is_an_error(self, workspace, monkeypatch):
        """Test that with neither a frozen copy nor a top-level file, load raises."""
        monkeypatch.setattr(FlatSettings, "TOP_LEVEL", paths.CONFIGS_PARENT / "flat.toml")
        with pytest.raises(FileNotFoundError):
            FlatSettings.load(workspace / "stage")

    def test_frozen_copy_names_the_top_level_file_by_its_repo_path(self, workspace, top_level):
        """Test that the frozen copy's header names the top-level file by its path in the repo, not a machine path."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        frozen = (stage / "flat.toml").read_text()
        assert "Edit diffracc/configs/flat.toml" in frozen
        assert str(workspace) not in frozen

    def test_frozen_copy_takes_the_name_of_a_top_level_file_anywhere(self, workspace, monkeypatch, tmp_path):
        """
        Test that a top-level file outside the configs folder is frozen under its own name, and that the frozen copy
        names it by its full path, since it has no path in the repo.
        """
        top_level = tmp_path / "elsewhere" / "other.toml"
        top_level.parent.mkdir()
        top_level.write_text(tomli_w.dumps(FLAT))
        monkeypatch.setattr(FlatSettings, "TOP_LEVEL", top_level)
        stage = workspace / "stage"

        settings = FlatSettings.load(stage)

        assert FlatSettings.from_toml(stage / "other.toml") == settings
        assert f"Edit {top_level} to change" in (stage / "other.toml").read_text()


class TestFrozenWith:
    """Tests for the [frozen_with] record of the software a stage's settings were frozen with, and a stage's header."""

    def test_the_record_is_written_into_the_frozen_copy_and_not_read_as_a_setting(self, workspace, top_level):
        """Test that freezing writes the record as a [frozen_with] table, which reading the copy back sets aside."""
        stage = workspace / "stage"
        settings = RecordedSettings.load(stage)

        assert base._read_toml(stage / "flat.toml")[base._RECORD_TABLE] == {"tool": "1.0"}
        assert RecordedSettings.from_toml(stage / "flat.toml") == settings

    def test_a_stage_with_nothing_to_record_writes_no_record(self, workspace, top_level):
        """Test that a stage whose settings depend on no software version is frozen without a [frozen_with] table."""
        stage = workspace / "stage"
        FlatSettings.load(stage)
        assert base._RECORD_TABLE not in base._read_toml(stage / "flat.toml")

    @pytest.mark.parametrize("read", [
        lambda stage: RecordedSettings.load(stage),
        lambda stage: RecordedSettings.from_toml(stage / "flat.toml"),
    ], ids=["load", "from_toml"])
    def test_a_copy_frozen_with_other_software_is_used_and_warned_about(self, workspace, top_level, recorded,
                                                                         monkeypatch, read):
        """
        Test that a frozen copy recorded with another version of the software is still used, with a warning naming
        the version it was frozen with and the version in use now.
        """
        stage = workspace / "stage"
        settings = RecordedSettings.load(stage)
        monkeypatch.setattr(RecordedSettings, "tool_version", "2.0")
        recorded.clear()

        assert read(stage) == settings
        assert recorded == [("warning", f"{stage / 'flat.toml'} was frozen with different software: tool 1.0 then, "
                                        "2.0 now")]

    def test_no_warning_when_the_software_matches(self, workspace, top_level, recorded):
        """Test that reading a frozen copy recorded with the software in use now logs nothing."""
        stage = workspace / "stage"
        RecordedSettings.load(stage)
        recorded.clear()
        RecordedSettings.load(stage)
        assert recorded == []

    def test_a_top_level_file_with_a_record_is_refused(self, workspace, top_level):
        """Test that a [frozen_with] table in the top-level file is refused, since only freezing writes one."""
        top_level.write_text(tomli_w.dumps(FLAT | {base._RECORD_TABLE: {"tool": "1.0"}}))
        with pytest.raises(ValueError, match=r"\[frozen_with\] is written into a frozen copy"):
            RecordedSettings.load(workspace / "stage")

    def test_the_stage_header_is_written_into_the_frozen_copy(self, workspace, top_level):
        """Test that a stage's own header follows the standard one in the frozen copy, as comment lines."""
        stage = workspace / "stage"
        RecordedSettings.load(stage)
        assert "# Notes on these settings,\n# over two lines.\n" in (stage / "flat.toml").read_text()
