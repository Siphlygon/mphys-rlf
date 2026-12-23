"""
Unit tests for diffracc/scripts/generate_rlf_plots.py.

main()'s heavy dependencies (get_catalogue_info, RLF, write_rlf_json) are monkeypatched out with fakes below - this
tests main()'s own orchestration logic (freezing the settings, argument wiring, RLF construction, calculate_rlf/plot_rlf
calls, writing the estimates, figure saving), not RLF's actual Monte Carlo numerics or the file's contents, which are
covered by tests/test_rlf.py.
"""
import argparse
import shutil

import numpy as np
import pytest

from diffracc.scripts import generate_rlf_plots as gp
from diffracc.utils import paths

RUN_ARGS = ["--run", "run", "--kind", "flux"]


class TestBuildArgParser:
    """Unit tests for the _build_arg_parser function."""

    def test_defaults(self):
        """
        Test that the run and kind are parsed, and that plot_rlagn_selection_contour defaults to False. (The flux cut
        is not a CLI arg - it is the fixed FLUX_CUTOFF_JY = 1.1 mJy constant in the RLF module.)
        """
        parser = gp._build_arg_parser()
        args = parser.parse_args(RUN_ARGS)
        assert (args.run, args.kind) == ("run", "flux")
        assert args.plot_rlagn_selection_contour is False

    def test_plot_rlagn_selection_contour_flag(self):
        """Test that the --plot_rlagn_selection_contour flag is correctly parsed."""
        parser = gp._build_arg_parser()
        args = parser.parse_args([*RUN_ARGS, "--plot_rlagn_selection_contour"])
        assert args.plot_rlagn_selection_contour is True

    @pytest.mark.parametrize("argv", [[], ["--run", "run"], ["--kind", "flux"]])
    def test_run_and_kind_are_required(self, argv):
        """Test that the run and the kind of completeness must both be given."""
        with pytest.raises(SystemExit):
            gp._build_arg_parser().parse_args(argv)

    def test_kind_must_be_a_kind_of_completeness(self):
        """Test that a kind other than the kinds of completeness is refused."""
        with pytest.raises(SystemExit):
            gp._build_arg_parser().parse_args(["--run", "run", "--kind", "peak"])


class _FakeRLF:
    """A fake RLF class to simulate the behavior of the real RLF class for testing purposes."""
    instances = []

    def __init__(self, fluxes, redshifts, luminosities, resolved, cosmology, settings, completeness_path,
                 bias=0, vmax_method=False):
        self.fluxes = fluxes
        self.redshifts = redshifts
        self.luminosities = luminosities
        self.resolved = resolved
        self.cosmology = cosmology
        self.settings = settings
        self.completeness_path = completeness_path
        self.bias = bias
        self.vmax_method = vmax_method
        self.calculate_rlf_calls = []
        self.plot_rlf_calls = []
        _FakeRLF.instances.append(self)

    def calculate_rlf(self, plot_rlf=False):
        self.calculate_rlf_calls.append(plot_rlf)

    def plot_rlf(self, title, colors, ax, draw_ylabel=True):
        self.plot_rlf_calls.append((title, ax, draw_ylabel))


@pytest.fixture(autouse=True)
def _clear_fake_rlf_instances():
    """
    Ensure that the _FakeRLF.instances list is cleared before and after each test to avoid cross-test contamination.
    """
    _FakeRLF.instances = []
    yield
    _FakeRLF.instances = []


@pytest.fixture
def rlf_json_writes(monkeypatch):
    """
    Record each call main() makes to write rlf.json, in place of writing it: the file, the estimates, and how far each
    had got (its calculate_rlf and plot_rlf calls) at that moment.
    """
    writes = []

    def _record(path, rlfs):
        writes.append({"path": path,
                       "rlfs": list(rlfs),
                       "calculated": [list(rlf.calculate_rlf_calls) for rlf in rlfs],
                       "plotted": [list(rlf.plot_rlf_calls) for rlf in rlfs]})
        return path

    monkeypatch.setattr(gp, "write_rlf_json", _record)
    return writes


@pytest.fixture
def patched_main_deps(monkeypatch, tmp_path, cosmology_toml, rlf_toml, completeness_args_path, rlf_json_writes):
    """
    Fixture to patch dependencies of main() for testing, with top-level cosmology and RLF settings and a flux
    completeness fit for the run "run" in the temporary workspace.
    """
    shutil.copy(completeness_args_path, paths.completeness_fit_file("run", "flux", create=True))
    n = 5
    rng = np.random.default_rng(0)
    catalogue_info = (
        rng.uniform(0.01, 1.0, n),   # redshifts
        rng.uniform(1.1e-3, 1.0, n),  # fluxes
        rng.uniform(21, 29, n),      # luminosities
        rng.integers(0, 2, n).astype(bool),  # resolved
    )
    monkeypatch.setattr(gp, "get_catalogue_info",
                        lambda cosmo, rlagn_selection_plot=None: catalogue_info)
    monkeypatch.setattr(gp, "RLF", _FakeRLF)
    monkeypatch.chdir(tmp_path)
    return catalogue_info


class TestMain:
    """Unit tests for the main function of generate_rlf_plots.py."""

    def _args(self, **overrides):
        """Helper function to create an argparse.Namespace with default values, overridden by any provided arguments."""
        defaults = dict(run="run", kind="flux", plot_rlagn_selection_contour=False)
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @pytest.mark.parametrize("flag, expected", [
        (True, "rlf/flux/plots/rlagn_selection.png"),
        (False, None),
    ])
    def test_rlagn_selection_is_plotted_beside_the_rlf_only_when_asked(self, patched_main_deps, monkeypatch, workspace,
                                                                       flag, expected):
        """
        Test that main() asks get_catalogue_info to plot the RLAGN selection, into the RLF's plots folder beside the
        RLF plot, only when --plot_rlagn_selection_contour is given.
        """
        calls = []
        monkeypatch.setattr(gp, "get_catalogue_info",
                            lambda cosmo, rlagn_selection_plot=None:
                            (calls.append(rlagn_selection_plot) or patched_main_deps))
        gp.main(self._args(plot_rlagn_selection_contour=flag))
        assert calls == [None if expected is None else paths.run_dir("run") / expected]

    def test_rlfs_and_selection_use_the_frozen_cosmology(self, patched_main_deps, monkeypatch, cosmology_settings,
                                                          flat_lcdm_cosmo):
        """
        Test that main() freezes the cosmology into the RLF folder, and gives both RLF instances those settings and
        get_catalogue_info their astropy cosmology.
        """
        selection_cosmologies = []
        monkeypatch.setattr(gp, "get_catalogue_info",
                            lambda cosmo, rlagn_selection_plot=None:
                            (selection_cosmologies.append(cosmo) or patched_main_deps))
        gp.main(self._args())
        assert (paths.rlf_dir("run", "flux") / "cosmology.toml").is_file()
        assert selection_cosmologies == [flat_lcdm_cosmo]
        assert [rlf.cosmology for rlf in _FakeRLF.instances] == [cosmology_settings, cosmology_settings]

    def test_rlfs_use_the_frozen_rlf_settings(self, patched_main_deps, rlf_settings):
        """
        Test that main() freezes the RLF settings into the RLF folder, and gives both RLF instances those settings.
        """
        gp.main(self._args())
        assert (paths.rlf_dir("run", "flux") / "rlf.toml").is_file()
        assert [rlf.settings for rlf in _FakeRLF.instances] == [rlf_settings, rlf_settings]

    def test_rlfs_are_corrected_by_the_runs_completeness_of_that_kind(self, patched_main_deps):
        """Test that both RLF instances read the completeness fit of the given kind, estimated for the given run."""
        gp.main(self._args())
        fit = paths.completeness_fit_file("run", "flux")
        assert [rlf.completeness_path for rlf in _FakeRLF.instances] == [fit, fit]

    def test_a_missing_completeness_fit_is_refused_before_anything_is_frozen(self, patched_main_deps,
                                                                              rlf_json_writes):
        """
        Test that main() refuses a run whose completeness of the given kind has not been estimated, before freezing
        settings, building an RLF or writing anything.
        """
        with pytest.raises(FileNotFoundError, match="estimate it first"):
            gp.main(self._args(kind="size"))
        assert not paths.rlf_dir("run", "size").exists()
        assert _FakeRLF.instances == []
        assert rlf_json_writes == []

    def test_writes_both_estimates_to_the_rlf_file(self, patched_main_deps, rlf_json_writes):
        """Test that main() writes both estimates, once, to the RLF file of the given run and kind."""
        gp.main(self._args())
        assert len(rlf_json_writes) == 1
        assert rlf_json_writes[0]["path"] == paths.rlf_file("run", "flux")
        assert rlf_json_writes[0]["rlfs"] == _FakeRLF.instances

    def test_writes_once_both_are_calculated_and_before_plotting(self, patched_main_deps, rlf_json_writes):
        """
        Test that main() writes the estimates after calculating both and before plotting either, so a failure in
        plotting cannot lose them.
        """
        gp.main(self._args())
        assert rlf_json_writes[0]["calculated"] == [[False], [False]]
        assert rlf_json_writes[0]["plotted"] == [[], []]

    def test_constructs_two_rlf_instances_with_zero_bias(self, patched_main_deps):
        """Test that main() constructs two RLF instances, both with bias=0."""
        gp.main(self._args())
        assert len(_FakeRLF.instances) == 2
        for rlf in _FakeRLF.instances:
            assert rlf.bias == 0

    def test_only_the_second_rlf_instance_uses_vmax_method(self, patched_main_deps):
        """Test that only the second RLF instance is constructed with vmax_method=True."""
        gp.main(self._args())
        assert _FakeRLF.instances[0].vmax_method is False
        assert _FakeRLF.instances[1].vmax_method is True

    def test_calls_calculate_rlf_and_plot_rlf_on_both_instances(self, patched_main_deps):
        """Test that main() calls calculate_rlf and plot_rlf on both RLF instances."""
        gp.main(self._args())
        for rlf in _FakeRLF.instances:
            assert rlf.calculate_rlf_calls == [False]  # plot_rlf=False passed to calculate_rlf
            assert len(rlf.plot_rlf_calls) == 1

    def test_draw_ylabel_true_only_for_first_axis(self, patched_main_deps):
        """Test that draw_ylabel is True for the first RLF instance and False for the second when plotting."""
        gp.main(self._args())
        draw_ylabels = [rlf.plot_rlf_calls[0][2] for rlf in _FakeRLF.instances]
        assert draw_ylabels == [True, False]

    def test_saves_figure_in_the_rlf_folder(self, patched_main_deps, tmp_path):
        """Test that main() saves the figure as the RLF folder's plot, not in the current working directory."""
        gp.main(self._args())
        assert paths.rlf_plot_file("run", "flux").is_file()
        assert not (tmp_path / "rlfs.png").exists()

    def test_resolved_passed_to_rlf_matches_get_catalogue_info(self, patched_main_deps):
        """Test that the resolved array passed to RLF instances matches the one returned by get_catalogue_info."""
        gp.main(self._args())
        expected_resolved = patched_main_deps[3]
        for rlf in _FakeRLF.instances:
            np.testing.assert_array_equal(rlf.resolved, expected_resolved)
