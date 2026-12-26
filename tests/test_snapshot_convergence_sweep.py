"""
Unit tests for diffracc/scripts/snapshot_convergence_sweep.py.

Covered here: snapshot discovery/selection, the metric-vs-iteration table, JSON serialisation, the held-out
reference loading / real-marginal conditioning (against a synthetic dataset), and sweep_snapshots()'s own orchestration,
with the model's sampling and the evaluation suite faked. Actually sampling a real model and running the
source-finder-backed evaluation needs a GPU and a trained model, so that path is exercised on the cluster rather than in
unit tests (mirroring how tests/test_trainer.py treats the training loop).
"""
import json
import types

import h5py
import numpy as np
import pytest

from diffracc.model.training_record import TrainingRecord
from diffracc.scripts import snapshot_convergence_sweep as scs
from diffracc.utils import paths
from diffracc.utils.power_transform import PowerTransform


# The transforms a model's training record holds for its peak-flux and LAS context values
_PEAK_TRANSFORM = PowerTransform(lmbda=-0.06, mean=-5.9, scale=2.6)
_LAS_TRANSFORM = PowerTransform(lmbda=0.2, mean=4.5, scale=1.3)


def _make_dataset(path, n=200, h=8, w=8, seed=0):
    """Write a synthetic h5 with positive images and a cat_info['LAS'] column, plus a 90/10 split; return them."""
    rng = np.random.default_rng(seed)
    images = np.abs(rng.standard_normal((n, h, w)).astype(np.float32)) + 0.01  # strictly positive -> box-cox path
    las = (rng.uniform(2.0, 120.0, size=n)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("images", data=images)
        f.create_dataset("cat_info", data=np.array(list(las), dtype=[("LAS", "f4")]))
    perm = rng.permutation(n)
    train_idx, val_idx = np.sort(perm[: int(0.9 * n)]), np.sort(perm[int(0.9 * n):])
    return path, train_idx, val_idx


def _make_snapshots(iterations, name="mymodel"):
    """Helper to create a model's snapshots folder (paths.model_snapshots_dir) holding snapshot files at the given
    iterations."""
    snap_dir = paths.model_snapshots_dir(name, create=True)
    for it in iterations:
        (snap_dir / f"snapshot_iter_{it:08d}.pt").write_text("dummy", encoding="utf-8")


class TestAvailableSnapshots:
    """
    Tests for _available_snapshots()'s discovery of snapshot iterations. Every paths.py location points at a temporary
    workspace (the workspace fixture).
    """

    def test_lists_iterations_sorted(self, workspace):
        """Testing snapshot iterations are parsed out of the filenames and returned ascending."""
        _make_snapshots([100000, 2000, 40000])
        assert scs._available_snapshots("mymodel") == [2000, 40000, 100000]

    def test_missing_snapshots_dir_raises(self, workspace):
        """Testing a model with no snapshots directory raises rather than silently sweeping nothing."""
        paths.model_dir("bare", create=True)
        with pytest.raises(FileNotFoundError):
            scs._available_snapshots("bare")

    def test_empty_snapshots_dir_raises(self, workspace):
        """Testing an existing but empty snapshots directory raises."""
        _make_snapshots([])
        with pytest.raises(FileNotFoundError):
            scs._available_snapshots("mymodel")


class TestExtractTable:
    """Tests for _extract_table()'s flattening of nested reports into table rows."""

    def test_includes_only_metrics_present(self):
        """Testing sections that were skipped (e.g. no calibration/memorisation) don't become columns."""
        reports = {1000: {"physical_distribution": {"physical_kid": 0.03, "density": 0.9}}}
        headers, _ = scs._extract_table(reports)
        assert headers == ["iteration", "physical_kid", "density"]

    def test_rows_are_sorted_by_iteration(self):
        """Testing rows come out in ascending iteration order regardless of dict insertion order."""
        reports = {
            100000: {"physical_distribution": {"physical_kid": 1.0}},
            2000: {"physical_distribution": {"physical_kid": 9.0}},
        }
        _, rows = scs._extract_table(reports)
        assert [r[0] for r in rows] == [2000, 100000]

    def test_failed_snapshot_becomes_nan_row(self):
        """Testing a snapshot whose evaluation failed still appears, as NaN - the sweep must not silently drop it."""
        reports = {
            2000: {"evaluation_error": "ValueError: empty"},
            50000: {"physical_distribution": {"physical_kid": 4.0}},
        }
        headers, rows = scs._extract_table(reports)
        assert headers == ["iteration", "physical_kid"]
        assert rows[0][0] == 2000 and np.isnan(rows[0][1])
        assert rows[1] == [50000, 4.0]

    def test_metric_missing_from_only_some_snapshots_is_nan(self):
        """Testing a metric present in one snapshot but not another yields NaN for the one lacking it."""
        reports = {
            1000: {"physical_distribution": {"physical_kid": 5.0}},
            2000: {"physical_distribution": {"physical_kid": 4.0},
                   "memorisation": {"gen_nn_median": 0.5}},
        }
        headers, rows = scs._extract_table(reports)
        assert "memo_nn_median" in headers
        col = headers.index("memo_nn_median")
        assert np.isnan(rows[0][col])
        assert rows[1][col] == 0.5


class TestWriteOutputs:
    """Tests for the CSV/JSON writers."""

    def test_csv_matches_extracted_table(self, tmp_path):
        """Testing the CSV's header and rows are exactly what _extract_table produced."""
        reports = {1000: {"physical_distribution": {"physical_kid": 0.03, "density": 0.9}}}
        path = tmp_path / "t.csv"
        scs._write_table(reports, path)
        lines = [line for line in path.read_text().splitlines() if line]
        assert lines[0] == "iteration,physical_kid,density"
        assert lines[1] == "1000,0.03,0.9"

    def test_json_drops_bulky_per_image_arrays(self, tmp_path):
        """Testing large per-image arrays (nn distances etc.) are stripped, keeping the summary file small."""
        reports = {1000: {"memorisation": {"gen_nn_median": 0.4, "gen_nn_distances": np.arange(500.0)}}}
        path = tmp_path / "t.json"
        scs._write_report_json(reports, path)
        saved = json.loads(path.read_text())
        assert "gen_nn_distances" not in saved["1000"]["memorisation"]
        assert saved["1000"]["memorisation"]["gen_nn_median"] == 0.4

    def test_json_keeps_short_arrays(self, tmp_path):
        """Testing short arrays (e.g. per-bin calibration summaries) are preserved as lists, not dropped."""
        reports = {1000: {"calibration": {"slope": 0.9, "bin_centers": np.arange(5.0)}}}
        path = tmp_path / "t.json"
        scs._write_report_json(reports, path)
        saved = json.loads(path.read_text())
        assert saved["1000"]["calibration"]["bin_centers"] == [0.0, 1.0, 2.0, 3.0, 4.0]


class TestLoadReference:
    """_load_reference draws the held-out reference and its physical prompts for a partition's rows."""

    def test_loads_partition_rows_with_peak_and_las(self, tmp_path):
        """Images/peak/LAS come from exactly the partition's rows; peak is the per-image max."""
        path, _, val_idx = _make_dataset(tmp_path / "d.h5", n=300, seed=1)
        images, peak, las, idx = scs._load_reference_cutouts(path, val_idx, n=None, seed=0)
        np.testing.assert_array_equal(idx, val_idx)
        assert images.shape[0] == val_idx.size == peak.size == las.size
        with h5py.File(path, "r") as f:
            expected_img = np.asarray(f["images"][val_idx], dtype=np.float32)
            expected_las = np.asarray(f["cat_info"][val_idx]["LAS"], dtype=np.float64)
        np.testing.assert_array_equal(images, expected_img)
        np.testing.assert_allclose(peak, expected_img.reshape(expected_img.shape[0], -1).max(axis=1))
        np.testing.assert_allclose(las, expected_las)

    def test_n_cap_is_a_fixed_seeded_subsample(self, tmp_path):
        """--n caps the set to a subsample of the partition, identical for a given seed (shared across the sweep)."""
        path, _, val_idx = _make_dataset(tmp_path / "d.h5", n=1000, seed=2)  # val ~100, comfortably above the cap
        _, _, _, idx_a = scs._load_reference_cutouts(path, val_idx, n=30, seed=7)
        _, _, _, idx_b = scs._load_reference_cutouts(path, val_idx, n=30, seed=7)
        assert idx_a.size == 30
        np.testing.assert_array_equal(idx_a, idx_b)
        assert set(idx_a.tolist()).issubset(val_idx.tolist())


class TestBuildContext:
    """
    _build_context maps physical prompts into the model's standardised context, through the transforms in its training
    record.
    """

    @staticmethod
    def _record(context_transforms):
        """A training record holding the transforms given."""
        return TrainingRecord(dataset="tiny", n_images=10, effective_batch_size=4, pixel_transform=None,
                              context_transforms=context_transforms)

    def test_prompts_go_through_the_recorded_transforms_in_column_order(self):
        """
        Test that each prompt is mapped by the transform its training record holds for that column, and that the
        columns follow the order the model's config gives, whatever the record's order.
        """
        peak = np.array([0.5, 1.0, 5.0])
        las = np.array([10.0, 30.0, 90.0])
        cfg = types.SimpleNamespace(context=[scs._LAS_KEY, scs._PEAK_KEY])
        record = self._record({scs._PEAK_KEY: _PEAK_TRANSFORM, scs._LAS_KEY: _LAS_TRANSFORM})

        ctx = scs._build_context(cfg, record, peak, las)

        assert ctx.shape == (3, 2) and ctx.dtype == np.float32
        np.testing.assert_allclose(ctx[:, 0], _LAS_TRANSFORM.transform(las), rtol=1e-6)
        np.testing.assert_allclose(ctx[:, 1], _PEAK_TRANSFORM.transform(peak), rtol=1e-6)

    def test_unconditional_returns_none(self):
        """A model with no context columns samples unconditionally (context None)."""
        cfg = types.SimpleNamespace(context=[])
        assert scs._build_context(cfg, self._record({}), np.array([1.0]), np.array([1.0])) is None

    def test_unknown_column_raises(self):
        """An unrecognised context column is a hard error, not a silent miscalibration."""
        cfg = types.SimpleNamespace(context=["something_else"])
        with pytest.raises(ValueError, match="Unhandled context column"):
            scs._build_context(cfg, self._record({"something_else": _LAS_TRANSFORM}), np.array([1.0]),
                               np.array([1.0]))

    def test_column_without_a_recorded_transform_raises(self):
        """A context column the training record has no transform for is a hard error, not a refit."""
        cfg = types.SimpleNamespace(context=[scs._PEAK_KEY, scs._LAS_KEY])
        with pytest.raises(ValueError, match="no transform for it"):
            scs._build_context(cfg, self._record({scs._PEAK_KEY: _PEAK_TRANSFORM}), np.array([1.0]),
                               np.array([1.0]))


@pytest.fixture
def faked_sweep(workspace, monkeypatch):
    """
    Fake everything sweep_snapshots() calls out to for the model "mymodel": its snapshots, its split (which records its
    dataset at a path elsewhere, as a split written on another machine does), the held-out reference, its config and
    prompts, sampling and the evaluation suite. Returns the dataset paths the reference was loaded from.
    """
    loaded_from = []

    def load_reference_cutouts(dataset_path, idx, n, seed):
        loaded_from.append(dataset_path)
        return np.ones((2, 8, 8), np.float32), np.array([1.0, 2.0]), np.array([10.0, 20.0]), np.arange(2)

    monkeypatch.setattr(scs, "_available_snapshots", lambda model_name: [1000, 50000])
    monkeypatch.setattr(scs, "load_split",
                        lambda path: (np.arange(8), np.arange(8, 10), "/elsewhere/datasets/tiny/dataset.h5"))
    monkeypatch.setattr(scs, "_load_reference_cutouts", load_reference_cutouts)
    monkeypatch.setattr(scs, "ModelConfig",
                        types.SimpleNamespace(from_preset=lambda path: types.SimpleNamespace(context=[scs._PEAK_KEY])))
    monkeypatch.setattr(scs, "_build_context", lambda config, *args: np.zeros((2, 1), np.float32))
    monkeypatch.setattr(scs, "_sample_snapshot", lambda *args, **kwargs: np.zeros((2, 8, 8), np.float32))
    monkeypatch.setattr(scs, "full_report", lambda *args, **kwargs: {"physical_distribution": {"physical_kid": 0.1}})
    TrainingRecord(dataset="tiny", n_images=10, effective_batch_size=4, pixel_transform=None,
                   context_transforms={scs._PEAK_KEY: _PEAK_TRANSFORM}).save("mymodel")
    return loaded_from


class TestSweepSnapshots:
    """Tests for sweep_snapshots()'s own orchestration, with sampling and evaluation faked (the faked_sweep fixture)."""

    def test_writes_its_outputs_into_the_model_convergence_folder(self, faked_sweep):
        """
        Test that the sweep writes its table, its reports and its contact sheet, under fixed names, into the model's
        convergence folder, and nothing named for the model into the model's folder.
        """
        scs.sweep_snapshots("mymodel", [1000, 50000])

        convergence = paths.model_convergence_dir("mymodel")
        assert sorted(f.name for f in convergence.iterdir()) == ["contact_sheet.png", "metrics.csv", "reports.json"]
        assert set(json.loads((convergence / "reports.json").read_text(encoding="utf-8"))) == {"1000", "50000"}
        assert not list(paths.model_dir("mymodel").glob("convergence_*"))

    def test_reads_the_dataset_its_training_record_names(self, faked_sweep):
        """
        Test that the held-out reference is read from the dataset the model's training record names, found through
        paths.py, not from the path its split file recorded when the model was trained.
        """
        scs.sweep_snapshots("mymodel", [1000, 50000])

        assert faked_sweep == [paths.dataset_h5("tiny")]

    def test_memorisation_compares_against_the_same_dataset(self, faked_sweep):
        """Test that the memorisation check reads the train partition from the same dataset as the reference."""
        scs.sweep_snapshots("mymodel", [1000, 50000], check_memorisation=True)

        assert faked_sweep == [paths.dataset_h5("tiny")] * 2
