"""
Unit tests for diffracc/data/cutout_downloader.py's CutoutDownloader.

Built against the cutout_downloader_factory fixture (tests/conftest.py), which constructs instances whose cutout folders
hold 100 cutouts each. No real network requests are made anywhere here - _get_cutout/download_all_cutouts are always
mocked or monkeypatched out.
"""
import inspect
import time

import numpy as np
import pytest
from astropy.io import fits

from diffracc.data import cutout_downloader as cdl
from diffracc.utils import paths


class TestReadPositions:
    """Tests that CutoutDownloader._read_positions correctly reads indexed RA/Dec pairs from a text file."""

    def test_parses_one_index_ra_dec_line_per_source(self, cutout_downloader_factory, tmp_path):
        """Test that _read_positions parses `index ra dec` lines into positions keyed by cutout index."""
        downloader = cutout_downloader_factory()
        positions_path = tmp_path / "positions.txt"
        positions_path.write_text("0 1.5 2.5\n7 3.0 4.0\n", encoding="utf-8")

        positions = downloader._read_positions(file_path=positions_path)

        assert positions == {0: (1.5, 2.5), 7: (3.0, 4.0)}

    def test_raises_on_lines_without_an_index(self, cutout_downloader_factory, tmp_path):
        """Test that a positions file of bare `ra dec` lines is rejected rather than read with made-up indices."""
        downloader = cutout_downloader_factory()
        positions_path = tmp_path / "positions.txt"
        positions_path.write_text("1.5 2.5\n3.0 4.0\n", encoding="utf-8")
        with pytest.raises(Exception):
            downloader._read_positions(file_path=positions_path)

    def test_raises_on_missing_file(self, cutout_downloader_factory, tmp_path):
        """Test that _read_positions raises an exception when the specified file does not exist."""
        downloader = cutout_downloader_factory()
        with pytest.raises(Exception):
            downloader._read_positions(file_path=tmp_path / "does_not_exist.txt")

    def test_defaults_to_resolved_positions_path(self):
        """Test that _read_positions reads paths.RESOLVED_POSITIONS_PATH by default."""
        default = inspect.signature(cdl.CutoutDownloader._read_positions).parameters["file_path"].default
        assert default == paths.RESOLVED_POSITIONS_PATH


class TestMakeFolder:
    """Tests that CutoutDownloader._make_folder correctly creates a folder for a given index range."""

    def test_folder_name_matches_index_range(self, cutout_downloader_factory, tmp_path):
        """Test that _make_folder creates a folder with the correct name based on the index range."""
        downloader = cutout_downloader_factory()  # IMAGE_BIN_SIZE=100
        folder_path = downloader._make_folder(2, directory_path=tmp_path)
        assert folder_path.name == "200-299"
        assert folder_path.exists()

    def test_first_folder_starts_at_zero(self, cutout_downloader_factory, tmp_path):
        """Test that the first folder created by _make_folder starts at index 0."""
        downloader = cutout_downloader_factory()
        folder_path = downloader._make_folder(0, directory_path=tmp_path)
        assert folder_path.name == "0-99"

    def test_does_not_error_if_folder_already_exists(self, cutout_downloader_factory, tmp_path):
        """Test that _make_folder does not raise an exception if the folder already exists."""
        downloader = cutout_downloader_factory()
        downloader._make_folder(0, directory_path=tmp_path)
        # Calling again for the same folder_num must not raise.
        folder_path = downloader._make_folder(0, directory_path=tmp_path)
        assert folder_path.exists()


class TestRateLimit:
    """Tests that CutoutDownloader._rate_limit correctly implements rate limiting based on recent errors."""

    def test_no_sleep_when_no_recent_errors(self, cutout_downloader_factory, monkeypatch):
        """Test that _rate_limit does not sleep when there are no recent errors."""
        downloader = cutout_downloader_factory()
        downloader.recent_errors = 0
        sleeps = []
        monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

        downloader._rate_limit()

        assert sleeps == []

    def test_short_sleep_for_a_few_recent_errors(self, cutout_downloader_factory, monkeypatch):
        """Test that _rate_limit sleeps for a short duration when there are a few recent errors."""
        downloader = cutout_downloader_factory()
        downloader.recent_errors = 2
        sleeps = []
        monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

        downloader._rate_limit()

        assert sleeps == [0.15]

    def test_longer_sleep_when_error_count_exceeds_three(self, cutout_downloader_factory, monkeypatch):
        """Test that _rate_limit sleeps for a longer duration when there are more than three recent errors."""
        downloader = cutout_downloader_factory()
        downloader.recent_errors = 5
        sleeps = []
        monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

        downloader._rate_limit()

        assert sleeps == [0.5]


class TestDownloadOne:
    """
    Tests that CutoutDownloader._download_one correctly handles downloading a single cutout, including skipping existing
    files and handling errors.
    """

    def test_skips_download_if_file_already_exists(self, cutout_downloader_factory, tmp_path, monkeypatch):
        """Test that _download_one skips downloading if the cutout file already exists."""
        downloader = cutout_downloader_factory()
        path = tmp_path / "cutout0.fits"
        path.write_bytes(b"already downloaded")

        def _unexpected_get_cutout(*args, **kwargs):
            raise AssertionError("_get_cutout should not be called when the file already exists")
        monkeypatch.setattr(downloader, "_get_cutout", _unexpected_get_cutout)

        i, err = downloader._download_one((0, 1.0, 2.0, path))

        assert (i, err) == (0, "exists")

    def test_success_returns_none_error_and_decrements_recent_errors(self, cutout_downloader_factory,
                                                                     tmp_path, monkeypatch):
        """Test that _download_one returns None for the error and decrements recent_errors on a successful download."""
        downloader = cutout_downloader_factory()
        downloader.recent_errors = 2
        monkeypatch.setattr(downloader, "_get_cutout", lambda *a, **k: None)
        path = tmp_path / "cutout0.fits"

        i, err = downloader._download_one((0, 1.0, 2.0, path))

        assert (i, err) == (0, None)
        assert downloader.recent_errors == 1

    def test_failure_returns_error_message_and_increments_recent_errors(self, cutout_downloader_factory,
                                                                        tmp_path,monkeypatch):
        """Test that _download_one returns an error message and increments recent_errors on a failed download."""
        downloader = cutout_downloader_factory()
        downloader.recent_errors = 0

        def _fail(*args, **kwargs):
            raise RuntimeError("Status 500")
        monkeypatch.setattr(downloader, "_get_cutout", _fail)
        path = tmp_path / "cutout0.fits"

        i, err = downloader._download_one((0, 1.0, 2.0, path))

        assert i == 0
        assert err == "Status 500"
        assert downloader.recent_errors == 1


class TestDownloadErrorLog:
    """
    Tests that CutoutDownloader.download_all_cutouts records each run's failed downloads at paths.DOWNLOAD_ERRORS_PATH.
    Downloads (_download_one) are monkeypatched out, so no request is made; the cutout folders are made in tmp_path.
    """

    @staticmethod
    def _run(downloader, monkeypatch, tmp_path, errors):
        """Run download_all_cutouts over one position per entry in `errors`, each download returning that error."""
        monkeypatch.setattr(downloader, "_download_one", lambda task: (task[0], errors[task[0]]))
        downloader.download_all_cutouts(directory_path=tmp_path / "cutouts",
                                        custom_positions={i: (float(i), float(i)) for i in range(len(errors))})

    def test_failed_downloads_are_logged_in_a_new_folder(self, cutout_downloader_factory, tmp_path, monkeypatch):
        """Test that failures, but not successes or existing files, are logged, making the log's folder if needed."""
        error_log_path = tmp_path / "new_folder" / "download_errors.log"
        monkeypatch.setattr(paths, "DOWNLOAD_ERRORS_PATH", error_log_path)

        self._run(cutout_downloader_factory(), monkeypatch, tmp_path, errors=[None, "Status 500", "exists"])

        assert error_log_path.read_text(encoding="utf-8").splitlines() == ["1: Status 500"]

    def test_previous_runs_errors_are_cleared(self, cutout_downloader_factory, tmp_path, monkeypatch):
        """Test that a run with no failures leaves no error log behind, even if an earlier run left one."""
        error_log_path = tmp_path / "download_errors.log"
        error_log_path.write_text("0: Status 500\n", encoding="utf-8")
        monkeypatch.setattr(paths, "DOWNLOAD_ERRORS_PATH", error_log_path)

        self._run(cutout_downloader_factory(), monkeypatch, tmp_path, errors=[None, None])

        assert not error_log_path.exists()


class TestDownloadFolders:
    """
    Tests that CutoutDownloader.download_all_cutouts saves each cutout in its numbered folder inside the given directory.
    Downloads (_download_one) are monkeypatched out to record each task, so no request is made.
    """

    def test_cutouts_go_in_numbered_folders_inside_the_given_directory(self, cutout_downloader_factory, tmp_path,
                                                                       monkeypatch):
        """Test that the cutouts are split across numbered folders made inside directory_path, given as a str."""
        downloader = cutout_downloader_factory()  # IMAGE_BIN_SIZE=100
        monkeypatch.setattr(paths, "DOWNLOAD_ERRORS_PATH", tmp_path / "download_errors.log")
        tasks = []
        monkeypatch.setattr(downloader, "_download_one", lambda task: (tasks.append(task), (task[0], None))[1])
        directory = tmp_path / "cutouts"

        downloader.download_all_cutouts(directory_path=str(directory),
                                        custom_positions={i: (float(i), float(i)) for i in range(150)})

        cutout_paths = {i: path for i, _, _, path in tasks}
        assert cutout_paths[0] == directory / "0-99" / "cutout0.fits"
        assert cutout_paths[99] == directory / "0-99" / "cutout99.fits"
        assert cutout_paths[100] == directory / "100-199" / "cutout100.fits"
        assert cutout_paths[149] == directory / "100-199" / "cutout149.fits"
        assert (directory / "0-99").is_dir() and (directory / "100-199").is_dir()

    def test_a_subset_of_positions_keeps_its_own_indices(self, cutout_downloader_factory, tmp_path, monkeypatch):
        """
        Test that custom positions for a subset of cutouts are downloaded under their own indices, each in the folder
        holding its index, rather than numbered again from 0.
        """
        downloader = cutout_downloader_factory()  # IMAGE_BIN_SIZE=100
        monkeypatch.setattr(paths, "DOWNLOAD_ERRORS_PATH", tmp_path / "download_errors.log")
        tasks = []
        monkeypatch.setattr(downloader, "_download_one", lambda task: (tasks.append(task), (task[0], None))[1])
        directory = tmp_path / "cutouts"

        downloader.download_all_cutouts(directory_path=directory, custom_positions={150: (5.0, 6.0), 4: (1.0, 2.0)})

        assert sorted(tasks) == [(4, 1.0, 2.0, directory / "0-99" / "cutout4.fits"),
                                 (150, 5.0, 6.0, directory / "100-199" / "cutout150.fits")]


class TestLoadSingleCutout:
    """Tests that CutoutDownloader._test_load_single_cutout correctly identifies valid and corrupted FITS files."""

    def test_valid_fits_file_returns_true(self, cutout_downloader_factory, tmp_path):
        """Test that _test_load_single_cutout returns True for a valid FITS file and does not delete it."""
        downloader = cutout_downloader_factory()
        path = tmp_path / "cutout0.fits"
        fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(path)

        assert downloader._test_load_single_cutout(path) is True
        assert path.exists()

    def test_corrupted_file_returns_false_and_deletes_it(self, cutout_downloader_factory, tmp_path):
        """Test that _test_load_single_cutout returns False for a corrupted FITS file and deletes it."""
        downloader = cutout_downloader_factory()
        path = tmp_path / "cutout1.fits"
        path.write_bytes(b"this is not a valid fits file")

        assert downloader._test_load_single_cutout(path) is False
        assert not path.exists()


class TestVerifyDownloads:
    """
    Tests that CutoutDownloader.verify_downloads correctly identifies missing and corrupted cutouts and requests their
    redownload.
    """

    def test_identifies_missing_and_corrupted_cutouts_and_requests_their_redownload(
        self, cutout_downloader_factory, tmp_path, monkeypatch
    ):
        """
        Test that verify_downloads identifies missing and corrupted cutouts and requests their redownload under their
        own cutout indices, into the folder it verified.
        """
        downloader = cutout_downloader_factory()
        positions = {0: (1.0, 10.0), 1: (2.0, 20.0), 2: (3.0, 30.0)}
        monkeypatch.setattr(downloader, "_read_positions", lambda: positions)

        download_dir = tmp_path / "cutouts"
        download_dir.mkdir()
        fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(download_dir / "cutout0.fits")  # valid, present
        # index 1 is entirely missing
        (download_dir / "cutout2.fits").write_bytes(b"not a real fits file")  # present but corrupted

        redownload_calls = []
        monkeypatch.setattr(downloader, "download_all_cutouts",
                            lambda directory_path=None, custom_positions=None:
                                redownload_calls.append((directory_path, custom_positions)))

        downloader.verify_downloads(download_path=download_dir)

        # the corrupted file should have been deleted by _test_load_single_cutout
        assert not (download_dir / "cutout2.fits").exists()
        assert redownload_calls == [(download_dir, {1: (2.0, 20.0), 2: (3.0, 30.0)})]

    def test_redownloaded_cutouts_replace_the_missing_files_and_are_counted(
        self, cutout_downloader_factory, tmp_path, monkeypatch, caplog
    ):
        """
        Test that, through the real download_all_cutouts, the missing and corrupted cutouts are fetched again under
        their own file names, and that the final count covers cutout files only.
        """
        downloader = cutout_downloader_factory()  # IMAGE_BIN_SIZE=100
        monkeypatch.setattr(paths, "DOWNLOAD_ERRORS_PATH", tmp_path / "download_errors.log")
        positions = {0: (1.0, 10.0), 1: (2.0, 20.0), 2: (3.0, 30.0)}
        monkeypatch.setattr(downloader, "_read_positions", lambda: positions)
        fetched = []

        def _fake_get_cutout(outfile, pos, **kwargs):
            fetched.append((outfile.name, pos))
            fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(outfile)
        monkeypatch.setattr(downloader, "_get_cutout", _fake_get_cutout)

        folder = tmp_path / "cutouts" / "0-99"
        folder.mkdir(parents=True)
        fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(folder / "cutout0.fits")  # valid, present
        (folder / "cutout2.fits").write_bytes(b"not a real fits file")  # present but corrupted
        (folder / "notes.txt").write_text("not a cutout", encoding="utf-8")  # must not be counted

        downloader.verify_downloads(download_path=tmp_path / "cutouts")

        assert sorted(fetched) == [("cutout1.fits", "2.0 20.0"), ("cutout2.fits", "3.0 30.0")]
        assert "Number of files downloaded: 2 of 2." in caplog.text
        assert "Final count of cutout files is 3 of 3." in caplog.text

    def test_no_redownload_requested_when_everything_is_present_and_valid(
        self, cutout_downloader_factory, tmp_path, monkeypatch
    ):
        """Test that verify_downloads does not request any redownload when all cutouts are present and valid."""
        downloader = cutout_downloader_factory()
        positions = {0: (1.0, 10.0), 1: (2.0, 20.0)}
        monkeypatch.setattr(downloader, "_read_positions", lambda: positions)

        download_dir = tmp_path / "cutouts"
        download_dir.mkdir()
        fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(download_dir / "cutout0.fits")
        fits.PrimaryHDU(data=np.zeros((4, 4))).writeto(download_dir / "cutout1.fits")

        def _unexpected_redownload(*args, **kwargs):
            raise AssertionError("download_all_cutouts should not be called when nothing is missing/corrupted")
        monkeypatch.setattr(downloader, "download_all_cutouts", _unexpected_redownload)

        downloader.verify_downloads(download_path=download_dir)  # must not raise
