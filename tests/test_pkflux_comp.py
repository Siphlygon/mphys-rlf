"""Unit tests for diffracc/scripts/pkflux_comp.py's main()."""
import argparse

import numpy as np
import pytest
from astropy.io import fits

from diffracc.scripts import pkflux_comp
from diffracc.utils import paths


@pytest.fixture
def run_images(workspace):
    """
    Point every paths.py location at a temporary workspace (see the workspace fixture) and return the run 'generated's
    (empty) images folder, to fill with FITS files.
    """
    return paths.images_dir("generated", create=True)


def _write_fits_file(folder, name, pixel_max, peakjy):
    """Write a FITS image whose brightest pixel is pixel_max, prompted with the peak flux peakjy (its PEAKJY header)."""
    data = np.full((4, 4), pixel_max / 2, dtype=np.float32)
    data[0, 0] = pixel_max
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["PEAKJY"] = float(peakjy)
    hdu.writeto(folder / name)


class TestMain:
    """Unit tests for the main function of pkflux_comp.py."""

    def _args(self, run="generated"):
        """Helper function to create an argparse.Namespace with default values, overridden by any provided arguments."""
        return argparse.Namespace(run=run)

    def test_runs_without_error_and_saves_a_figure(self, run_images, tmp_path, monkeypatch):
        """
        Test that main() runs without error and saves a figure in the run's plots folder, and nothing in the current
        directory.
        """
        for i, peak in enumerate([1.0, 2.0, 3.0]):
            _write_fits_file(run_images, f"img{i}.fits", pixel_max=peak, peakjy=peak)

        monkeypatch.chdir(tmp_path)
        pkflux_comp.main(self._args())

        assert (paths.run_plots_dir("generated") / "peak_flux_conditioning.png").exists()
        assert not list(tmp_path.glob("*.png"))

    def test_plots_each_prompt_against_its_brightest_pixel(self, run_images, tmp_path, monkeypatch):
        """
        Test that main() plots each image's peak-flux prompt, read from its PEAKJY header, against the image's brightest
        pixel.
        """
        prompts = np.array([1.0, 2.0, 3.0])
        pixel_maxes = np.array([1.5, 1.8, 4.0])
        for i, (prompt, pixel_max) in enumerate(zip(prompts, pixel_maxes)):
            _write_fits_file(run_images, f"img{i}.fits", pixel_max=pixel_max, peakjy=prompt)

        monkeypatch.chdir(tmp_path)
        pkflux_comp.main(self._args())

        import matplotlib.pyplot as plt
        offsets = plt.gca().collections[0].get_offsets()
        offsets = offsets[np.argsort(offsets[:, 0])]
        np.testing.assert_allclose(offsets[:, 0], prompts)
        np.testing.assert_allclose(offsets[:, 1], pixel_maxes, rtol=1e-6)

    def test_reads_files_recursively_from_nested_subdirectories(self, run_images, tmp_path, monkeypatch):
        """Test that main() reads FITS files recursively from nested subdirectories."""
        nested = run_images / "nested"
        nested.mkdir()
        _write_fits_file(nested, "deep.fits", pixel_max=2.0, peakjy=2.0)

        monkeypatch.chdir(tmp_path)
        pkflux_comp.main(self._args())

        import matplotlib.pyplot as plt
        offsets = plt.gca().collections[0].get_offsets()
        assert len(offsets) == 1

    def test_a_run_without_images_raises_a_clear_runtime_error(self, run_images, tmp_path, monkeypatch):
        """Test that main() raises a RuntimeError with a clear message when the run's images folder has no FITS files."""
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RuntimeError, match="No FITS files found"):
            pkflux_comp.main(self._args())
