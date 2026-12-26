"""
Module for estimating how completeness varies with source size: the same estimate as `completeness_estimator`, made
separately for the sources in each bin of angular size.

Each source's size is the largest angular size (LAS) estimated from its PyBDSF catalog. The size bins are part of the
completeness settings (completeness.toml), frozen into the run's size completeness folder, where the command line also
writes the results: a folder for each size bin, and one plot of every bin's curve.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..utils import paths
from ..utils.functions import sigmoid
from .completeness_estimator import CompletenessEstimator


class SizeBinnedCompleteness(CompletenessEstimator):
    """
    A class to estimate the completeness of a run separately for the sources in each bin of angular size.
    """
    # The kind of completeness estimated, which names its folder (paths.completeness_dir): binned by flux and size
    KIND = "size"

    def estimate_size_binned_completeness(self, show_progress: bool = True) \
                                            -> dict[tuple[float, float], tuple[np.ndarray, ...]]:
        """
        Estimate a completeness curve for each size bin, writing each bin's results to its own folder. A size bin with
        no sources is skipped.

        Parameters
        ----------
        show_progress : bool, optional
            Whether to show progress bars during each estimate. Defaults to True.

        Returns
        -------
        dict[tuple[float, float], tuple[np.ndarray, ...]]
            What `estimate_completeness` returns for each size bin, keyed by the bin's lower and upper edges (arcsec).
        """
        sizes = self.data.las_values
        edges = self.settings.size_bin_edges
        in_range = (sizes >= edges[0]) & (sizes < edges[-1])
        self.logger.info(f"{np.sum(in_range)} of {len(sizes)} images are in the size bins")

        results = {}
        for size_bin in zip(edges[:-1], edges[1:]):
            low, high = size_bin
            in_bin = (sizes >= low) & (sizes < high)
            self.logger.info(f"Size bin {low:g} - {high:g} arcsec: {np.sum(in_bin)} sources")
            if not np.any(in_bin):
                self.logger.warning(f"No sources in size bin {low:g} - {high:g} arcsec, skipping it")
                continue

            files = {"run": self.run, "kind": self.KIND, "size_bin": size_bin, "create": True}
            results[size_bin] = self.estimate_completeness(
                selection=in_bin,
                comp_output_file=paths.completeness_binned_file(**files),
                func_output_file=paths.completeness_fit_file(**files),
                mocks_output_file=paths.completeness_mocks_file(**files),
                plot_completeness=False,
                show_progress=show_progress,
            )
        return results


    def plot_size_binned_completeness(self, results: dict[tuple[float, float], tuple[np.ndarray, ...]]):
        """
        Plot every size bin's completeness curve and its fitted function in one figure, saved as the run's size
        completeness plot.

        Parameters
        ----------
        results : dict[tuple[float, float], tuple[np.ndarray, ...]]
            The results of `estimate_size_binned_completeness`.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        smooth_flux = np.logspace(self.min_log_flux, self.max_log_flux, 200)
        # The bins are in order of size, so their colours run from dark (small) to light (large)
        colours = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(results)))

        for colour, ((low, high), estimate) in zip(colours, results.items()):
            log_bin_centers, completeness, yerr, fitted_params, _ = estimate
            # A flux bin with no sources is given zero completeness and zero error: it measures nothing
            measured = yerr > 0
            label = f"{low:g} - {high:g} arcsec"
            ax.errorbar(10 ** log_bin_centers[measured], completeness[measured], yerr=yerr[measured], fmt='.',
                        color=colour, label=None if len(fitted_params) else label)
            if len(fitted_params):  # empty if the fit failed
                ax.plot(smooth_flux, sigmoid(np.log10(smooth_flux), *fitted_params), color=colour, label=label)

        ax.set_xscale('log')
        ax.set_ylim(-0.01, 1.05)  # Slightly beyond [0, 1] for better visibility of error bars
        ax.set_xlabel("Integrated Flux Density (mJy)")
        ax.set_ylabel("Completeness")
        ax.set_title("Completeness Curves Binned by Angular Size")
        ax.legend()
        ax.grid(True, which='both', ls='--', lw=0.5)
        fig.savefig(paths.completeness_plot_file(self.run, self.KIND, create=True), dpi=300)
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate a run's completeness in bins of angular size, from its "
                                                 "generated images")
    parser.add_argument("run", help="The run whose generated images are used")
    args = parser.parse_args()

    estimator = SizeBinnedCompleteness(args.run)
    estimator.plot_size_binned_completeness(estimator.estimate_size_binned_completeness())
