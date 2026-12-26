"""
Quick and dirty script to plot unscaled peak fluxes vs pybdsf-measured model fluxes for data verification
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..utils import paths
from ..utils.img_data_arrays import ImageDataArrays


def plot_peak_vs_model_flux(run: str, dataset: str):
    """
    Plot the peak-flux prompt (a generated image's PEAKJY, a cutout's brightest pixel) against PyBDSF-measured
    integrated (model) flux for a run's generated images and a training dataset's DR2 cutouts, for data verification.

    Parameters
    ----------
    run : str
        The run whose generated images are plotted
    dataset : str
        The training dataset whose DR2 cutouts are plotted
    """
    xticks = np.logspace(-5, 5, 11)
    yticks = np.logspace(-5, 5, 11)
    data = ImageDataArrays(run=run, dataset=dataset)

    for name, c, data_arrays in zip([run, paths.DR2], ['g', 'b'], [data.generated_data, data.dataset_data]):
        plt.scatter(data_arrays.peak_flux_prompts, data_arrays.model_fluxes, label=name, c=c, s=0.01)

    plt.plot(xticks, yticks, c='r')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Peak Flux (mJy/beam)')
    plt.ylabel('Integrated Flux (mJy)')
    plt.title(f'Peak vs Integrated Flux {run}')
    plt.grid(True)
    plt.xticks(xticks)
    plt.yticks(yticks)
    plt.legend(markerscale=100)
    plt.savefig(paths.run_plots_dir(run, create=True) / f'peak_vs_model_flux_{dataset}.png')
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="The run whose generated images are plotted")
    parser.add_argument("--dataset", required=True, help="The training dataset whose DR2 cutouts are plotted")
    args = parser.parse_args()

    plot_peak_vs_model_flux(args.run, args.dataset)
