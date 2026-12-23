"""
Quick and dirty script to plot unscaled peak fluxes vs pybdsf-measured model fluxes for data verification
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..utils import paths
from ..utils.img_data_arrays import ImageDataArrays


def plot_rms_vs_peak_flux(run: str, dataset: str):
    """
    Plot the peak-flux prompt (a generated image's PEAKJY, a cutout's brightest pixel) against the RMS of the residual
    images for a run's generated images and a training dataset's DR2 cutouts, for data verification.

    Parameters
    ----------
    run : str
        The run whose generated images are plotted
    dataset : str
        The training dataset whose DR2 cutouts are plotted
    """
    data = ImageDataArrays(run=run, dataset=dataset)
    # Plotting peak flux vs RMS of residuals
    for name, c, data_arrays in zip([run, paths.DR2], ['g', 'b'], [data.generated_data, data.dataset_data]):
        plt.scatter(data_arrays.peak_flux_prompts, np.std(data_arrays.residual_images, axis=(1,2)),
                    label=name, c=c, s=0.01)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Peak Flux (mJy/pix)')
    plt.ylabel('RMS (mJy)')
    plt.grid(True)
    plt.legend(markerscale=100)
    plt.savefig('peak_vs_rms.png')
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="The run whose generated images are plotted")
    parser.add_argument("--dataset", required=True, help="The training dataset whose DR2 cutouts are plotted")
    args = parser.parse_args()

    plot_rms_vs_peak_flux(args.run, args.dataset)
