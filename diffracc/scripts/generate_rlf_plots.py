"""
A script to generate RLF plots using the RLF class and catalogue information
.
This script reads the Hardcastle catalogue, applies a flux cut, and generates RLF plots using both the Page & Carrera
2000 method and the 1/Vmax method. The resulting plots are saved as 'rlfs.png' and displayed to the user.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..rlf.agn_selection import get_catalogue_info
from ..rlf.rlf import RLF
from ..rlf.rlf_constants import colors
from ..settings.cosmology import CosmologySettings
from ..utils import paths
from ..utils.logger import LoggingLevels, get_logger


def main(args):
    """
    Main function to generate RLF plots.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments containing flux cut and plot selection options.
    """
    logger = get_logger("Generate RLF Plots", LoggingLevels.INFO.value)
    plt.rcParams['font.size'] = 18

    # The top-level cosmology, read without freezing, since this script keeps no record of its settings
    cosmology = CosmologySettings.from_toml(paths.CONFIGS_PARENT / CosmologySettings.FILENAME)

    redshifts, fluxes, luminosities, resolved = get_catalogue_info(cosmology.to_astropy(),
                                                                   args.plot_rlagn_selection_contour)

    rlf0 = RLF(fluxes, redshifts, luminosities, resolved, cosmology, bias=0)
    rlf1 = RLF(fluxes, redshifts, luminosities, resolved, cosmology, bias=0, vmax_method=True)
    rlfs = [rlf0, rlf1]

    fig, axes = plt.subplots(ncols=2, figsize=(20, 10))

    logger.debug(f"lum: {np.min(luminosities)}-{np.max(luminosities)}, "
                f"redsh: {np.min(redshifts)}-{np.max(redshifts)}, "
                f"flux: {np.min(fluxes)}-{np.max(fluxes)}")

    rlf_titles = ['H25 RLAGN RLF using Page & Carrera 2000', 'H25 RLAGN RLF using $1/V_a$']
    draw_ylabels = [True, False]

    for rlf, ax, title, draw_ylabel in zip(rlfs, axes, rlf_titles, draw_ylabels):
        rlf.calculate_rlf(plot_rlf=False)
        rlf.plot_rlf(title, colors, ax, draw_ylabel=draw_ylabel)

    plt.savefig('rlfs.png')
    plt.show()

    logger.info('done')


def _build_arg_parser():
    parser = argparse.ArgumentParser(description='Generate RLF plots.')
    parser.add_argument('--plot_rlagn_selection_contour', action='store_true',
                        help='Plot RLAGN selection contour (default: False)')

    return parser


if __name__ == "__main__":
    parser = _build_arg_parser()
    args = parser.parse_args()

    main(args)
