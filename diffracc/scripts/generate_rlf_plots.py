"""
A script to generate RLF plots using the RLF class and catalogue information
.
This script reads the Hardcastle catalogue, applies a flux cut, and generates RLF plots using both the Page & Carrera
2000 method and the 1/Vmax method, with resolved sources corrected by one kind of completeness estimated for a run. The
RLF and cosmology settings are frozen into that run's RLF folder, where both estimates are written (rlf.json) and the
plots are saved.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..rlf.agn_selection import get_catalogue_info
from ..rlf.rlf import RLF, write_rlf_json
from ..rlf.rlf_constants import colors
from ..settings.cosmology import CosmologySettings
from ..settings.rlf import RLFSettings
from ..utils import paths
from ..utils.logger import LoggingLevels, get_logger


def main(args):
    """
    Main function to generate RLF plots.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments: the run and kind of completeness, and the plot selection options.
    """
    logger = get_logger("Generate RLF Plots", LoggingLevels.INFO.value)
    plt.rcParams['font.size'] = 18

    # Refuse before freezing anything if the completeness the RLF is corrected by has not been estimated
    completeness_path = paths.completeness_fit_file(args.run, args.kind)
    if not completeness_path.exists():
        raise FileNotFoundError(f"No {args.kind} completeness fit for {args.run} at {completeness_path}: estimate it "
                                "first (completeness_estimator)")

    # The RLF settings, and the cosmology both the RLAGN selection and the RLF use, frozen into the RLF folder
    rlf_folder = paths.rlf_dir(args.run, args.kind)
    cosmology = CosmologySettings.load(rlf_folder)
    settings = RLFSettings.load(rlf_folder)

    # Beside the RLF plot, since it is drawn with the cosmology frozen for this RLF
    rlagn_selection_plot = (paths.rlf_plot_file(args.run, args.kind, create=True).with_name("rlagn_selection.png")
                            if args.plot_rlagn_selection_contour else None)
    redshifts, fluxes, luminosities, resolved = get_catalogue_info(cosmology.to_astropy(), rlagn_selection_plot)

    rlf0 = RLF(fluxes, redshifts, luminosities, resolved, cosmology, settings, completeness_path, bias=0)
    rlf1 = RLF(fluxes, redshifts, luminosities, resolved, cosmology, settings, completeness_path, bias=0,
               vmax_method=True)
    rlfs = [rlf0, rlf1]

    fig, axes = plt.subplots(ncols=2, figsize=(20, 10))

    logger.debug(f"lum: {np.min(luminosities)}-{np.max(luminosities)}, "
                f"redsh: {np.min(redshifts)}-{np.max(redshifts)}, "
                f"flux: {np.min(fluxes)}-{np.max(fluxes)}")

    rlf_titles = ['H25 RLAGN RLF using Page & Carrera 2000', 'H25 RLAGN RLF using $1/V_a$']
    draw_ylabels = [True, False]

    for rlf in rlfs:
        rlf.calculate_rlf(plot_rlf=False)
    write_rlf_json(paths.rlf_file(args.run, args.kind, create=True), rlfs)

    for rlf, ax, title, draw_ylabel in zip(rlfs, axes, rlf_titles, draw_ylabels):
        rlf.plot_rlf(title, colors, ax, draw_ylabel=draw_ylabel)

    plt.savefig(paths.rlf_plot_file(args.run, args.kind, create=True))
    plt.show()

    logger.info('done')


def _build_arg_parser():
    parser = argparse.ArgumentParser(description='Generate RLF plots.')
    parser.add_argument('--run', required=True,
                        help=f'The run (or {paths.DR2}) whose completeness corrects the resolved sources')
    parser.add_argument('--kind', required=True, choices=paths.COMPLETENESS_KINDS,
                        help='The kind of completeness the resolved sources are corrected by')
    parser.add_argument('--plot_rlagn_selection_contour', action='store_true',
                        help='Plot the RLAGN selection contour into the RLF folder (default: False)')

    return parser


if __name__ == "__main__":
    parser = _build_arg_parser()
    args = parser.parse_args()

    main(args)
