import argparse

import astropy.stats
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..utils import paths
from ..utils.img_data_arrays import ImageDataArrays
from ..utils.logger import LoggingLevels, get_logger


class HistogramErrorDrawer:
    """
    Purely utility class to draw histograms with error bars
    """
    def __init__( self ):
        pass

    def draw( self,
             data: np.ndarray,
             ax: Axes,
             bins: int,
             range: tuple[ float, float ],
             label: str,
             color: str,
             density: bool,
             relative: bool ):
        """
        Utility function to draw a histogram with error bars according to astropy.stats.poisson_conf_interval with 
        sigma=1.0

        Parameters
        ----------
        data: np.ndarray
            The data to plot
        ax: Axes
            The axes to plot the histogram and error bars on
        bins: int
            Number of bins to sort the data into
        range: tuple[ float, float ]
            Range to plot the histogram on (neccesary parameter to compare histograms of slightly different data)
        label: str
            How to label the data
        color: str
            How to color the data
        density: bool
            Whether or not to make the histogram (and associated error bars) a density plot
        relative: bool
            Whether or not to draw a relative frequency histogram. Mutually exclusive with density.
        """
        if density and relative:
            raise RuntimeError( "Cannot have a histogram be both density and relative frequency" )

        hist, _ = np.histogram( data, bins=bins, range=range )
        conf_interval = astropy.stats.poisson_conf_interval( hist, sigma=1.0, interval='frequentist-confidence' )


        drawn_histogram, bin_edges = np.histogram( data, bins=bins, range=range, density=density )
        if relative:
            drawn_histogram = drawn_histogram / data.shape[ 0 ]
        bin_centres = ( bin_edges[ :-1 ] + bin_edges[ 1: ] )/2.0
        ax.step( bin_edges, np.append( drawn_histogram, np.zeros( 1 ) ), label=label, color=color, where='post' )

        yerr = conf_interval[ 1 ] - conf_interval[ 0 ]

        #poisson_conf_interval needs the raw data to be accurate, so we do it on the unweighted histogram and weight it
        # afterward here
        if density:
            yerr = yerr / np.sum( data )
        elif relative:
            yerr = yerr / data.shape[ 0 ]

        ax.errorbar( bin_centres, drawn_histogram, yerr, fmt='.', color=color )


class HistogramPlotter:
    """
    A class to plot histograms of flux, mean, rms, and pixel values for a run's generated images and a training
    dataset's DR2 cutouts.
    """

    def __init__(self,
                 run: str,
                 dataset: str,
                 bin_count : int = 25):
        """
        Initialises a HistogramPlotter object to plot histograms of flux, mean, rms, and pixel values for a run's
        generated images and a training dataset's DR2 cutouts.

        Parameters
        ----------
        run : str
            The run whose generated images are plotted
        dataset : str
            The training dataset whose DR2 cutouts are plotted
        bin_count : int, optional
            The number of bins to use for the histograms, by default 25
        """
        self.bin_count = bin_count
        self.run = run
        self.dataset = dataset
        self.logger = get_logger(__name__, LoggingLevels.DEBUG.value)

        self.hist_err_drwer = HistogramErrorDrawer()


    def set_up_figure(self,
                      titles : list[str],
                      ranges : list[tuple[float, float]],
                      xlabels : list[str],
                      ylabels : list[str]) -> tuple[Figure, list[Axes]]:
        """
        A method to set up a figure with 4 subplots for plotting histograms of flux, mean, rms, and pixel values.

        Parameters
        ----------
        titles : list[str]
            The titles for each subplot
        ranges : list[tuple[float, float]]
            The ranges for each subplot
        xlabels : list[str]
            The x-axis labels for each subplot
        ylabels : list[str]
            The y-axis labels for each subplot

        Returns
        -------
        tuple[Figure, list[Axes]]
            The figure and list of axes for the subplots
        """
        fig = plt.figure(figsize=(10, 6))
        gs = fig.add_gridspec( 2, 2,
                                left=0.11, right=0.99, bottom=0.05, top=0.95,
                                wspace=0.25, hspace=0.30 )
        ax_flux = fig.add_subplot( gs[ 0, 0 ] )
        ax_mean = fig.add_subplot( gs[ 0, 1 ] )
        ax_rms = fig.add_subplot( gs[ 1, 0 ] )
        ax_pix = fig.add_subplot( gs[ 1, 1 ] )
        axes = [ ax_flux, ax_mean, ax_rms, ax_pix ]

        for ax, title, range, xlabel, ylabel in zip( axes, titles, ranges, xlabels, ylabels ):
            #ax.legend()
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_yscale('log')
            #ax.set_xbound(range[0], range[1])

        return fig, axes


    def plot_histograms(self):
        """
        Plots histograms of flux, mean, rms, and pixel values for a run's generated images and a training dataset's DR2
        cutouts. Each side's values are its image arrays (ImageDataArrays), so every panel shows the same images: those
        PyBDSF analysed.
        """
        # Plotting flux, mean, rms, and pixel values
        titles = [ "Flux", "Mean", "RMS", "Pixel Values" ]
        xlabels = [ "Integrated Flux (mJy)", "Image Mean (mJy/beam)", "Image RMS (mJy/beam)", "Pixel Value (mJy/beam)" ]
        ranges = [ (0, 30000), (0, 250), (0, 500), (0, 50000) ]
        ylabels = [ "Relative Frequency" ] * 4

        fig, axes = self.set_up_figure(titles, ranges, xlabels, ylabels)
        # Memory mapped, so neither side's image stack is held in memory once its histograms are drawn
        data = ImageDataArrays(run=self.run, dataset=self.dataset, mmap_mode='r')
        # Plot histograms for the run and DR2, the dataset side
        for name, c, arrays in zip( [ self.run, paths.DR2 ], [ 'g', 'b' ], [ data.generated_data, data.dataset_data ] ):
            images = arrays.images
            means = np.mean( images, axis=(1,2) )
            rmsds = np.std( images, axis=(1,2) )

            # Plot the histograms
            axes_data = [ arrays.model_fluxes, means, rmsds, images.ravel() ]
            for ax, ax_data, range in zip( axes, axes_data, ranges ):
                ax_data_nonnan = ax_data[ ~np.isnan( ax_data ) ]
                self.logger.info( f'ax_data length: {ax_data.shape[ 0 ]}' )
                self.logger.info( f'ax_data_nonnan length: {ax_data_nonnan.shape[ 0 ]}' )
                self.hist_err_drwer.draw( ax_data_nonnan,
                           ax=ax,
                           bins=self.bin_count,
                           range=range,
                           #range=None,
                           label=name,
                           color=c,
                           density=False,
                           relative=True )
            for ax in axes:
                ax.legend()

        plt.savefig( paths.run_plots_dir(self.run, create=True) / f"histograms_{self.dataset}.png" )
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument( "-v", "--verbose",
                        help="Print a message to the console every time a file is read or a directory is entered",
                        action='store_true' )
    parser.add_argument( "run", help="The run whose generated images are plotted" )
    parser.add_argument( "--dataset", required=True, help="The training dataset whose DR2 cutouts are plotted" )
    args = parser.parse_args()
    verbose = args.verbose
    log_level = LoggingLevels.DEBUG.value if verbose else LoggingLevels.INFO.value

    hp = HistogramPlotter( args.run, args.dataset )
    hp.plot_histograms()
