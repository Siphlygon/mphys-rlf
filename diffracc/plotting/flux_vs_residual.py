import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..utils import paths
from ..utils.img_data_arrays import ImageDataArrays
from ..utils.logger import get_logger
from ..utils.power_transform import PowerTransform

logger = get_logger( __name__ )

def plot_flux_vs_residuals( run: str, dataset: str ):
    """
    A function to plot the transformed peak fluxes against the summed positive residuals for a run's generated images
    and a training dataset's DR2 cutouts, for comparison.

    Parameters
    ----------
    run : str
        The run whose generated images are plotted
    dataset : str
        The training dataset whose DR2 cutouts are plotted
    """
    data = ImageDataArrays( run=run, dataset=dataset )

    # One transform for both sides, fitted to the dataset's peak fluxes in Jy/beam: its images' brightest pixels, the
    # values the model's peak-flux transform was fitted to in training
    pt = PowerTransform.fit( data.dataset_data.peak_fluxes / 1000 )

    for subdir, color, data_arrays in zip( [ run, paths.DR2 ], [ 'g', 'b' ],
                                          [ data.generated_data, data.dataset_data ] ):
        #Select for peak flux >0.5 mJy
        valid = data_arrays.peak_fluxes > 0.5
        data_arrays.peak_fluxes = data_arrays.peak_fluxes[ valid ]
        data_arrays.image_scale_factors = data_arrays.image_scale_factors[ valid ]
        data_arrays.residual_images = data_arrays.residual_images[ valid, :, : ]

        transformed_peak_fluxes = pt.transform( data_arrays.peak_fluxes / 1000 )

        # Delta - summed clipped residuals, per image
        #transform to 0-1 scale
        resid_images = data_arrays.residual_images / data_arrays.image_scale_factors[ :, np.newaxis, np.newaxis ]
        rv_clipped = np.where( resid_images > 0, resid_images, 0 )
        delta = np.sum( rv_clipped, axis=tuple( [ i for i in range( 1, len( resid_images.shape ) ) ] ) )

        # Scaled flux
        scaled_flux = transformed_peak_fluxes

        plt.scatter( scaled_flux, delta, label=subdir, color=color, s=0.01 )

    plt.xlabel( 'Transformed peak flux, arbitrary units' )
    plt.ylabel( 'Summed positive residuals mJy/image' )
    plt.yscale( 'log' )
    plt.title( 'Summed positive residuals vs transformed peak flux' )
    plt.grid( True )
    plt.legend( markerscale=1 )
    plt.savefig( 'scatter.png' )
    plt.show()
    logger.info( 'Saved figure to scatter.png' )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument( "run", help="The run whose generated images are plotted" )
    parser.add_argument( "--dataset", required=True, help="The training dataset whose DR2 cutouts are plotted" )
    args = parser.parse_args()

    plot_flux_vs_residuals(args.run, args.dataset)
