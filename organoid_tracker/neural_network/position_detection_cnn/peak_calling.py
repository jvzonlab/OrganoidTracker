from typing import Tuple


import math

import numpy
from numpy import ndarray

from organoid_tracker.core import bounding_box
from organoid_tracker.core.mask import Mask
from organoid_tracker.core.resolution import ImageResolution


# Helps peak calling
def reconstruct_volume(multi_im: ndarray, mid_layers_nb: int) -> Tuple[ndarray, int]:
    """Reconstructs a volume so that the xy scale is roughly equal to the z scale. Returns the used scale."""
    # Make sure that
    if mid_layers_nb < 0:
        raise ValueError("negative number of mid layers")
    if mid_layers_nb == 0:
        return multi_im, 1  # No need to reconstruct anything

    out_img = numpy.zeros(
        (int((len(multi_im)-1)*(mid_layers_nb + 1) + 1),) + multi_im[0].shape, dtype=
        multi_im[0].dtype)

    layer_index = 0
    orig_index = []

    for i in range(len(multi_im) - 1):

        for layer in range(mid_layers_nb + 1):
            t = float(layer) / (mid_layers_nb + 1)
            interpolate = ((1 - t) * (multi_im[i]).astype(float) + t * (multi_im[i + 1]).astype(float))

            out_img[layer_index] = interpolate

            if t == 0:
                orig_index.append(layer_index)
            layer_index += 1

    out_img[layer_index] = multi_im[i+1].astype(float)

    return out_img, mid_layers_nb + 1
