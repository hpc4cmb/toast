# Copyright (c) 2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

from ..._libtoast import ops_real_space_convolve as libtoast_real_space_convolve
from ...accelerator import ImplementationType, kernel
from .kernels_numpy import real_space_convolve_numpy


@kernel(impl=ImplementationType.DEFAULT)
def real_space_convolve(
    quat_index,
    quats,
    weight_index,
    weights,
    det_data_index,
    det_data,
    intervals,
    nside,
    maps,
    node_dirs,
    node_weights_I,
    node_weights_P,
    use_accel=False,
):
    """Kernel for convolving a map with a discretized beam into timestreams.

    At each sample, every beam node is read from the map with bilinear
    interpolation, Q and U are transported to the line of sight, and the weighted
    sum over the nodes is contracted with the Stokes weights and added to the
    detector data.  Nodes with zero Q and U weight skip the polarization work.

    Args:
        quat_index (array):  The index into the detector quaternion array for each
            detector.
        quats (array):  The array of detector quaternions at each sample for each
            detector.
        weight_index (array):  The index into the weights array for each detector.
        weights (array):  The array of Stokes weights at each sample for each
            detector, with as many weights as map components.
        det_data_index (array):  The index into the data array for each detector.
        det_data (array):  The detector data at each sample for each detector.
        intervals (array):  The array of sample intervals.
        nside (int):  The NSIDE of the map.
        maps (array):  The full-sky RING map, shape (n_map, n_pix), with the
            components I; Q, U; or I, Q, U.
        node_dirs (array):  The direction of each beam node in the detector frame,
            shape (n_node, 3).
        node_weights_I (array):  The I weight of each beam node, or an empty array
            if the map has no I.
        node_weights_P (array):  The Q and U weight of each beam node, or an empty
            array if the map has no Q and U.
        use_accel (bool):  Whether to use the accelerator for this call (not
            supported).

    Returns:
        None.

    """
    return _real_space_convolve_compiled(
        quat_index,
        quats,
        weight_index,
        weights,
        det_data_index,
        det_data,
        intervals,
        nside,
        maps,
        node_dirs,
        node_weights_I,
        node_weights_P,
        use_accel=use_accel,
    )


@kernel(impl=ImplementationType.COMPILED, name="real_space_convolve")
def real_space_convolve_compiled(*args, use_accel=False):
    return _real_space_convolve_compiled(*args, use_accel=use_accel)


def _real_space_convolve_compiled(
    quat_index,
    quats,
    weight_index,
    weights,
    det_data_index,
    det_data,
    intervals,
    nside,
    maps,
    node_dirs,
    node_weights_I,
    node_weights_P,
    use_accel=False,
):
    if use_accel:
        raise NotImplementedError("real_space_convolve has no accelerator support")
    if weights.ndim == 2:
        # Intensity-only weights have one value per sample, but the compiled
        # kernel expects a 3D array.
        weights = weights.reshape(weights.shape + (1,))
    libtoast_real_space_convolve(
        quat_index,
        quats,
        weight_index,
        weights,
        det_data_index,
        det_data,
        intervals,
        nside,
        maps,
        node_dirs,
        node_weights_I,
        node_weights_P,
    )
