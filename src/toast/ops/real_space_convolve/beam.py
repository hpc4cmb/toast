# Copyright (c) 2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

import healpy as hp
import numpy as np
from astropy import units as u
from astropy.io import fits

from ... import qarray as qa

ZAXIS = np.array([0.0, 0.0, 1.0])


class RealSpaceBeam(object):
    """A beam discretized as weighted nodes around the beam center.

    The beam has an intensity part (I) and a polarization part (P), whose weight
    is shared by Q and U.  Each part is a set of nodes given by their focal-plane
    coordinates (xi, eta) about the line of sight, as in
    `toast.instrument_coords`, in the frame of a detector with polarization angle
    gamma = 0, with a weight per node.  The two parts may have different nodes.

    The parts are merged into one node list: a node at the same (xi, eta) in both
    parts carries both weights, and a node of one part has weight zero in the
    other.  The nodes are ordered as I only, both, P only, so the nodes of each
    part are contiguous (`nodes_I` and `nodes_P`), and within each group in NESTED
    pixel order of their directions, which speeds up the compiled kernel.

    Args:
        xieta_I (tuple):  The (xi, eta, weights) arrays of the I part, with xi and
            eta in radians, or None for a polarization-only beam.
        xieta_P (tuple):  The (xi, eta, weights) arrays of the P part, or None for
            an intensity-only beam.

    """

    def __init__(self, xieta_I=None, xieta_P=None):
        if xieta_I is None and xieta_P is None:
            raise ValueError("A beam needs an I part, a P part, or both")
        parts = dict()
        for name, part in (("I", xieta_I), ("P", xieta_P)):
            if part is not None:
                parts[name] = self._check_part(name, *part)

        # A missing part is an empty one.
        empty = (np.zeros(0), np.zeros(0), np.zeros(0))
        xi_I, eta_I, wt_I = parts.get("I", empty)
        xi_P, eta_P, wt_P = parts.get("P", empty)

        # Match the nodes present in both parts by their exact (xi, eta).
        _, both_I, both_P = np.intersect1d(
            xi_I + 1j * eta_I,
            xi_P + 1j * eta_P,
            assume_unique=True,
            return_indices=True,
        )
        only_I = np.ones(len(xi_I), dtype=bool)
        only_I[both_I] = False
        only_P = np.ones(len(xi_P), dtype=bool)
        only_P[both_P] = False

        # Assemble the groups: I only, both, P only.
        groups = [np.sum(only_I), len(both_I), np.sum(only_P)]
        xi = np.concatenate([xi_I[only_I], xi_I[both_I], xi_P[only_P]])
        eta = np.concatenate([eta_I[only_I], eta_I[both_I], eta_P[only_P]])
        w_I = np.concatenate([wt_I[only_I], wt_I[both_I], np.zeros(groups[2])])
        w_P = np.concatenate([np.zeros(groups[0]), wt_P[both_P], wt_P[only_P]])
        dirs = np.stack([-eta, -xi, np.sqrt(1.0 - xi**2 - eta**2)], axis=1)

        # Consecutive nodes in NESTED pixel order are close on the sky, so they share
        # map pixels and the compiled kernel reuses their transport.  At NSIDE 2^20
        # the pixels are much smaller than the node spacing, so each node gets its
        # own index.
        nest = hp.vec2pix(2**20, *dirs.T, nest=True)
        order = list()
        first = 0
        for n in groups:
            sub = np.argsort(nest[first : first + n], kind="stable")
            order.append(first + sub)
            first += n
        order = np.concatenate(order)

        self.dirs = np.ascontiguousarray(dirs[order])
        self.weights_I = w_I[order] if "I" in parts else None
        self.weights_P = w_P[order] if "P" in parts else None
        self.nodes_I = slice(0, groups[0] + groups[1]) if "I" in parts else None
        self.nodes_P = slice(groups[0], len(self.dirs)) if "P" in parts else None

    @staticmethod
    def _check_part(name, xi, eta, weights):
        xi = np.ascontiguousarray(xi, dtype=np.float64)
        eta = np.ascontiguousarray(eta, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        n_node = len(xi)
        for arr in (xi, eta, weights):
            if n_node == 0 or arr.shape != (n_node,):
                msg = f"Beam part {name} has arrays of shapes {xi.shape}, "
                msg += f"{eta.shape} and {weights.shape}, expected equal (n_node,) "
                msg += "with n_node > 0"
                raise ValueError(msg)
        if np.any(xi**2 + eta**2 >= 1.0):
            msg = f"Beam part {name} has nodes with xi^2 + eta^2 >= 1"
            raise ValueError(msg)
        if len(np.unique(xi + 1j * eta)) != n_node:
            msg = f"Beam part {name} has several nodes at the same (xi, eta)"
            raise ValueError(msg)
        return xi, eta, weights

    def xieta(self, part):
        """Return the nodes of one part of the beam.

        Args:
            part (str):  "I" or "P".

        Returns:
            (tuple):  The xi and eta in radians and the weights of the part's nodes,
                or None if the beam has no such part.

        """
        nodes = self.nodes_I if part == "I" else self.nodes_P
        if nodes is None:
            return None
        weights = self.weights_I if part == "I" else self.weights_P
        dirs = self.dirs[nodes]
        return -dirs[:, 1], -dirs[:, 0], weights[nodes]

    def detector_dirs(self, gamma):
        """Return the node directions in the frame of a detector.

        A detector with polarization angle gamma sees the beam rotated by -gamma
        about its line of sight, since its frame is the gamma = 0 frame rotated by
        gamma.  A rotation keeps nearby nodes nearby, so the NESTED order holds.

        Args:
            gamma (float):  The detector polarization angle in radians.

        Returns:
            (array):  The node directions, shape (n_node, 3).

        """
        return qa.rotate(qa.rotation(ZAXIS, -gamma), self.dirs)

    @classmethod
    def load(cls, path, mode="IQU"):
        """Read a beam from a FITS file.

        The file holds one binary table per part of the beam, and at least one
        of them:

            HDU "BEAM_I"  (intensity beam, optional)
                XI      float64, angular unit in TUNIT (e.g. "deg" or "rad")
                ETA     float64, angular unit in TUNIT
                WEIGHT  float64
            HDU "BEAM_P"  (polarization beam, weight shared by Q and U, optional)
                XI, ETA, WEIGHT  as above

        Each row is one node.  XI and ETA are its focal-plane coordinates about
        the line of sight (see `toast.instrument_coords.iso_to_xieta`), in the
        frame of a detector with polarization angle gamma = 0, and the beam center
        is at (0, 0).  The weights are used as given, so they include the solid
        angle of each node and sum to one for a beam with unit gain.  The two
        tables may have different nodes, and a node at the same (XI, ETA) in both
        is computed once.

        Only the parts that the Stokes mode needs are read: BEAM_I for "I",
        BEAM_P for "QU", and both for "IQU".  A file without a needed part is an
        error, since convolving the other part alone would silently drop a
        component of the signal.

        Args:
            path (str):  The file to read.
            mode (str):  The Stokes mode, "I", "QU" or "IQU".

        Returns:
            (RealSpaceBeam):  The beam.

        """
        modes = {"I": ("I",), "QU": ("P",), "IQU": ("I", "P")}
        if mode not in modes:
            raise ValueError(f"Unknown Stokes mode '{mode}', expected I, QU or IQU")
        requested = modes[mode]
        parts = dict()
        with fits.open(path) as hdul:
            for name in requested:
                extname = f"BEAM_{name}"
                if extname not in hdul:
                    msg = f"{path}: Stokes mode {mode} needs the table {extname}, "
                    msg += "which the file does not have"
                    raise ValueError(msg)
                hdu = hdul[extname]
                cols = list()
                for col in ("XI", "ETA"):
                    unit = hdu.columns[col].unit
                    if unit is None:
                        msg = f"{path}: column {col} of {extname} has no unit"
                        raise ValueError(msg)
                    cols.append(u.Quantity(hdu.data[col], unit).to_value(u.radian))
                cols.append(np.array(hdu.data["WEIGHT"], dtype=np.float64))
                parts[name] = cols
        return cls(parts.get("I"), parts.get("P"))

    def save(self, path):
        """Write the beam to a FITS file with tables BEAM_I and/or BEAM_P.

        Args:
            path (str):  The file to write.

        Returns:
            None

        """
        hdus = [fits.PrimaryHDU()]
        for name in ("I", "P"):
            part = self.xieta(name)
            if part is None:
                continue
            xi, eta, weights = part
            columns = [
                fits.Column(name="XI", format="D", unit="rad", array=xi),
                fits.Column(name="ETA", format="D", unit="rad", array=eta),
                fits.Column(name="WEIGHT", format="D", array=weights),
            ]
            hdus.append(fits.BinTableHDU.from_columns(columns, name=f"BEAM_{name}"))
        fits.HDUList(hdus).writeto(path, overwrite=True)
