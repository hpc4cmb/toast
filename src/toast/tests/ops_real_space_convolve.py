# Copyright (c) 2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

import os

import healpy as hp
import numpy as np
import numpy.testing as nt
from astropy import units as u
from astropy.io import fits

from .. import ops as ops
from .. import qarray as qa
from ..accelerator import ImplementationType
from ..instrument_coords import quat_to_xieta, xieta_to_quat
from ..intervals import IntervalList
from ..observation import default_values as defaults
from ..ops.real_space_convolve.kernels import real_space_convolve
from ..ops.real_space_convolve.kernels_numpy import _spin2_transport
from .helpers import close_data, create_outdir, create_satellite_data
from .mpi import MPITestCase

ZAXIS = np.array([0.0, 0.0, 1.0])


def beam_from_directions(directions, weights_I, weights_P=None):
    """Build a beam from node directions in the frame of a beam map.

    The beam map has the beam center along X, with offsets in declination along Z
    and in right ascension along Y.  A detector looks along its Z axis and is
    sensitive to polarization along its X axis, so the map direction (x, y, z)
    is the detector-frame direction (-z, y, x), whose focal-plane coordinates are
    xi = -y and eta = z.  The I and P parts share the nodes.

    """
    b = np.atleast_2d(directions)
    b = b / np.linalg.norm(b, axis=1)[:, None]
    xi, eta = -b[:, 1], b[:, 2]
    part_P = None if weights_P is None else (xi, eta, weights_P)
    return ops.RealSpaceBeam((xi, eta, weights_I), part_P)


def bearing(z1, s1, p1, z2, s2, p2):
    """Bearing east of north at point 1 towards point 2."""
    return np.arctan2(np.sin(p2 - p1) * s2, s1 * z2 - z1 * s2 * np.cos(p2 - p1))


def interp_iqu(maps, theta, phi):
    """Bilinear I, Q, U at each direction, with Q and U of each pixel transported to
    that direction."""
    nside = hp.get_nside(maps[0])
    pix, wts = hp.get_interp_weights(nside, theta, phi)
    theta_p, phi_p = hp.pix2ang(nside, pix)
    pix_angles = (np.cos(theta_p), np.sin(theta_p), phi_p)
    los_angles = (np.cos(theta), np.sin(theta), phi)
    delta = bearing(*pix_angles, *los_angles) - bearing(*los_angles, *pix_angles)
    pol = np.sum(wts * (maps[1][pix] + 1j * maps[2][pix]) * np.exp(2j * delta), 0)
    return np.sum(wts * maps[0][pix], 0), pol.real, pol.imag


class RealSpaceConvolveTest(MPITestCase):
    def setUp(self):
        fixture_name = os.path.splitext(os.path.basename(__file__))[0]
        self.outdir = create_outdir(self.comm, subdir=fixture_name)
        np.random.seed(123456)
        self.rank = 0 if self.comm is None else self.comm.rank

    def barrier(self):
        if self.comm is not None:
            self.comm.barrier()

    def write_map(self, name, maps):
        path = os.path.join(self.outdir, name)
        if self.rank == 0:
            hp.write_map(path, maps, overwrite=True, dtype=np.float64)
        self.barrier()
        return path

    def write_beam(self, name, beam):
        path = os.path.join(self.outdir, f"beam_{name}")
        if self.rank == 0:
            beam.save(path)
        self.barrier()
        return path

    def random_map(self, nside, fwhm_deg):
        lmax = 3 * nside - 1
        cl = np.zeros((4, lmax + 1))
        cl[:3, 2:] = 1.0 / np.arange(2, lmax + 1)[None, :] ** 2
        np.random.seed(1234)
        return hp.synfast(cl, nside, fwhm=np.radians(fwhm_deg), new=True)

    def pointing(self, mode):
        detpointing = ops.PointingDetectorSimple()
        weights = ops.StokesWeights(
            mode=mode,
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )
        return detpointing, weights

    def beam_parts(self):
        """An I part and a P part sharing two nodes, with one node each alone."""
        xi = np.radians([0.0, 0.1, -0.2, 0.3])
        eta = np.radians([0.0, 0.2, 0.1, -0.1])
        part_I = (xi[:3], eta[:3], np.array([0.5, 0.3, 0.2]))
        part_P = (xi[[0, 1, 3]], eta[[0, 1, 3]], np.array([0.6, 0.3, 0.1]))
        return part_I, part_P

    def assert_same_part(self, actual, expected, atol=0.0):
        """Compare two (xi, eta, weights) parts as sets of nodes."""
        ka = np.lexsort(actual[:2])
        ke = np.lexsort(expected[:2])
        for a, e in zip(actual, expected):
            nt.assert_allclose(np.asarray(a)[ka], np.asarray(e)[ke], rtol=0, atol=atol)

    def test_beam_merge(self):
        part_I, part_P = self.beam_parts()
        beam = ops.RealSpaceBeam(part_I, part_P)
        # The nodes are ordered I only (1), both (2), P only (1).
        self.assertEqual(len(beam.dirs), 4)
        self.assertEqual(beam.nodes_I, slice(0, 3))
        self.assertEqual(beam.nodes_P, slice(1, 4))
        nt.assert_array_equal(beam.weights_P[:1], 0.0)
        nt.assert_array_equal(beam.weights_I[3:], 0.0)
        self.assert_same_part(beam.xieta("I"), part_I)
        self.assert_same_part(beam.xieta("P"), part_P)
        for part_I, part_P in ((part_I, None), (None, part_P)):
            beam = ops.RealSpaceBeam(part_I, part_P)
            for name, part in (("I", part_I), ("P", part_P)):
                if part is None:
                    self.assertIsNone(beam.xieta(name))
                    self.assertIsNone(getattr(beam, f"weights_{name}"))
                else:
                    self.assert_same_part(beam.xieta(name), part)

    def test_beam_file(self):
        part_I, part_P = self.beam_parts()
        path = os.path.join(self.outdir, f"beam_{self.rank}.fits")
        for parts, mode in (
            ((part_I, None), "I"),
            ((None, part_P), "QU"),
            ((part_I, part_P), "IQU"),
        ):
            ops.RealSpaceBeam(*parts).save(path)
            beam = ops.RealSpaceBeam.load(path, mode=mode)
            for name, part in zip("IP", parts):
                if part is None:
                    self.assertIsNone(beam.xieta(name))
                else:
                    self.assert_same_part(beam.xieta(name), part)

        # A mode only reads the parts it needs, and a missing one is an error.
        ops.RealSpaceBeam(part_I, part_P).save(path)
        self.assertIsNone(ops.RealSpaceBeam.load(path, mode="I").weights_P)
        self.assertIsNone(ops.RealSpaceBeam.load(path, mode="QU").weights_I)
        ops.RealSpaceBeam(part_I).save(path)
        for mode in ("QU", "IQU", "Q"):
            with self.assertRaises(ValueError):
                ops.RealSpaceBeam.load(path, mode=mode)

        # Coordinates in degrees are converted, and a column without a unit is an
        # error.
        for unit in ("deg", None):
            columns = [
                fits.Column(
                    name="XI", format="D", unit=unit, array=np.degrees(part_I[0])
                ),
                fits.Column(
                    name="ETA", format="D", unit=unit, array=np.degrees(part_I[1])
                ),
                fits.Column(name="WEIGHT", format="D", array=part_I[2]),
            ]
            hdu = fits.BinTableHDU.from_columns(columns, name="BEAM_I")
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
            if unit is None:
                with self.assertRaises(ValueError):
                    ops.RealSpaceBeam.load(path, mode="I")
            else:
                beam = ops.RealSpaceBeam.load(path, mode="I")
                self.assert_same_part(beam.xieta("I"), part_I, atol=1e-18)

    def test_beam_errors(self):
        x = np.radians([0.0, 0.1])
        w = np.array([0.5, 0.5])
        with self.assertRaises(ValueError):
            ops.RealSpaceBeam()
        with self.assertRaises(ValueError):
            ops.RealSpaceBeam((x[:0], x[:0], w[:0]))
        with self.assertRaises(ValueError):
            ops.RealSpaceBeam((x, x, w[:1]))
        with self.assertRaises(ValueError):
            ops.RealSpaceBeam(None, (np.array([0.0, 0.8]), np.array([0.0, 0.7]), w))
        with self.assertRaises(ValueError):
            ops.RealSpaceBeam((np.zeros(2), np.zeros(2), w))

    def test_beam_frame(self):
        xi = np.radians([0.0, 0.5, -1.0, 2.0])
        eta = np.radians([0.0, 1.0, 0.3, -0.7])
        beam = ops.RealSpaceBeam((xi, eta, np.full(4, 0.25)))
        # A node at (xi, eta) points where TOAST puts a detector at the same
        # focal-plane coordinates.
        xi, eta, _ = beam.xieta("I")
        expected = qa.rotate(xieta_to_quat(xi, eta, np.zeros(4)), ZAXIS)
        nt.assert_allclose(beam.dirs, expected, rtol=0, atol=1e-15)
        # The rotation by -gamma about the line of sight: gamma = 0 leaves the
        # nodes unchanged, and gamma = 90 degrees maps (x, y, z) to (y, -x, z).
        nt.assert_allclose(beam.detector_dirs(0.0), beam.dirs, rtol=0, atol=1e-16)
        x, y, z = beam.dirs.T
        nt.assert_allclose(
            beam.detector_dirs(np.pi / 2),
            np.stack([y, -x, z], axis=1),
            rtol=0,
            atol=1e-16,
        )
        # A detector with polarization angle gamma sees the beam rotated by -gamma,
        # so the beam lands on the same sky directions for any gamma.
        sky = qa.rotate(xieta_to_quat(0.01, -0.02, 0.0), beam.dirs)
        for gamma in (0.3, np.pi / 2, -2.0):
            q_det = xieta_to_quat(0.01, -0.02, gamma)
            nt.assert_allclose(
                qa.rotate(q_det, beam.detector_dirs(gamma)), sky, rtol=0, atol=1e-15
            )

    def test_transport(self):
        np.random.seed(1)
        n = 10000
        z1 = np.random.uniform(-0.95, 0.95, n)
        p1 = np.random.uniform(0, 2 * np.pi, n)
        sep = np.radians(np.random.uniform(0.5, 60, n) / 60)
        az = np.random.uniform(0, 2 * np.pi, n)
        s1 = np.sqrt(1 - z1**2)
        z2 = z1 * np.cos(sep) + s1 * np.sin(sep) * np.cos(az)
        s2 = np.sqrt(1 - z2**2)
        p2 = p1 + np.arctan2(np.sin(az) * np.sin(sep) * s1, np.cos(sep) - z1 * z2)
        c2d, s2d = _spin2_transport(z1, s1, p1, z2, s2, p2)
        delta = bearing(z1, s1, p1, z2, s2, p2) - bearing(z2, s2, p2, z1, s1, p1)
        nt.assert_allclose(c2d, np.cos(2 * delta), rtol=0, atol=1e-10)
        nt.assert_allclose(s2d, np.sin(2 * delta), rtol=0, atol=1e-10)
        # Coincident points
        c2c, s2c = _spin2_transport(z1, s1, p1, z1, s1, p1)
        nt.assert_array_equal(c2c, 1.0)
        nt.assert_array_equal(s2c, 0.0)

    def test_orientation(self):
        # A node 1 degree from the center, along +declination of the beam map,
        # lies opposite the polarization direction of a detector with angle zero.
        # Each detector sees the beam rotated by its own angle gamma, so the node
        # stays fixed to the focal plane.
        data = create_satellite_data(self.comm, obs_time=2 * u.minute)
        nside = 64
        maps = self.random_map(nside, 3.0)
        delta = np.radians(1.0)
        beam = beam_from_directions([np.cos(delta), 0.0, np.sin(delta)], [1.0])
        detpointing, weights = self.pointing("I")
        ops.SimRealSpaceConvolve(
            maps=[maps[0]],
            beam_file=self.write_beam("north.fits", beam),
            det_data="conv",
            stokes_weights=weights,
        ).apply(data)
        weights.apply(data)
        gammas = list()
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                _, _, gamma = quat_to_xieta(ob.telescope.focalplane[det]["quat"])
                gammas.append(gamma)
                theta, phi, psi = qa.to_iso_angles(ob.detdata[detpointing.quats][det])
                los = hp.ang2vec(theta, phi)
                e_theta = np.stack(
                    [
                        np.cos(theta) * np.cos(phi),
                        np.cos(theta) * np.sin(phi),
                        -np.sin(theta),
                    ],
                    axis=-1,
                )
                e_phi = np.stack(
                    [-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1
                )
                pol = np.cos(psi)[:, None] * e_theta + np.sin(psi)[:, None] * e_phi
                # The detector X axis rotated by -gamma about the line of sight.
                x0 = np.cos(gamma) * pol - np.sin(gamma) * np.cross(los, pol)
                node = np.cos(delta) * los - np.sin(delta) * x0
                expected = hp.get_interp_val(maps[0], *hp.vec2ang(node))
                nt.assert_allclose(
                    ob.detdata["conv"][det],
                    expected,
                    rtol=0,
                    atol=1e-12 * np.std(maps[0]),
                )
        # The detectors cover several polarization angles, so the rotation is
        # exercised.
        self.assertGreater(np.ptp(gammas), 1.0)
        close_data(data)

    def test_pencil_intensity(self):
        # A one-node beam at the center matches InterpolateHealpixMap, which reads
        # the map in single precision.
        data = create_satellite_data(self.comm, obs_time=2 * u.minute)
        maps = self.random_map(64, 3.0)
        path = self.write_map("intensity.fits", maps[0])
        beam = beam_from_directions([1.0, 0.0, 0.0], [1.0])
        detpointing, weights = self.pointing("I")
        ops.SimRealSpaceConvolve(
            file=path,
            beam_file=self.write_beam("pencil.fits", beam),
            det_data="conv",
            stokes_weights=weights,
        ).apply(data)
        ops.InterpolateHealpixMap(
            file=path,
            det_data="interp",
            detector_pointing=detpointing,
            stokes_weights=weights,
        ).apply(data)
        weights.apply(data)
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                nt.assert_allclose(
                    ob.detdata["conv"][det],
                    ob.detdata["interp"][det],
                    rtol=0,
                    atol=1e-6 * np.std(maps[0]),
                )
        close_data(data)

    def test_pencil_polarization(self):
        # A one-node beam at the center on an IQU map, against bilinear weights
        # and the two-bearing transport of each pixel to the line of sight.
        data = create_satellite_data(self.comm, obs_time=2 * u.minute)
        nside = 64
        maps = self.random_map(nside, 3.0)
        beam = beam_from_directions([1.0, 0.0, 0.0], [1.0], [1.0])
        detpointing, weights = self.pointing("IQU")
        ops.SimRealSpaceConvolve(
            maps=list(maps),
            beam_file=self.write_beam("pencil_pol.fits", beam),
            det_data="conv",
            stokes_weights=weights,
        ).apply(data)
        weights.apply(data)
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                theta, phi, _ = qa.to_iso_angles(ob.detdata[detpointing.quats][det])
                iqu = interp_iqu(maps, theta, phi)
                w = ob.detdata[weights.weights][det]
                expected = sum(w[:, i] * iqu[i] for i in range(3))
                nt.assert_allclose(
                    ob.detdata["conv"][det], expected, rtol=0, atol=1e-10 * np.std(maps)
                )
        close_data(data)

    def test_gaussian_beam(self):
        # A symmetric Gaussian beam against the harmonic convolution of
        # healpy.smoothing, read at the line of sight.  This pins the sign of the
        # parallel transport.  The transport angle grows with the beam size and
        # the latitude, and the test scan stays below 22 degrees, so the beam is
        # wide: the bilinear interpolation leaves about 0.6% of the Q and U rms,
        # and a reversed transport about 13%.
        data = create_satellite_data(self.comm, obs_time=2 * u.minute)
        nside = 64
        fwhm = np.radians(10.0)
        sigma = fwhm / np.sqrt(8 * np.log(2))
        maps = self.random_map(nside, 5.0)

        # Grid the beam on equal steps in right ascension and declination, with the
        # cell solid angle cos(dec) in the weights.
        step = sigma / 4
        offsets = np.arange(-4 * sigma, 4 * sigma + step / 2, step)
        ra, dec = np.meshgrid(offsets, offsets)
        ra, dec = ra.ravel(), dec.ravel()
        keep = ra**2 + dec**2 <= (4 * sigma) ** 2
        ra, dec = ra[keep], dec[keep]
        directions = np.stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1
        )
        r2 = 2 * (1 - directions[:, 0])
        node_weights = np.exp(-r2 / (2 * sigma**2)) * np.cos(dec)
        node_weights /= np.sum(node_weights)
        beam = beam_from_directions(directions, node_weights, node_weights)

        detpointing, weights = self.pointing("IQU")
        ops.SimRealSpaceConvolve(
            maps=list(maps),
            beam_file=self.write_beam("gauss.fits", beam),
            det_data="conv",
            stokes_weights=weights,
        ).apply(data)
        weights.apply(data)

        smoothed = hp.smoothing(maps, fwhm=fwhm, pol=True)
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                theta, phi, _ = qa.to_iso_angles(ob.detdata[detpointing.quats][det])
                iqu = interp_iqu(smoothed, theta, phi)
                w = ob.detdata[weights.weights][det]
                expected = sum(w[:, i] * iqu[i] for i in range(3))
                nt.assert_allclose(
                    ob.detdata["conv"][det],
                    expected,
                    rtol=0,
                    atol=0.03 * np.std(smoothed[1:]),
                )
        close_data(data)

    def test_errors(self):
        data = create_satellite_data(self.comm, obs_time=1 * u.minute)
        nside = 16
        iqu = list(self.random_map(nside, 10.0))
        beam_I = self.write_beam("err_I.fits", beam_from_directions([1.0, 0, 0], [1.0]))
        beam_IP = self.write_beam(
            "err_IP.fits", beam_from_directions([1.0, 0, 0], [1.0], [1.0])
        )
        _, weights_I = self.pointing("I")
        _, weights_QU = self.pointing("QU")
        _, weights_IQU = self.pointing("IQU")
        _, weights_iau = self.pointing("IQU")
        weights_iau.IAU = True
        valid = dict(maps=iqu, beam_file=beam_IP, stokes_weights=weights_IQU)
        bad = [
            (dict(beam_file=None), RuntimeError, "'beam_file'"),
            (dict(stokes_weights=None), RuntimeError, "'stokes_weights'"),
            (dict(maps=None), RuntimeError, "exactly one"),
            (dict(file="unused.fits"), RuntimeError, "exactly one"),
            (dict(stokes_weights=weights_iau), RuntimeError, "IAU"),
            (dict(maps=iqu[:1]), RuntimeError, "components"),
            (dict(maps=iqu[:1], stokes_weights=weights_QU), RuntimeError, "components"),
            (dict(maps=iqu[:2], stokes_weights=weights_I), RuntimeError, "components"),
            (dict(beam_file=beam_I), ValueError, "BEAM_P"),
            (dict(beam_file=beam_I, stokes_weights=weights_QU), ValueError, "BEAM_P"),
        ]
        for change, error, message in bad:
            traits = dict(valid, **change)
            with self.assertRaisesRegex(error, message):
                ops.SimRealSpaceConvolve(det_data="conv", **traits).apply(data)
        close_data(data)

    def test_accumulate_view_mask(self):
        # The signal is added to existing data, only inside the view of the
        # detector pointing, and only for unflagged detectors.
        data = create_satellite_data(self.comm, obs_time=1 * u.minute)
        maps = self.random_map(16, 10.0)
        beam = beam_from_directions([1.0, 0.0, 0.0], [1.0])
        detpointing, weights = self.pointing("I")
        detpointing.view = "half"
        for ob in data.obs:
            half = ob.n_local_samples // 2
            ob.intervals["half"] = IntervalList(
                ob.shared[defaults.times], samplespans=[(0, half)]
            )
            ob.detdata.ensure("conv", create_units=u.K)
            ob.detdata["conv"][:] = 1.0
        convolve = ops.SimRealSpaceConvolve(
            maps=[maps[0]],
            beam_file=self.write_beam("accum.fits", beam),
            det_data="conv",
            stokes_weights=weights,
        )
        convolve.apply(data)
        convolve.apply(data)
        weights.apply(data)
        for ob in data.obs:
            half = ob.n_local_samples // 2
            good = ob.select_local_detectors(flagmask=defaults.det_mask_invalid)
            for det in ob.local_detectors:
                conv = ob.detdata["conv"][det]
                if det not in good:
                    nt.assert_array_equal(conv, 1.0)
                    continue
                theta, phi, _ = qa.to_iso_angles(
                    ob.detdata[detpointing.quats][det][:half]
                )
                expected = 1.0 + 2 * hp.get_interp_val(maps[0], theta, phi)
                nt.assert_allclose(
                    conv[:half], expected, rtol=0, atol=1e-12 * np.std(maps[0])
                )
                nt.assert_array_equal(conv[half:], 1.0)
        close_data(data)

    def test_polar_pointing(self):
        # The test observations stay at low latitudes, so the transport near the
        # poles is checked on the kernels directly, against the two-bearing
        # transport, within 1 degree of both poles.
        nside = 64
        maps = self.random_map(nside, 3.0)
        np.random.seed(2)
        n = 1000
        theta = np.radians(np.random.uniform(0.001, 1.0, n))
        theta[n // 2 :] = np.pi - theta[n // 2 :]
        phi = np.random.uniform(0, 2 * np.pi, n)
        psi = np.random.uniform(0, 2 * np.pi, n)
        quats = qa.from_iso_angles(theta, phi, psi).reshape((1, n, 4))
        expected = interp_iqu(maps, theta, phi)
        index = np.zeros(1, dtype=np.int32)
        times = np.arange(n, dtype=np.float64)
        intervals = IntervalList(times, samplespans=[(0, n)]).data
        for impl in (ImplementationType.NUMPY, ImplementationType.COMPILED):
            for i in range(3):
                # A unit weight on one Stokes component selects that component.
                weights = np.zeros((1, n, 3))
                weights[0, :, i] = 1.0
                result = np.zeros((1, n))
                real_space_convolve(
                    index,
                    quats,
                    index,
                    weights,
                    index,
                    result,
                    intervals,
                    nside,
                    maps,
                    np.array([ZAXIS]),
                    np.ones(1),
                    np.ones(1),
                    impl=impl,
                )
                nt.assert_allclose(
                    result[0], expected[i], rtol=0, atol=1e-10 * np.std(maps)
                )

    def test_modes(self):
        # The I and QU modes give the parts of the IQU signal, from a map with all
        # three components or with only the components they use.  The I and P
        # parts of the beam share a third of their nodes, so the IQU run skips the
        # polarization work on the I-only nodes, and the data have a half-wave
        # plate.
        data = create_satellite_data(self.comm, obs_time=1 * u.minute)
        maps = self.random_map(16, 10.0)
        xi, eta = np.random.normal(scale=0.02, size=(2, 75))
        beam = ops.RealSpaceBeam(
            (xi[:50], eta[:50], np.random.uniform(size=50)),
            (xi[25:], eta[25:], np.random.uniform(size=50)),
        )
        beam_file = self.write_beam("modes.fits", beam)
        runs = [
            ("iqu", "IQU", maps),
            ("i", "I", maps),
            ("i_map_i", "I", maps[:1]),
            ("qu", "QU", maps),
            ("qu_map_qu", "QU", maps[1:]),
        ]
        for key, mode, components in runs:
            # Stokes weights of different modes need their own detector data.
            _, weights = self.pointing(mode)
            weights.weights = f"weights_{key}"
            ops.SimRealSpaceConvolve(
                maps=list(components),
                beam_file=beam_file,
                det_data=key,
                stokes_weights=weights,
            ).apply(data)
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                tod = {key: ob.detdata[key][det] for key, _, _ in runs}
                scale = np.std(tod["iqu"])
                nt.assert_array_equal(tod["i_map_i"], tod["i"])
                nt.assert_array_equal(tod["qu_map_qu"], tod["qu"])
                nt.assert_allclose(
                    tod["i"] + tod["qu"], tod["iqu"], rtol=0, atol=1e-12 * scale
                )
                self.assertGreater(np.std(tod["qu"]), 1e-2 * scale)
        close_data(data)

    def test_compiled_numpy(self):
        # The compiled kernel matches the NumPy kernel on a beam with many nodes,
        # with a half-wave plate and a view that skips part of each observation.
        # The I and P parts of the beam share a third of their nodes, so both
        # kernels skip the polarization work on the I-only nodes.
        data = create_satellite_data(self.comm, obs_time=1 * u.minute)
        maps = self.random_map(32, 5.0)
        path = self.write_map("compiled.fits", maps)
        xi, eta = np.random.normal(scale=0.02, size=(2, 75))
        beam = ops.RealSpaceBeam(
            (xi[:50], eta[:50], np.random.uniform(size=50)),
            (xi[25:], eta[25:], np.random.uniform(size=50)),
        )
        beam_file = self.write_beam("compiled.fits", beam)
        detpointing, weights = self.pointing("IQU")
        detpointing.view = "skip"
        for ob in data.obs:
            n = ob.n_local_samples
            ob.intervals["skip"] = IntervalList(
                ob.shared[defaults.times], samplespans=[(0, n // 3), (n // 2, n)]
            )
        for key, impl in (
            ("numpy", ImplementationType.NUMPY),
            ("compiled", ImplementationType.COMPILED),
        ):
            ops.SimRealSpaceConvolve(
                file=path,
                beam_file=beam_file,
                det_data=key,
                stokes_weights=weights,
                kernel_implementation=impl,
            ).apply(data)
        for ob in data.obs:
            n = ob.n_local_samples
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                compiled = ob.detdata["compiled"][det]
                nt.assert_allclose(
                    compiled,
                    ob.detdata["numpy"][det],
                    rtol=0,
                    atol=1e-12 * np.std(maps),
                )
                nt.assert_array_equal(compiled[n // 3 : n // 2], 0.0)
        close_data(data)

    def test_pipeline_single(self):
        # A pipeline that runs one detector at a time calls exec once per detector,
        # with the map kept between calls, and gives the same result.
        data = create_satellite_data(self.comm, obs_time=1 * u.minute)
        maps = self.random_map(16, 10.0)
        path = self.write_map("pipeline.fits", maps)
        beam_file = self.write_beam(
            "pipeline.fits", beam_from_directions([1.0, 0.01, 0.0], [1.0], [1.0])
        )
        _, weights = self.pointing("IQU")
        for key, sets in (("direct", ["ALL"]), ("single", ["SINGLE"])):
            convolve = ops.SimRealSpaceConvolve(
                file=path, beam_file=beam_file, det_data=key, stokes_weights=weights
            )
            ops.Pipeline(operators=[convolve], detector_sets=sets).apply(data)
        for ob in data.obs:
            for det in ob.select_local_detectors(flagmask=defaults.det_mask_invalid):
                nt.assert_array_equal(
                    ob.detdata["single"][det], ob.detdata["direct"][det]
                )
        close_data(data)
