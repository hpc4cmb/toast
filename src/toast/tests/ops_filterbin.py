# Copyright (c) 2015-2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

import glob
import os
import sys

import healpy as hp
import numpy as np
import numpy.testing as nt
import scipy.sparse
from astropy import units as u
from astropy.table import Column
from ruamel.yaml import YAML

from toast import ObsMat

from .. import ops as ops
from .. import qarray as qa
from ..mpi import MPI, Comm
from ..noise import Noise
from ..observation import default_values as defaults
from ..pixels import PixelData, PixelDistribution
from ..pixels_io_healpix import read_healpix
from ..traits import trait_to_string
from ..vis import set_matplotlib_backend
from .helpers import (
    close_data, create_ground_data, create_outdir, create_satellite_data, fake_flags
)
from .mpi import MPITestCase

yaml = YAML()


class FilterBinTest(MPITestCase):
    def setUp(self):
        fixture_name = os.path.splitext(os.path.basename(__file__))[0]
        self.outdir = create_outdir(self.comm, subdir=fixture_name)
        self.nside = 64

    # Individual deproject_alm tests are commented out to save time but
    # can be useful if the "all" case starts to fail

    # def test_deproject_alm_gain(self):
    #     self._test_deproject_alm("alm_gain", modes=["gain"], tol=1e-6)

    # def test_deproject_alm_pointing(self):
    #     self._test_deproject_alm("alm_pointing", modes=["pointing"], tol=5e-3)

    # def test_deproject_alm_width(self):
    #     self._test_deproject_alm("alm_width", modes=["width"], tol=5e-2)

    # def test_deproject_alm_ellipticity(self):
    #     self._test_deproject_alm("alm_ellipticity", modes=["ellipticity"], tol=1e-1)

    def test_deproject_alm_all(self):
        self._test_deproject_alm(
            "alm_all", modes=["gain", "pointing", "width", "ellipticity"], tol=5e-2
    )

    def _test_deproject_alm(self, test_name, modes, tol):
        # Create a fake data set for testing.  We use satellite data
        # where the position angle across pixels varies all the time.
        fwhm = 1.0 * u.deg
        data = create_satellite_data(
            self.comm,
            fwhm=fwhm,
            hwp_rpm=None,
            flagged_pixels=False,
            flagged_obs=False,
            flagged_proc=True,
            pixel_per_process=4,
            width=1.00 * u.degree,
            obs_time=60 * u.minute,
            prec_period=5.0 * u.minute,
            spin_period=0.65 * u.minute,
            sample_rate=1.0 * u.Hz,
        )

        nside = 512
        lmax = 2 * nside

        # Supporting operators

        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=nside,
            detector_pointing=detpointing,
        )
        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=None,
            detector_pointing=detpointing,
        )

        # Create a sky map and a matching deprojection alm

        fname_alm = os.path.join(self.outdir, f"input_alm.{test_name}.fits")
        fname_map = os.path.join(self.outdir, f"input_map.{test_name}.fits")
        fname_deproject = os.path.join(self.outdir, f"deproject_alm.{test_name}.fits")
        if data.comm.world_rank == 0:
            if False:
                # Smooth sky
                ell = np.arange(lmax + 1, dtype=int)
                cl = np.zeros(lmax + 1, dtype=float)
                cl[1:] = ell[1:]**(-2.)  # Use a power-law spectrum as input
                alm = hp.synalm(cl, new=True)
            else:
                # Sky with point sources at regular locations
                nside_ps = nside * 2
                npix = 12 * nside_ps**2
                map_ps = np.zeros(npix)
                lon, lat = np.meshgrid(
                    np.arange(0, 360, 2),
                    np.arange(-90, 90, 2),
                )
                pix = hp.ang2pix(nside_ps, lon.ravel(), lat.ravel(), lonlat=True)
                map_ps[pix] = 1
                alm = hp.map2alm(map_ps, lmax=lmax)
            # Write the unsmoothed alm with zero polarization
            hp.write_alm(fname_alm, [alm, alm * 0, alm * 0])
            # Now smooth the alm with average FWHM
            bl = hp.gauss_beam(fwhm.to_value(u.rad), lmax=lmax, pol=False)
            alm = hp.smoothalm(alm, beam_window=bl)
            hp.write_alm(fname_deproject, [alm, alm * 0, alm * 0])
            # Make a map of the alm for reference
            m = hp.alm2map(alm, nside)
            hp.write_map(fname_map, m)

        if "pointing" in modes:
            # Perturb detector positions
            sigma_pointing = 0.01 * fwhm.to_value(u.rad)
            for ob in data.obs:
                fp = ob.telescope.focalplane
                for idet, det in enumerate(sorted(ob.select_local_detectors())):
                    quat = fp[det]["quat"]
                    theta, phi, psi = qa.to_iso_angles(quat)
                    dtheta = np.random.randn() * sigma_pointing
                    dphi = np.random.rand() * 2 * np.pi
                    perturb = qa.from_iso_angles(dtheta, dphi, 0)
                    newtheta, newphi, _ = qa.to_iso_angles(qa.mult(quat, perturb))
                    newquat = qa.from_iso_angles(newtheta, newphi, psi)
                    fp[det]["quat"] = newquat

        # Scan TOD from alm

        beamparams = {}
        for ob in data.obs:
            for idet, det in enumerate(sorted(ob.select_local_detectors())):
                key = f"name={det}"
                if key in beamparams:
                    # Already added
                    continue
                beamparams[key] = {}
                if "width" in modes:
                    beamparams[key]["fwhm"] = fwhm * (1 + np.random.randn() * 0.01)
                else:
                    beamparams[key]["fwhm"] = fwhm
                if "ellipticity" in modes:
                    beamparams[key]["ellipticity"] = np.abs(np.random.randn() * 0.01)
                    beamparams[key]["orientation"] = np.random.rand() * 2 * np.pi * u.rad

        ops.ScanAlm(
            file=fname_alm,
            detector_pointing=detpointing,
            stokes_weights=weights,
            fwhm=fwhm,
            det_data="signal",
            beamparams=beamparams,
            focalplane_keys="name",
        ).apply(data)

        if "gain" in modes:
            # Add gain fluctuations
            ops.GainScrambler(sigma=1e-2).apply(data)

        # Pairdifference

        ops.PairDifference(
            fpkeys=["pixel"], pair_name="{pixel}", in_place=True
        ).apply(data)

        # Make copies for comparison

        ops.Copy(detdata=[("signal", "input")]).apply(data)

        # Bin, deproject and bin again

        pairdiff_weights = ops.StokesWeightsPairDiff(
            detector_pointing=detpointing,
            mode="IQU",
            hwp_angle=None,
        )

        binner = ops.BinMap(
            pixel_pointing=pixels,
            stokes_weights=pairdiff_weights,
        )

        deproject_modes = []
        for mode in modes:
            if mode == "gain" or mode == "all":
                deproject_modes.append("gain")
            if mode == "pointing" or mode == "all":
                deproject_modes.append("x-position")
                deproject_modes.append("y-position")
            if mode == "width" or mode == "all":
                deproject_modes.append("width")
            if mode == "ellipticity" or mode == "all":
                deproject_modes.append("plus-ellipticity")
                deproject_modes.append("cross-ellipticity")

        ops.FilterBin(
            name="filterbin_deproject_alm",
            binning=binner,
            poly_filter_order=None,
            output_dir=self.outdir,
            write_binmap=True,
            write_map=True,
            write_hits=True,
            deproject_alm=fname_deproject,
            deproject_pattern="pairdiff_.*",
            deproject_modes=deproject_modes,
        ).apply(data)

        # Verify significant reduction in T->P leakage

        if data.comm.world_rank == 0:
            import matplotlib.pyplot as plt
            # Verify reduction in the filtered map RMS
            fname_binned = os.path.join(self.outdir, "filterbin_deproject_alm_unfiltered_map.fits")
            fname_filtered = os.path.join(self.outdir, "filterbin_deproject_alm_filtered_map.fits")
            binned = hp.read_map(fname_binned, None)
            filtered = hp.read_map(fname_filtered, None)
            # Figure out the center of the observed region
            nside = hp.get_nside(binned)
            good = binned[0] != 0
            bad = np.logical_not(good)
            pix = np.arange(binned[0].size)[good]
            lon, lat = hp.pix2ang(nside, pix, lonlat=True)
            lon0 = np.median(lon)
            lat0 = np.median(lat)
            args = {"rot" : [lon0, lat0], "xsize" : 800, "reso" : 2}
            nrow, ncol = 1, 3
            rms1 = np.std(binned[1:, good])
            rms2 = np.std(filtered[1:, good])
            fig = plt.figure(figsize=[4 * ncol, 6 * nrow])
            fig.suptitle(test_name)
            binned[binned == 0] = hp.UNSEEN
            filtered[filtered == 0] = hp.UNSEEN
            hp.gnomview(binned[0], sub=[nrow, ncol, 1], title="Binned T", **args)
            args["min"] = 0
            args["max"] = 3 * rms1
            pb = np.sqrt(binned[1]**2 + binned[2]**2)
            pb[bad] = hp.UNSEEN
            title = f"Binned P (RMS = {rms1:.2e})"
            hp.gnomview(pb, sub=[nrow, ncol, 2], title=title, **args)
            pf = np.sqrt(filtered[1]**2 + filtered[2]**2)
            pf[bad] = hp.UNSEEN
            title = f"Filtered P (RMS = {rms2:.2e}, {rms2/rms1*100:6.3f} %)"
            hp.gnomview(pf, sub=[nrow, ncol, 3], title=title, **args)
            fname_plot = os.path.join(self.outdir, f"{test_name}.png")
            fig.savefig(fname_plot)
            # print(f"Map RMS {rms1} : {rms2} : {rms2 / rms1}")
            assert rms2 < tol * rms1

        for ob in data.obs:
            dets = ob.detdata.detectors
            for det in dets:
                if det.startswith("pairsum_"):
                    continue
                orig = ob.detdata["input"][det]
                filtered = ob.detdata["signal"][det]
                rms1 = np.std(orig)
                rms2 = np.std(filtered)
                # print(f"{det} : {rms1} : {rms2} : {rms2 / rms1}")
                assert rms2 < tol * rms1

        close_data(data)

    # Individual deproject_map tests are commented out to save time but
    # can be useful if the "all" case starts to fail

    def test_deproject_map_gain(self):
        self._test_deproject_map("map_gain", modes=["gain"], tol=2e-1)

    def test_deproject_map_pointing(self):
        self._test_deproject_map("map_pointing", modes=["pointing"], tol=2e-1)

    def test_deproject_map_width(self):
        self._test_deproject_map("map_width", modes=["width"], tol=2e-1)

    def test_deproject_map_ellipticity(self):
        self._test_deproject_map("map_ellipticity", modes=["ellipticity"], tol=3e-1)

    def test_deproject_map_all(self):
        self._test_deproject_map(
            "map_all", modes=["gain", "pointing", "width", "ellipticity"], tol=5e-1
        )

    def _test_deproject_map(self, test_name, modes, tol):
        # Create a fake data set for testing.  We use satellite data
        # where the position angle across pixels varies all the time.
        fwhm = 1.0 * u.deg
        data = create_satellite_data(
            self.comm,
            fwhm=fwhm,
            hwp_rpm=None,
            flagged_pixels=False,
            flagged_obs=False,
            flagged_proc=True,
            pixel_per_process=4,
            width=1.00 * u.degree,
            obs_time=60 * u.minute,
            prec_period=5.0 * u.minute,
            spin_period=0.65 * u.minute,
            sample_rate=1.0 * u.Hz,
        )

        nside = 512
        lmax = 2 * nside

        # Supporting operators

        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=nside,
            detector_pointing=detpointing,
        )
        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=None,
            detector_pointing=detpointing,
        )

        # Create a sky map and a matching deprojection map

        fname_alm = os.path.join(self.outdir, f"input_alm.{test_name}.fits")
        fname_map = os.path.join(self.outdir, f"input_map.{test_name}.fits")
        fname_deproject = os.path.join(self.outdir, f"deproject_map.{test_name}.fits")
        if data.comm.world_rank == 0:
            ell = np.arange(lmax + 1, dtype=int)
            if False:
                # Smooth sky
                cl = np.zeros(lmax + 1, dtype=float)
                cl[1:] = ell[1:]**(-2.)  # Use a power-law spectrum as input
                alm = hp.synalm(cl, new=True)
            else:
                # Sky with point sources at regular locations
                nside_ps = nside * 2
                npix = 12 * nside_ps**2
                map_ps = np.zeros(npix)
                lon, lat = np.meshgrid(
                    # np.linspace(0, 360, 100),
                    # np.linspace(-90, 90, 100),
                    np.arange(0, 360, 2),
                    np.arange(-90, 90, 2),
                )
                pix = hp.ang2pix(nside_ps, lon.ravel(), lat.ravel(), lonlat=True)
                map_ps[pix] = 1
                alm = hp.map2alm(map_ps, lmax=lmax)
            # Write the unsmoothed alm with zero polarization
            hp.write_alm(fname_alm, [alm, alm * 0, alm * 0])
            # Now smooth the alm with average FWHM and derive deprojection maps
            bl = hp.gauss_beam(fwhm.to_value(u.rad), lmax=lmax, pol=False)
            blcut = np.isfinite(bl)  # bl > 1e-3
            alm = hp.smoothalm(alm, beam_window=bl * blcut) # fwhm=fwhm.to_value(u.rad))
            m, dtheta, dphi = hp.alm2map_der1(alm, nside)
            alm_dtheta = hp.map2alm(dtheta, lmax=lmax)
            alm_dphi = hp.map2alm(dphi, lmax=lmax)
            # cut out the small noisy scales in the derivative maps
            alm_dtheta = hp.smoothalm(alm_dtheta, beam_window=blcut)
            alm_dphi = hp.smoothalm(alm_dphi, beam_window=blcut)
            _, dtheta_dtheta, dphi_dtheta = hp.alm2map_der1(alm_dtheta, nside)
            _, dtheta_dphi, dphi_dphi = hp.alm2map_der1(alm_dphi, nside)
            # Average the mixed term to reduce numerical noise
            dtheta_dphi = 0.5 * (dtheta_dphi + dphi_dtheta)
            # Write the IQU input map with zero polarization
            input_map = [m, m * 0, m * 0]
            hp.write_map(fname_map, input_map, dtype=np.float32)
            # Write the deprojection map. The column order matches output
            # from the synfast executable
            deproject_map = [m, dtheta, dphi, dtheta_dtheta, dtheta_dphi, dphi_dphi]
            names = ["T", "d_theta", "d_phi", "d2_theta", "d_theta_d_phi", "d2_phi"]
            hp.write_map(
                fname_deproject, deproject_map, column_names=names, dtype=np.float32
            )
            # Make plots of the power spectra
            import matplotlib.pyplot as plt
            cl = [hp.anafast(deproject_map[i], lmax=lmax) for i in range(6)]
            nrow, ncol = 2, 3
            fig = plt.figure(figsize=[ncol * 6, nrow * 4])
            fig.suptitle("Deprojection map power spectra")
            for i, name in enumerate(names):
                ax = fig.add_subplot(nrow, ncol, 1 + i)
                ax.loglog(ell[2:], cl[i][2:])
                ax.set_title(name)
                ax.set_xlabel(r"Multipole, $\ell$")
                ax.set_ylabel(r"C$_\ell$")
            fig.tight_layout()
            fname_plot = os.path.join(self.outdir, f"deproject_cl.{test_name}.png")
            fig.savefig(fname_plot)

        if "pointing" in modes:
            # Perturb detector positions
            sigma_pointing = 0.01 * fwhm.to_value(u.rad)
            for ob in data.obs:
                fp = ob.telescope.focalplane
                for idet, det in enumerate(sorted(ob.select_local_detectors())):
                    quat = fp[det]["quat"]
                    theta, phi, psi = qa.to_iso_angles(quat)
                    dtheta = np.random.randn() * sigma_pointing
                    dphi = np.random.rand() * 2 * np.pi
                    perturb = qa.from_iso_angles(dtheta, dphi, 0)
                    newtheta, newphi, _ = qa.to_iso_angles(qa.mult(quat, perturb))
                    newquat = qa.from_iso_angles(newtheta, newphi, psi)
                    fp[det]["quat"] = newquat

        # Scan TOD from alm

        beamparams = {}
        for ob in data.obs:
            for idet, det in enumerate(sorted(ob.select_local_detectors())):
                key = f"name={det}"
                if key in beamparams:
                    # Already added
                    continue
                beamparams[key] = {}
                if "width" in modes:
                    beamparams[key]["fwhm"] = fwhm * (1 + np.random.randn() * 0.01)
                else:
                    beamparams[key]["fwhm"] = fwhm
                if "ellipticity" in modes:
                    beamparams[key]["ellipticity"] = np.abs(np.random.randn() * 0.01)
                    beamparams[key]["orientation"] = np.random.rand() * 2 * np.pi * u.rad

        ops.ScanAlm(
            file=fname_alm,
            detector_pointing=detpointing,
            stokes_weights=weights,
            fwhm=fwhm,
            det_data="signal",
            beamparams=beamparams,
            focalplane_keys="name",
        ).apply(data)

        if "gain" in modes:
            # Add gain fluctuations
            ops.GainScrambler(sigma=1e-2).apply(data)

        # Pairdifference

        ops.PairDifference(
            fpkeys=["pixel"], pair_name="{pixel}", in_place=True
        ).apply(data)

        # Make copies for comparison

        ops.Copy(detdata=[("signal", "input")]).apply(data)

        # Bin, deproject and bin again

        pairdiff_weights = ops.StokesWeightsPairDiff(
            detector_pointing=detpointing,
            mode="IQU",
            hwp_angle=None,
        )

        binner = ops.BinMap(
            pixel_pointing=pixels,
            stokes_weights=pairdiff_weights,
        )

        deproject_modes = []
        for mode in modes:
            if mode == "gain" or mode == "all":
                deproject_modes.append("gain")
            if mode == "pointing" or mode == "all":
                deproject_modes.append("x-position")
                deproject_modes.append("y-position")
            if mode == "width" or mode == "all":
                deproject_modes.append("width")
            if mode == "ellipticity" or mode == "all":
                deproject_modes.append("plus-ellipticity")
                deproject_modes.append("cross-ellipticity")

        ops.FilterBin(
            name="filterbin_deproject_map",
            binning=binner,
            poly_filter_order=None,
            output_dir=self.outdir,
            write_binmap=True,
            write_map=True,
            write_hits=True,
            deproject_map=fname_deproject,
            deproject_pattern="pairdiff_.*",
            deproject_modes=deproject_modes,
        ).apply(data)

        # Verify significant reduction in T->P leakage

        if data.comm.world_rank == 0:
            import matplotlib.pyplot as plt
            # Verify reduction in the filtered map RMS
            fname_binned = os.path.join(self.outdir, "filterbin_deproject_map_unfiltered_map.fits")
            fname_filtered = os.path.join(self.outdir, "filterbin_deproject_map_filtered_map.fits")
            binned = hp.read_map(fname_binned, None)
            filtered = hp.read_map(fname_filtered, None)
            # Figure out the center of the observed region
            nside = hp.get_nside(binned)
            good = binned[0] != 0
            bad = np.logical_not(good)
            pix = np.arange(binned[0].size)[good]
            lon, lat = hp.pix2ang(nside, pix, lonlat=True)
            lon0 = np.median(lon)
            lat0 = np.median(lat)
            args = {"rot" : [lon0, lat0], "xsize" : 800, "reso" : 2}
            nrow, ncol = 1, 3
            rms1 = np.std(binned[1:, good])
            rms2 = np.std(filtered[1:, good])
            fig = plt.figure(figsize=[4 * ncol, 6 * nrow])
            fig.suptitle(test_name)
            binned[binned == 0] = hp.UNSEEN
            filtered[filtered == 0] = hp.UNSEEN
            hp.gnomview(binned[0], sub=[nrow, ncol, 1], title="Binned T", **args)
            args["min"] = 0
            args["max"] = 3 * rms1
            pb = np.sqrt(binned[1]**2 + binned[2]**2)
            pb[bad] = hp.UNSEEN
            title = f"Binned P (RMS = {rms1:.2e})"
            hp.gnomview(pb, sub=[nrow, ncol, 2], title=title, **args)
            pf = np.sqrt(filtered[1]**2 + filtered[2]**2)
            pf[bad] = hp.UNSEEN
            title = f"Filtered P (RMS = {rms2:.2e}, {rms2/rms1*100:6.3f} %)"
            hp.gnomview(pf, sub=[nrow, ncol, 3], title=title, **args)
            fname_plot = os.path.join(self.outdir, f"{test_name}.png")
            fig.savefig(fname_plot)
            print(f"Map RMS {rms1} : {rms2} : {rms2 / rms1}")
            assert rms2 < tol * rms1

        for ob in data.obs:
            dets = ob.detdata.detectors
            for det in dets:
                if det.startswith("pairsum_"):
                    continue
                orig = ob.detdata["input"][det]
                filtered = ob.detdata["signal"][det]
                rms1 = np.std(orig)
                rms2 = np.std(filtered)
                print(f"{det} : {rms1} : {rms2} : {rms2 / rms1}")
                assert rms2 < tol * rms1

        close_data(data)

    def test_extend_turnaround(self):
        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, turnarounds_invalid=True, schedule_hours=1)

        nside = 256

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
        )
        weights = ops.StokesWeights(
            mode="I",  # "IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        # Simulate noise from this model
        sim_noise = ops.SimNoise(noise_model="noise_model", out=defaults.det_data)
        sim_noise.apply(data)

        # Add a strong gradient that should be filtered out completely
        for obs in data.obs:
            grad = np.arange(obs.n_local_samples)
            for det in obs.local_detectors:
                obs.detdata[defaults.det_data][det] += grad

        # Make fake flags
        fake_flags(data)

        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=sim_noise.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_invalid,
        )

        # Copy the signal
        ops.Copy(
            shared=[(defaults.shared_flags, "shared_flags_copy")],
            detdata=[
                (defaults.det_data, "signal_copy"),
                (defaults.det_flags, "det_flags_copy"),
            ],
        ).apply(data)

        name = "filterbin_turnaround_ref"
        filterbin_ref = ops.FilterBin(
            name=name,
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            poly_filter_view="scanning",
            poly_filter_order=1,
            output_dir=self.outdir,
            write_binmap=True,
            write_map=True,
            write_hits=True,
            write_hdf5=True,
        )
        filterbin_ref.apply(data)

        name = "filterbin_turnaround"
        filterbin = ops.FilterBin(
            name=name,
            det_data="signal_copy",
            det_flags="det_flags_copy",
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags="shared_flags_copy",
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            poly_filter_view="scanning",
            poly_filter_order=1,
            poly_filter_view_crop_start=1,
            poly_filter_view_crop_end=1,
            output_dir=self.outdir,
            write_binmap=True,
            write_map=True,
            write_hits=True,
            write_hdf5=True,
        )
        filterbin.apply(data)

        if data.comm.world_rank == 0:
            # Check that the number of hits drops

            fname_hits_ref = os.path.join(
                self.outdir, f"{filterbin_ref.name}_filtered_hits.h5"
            )
            fname_hits = os.path.join(
                self.outdir, f"{filterbin.name}_filtered_hits.h5"
            )
            hits_ref = read_healpix(fname_hits_ref)
            hits = read_healpix(fname_hits)

            assert np.sum(hits) < 0.9 * np.sum(hits_ref)

            # Check that filtering is still effective

            fname_binned = os.path.join(
                self.outdir, f"{filterbin.name}_unfiltered_map.h5"
            )
            fname_filtered = os.path.join(
                self.outdir, f"{filterbin.name}_filtered_map.h5"
            )
            binned = np.atleast_2d(read_healpix(fname_binned, None))
            filtered = np.atleast_2d(read_healpix(fname_filtered, None))

            good = binned != 0
            rms1 = np.std(binned[good])
            rms2 = np.std(filtered[good])

            assert rms2 < 1e-3 * rms1

        close_data(data)

    def test_filterbin_with_config(self):
        if "CIBUILDWHEEL" in os.environ:
            print(f"WARNING:  Skipping test_filterbin_with_config during wheel tests")
            return
        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, turnarounds_invalid=True, schedule_hours=1)

        nside = 256

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
        )
        weights = ops.StokesWeights(
            mode="I",  # "IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        # Simulate noise from this model
        sim_noise = ops.SimNoise(noise_model="noise_model", out=defaults.det_data)
        sim_noise.apply(data)

        # Add a strong gradient that should be filtered out completely
        for obs in data.obs:
            grad = np.arange(obs.n_local_samples)
            for det in obs.local_detectors:
                obs.detdata[defaults.det_data][det] += grad

        # Make fake flags
        fake_flags(data)

        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=sim_noise.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_invalid,
        )

        # Create and save filter configuration
        config = {}
        for obs in data.obs:
            config[obs.name] = {
                "poly_filter_order": "1",
                "poly_filter_view": "scanning",
                "ground_filter_bin_width": trait_to_string(1 * u.deg),
                "ground_filter_order": None,
            }
        if data.comm.comm_world is not None:
            all_configs = data.comm.comm_world.gather(config)
        else:
            all_configs = [config]
        fname_config = f"{self.outdir}/filter_config.yaml"
        if data.comm.comm_world is None or data.comm.comm_world.rank == 0:
            for c in all_configs:
                config.update(c)
            with open(fname_config, "w") as f:
                yaml.dump(config, f)

        name = "filterbin_config"
        filterbin = ops.FilterBin(
            name=name,
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            filter_config_file=fname_config,
            output_dir=self.outdir,
            write_binmap=True,
            write_hdf5=True,
        )
        filterbin.apply(data)

        close_data(data)

    def _test_filterbin(self, ground_order=None, ground_bin_width=None):
        if "CIBUILDWHEEL" in os.environ:
            print(f"WARNING:  Skipping test_filterbin during wheel tests")
            return
        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, turnarounds_invalid=True, schedule_hours=1)

        nside = 256

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
        )
        weights = ops.StokesWeights(
            mode="I",  # "IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        # Simulate noise from this model
        sim_noise = ops.SimNoise(noise_model="noise_model", out=defaults.det_data)
        sim_noise.apply(data)

        # Add a strong gradient that should be filtered out completely
        for obs in data.obs:
            grad = np.arange(obs.n_local_samples)
            for det in obs.local_detectors:
                obs.detdata[defaults.det_data][det] += grad

        # Make fake flags
        fake_flags(data)

        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=sim_noise.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_invalid,
        )

        name = "filterbin"
        if ground_order is not None:
            name += "_ground_poly"
        if ground_bin_width is not None:
            name += "_ground_binned"
        filterbin = ops.FilterBin(
            name=name,
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            hwp_filter_order=4,
            ground_filter_order=ground_order,
            ground_filter_bin_width=ground_bin_width,
            ground_template_time_step=600,
            split_ground_template=True,
            poly_filter_order=2,
            output_dir=self.outdir,
            write_binmap=True,
            write_hdf5=True,
            amplitude_dir=self.outdir,
            n_save_templates=4,
        )
        filterbin.apply(data)

        # Confirm that the filtered map has less noise than the unfiltered map

        if data.comm.world_rank == 0:
            if sys.platform.lower() == "darwin":
                print(f"WARNING:  Skipping test_filterbin plots on MacOS")
            else:
                import matplotlib.pyplot as plt

                rot = [43, -42]
                reso = 4
                fig = plt.figure(figsize=[18, 12])
                cmap = "coolwarm"

                fname_binned = os.path.join(
                    self.outdir, f"{filterbin.name}_unfiltered_map.h5"
                )
                fname_filtered = os.path.join(
                    self.outdir, f"{filterbin.name}_filtered_map.h5"
                )

                binned = np.atleast_2d(read_healpix(fname_binned, None))
                filtered = np.atleast_2d(read_healpix(fname_filtered, None))

                good = binned != 0
                rms1 = np.std(binned[good])
                rms2 = np.std(filtered[good])

                nrow, ncol = 2, 2
                for m in binned, filtered:
                    m[m == 0] = hp.UNSEEN
                args = {"rot": rot, "reso": reso, "cmap": cmap}
                hp.gnomview(
                    binned[0],
                    sub=[nrow, ncol, 1],
                    title=f"Binned map : {rms1}",
                    **args,
                )
                hp.gnomview(
                    filtered[0],
                    sub=[nrow, ncol, 2],
                    title=f"Filtered map : {rms2}",
                    **args,
                )

                fname = os.path.join(self.outdir, filterbin.name + ".png")
                fig.savefig(fname)
                check = rms2 < 1e-4 * rms1
                if not check:
                    print(f"rms2 = {rms2}, rms1 = {rms1}")
                self.assertTrue(check)

        close_data(data)

    def test_filterbin_ground_binned(self):
        self._test_filterbin(ground_bin_width=1.0 * u.deg)

    def test_filterbin_ground_poly(self):
        self._test_filterbin(ground_order=5)

    def plot_obsmatrix_result(
        self, suffix, input_map_file, obsmat_file, name, nest, filtered=None
    ):
        import matplotlib.pyplot as plt

        rot = [42, -42]
        reso = 4
        fig = plt.figure(figsize=[18, 12])
        cmap = "coolwarm"

        obs_matrix = ObsMat(obsmat_file)

        input_map = hp.read_map(input_map_file, None, nest=nest)

        fname_filtered = os.path.join(self.outdir, f"{name}_filtered_map.fits")
        if filtered is None:
            filtered = hp.read_map(fname_filtered, None, nest=nest)

        test_map = obs_matrix.apply(input_map)

        good = filtered[0] != 0

        nrow, ncol = 2, 2
        args = {"rot": rot, "reso": reso, "cmap": cmap, "nest": nest}

        diffmap = test_map - filtered
        diffmap[filtered == 0] = hp.UNSEEN
        filtered[filtered == 0] = hp.UNSEEN
        test_map[test_map == 0] = hp.UNSEEN
        hp.gnomview(filtered[0], sub=[nrow, ncol, 1], title="Filtered map", **args)
        hp.gnomview(
            test_map[0], sub=[nrow, ncol, 2], title="Input x obs.matrix", **args
        )
        hp.gnomview(input_map[0], sub=[nrow, ncol, 3], title="Input map", **args)
        hp.gnomview(diffmap[0], sub=[nrow, ncol, 4], title="Difference", **args)
        fname = os.path.join(self.outdir, f"obs_matrix_{suffix}.png")
        fig.savefig(fname)

        for i in range(3):
            rms1 = np.std(filtered[i][good])
            rms2 = np.std((filtered - test_map)[i][good])
            if rms2 >= 1e-5 * rms1:
                msg = f"rms1 (filtered) = {rms1}, rms2 (filtered - test) = {rms2},"
                msg += f" rms2/rms1 = {rms2 / rms1}"
                print(msg)
            self.assertTrue(rms2 < 1e-5 * rms1)

    def test_filterbin_obsmatrix(self):
        if sys.platform.lower() == "darwin":
            print(f"WARNING:  Skipping test_filterbin_obsmatrix on MacOS")
            return
        if "CIBUILDWHEEL" in os.environ:
            print(f"WARNING:  Skipping test_filterbin_obsmatrix during wheel tests")
            return

        # Create a fake ground data set for testing
        data = create_ground_data(
            self.comm, sample_rate=1 * u.Hz, pixel_per_process=4, schedule_hours=1
        )

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=self.nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
        )
        pixels.apply(data)

        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )
        weights.apply(data)

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        input_map_file = os.path.join(self.outdir, "input_map.fits")
        if not os.path.exists(input_map_file):
            if data.comm.world_rank == 0:
                lmax = 3 * self.nside
                cls = np.ones(4 * (lmax + 1)).reshape(4, -1)
                fwhm = np.radians(10)
                input_map = hp.synfast(
                    cls, self.nside, lmax=lmax, fwhm=fwhm, verbose=False
                )
                if pixels.nest:
                    input_map = hp.reorder(input_map, r2n=True)
                hp.write_map(
                    input_map_file, input_map, nest=pixels.nest, column_units="K"
                )

        if data.comm.comm_world is not None:
            data.comm.comm_world.Barrier()

        # Scan map into timestreams
        scan_hpix = ops.ScanHealpixMap(
            file=input_map_file,
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
        )
        scan_hpix.apply(data)

        # Configure and apply the filterbin operator
        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_invalid,
        )

        filterbin = ops.FilterBin(
            name="filterbin",
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            ground_filter_order=5,
            split_ground_template=True,
            poly_filter_order=2,
            output_dir=self.outdir,
            write_obs_matrix=True,
        )
        filterbin.apply(data)

        if data.comm.world_rank == 0:
            rootname = os.path.join(self.outdir, f"{filterbin.name}_obs_matrix")
            fname_matrix = ops.combine_observation_matrix(rootname)
            self.plot_obsmatrix_result(
                "test", input_map_file, fname_matrix, filterbin.name, pixels.nest
            )

        close_data(data)

    def test_filterbin_obsmatrix_flags(self):
        if sys.platform.lower() == "darwin":
            print(f"WARNING:  Skipping test_filterbin_obsmatrix_flags on MacOS")
            return
        if "CIBUILDWHEEL" in os.environ:
            print(
                f"WARNING:  Skipping test_filterbin_obsmatrix_flags during wheel tests"
            )
            return

        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, sample_rate=1 * u.Hz, schedule_hours=1)

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=self.nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
            # view="scanning",
        )
        pixels.apply(data)
        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )
        weights.apply(data)

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        # Make fake flags
        fake_flags(data)

        input_map_file = os.path.join(self.outdir, "input_map2.fits")
        if data.comm.world_rank == 0:
            lmax = 3 * self.nside
            cls = np.ones(4 * (lmax + 1)).reshape(4, -1)
            fwhm = np.radians(10)
            input_map = hp.synfast(cls, self.nside, lmax=lmax, fwhm=fwhm, verbose=False)
            if pixels.nest:
                input_map = hp.reorder(input_map, r2n=True)
            hp.write_map(input_map_file, input_map, nest=pixels.nest, column_units="K")

        # Scan map into timestreams
        scan_hpix = ops.ScanHealpixMap(
            file=input_map_file,
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
        )
        scan_hpix.apply(data)

        # Configure and apply the filterbin operator that
        # *does not* check the detector flags
        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=255,
        )

        filterbin = ops.FilterBin(
            name="filterbin_flagged",
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            ground_filter_order=5,
            split_ground_template=True,
            poly_filter_order=2,
            output_dir=self.outdir,
            write_obs_matrix=True,
        )
        filterbin.apply(data)

        if data.comm.world_rank == 0:
            rootname = os.path.join(self.outdir, f"{filterbin.name}_obs_matrix")
            fname_matrix = ops.combine_observation_matrix(rootname)
            self.plot_obsmatrix_result(
                "flagged_test",
                input_map_file,
                fname_matrix,
                filterbin.name,
                pixels.nest,
            )

        close_data(data)

    def test_filterbin_obsmatrix_cached(self):
        if sys.platform.lower() == "darwin":
            print(f"WARNING:  Skipping test_filterbin_obsmatrix_cached on MacOS")
            return
        if "CIBUILDWHEEL" in os.environ:
            print(
                f"WARNING:  Skipping test_filterbin_obsmatrix_cached during wheel tests"
            )
            return

        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, sample_rate=1 * u.Hz, schedule_hours=1)

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple()
        pixels = ops.PixelsHealpix(
            nside=self.nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
            # view="scanning",
        )
        pixels.apply(data)
        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )
        weights.apply(data)

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        input_map_file = os.path.join(self.outdir, "input_map3.fits")
        if data.comm.world_rank == 0:
            lmax = 3 * self.nside
            cls = np.ones(4 * (lmax + 1)).reshape(4, -1)
            fwhm = np.radians(10)
            input_map = hp.synfast(cls, self.nside, lmax=lmax, fwhm=fwhm, verbose=False)
            if pixels.nest:
                input_map = hp.reorder(input_map, r2n=True)
            hp.write_map(input_map_file, input_map, nest=pixels.nest, column_units="K")

        # Scan map into timestreams
        scan_hpix = ops.ScanHealpixMap(
            file=input_map_file,
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
        )
        scan_hpix.apply(data)

        # Copy the signal
        ops.Copy(
            shared=[(defaults.shared_flags, "shared_flags_copy")],
            detdata=[
                (defaults.det_data, "signal_copy"),
                (defaults.det_flags, "det_flags_copy"),
            ],
        ).apply(data)

        # Configure and apply the filterbin operator
        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_invalid,
        )

        filterbin = ops.FilterBin(
            name="filterbin",
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=defaults.det_mask_nonscience,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            ground_filter_order=5,
            split_ground_template=True,
            poly_filter_order=2,
            output_dir=self.outdir,
            write_obs_matrix=True,
            cache_dir=os.path.join(self.outdir, "cache"),
        )

        # Run filterbin twice and confirm that we get the
        # same observation matrix.  The second run uses cached
        # accumulants.

        filterbin.name = "cached_run_1"
        filterbin.apply(data)

        filterbin.name = "cached_run_2"
        # First run changed the flags to reject samples that failed to
        # filter.  Running against the modified flags would change
        # the result.
        filterbin.det_data = "signal_copy"
        binning.det_flags = "det_flags_copy"
        binning.shared_flags = "shared_flags_copy"
        filterbin.det_flags = "det_flags_copy"
        filterbin.shared_flags = "shared_flags_copy"
        filterbin.apply(data)

        if data.comm.world_rank == 0:
            import matplotlib.pyplot as plt

            rot = [42, -42]
            reso = 4
            fig = plt.figure(figsize=[18, 12])
            cmap = "coolwarm"
            nest = pixels.nest

            rootname = os.path.join(self.outdir, f"cached_run_1_obs_matrix")
            fname_matrix = ops.combine_observation_matrix(rootname)
            obs_matrix1 = ObsMat(fname_matrix)

            rootname = os.path.join(self.outdir, f"cached_run_2_obs_matrix")
            fname_matrix = ops.combine_observation_matrix(rootname)
            obs_matrix2 = ObsMat(fname_matrix)

            # Comparing the matrices fails with MPI for some reason
            # assert np.allclose(obs_matrix1.data, obs_matrix2.data)

            input_map = hp.read_map(input_map_file, None, nest=nest)

            fname_filtered = os.path.join(self.outdir, "cached_run_1_filtered_map.fits")
            filtered1 = hp.read_map(fname_filtered, None, nest=nest)

            fname_filtered = os.path.join(self.outdir, "cached_run_2_filtered_map.fits")
            filtered2 = hp.read_map(fname_filtered, None, nest=nest)

            test_map1 = obs_matrix1.apply(input_map)

            test_map2 = obs_matrix2.apply(input_map)

            nrow, ncol = 3, 3
            args = {"rot": rot, "reso": reso, "cmap": cmap, "nest": nest}

            filtered1[filtered1 == 0] = hp.UNSEEN
            filtered2[filtered2 == 0] = hp.UNSEEN
            test_map1[test_map1 == 0] = hp.UNSEEN
            test_map2[test_map2 == 0] = hp.UNSEEN
            hp.gnomview(
                filtered1[0],
                sub=[nrow, ncol, 1],
                title="Filtered map (no cache)",
                **args,
            )
            hp.gnomview(
                filtered2[0],
                sub=[nrow, ncol, 2],
                title="Filtered map (with cache)",
                **args,
            )
            diffmap = filtered1 - filtered2
            diffmap[diffmap == 0] = hp.UNSEEN
            hp.gnomview(diffmap[0], sub=[nrow, ncol, 3], title="Difference", **args)
            hp.gnomview(
                test_map1[0], sub=[nrow, ncol, 4], title="Input x obs.matrix", **args
            )
            hp.gnomview(
                test_map2[0], sub=[nrow, ncol, 5], title="Input x obs.matrix", **args
            )
            diffmap = test_map1 - test_map2
            diffmap[diffmap == 0] = hp.UNSEEN
            hp.gnomview(diffmap[0], sub=[nrow, ncol, 6], title="Difference", **args)
            diffmap = test_map1 - filtered1
            diffmap[diffmap == 0] = hp.UNSEEN
            hp.gnomview(diffmap[0], sub=[nrow, ncol, 7], title="Difference", **args)
            diffmap = test_map2 - filtered2
            diffmap[diffmap == 0] = hp.UNSEEN
            hp.gnomview(diffmap[0], sub=[nrow, ncol, 8], title="Difference", **args)
            fname = os.path.join(self.outdir, "obs_matrix_cached_test.png")
            fig.savefig(fname)

            for filtered, test_map in [(filtered1, test_map1), (filtered2, test_map2)]:
                good = filtered[0] != 0
                for i in range(3):
                    rms1 = np.std(filtered[i][good])
                    rms2 = np.std((filtered - test_map)[i][good])
                    if rms2 > 1e-5 * rms1:
                        print(f"rms2 = {rms2}, rms1 = {rms1}")
                    assert rms2 < 1e-5 * rms1

        close_data(data)

    def test_filterbin_obsmatrix_noiseweighted(self):
        if sys.platform.lower() == "darwin":
            print(f"WARNING:  Skipping test_filterbin_obsmatrix_noiseweighted on MacOS")
            return
        if "CIBUILDWHEEL" in os.environ:
            print(
                f"WARNING:  Skipping test_filterbin_obsmatrix_noiseweighted during wheel tests"
            )
            return

        # Create a fake ground data set for testing
        data = create_ground_data(self.comm, sample_rate=1 * u.Hz)

        # Create some detector pointing matrices
        detpointing = ops.PointingDetectorSimple(shared_flag_mask=0, schedule_hours=1)
        pixels = ops.PixelsHealpix(
            nside=self.nside,
            create_dist="pixel_dist",
            detector_pointing=detpointing,
            # view="scanning",
        )
        pixels.apply(data)
        weights = ops.StokesWeights(
            mode="IQU",
            hwp_angle=defaults.hwp_angle,
            detector_pointing=detpointing,
        )
        weights.apply(data)

        # Create an uncorrelated noise model from focalplane detector properties
        default_model = ops.DefaultNoiseModel(noise_model="noise_model")
        default_model.apply(data)

        input_map_file = os.path.join(self.outdir, "input_map4.fits")
        if data.comm.world_rank == 0:
            lmax = 3 * self.nside
            cls = np.ones(4 * (lmax + 1)).reshape(4, -1)
            fwhm = np.radians(10)
            input_map = hp.synfast(cls, self.nside, lmax=lmax, fwhm=fwhm, verbose=False)
            if pixels.nest:
                input_map = hp.reorder(input_map, r2n=True)
            hp.write_map(input_map_file, input_map, nest=pixels.nest, column_units="K")

        # Scan map into timestreams
        scan_hpix = ops.ScanHealpixMap(
            file=input_map_file,
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
        )
        scan_hpix.apply(data)

        # Copy the signal and flags so we can run twice against the same
        # inputs.  Filtering may change the flags since it discards
        # samples that fail to filter.
        ops.Copy(
            shared=[(defaults.shared_flags, "shared_flags_copy")],
            detdata=[
                (defaults.det_data, "signal_copy"),
                (defaults.det_flags, "det_flags_copy"),
            ],
        ).apply(data)

        # Configure and apply the filterbin operator
        binning = ops.BinMap(
            pixel_dist="pixel_dist",
            covariance="covariance",
            det_data=defaults.det_data,
            pixel_pointing=pixels,
            stokes_weights=weights,
            noise_model=default_model.noise_model,
            sync_type="allreduce",
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            det_flags=defaults.det_flags,
            det_flag_mask=255,
        )

        filterbin = ops.FilterBin(
            name="filterbin",
            det_data=defaults.det_data,
            det_flags=defaults.det_flags,
            det_flag_mask=255,
            shared_flags=defaults.shared_flags,
            shared_flag_mask=defaults.shared_mask_nonscience,
            binning=binning,
            ground_filter_order=5,
            split_ground_template=True,
            poly_filter_order=2,
            output_dir=self.outdir,
            write_invcov=True,
            write_obs_matrix=True,
            poly_filter_view="scanning",
        )

        # Build the observation matrix twice, first in a single run and
        # then running each observation separately and saving the
        # noise-weighted matrix.

        filterbin.name = "split_run"
        filterbin.apply(data)

        if data.comm.comm_world is not None:
            data.comm.comm_world.barrier()

        filterbin.name = "noise-weighted_run"
        filterbin.reset_pix_dist = True
        filterbin.noiseweight_obs_matrix = True
        # First run changed the flags to reject samples that failed to
        # filter.  Running against the modified flags would change
        # the result.
        filterbin.det_data = "signal_copy"
        binning.det_flags = "det_flags_copy"
        binning.shared_flags = "shared_flags_copy"
        filterbin.det_flags = "det_flags_copy"
        filterbin.shared_flags = "shared_flags_copy"

        orig_name_filterbin = filterbin.name
        orig_comm = data.comm
        new_comm = Comm(world=data.comm.comm_group)

        for iobs, obs in enumerate(data.obs):
            # Data object that only covers one observation
            obs_data = data.select(obs_uid=obs.uid)
            # Replace comm_world with the group communicator
            obs_data._comm = new_comm
            filterbin.name = f"{orig_name_filterbin}_{obs.name}"
            filterbin.apply(obs_data)
            del obs_data
            # close_data(obs_data)

        if data.comm.comm_world is not None:
            # Make sure all observations are processed before proceeding
            data.comm.comm_world.barrier()

        if data.comm.world_rank == 0:
            # Assemble the single-run matrix
            rootname = os.path.join(self.outdir, f"split_run_obs_matrix")
            fname_matrix = ops.combine_observation_matrix(rootname)
            self.plot_obsmatrix_result(
                "split_run", input_map_file, fname_matrix, "split_run", pixels.nest
            )

            obs_matrix1 = ObsMat(fname_matrix)
            obs_matrix1.sort_indices()

            # Assemble the noise-weighted, per-observation matrix
            fnames = glob.glob(
                f"{self.outdir}/{orig_name_filterbin}*noiseweighted_obs_matrix*"
            )
            rootnames = set()
            for fname in fnames:
                rootnames.add(fname.split(".")[0])

            filenames = []
            for rootname in rootnames:
                fname_matrix = ops.combine_observation_matrix(rootname)
                filenames.append(fname_matrix)

            fname_matrix = f"{self.outdir}/noise-weighted_run_obs_matrix"
            if MPI is None:
                comm_self = None
            else:
                comm_self = MPI.COMM_SELF
            fname_matrix = ops.coadd_observation_matrix(
                filenames, fname_matrix, double_precision=True, comm=comm_self
            )
            split_file = os.path.join(self.outdir, "split_run_filtered_map.fits")
            self.plot_obsmatrix_result(
                "noise-weighted_run",
                input_map_file,
                fname_matrix,
                "noise-weighted_run",
                pixels.nest,
                filtered=hp.read_map(split_file, None, nest=pixels.nest),
            )

            obs_matrix2 = ObsMat(fname_matrix)
            obs_matrix2.sort_indices()

            input_map = hp.read_map(input_map_file, None, nest=pixels.nest)

            # Compare the results from application of the observation matrix
            test_map1 = obs_matrix1.apply(input_map).ravel()
            test_map2 = obs_matrix2.apply(input_map).ravel()
            disagree = np.logical_not(
                np.isclose(test_map1, test_map2, rtol=1e-3, atol=1e-5)
            )
            for elem in np.arange(len(test_map1))[disagree]:
                print(f"obs x input {elem}:  {test_map1[elem]} != {test_map2[elem]}")
            self.assertTrue(np.allclose(test_map1, test_map2, rtol=1e-5, atol=1e-6))

            # Compare the values that are not tiny. Some of the tiny
            # values may be missing in one matrix
            values1 = obs_matrix1.data[np.abs(obs_matrix1.data) > 1e-10]
            values2 = obs_matrix2.data[np.abs(obs_matrix2.data) > 1e-10]
            self.assertTrue(np.allclose(values1, values2))

        close_data(data)
