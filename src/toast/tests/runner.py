# Copyright (c) 2015-2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

import os
import shutil
import sys
import unittest

from .. import timing
from ..mpi import MPI, use_mpi
from ..spt3g import available as spt3g_available
from ..vis import set_matplotlib_backend
from . import accelerator as test_accelerator
from . import arithmetic as test_arithmetic
from . import config as test_config
from . import covariance as test_covariance
from . import dist as test_dist
from . import env as test_env
from . import fft as test_fft
from . import footprint as test_footprint
from . import healpix as test_healpix
from . import instrument as test_instrument
from . import intervals as test_intervals
from . import ops_flag_intervals as test_ops_flag_intervals
from . import io_hdf5 as test_io_hdf5
from . import math_misc as test_math_misc
from . import noise as test_noise
from . import observation as test_observation
from . import ops_azimuth_intervals as test_ops_azimuth_intervals
from . import ops_cadence_map as test_ops_cadence_map
from . import ops_common_mode_noise as test_ops_common_mode_noise
from . import ops_crosslinking as test_ops_crosslinking
from . import ops_decimate_focalplane as test_ops_decimate_focalplane
from . import ops_demodulate as test_ops_demodulate
from . import ops_demod_common_mode as test_ops_demod_common_mode
from . import ops_detrend as test_ops_detrend
from . import ops_elevation_noise as test_ops_elevation_noise
from . import ops_example_ground as test_ops_example_ground
from . import ops_fill_gaps as test_ops_fill_gaps
from . import ops_extend_flags as test_ops_extend_flags
from . import ops_filterbin as test_ops_filterbin
from . import ops_flag_sso as test_ops_flag_sso
from . import ops_flag_nans as test_ops_flag_nans
from . import ops_gainscrambler as test_ops_gainscrambler
from . import ops_groundfilter as test_ops_groundfilter
from . import ops_hwpfilter as test_ops_hwpfilter
from . import ops_t2pfilter as test_ops_t2pfilter
from . import ops_hwpss_model as test_ops_hwpss_model
from . import ops_interpolate_healpix as test_ops_interpolate_healpix
from . import ops_loader as test_ops_loader
from . import ops_madam as test_ops_madam
from . import ops_mapmaker as test_ops_mapmaker
from . import ops_mapmaker_binning as test_ops_mapmaker_binning
from . import ops_mapmaker_solve as test_ops_mapmaker_solve
from . import ops_mapmaker_utils as test_ops_mapmaker_utils
from . import ops_memory_counter as test_ops_memory_counter
from . import ops_noise_estim as test_ops_noise_estim
from . import ops_noise_filter as test_ops_noise_filter
from . import ops_pairdiff as test_ops_pairdiff
from . import ops_perturbhwp as test_ops_perturbhwp
from . import ops_pixels_healpix as test_ops_pixels_healpix
from . import ops_pointing_detector as test_ops_pointing_detector
from . import ops_pointing_healpix as test_ops_pointing_healpix
from . import ops_pointing_wcs as test_ops_pointing_wcs
from . import ops_polyfilter as test_ops_polyfilter
from . import ops_real_space_convolve as test_ops_real_space_convolve
from . import ops_scan_alm as test_ops_scan_alm
from . import ops_scan_healpix as test_ops_scan_healpix
from . import ops_scan_healpix_detector as test_ops_scan_healpix_detector
from . import ops_scan_map as test_ops_scan_map
from . import ops_scan_wcs as test_ops_scan_wcs
from . import ops_scan_wcs_detector as test_ops_scan_wcs_detector
from . import ops_signal_diff_noise as test_ops_signal_diff_noise
from . import ops_sim_cosmic_rays as test_ops_sim_cosmic_rays
from . import ops_sim_crosstalk as test_ops_sim_crosstalk
from . import ops_sim_gaindrifts as test_ops_sim_gaindrifts
from . import ops_sim_ground as test_ops_sim_ground
from . import ops_sim_satellite as test_ops_sim_satellite
from . import ops_sim_tod_atm as test_ops_sim_tod_atm
from . import ops_sim_tod_catalog as test_ops_sim_tod_catalog
from . import ops_sim_tod_conviqt as test_ops_sim_tod_conviqt
from . import ops_sim_tod_dipole as test_ops_sim_tod_dipole
from . import ops_sim_tod_noise as test_ops_sim_tod_noise
from . import ops_sim_tod_totalconvolve as test_ops_sim_tod_totalconvolve
from . import ops_sss as test_ops_sss
from . import ops_statistics as test_ops_statistics
from . import ops_statcut as test_ops_statcut
from . import ops_stokes_weights as test_ops_stokes_weights
from . import ops_stokes_hwp as test_ops_stokes_hwp
from . import ops_derivatives_weights as test_ops_derivatives_weights
from . import ops_time_constant as test_ops_time_constant
from . import ops_yield_cut as test_ops_yield_cut
from . import pixels_healpix as test_pixels_healpix
from . import pixels_wcs as test_pixels_wcs
from . import qarray as test_qarray
from . import rng as test_rng
from . import schedule as test_schedule
from . import template_amplitudes as test_template_amplitudes
from . import template_fourier2d as test_template_fourier2d
from . import template_gain as test_template_gain
from . import template_offset as test_template_offset
from . import template_periodic as test_template_periodic
from . import template_subharmonic as test_template_subharmonic
from . import timing as test_timing
from . import weather as test_weather
from .mpi import MPITestRunner

#
# from . import psd_math as testpsdmath
#
# from . import ops_dipole as testopsdipole
# from . import ops_sim_sss as testopssimsss
#
# from . import ops_gainscrambler as testopsgainscrambler
# from . import ops_applygain as testopsapplygain
#
# from . import map_satellite as testmapsatellite
#
# from . import map_ground as testmapground
#
# from . import sim_focalplane as testsimfocalplane
# from . import tod_satellite as testtodsat
#
# from ..todmap import pysm
#
# if pysm is not None:
#     from . import ops_sim_pysm as testopspysm
#
# from . import ops_sim_atm as testopsatm
#
# from ..tod import tidas_available
#
# # if tidas_available:
# #     from . import tidas as testtidas
# testtidas = None
# tidas_available = False
#


if spt3g_available:
    from . import spt3g as test_spt3g


def test(name=None, verbosity=2):
    # We run tests with COMM_WORLD if available
    comm = None
    rank = 0
    if use_mpi:
        comm = MPI.COMM_WORLD
        rank = comm.rank

    # set_matplotlib_backend(backend="agg")

    outdir = "toast_output"

    if rank == 0:
        outdir = os.path.abspath(outdir)
        if os.path.isdir(outdir):
            shutil.rmtree(outdir)
        os.makedirs(outdir)

    if comm is not None:
        outdir = comm.bcast(outdir, root=0)

    running_on_ci = False
    if (
        ("CONDA_BUILD" in os.environ)
        or ("CIBUILDWHEEL" in os.environ)
        or ("CI" in os.environ)
    ):
        running_on_ci = True

    # Run python tests.

    loader = unittest.TestLoader()
    mpirunner = MPITestRunner(verbosity=verbosity, warnings="ignore")
    suite = unittest.TestSuite()

    if name is None:
        suite.addTest(loader.loadTestsFromModule(test_env))
        if not running_on_ci:
            # Only run timing tests when outside VMs
            suite.addTest(loader.loadTestsFromModule(test_timing))
        suite.addTest(loader.loadTestsFromModule(test_rng))
        suite.addTest(loader.loadTestsFromModule(test_math_misc))
        suite.addTest(loader.loadTestsFromModule(test_fft))
        suite.addTest(loader.loadTestsFromModule(test_healpix))
        suite.addTest(loader.loadTestsFromModule(test_qarray))
        suite.addTest(loader.loadTestsFromModule(test_noise))
        suite.addTest(loader.loadTestsFromModule(test_intervals))
        suite.addTest(loader.loadTestsFromModule(test_ops_flag_intervals))
        suite.addTest(loader.loadTestsFromModule(test_instrument))
        suite.addTest(loader.loadTestsFromModule(test_pixels_healpix))
        suite.addTest(loader.loadTestsFromModule(test_pixels_wcs))
        suite.addTest(loader.loadTestsFromModule(test_weather))
        suite.addTest(loader.loadTestsFromModule(test_footprint))

        suite.addTest(loader.loadTestsFromModule(test_observation))
        suite.addTest(loader.loadTestsFromModule(test_dist))
        suite.addTest(loader.loadTestsFromModule(test_config))
        suite.addTest(loader.loadTestsFromModule(test_arithmetic))

        suite.addTest(loader.loadTestsFromModule(test_ops_azimuth_intervals))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_satellite))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_ground))
        suite.addTest(loader.loadTestsFromModule(test_ops_memory_counter))
        suite.addTest(loader.loadTestsFromModule(test_ops_pointing_detector))
        suite.addTest(loader.loadTestsFromModule(test_ops_pointing_healpix))
        suite.addTest(loader.loadTestsFromModule(test_ops_pointing_wcs))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_noise))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_dipole))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_atm))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_conviqt))
        # FIXME:  Restore this as part of addressing PR #555
        # suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_totalconvolve))

        suite.addTest(loader.loadTestsFromModule(test_ops_flag_sso))
        suite.addTest(loader.loadTestsFromModule(test_ops_flag_nans))
        suite.addTest(loader.loadTestsFromModule(test_ops_statistics))
        suite.addTest(loader.loadTestsFromModule(test_ops_statcut))
        suite.addTest(loader.loadTestsFromModule(test_ops_loader))
        suite.addTest(loader.loadTestsFromModule(test_ops_mapmaker_utils))
        suite.addTest(loader.loadTestsFromModule(test_ops_mapmaker_binning))
        suite.addTest(loader.loadTestsFromModule(test_ops_mapmaker_solve))
        suite.addTest(loader.loadTestsFromModule(test_ops_mapmaker))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_map))
        suite.addTest(loader.loadTestsFromModule(test_ops_interpolate_healpix))
        suite.addTest(loader.loadTestsFromModule(test_ops_real_space_convolve))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_alm))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_healpix))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_healpix_detector))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_wcs))
        suite.addTest(loader.loadTestsFromModule(test_ops_scan_wcs_detector))
        suite.addTest(loader.loadTestsFromModule(test_ops_madam))
        suite.addTest(loader.loadTestsFromModule(test_ops_gainscrambler))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_gaindrifts))
        suite.addTest(loader.loadTestsFromModule(test_ops_polyfilter))
        suite.addTest(loader.loadTestsFromModule(test_ops_fill_gaps))
        suite.addTest(loader.loadTestsFromModule(test_ops_extend_flags))
        suite.addTest(loader.loadTestsFromModule(test_ops_groundfilter))
        suite.addTest(loader.loadTestsFromModule(test_ops_hwpfilter))
        suite.addTest(loader.loadTestsFromModule(test_ops_t2pfilter))
        suite.addTest(loader.loadTestsFromModule(test_ops_hwpss_model))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_crosstalk))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_tod_catalog))
        suite.addTest(loader.loadTestsFromModule(test_ops_sim_cosmic_rays))
        suite.addTest(loader.loadTestsFromModule(test_ops_time_constant))
        suite.addTest(loader.loadTestsFromModule(test_ops_pixels_healpix))
        suite.addTest(loader.loadTestsFromModule(test_ops_cadence_map))
        suite.addTest(loader.loadTestsFromModule(test_ops_crosslinking))
        suite.addTest(loader.loadTestsFromModule(test_ops_sss))
        suite.addTest(loader.loadTestsFromModule(test_ops_stokes_weights))
        suite.addTest(loader.loadTestsFromModule(test_ops_stokes_hwp))
        suite.addTest(loader.loadTestsFromModule(test_ops_derivatives_weights))
        suite.addTest(loader.loadTestsFromModule(test_ops_pairdiff))
        suite.addTest(loader.loadTestsFromModule(test_ops_demodulate))
        suite.addTest(loader.loadTestsFromModule(test_ops_demod_common_mode))
        suite.addTest(loader.loadTestsFromModule(test_ops_detrend))
        suite.addTest(loader.loadTestsFromModule(test_ops_perturbhwp))
        suite.addTest(loader.loadTestsFromModule(test_ops_filterbin))
        suite.addTest(loader.loadTestsFromModule(test_ops_noise_estim))
        suite.addTest(loader.loadTestsFromModule(test_ops_noise_filter))
        suite.addTest(loader.loadTestsFromModule(test_ops_yield_cut))
        suite.addTest(loader.loadTestsFromModule(test_ops_elevation_noise))
        suite.addTest(loader.loadTestsFromModule(test_ops_signal_diff_noise))

        suite.addTest(loader.loadTestsFromModule(test_covariance))
        suite.addTest(loader.loadTestsFromModule(test_schedule))

        suite.addTest(loader.loadTestsFromModule(test_template_amplitudes))
        suite.addTest(loader.loadTestsFromModule(test_template_periodic))
        suite.addTest(loader.loadTestsFromModule(test_template_offset))
        suite.addTest(loader.loadTestsFromModule(test_template_fourier2d))
        suite.addTest(loader.loadTestsFromModule(test_template_subharmonic))
        suite.addTest(loader.loadTestsFromModule(test_template_gain))

        suite.addTest(loader.loadTestsFromModule(test_io_hdf5))

        suite.addTest(loader.loadTestsFromModule(test_accelerator))

        #
        # suite.addTest(loader.loadTestsFromModule(testopssimsss))

        # suite.addTest(loader.loadTestsFromModule(testopsapplygain))

        # suite.addTest(loader.loadTestsFromModule(testopsdipole))
        # suite.addTest(loader.loadTestsFromModule(testopsgroundfilter))
        # suite.addTest(loader.loadTestsFromModule(testsimfocalplane))
        # suite.addTest(loader.loadTestsFromModule(testopsgainscrambler))

        # suite.addTest(loader.loadTestsFromModule(testpsdmath))

        # suite.addTest(loader.loadTestsFromModule(testmapsatellite))
        # suite.addTest(loader.loadTestsFromModule(testmapground))

        # suite.addTest(loader.loadTestsFromModule(testopsatm))
        #
        # # These tests segfault locally.  Re-enable once we are doing bandpass
        # # integration on on the fly.
        # # if pysm is not None:
        # #     suite.addTest(loader.loadTestsFromModule(testopspysm))
        #
        # if tidas_available:
        #     suite.addTest(loader.loadTestsFromModule(testtidas))

        if spt3g_available:
            suite.addTest(loader.loadTestsFromModule(test_spt3g))
    else:
        if (name == "spt3g") and (not spt3g_available):
            print("Cannot run SPT3G tests- package not available")
            return
        else:
            modname = "toast.tests.{}".format(name)
            if modname not in sys.modules:
                result = '"{}" is not a valid test.  Try'.format(name)
                for name in sys.modules:
                    if name.startswith("toast.tests."):
                        result += '\n  - "{}"'.format(name.replace("toast.tests.", ""))
                result += "\n"
                raise RuntimeError(result)
            suite.addTest(loader.loadTestsFromModule(sys.modules[modname]))

    ret = 0
    _ret = mpirunner.run(suite)
    if not _ret.wasSuccessful():
        ret += 1

    if comm is not None:
        ret = comm.allreduce(ret, op=MPI.SUM)

    if ret > 0:
        print(f"{ret} Processes had failures")
        sys.exit(6)

    # alltimers = timing.gather_timers(comm=comm)
    # if rank == 0:
    #     out = os.path.join(outdir, "timing")
    #     timing.dump(alltimers, out)

    return ret
