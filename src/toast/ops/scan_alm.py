# Copyright (c) 2026 by the parties listed in the AUTHORS file.
# All rights reserved.  Use of this source code is governed by
# a BSD-style license that can be found in the LICENSE file.

import numpy as np
import traitlets
from astropy import units as u
from astropy.stats import gaussian_fwhm_to_sigma as fwhm2sigma

try:
    from ducc0 import totalconvolve

    ducc_available = True
except (ModuleNotFoundError, ImportError) as e:
    ducc_available = False
import healpy as hp
from pshmem import MPIShared

from .. import qarray as qa
from ..observation import default_values as defaults
from ..pixels import PixelData, PixelDistribution
from ..timing import Timer, function_timer
from ..traits import (
    Bool, Dict, Instance, Int, List, Quantity, Unicode, Unit, trait_docs
)
from ..utils import Logger
from .operator import Operator
from .pipeline import Pipeline
from .pointing import BuildPixelDistribution
from .scan_map import ScanMap, ScanMask


@trait_docs
class ScanAlm(Operator):
    """Operator which reads an a_lm expansion of a sky from disk and
    scans it to a timestream.

    The a_lm file is loaded into node-shared memory.  For each
    observation, the pointing model is used to expand the pointing and
    interpolate values into detector data.

    Since the Stokes weights can carry information beyond the
    polarization angle, this operator scans the sky into separate I/Q/U
    timestreams that are co-added with the appropriate pointing weights.
    """

    # Class traits

    API = Int(0, help="Internal interface version for this operator")

    file = Unicode(
        help="Path to a_lm FITS file.  Use ';' if providing multiple files.  "
        "Any focalplane key listed in `focalplane_keys` can be used here and even "
        "formatted. For example: {psi_pol:.0f}"
    )

    fwhm = Quantity(
        0 * u.deg,
        help="Additional smoothing to apply to loaded sky",
    )

    beamparams = Dict(
        None,
        allow_none=True,
        help="Dictionary of beam parameters by focalplane key. "
        "Supported keys are 'fwhm', 'ellipticity' and 'orientation'"
    )

    det_data = Unicode(
        defaults.det_data,
        help="Observation detdata key for accumulating output.  Use ';' if different "
        "files are applied to different flavors",
    )

    det_data_units = Unit(
        defaults.det_data_units, help="Output units if creating detector data"
    )

    det_mask = Int(
        defaults.det_mask_invalid,
        help="Bit mask value for per-detector flagging",
    )

    focalplane_keys = Unicode(
        None,
        allow_none=True,
        help="Comma-separated list of keys to retrieve from the focalplane.  "
        "Used to expand map file names and retrieve beam parameters.",
    )

    subtract = Bool(
        False, help="If True, subtract the timestream instead of accumulating"
    )

    zero = Bool(False, help="If True, zero the data before accumulating / subtracting")

    detector_pointing = Instance(
        klass=Operator,
        allow_none=True,
        help="Operator that translates boresight pointing into detector frame",
    )

    stokes_weights = Instance(
        klass=Operator,
        allow_none=True,
        help="This must be an instance of a Stokes weights operator",
    )

    @traitlets.validate("det_mask")
    def _check_det_mask(self, proposal):
        check = proposal["value"]
        if check < 0:
            raise traitlets.TraitError("Det mask should be a positive integer")
        return check

    @traitlets.validate("detector_pointing")
    def _check_detector_pointing(self, proposal):
        detpointing = proposal["value"]
        if detpointing is not None:
            if not isinstance(detpointing, Operator):
                raise traitlets.TraitError(
                    "detector_pointing should be an Operator instance"
                )
            # Check that this operator has the traits we expect
            for trt in [
                "view",
                "boresight",
                "shared_flags",
                "shared_flag_mask",
                "quats",
                "coord_in",
                "coord_out",
            ]:
                if not detpointing.has_trait(trt):
                    msg = f"detector_pointing operator should have a '{trt}' trait"
                    raise traitlets.TraitError(msg)
        return detpointing

    @traitlets.validate("stokes_weights")
    def _check_stokes_weights(self, proposal):
        weights = proposal["value"]
        if weights is not None:
            if not isinstance(weights, Operator):
                raise traitlets.TraitError(
                    "stokes_weights should be an Operator instance"
                )
            # Check that this operator has the traits we expect
            for trt in ["weights", "view"]:
                if not weights.has_trait(trt):
                    msg = f"stokes_weights operator should have a '{trt}' trait"
                    raise traitlets.TraitError(msg)
        return weights

    def _get_sorted_dets(self, data, detectors=None):
        """Pass through the data, grouping valid detectors.

        For each observation, group valid detectors according to one or more
        focalplane column values.  In the calling code, we must collectively
        iterate over unique combinations of these values.  To make that
        easier, we group things by a top-level key that is a combination of
        these values.  The syntax of the returned value is:

        {
            <unique fp value combination string>: {
                "key_value": <fp key / values as a dict>,
                "obs": {
                    <obs UID>: <list of detectors>,
                    <obs UID>: <list of detectors>,
                    ...
                }
            },
            ...
        }

        """
        dets_sorted = dict()

        if self.focalplane_keys is None:
            dets_sorted["ALL"] = {"key_value": None, "obs": dict()}
            for ob in data.obs:
                dets = ob.select_local_detectors(
                    selection=detectors, flagmask=self.det_mask
                )
                dets_sorted["ALL"]["obs"][ob.uid] = [str(x) for x in dets]
        else:
            fp_keys = self.focalplane_keys.split(",")
            for ob in data.obs:
                focalplane = ob.telescope.focalplane
                dets = ob.select_local_detectors(
                    selection=detectors, flagmask=self.det_mask
                )
                for det in dets:
                    key_seq = []
                    key_value = {}
                    key_str = []
                    for ikey, key in enumerate(fp_keys):
                        if key not in focalplane.detector_data.keys():
                            msg = f"{key} is not in the focalplane during {ob.name}"
                            raise KeyError(msg)
                        key_seq.append(key)
                        value = str(focalplane[det][key])
                        key_value[key] = value
                        key_str.append(f"{key}={value}")
                    key_str = ":".join(key_str)
                    if key_str not in dets_sorted:
                        dets_sorted[key_str] = {"key_value": key_value, "obs": dict()}
                    if ob.uid not in dets_sorted[key_str]["obs"]:
                        dets_sorted[key_str]["obs"][ob.uid] = list()
                    dets_sorted[key_str]["obs"][ob.uid].append(str(det))

        # Find the global set of key / value strings
        if data.comm.comm_world is None:
            all_key_str = list(sorted(dets_sorted.keys()))
        else:
            local_key_str = list(dets_sorted.keys())
            proc_key_str = data.comm.comm_world.gather(local_key_str, root=0)
            all_key_str = None
            if data.comm.world_rank == 0:
                all_key_str = set()
                for pdata in proc_key_str:
                    for kstr in pdata:
                        all_key_str.add(kstr)
                all_key_str = list(sorted(all_key_str))
            all_key_str = data.comm.comm_world.bcast(all_key_str, root=0)

        # Ensure we have the same top-level keys on all processes
        for kstr in all_key_str:
            if kstr not in dets_sorted:
                dets_sorted[kstr] = {"key_value": {}, "obs": dict()}

        return dets_sorted

    def _parse_alm(self):
        # Split up the file and map names
        self.file_names = self.file.split(";")
        nalm = len(self.file_names)
        self.alms = []
        return nalm

    def _parse_detdata_keys(self):
        self.det_data_keys = self.det_data.split(";")
        nkey = len(self.det_data_keys)
        if nkey != 1 and (len(self.alm) != nkey):
            msg = "If multiple detdata keys are provided, each must have its own alm"
            raise RuntimeError(msg)
        return

    @function_timer
    def _load_alm(self, file_name, key, values):
        """Load and save sky a_lm"""

        if values is None:
            filename_alm = file_name
        else:
            filename_alm = file_name.format(**values)

        if self.filename_alm == filename_alm:
            # Already cached
            return

        self.alm = hp.read_alm(filename_alm, hdu=(1, 2, 3)).astype(complex)
        self.filename_alm = filename_alm

        lmax = hp.Alm.getlmax(self.alm[0].size)
        if self.lmax is None:
            self.lmax = lmax
        elif lmax != self.lmax:
            msg = f"lmax({filename_alm}) = {lmax} but "
            msg += f"lmax({self.filenames_alm}) = {self.lmax}"
            raise RuntimeError(msg)

        return

    @function_timer
    def _get_pointing(self, ob_data, det):
        """Return detector pointing for one observation"""

        ob = ob_data.obs[0]  # Only one observation in this data object

        # Convert pointing quaternion into angles

        self.detector_pointing.apply(ob_data, detectors=[det])
        det_quat = ob.detdata[self.detector_pointing.quats][det]
        theta, phi, psi = qa.to_iso_angles(det_quat)

        # Remove polarization angle from psi

        fp = ob.telescope.focalplane
        psi_pol = fp[det]["gamma"]
        psi -= psi_pol.to_value(u.rad)

        # Get pointing weights

        self.stokes_weights.apply(ob_data, detectors=[det])
        weights = np.atleast_2d(ob.detdata[self.stokes_weights.weights][det]).T

        return theta, phi, psi, weights

    @function_timer
    def _scan_alms(self, interpolators, theta, phi, psi, weights, psi_beam):
        """Scan one a_lm expansion into TOD"""

        signal = np.zeros(theta.size)

        for stokes, stokes_weights in zip(self.stokes_weights.mode, weights):
            if np.all(stokes_weights == 0):
                continue

            if stokes == "I":
                psi = np.zeros_like(theta) + psi + psi_beam
                interpolator = interpolators["I"]
            elif stokes == "Q":
                psi = np.zeros_like(theta) + np.radians(90)
                interpolator = interpolators["QU"]
            elif stokes == "U":
                psi = np.zeros_like(theta) + np.radians(135)
                interpolator = interpolators["QU"]
            else:
                msg = f"Unsupported Stokes component: {stokes}"
                raise RuntimeError(msg)

            phi[phi < 0] += 2 * np.pi
            pointing = np.vstack([theta, phi, psi]).T
            signal += interpolator.interpol(pointing).ravel() * stokes_weights

        return signal

    @function_timer
    def _get_blm(self, key, values):
        """Derive polarized and unpolarized beam expansions

        """

        params = self.beamparams[key]
        fwhm = params["fwhm"]
        if "ellipticity" in params:
            chi = params["ellipticity"]
            # Derive effective, symmetric beam width
            fwhm_pol = fwhm * (1 + 0.25 * chi)
        else:
            chi = None
            fwhm_pol = fwhm
        if "orientation" in params:
            orientation = params["orientation"]
        else:
            orientation = None

        if chi is None:
            # Get an mmax=0 symmetric temperature beam expansion
            blm_I = np.atleast_2d(
                hp.blm_gauss(fwhm.to_value(u.rad), self.lmax, pol=False)
            )
            psi_beam = 0
        else:
            # Get an mmax=4 elliptical beam expansion
            # Asymmetric expansion is based on
            # https://arxiv.org/abs/astro-ph/0107346
            nalm = hp.Alm.getsize(lmax=self.lmax, mmax=4)
            blm_I = np.zeros(nalm, dtype=complex)
            ell, m = hp.Alm.getlm(self.lmax)
            ell, m = ell[:nalm], m[:nalm]
            N0 = np.sqrt((2 * ell + 1) / (4 * np.pi))
            sigma = fwhm.to_value(u.rad) * fwhm2sigma
            ellsigma2 = ell**2 * sigma**2  # shorthand
            expo = N0 * np.exp(-0.5 * ellsigma2)  # shorthand
            # Up to second order in chi
            ind = m == 0
            blm_I[ind] = expo[ind] * (
                1 - chi**2 / 4 * ellsigma2[ind]
                + chi**2 / 4 * (-ellsigma2[ind] + (3/16) * ellsigma2[ind]**2)
            )
            ind = m == 2
            blm_I[ind] = expo[ind] * chi / 8 * ellsigma2[ind] * (
                1 + chi * (1 - 0.25 * ellsigma2[ind])
            )
            ind = m == 4
            blm_I[ind] = expo[ind] * chi**2 / 128 * ellsigma2[ind]
            blm_I = np.atleast_2d(blm_I)

            if orientation is None:
                psi_beam = 0
            else:
                psi_beam = orientation.to_value(u.rad)

        # Get an mmax=2 symmetric IQU beam expansion
        blm_P = hp.blm_gauss(fwhm_pol.to_value(u.rad), self.lmax, pol=True)
        blm_P[0] = 0  # Only scan polarization
        blm_P *= np.sqrt(2)  # Seems to be required for E/B beam

        return blm_I, blm_P, psi_beam

    @function_timer
    def _cache_interpolators(self, data, key=None, values=None):
        """Set up the polarized and unpolarized interpolators"""

        separate = False  # Co-add T/E/B
        epsilon = 1e-5

        blm_I, blm_P, psi_beam = None, None, None

        self.interpolators = []
        for file_name in self.file_names:
            self._load_alm(file_name, key, values)

            if blm_I is None:
                blm_I, blm_P, psi_beam = self._get_blm(key, values)

            interpolators = {}
            for stokes in "I", "QU":
                if stokes == "I":
                    # kmax = 0  # Symmetric, unpolarized beam
                    alm = np.atleast_2d(self.alm[0])
                    blm = blm_I
                elif stokes == "QU":
                    # kmax = 2  # Symmetric, polarized beams
                    alm = self.alm
                    blm = blm_P
                else:
                    msg = f"Unsupported Stokes component: {stokes}"
                    raise RuntimeError(msg)

                # Figure out the mmax. Why is this function not in healpy?
                nblm = blm[0].size
                nalm = 0
                for mmax in range(self.lmax + 1):
                    nalm += (self.lmax + 1 - mmax)
                    if nalm == nblm:
                        break
                    if nalm > nblm:
                        raise RuntimeError(f"Could not find mmax")
                kmax = mmax

                # Compute the interpolator for the beam/sky combination
                # This can take a while
                interpolators[stokes] = totalconvolve.Interpolator(
                    alm, blm, separate, self.lmax, kmax, epsilon
                )
            self.interpolators.append(interpolators)

            del alm

        return psi_beam

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @function_timer
    def _exec(self, data, detectors=None, **kwargs):
        log = Logger.get()

        if not ducc_available:
            msg = "ScanAlm requires ducc0"
            raise RuntimeError(msg)

        for trait in ("detector_pointing", "stokes_weights"):
            if getattr(self, trait) is None:
                msg = f"You must set the '{trait}' trait before calling exec()"
                raise RuntimeError(msg)

        self._parse_alm()
        self._parse_detdata_keys()

        # lmax and filename_alm will be set by the first sky a_lm that is loaded.
        self.lmax = None
        self.filename_alm = None

        # Ensure that our output detector data exists.
        for ob in data.obs:
            dets = ob.select_local_detectors(
                selection=detectors, flagmask=self.det_mask
            )
            for key in self.det_data_keys:
                # If our output detector data does not yet exist, create it
                exists_data = ob.detdata.ensure(
                    key, detectors=dets, create_units=self.det_data_units
                )
                if self.zero:
                    ob.detdata[key].reset()

        # Get the list of all valid detectors for each observation, organized
        # by focalplane values.
        dets_sorted = self._get_sorted_dets(data, detectors=detectors)

        # Construct a dummy dictionary of beam parameters if one was not provided
        if self.beamparams is None or len(self.beamparams) == 0:
            self.beamparams = {}
            for key in dets_sorted:
                self.beamparams[key] = {"fwhm" : self.fwhm}

        # Loop over unique focalplane key / value combinations.  All processes
        # Do this loop collectively, even if they have no observations or detectors
        # that match this combination.
        for key_val_str, props in dets_sorted.items():
            psi_beam = self._cache_interpolators(
                data, key=key_val_str, values=props["key_value"]
            )
            # Loop over all observations and local detectors, sampling each alm.
            for obs_uid, det_list in props["obs"].items():
                ob_data = data.select(obs_uid=obs_uid)
                the_obs = ob_data.obs[0]
                for idet, det in enumerate(det_list):
                    theta, phi, psi, weights = self._get_pointing(ob_data, det)
                    for ialm in range(len(self.file_names)):
                        if len(self.det_data_keys) == 1:
                            det_data_key = self.det_data_keys[0]
                        else:
                            det_data_key = self.det_data_keys[ialm]
                        interpolators = self.interpolators[ialm]
                        sig = self._scan_alms(
                            interpolators, theta, phi, psi, weights, psi_beam
                        )
                        if self.subtract:
                            the_obs.detdata[det_data_key][det] -= sig
                        else:
                            the_obs.detdata[det_data_key][det] += sig
                        del interpolators, sig, theta, phi, weights
                # Report progress after each observation for each key_value combination.
                # this is collective on the group communicator- remember each group is
                # working on the same observation list.
                msg = f"ScanAlm: finished {key_val_str} for {the_obs.name}"
                log.debug_rank(msg, comm=data.comm.comm_group)

        # Clean up
        del self.interpolators
        del self.alm
        del self.filename_alm

    def _finalize(self, data, **kwargs):
        return

    def _requires(self):
        req = self.detector_pointing.requires()
        req.update(self.stokes_weights.requires())
        return req

    def _provides(self):
        prov = {"global": list(), "detdata": [self.det_data]}
        return prov
