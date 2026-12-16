#!/usr/bin/env python3
"""Lab-frame measurements of a raw-skewed OPM PSF: FWHM, uprightness, the fit gate, and the
PetaKit `psf_gen_new` edge-row loss. Pure numpy/scipy; shared by the fitter and the band generator.

Frames (see synthetic_opm_psf.py):
  raw   (k, u, v): scan plane k, tilted in-plane pixel u, coverslip pixel v (what the model works in)
  file  (k, v, u): the PSF tif frame, the measured 20260910 PSF's own layout = raw.transpose(0, 2, 1)
  lab   (z, y, x) in um: z = O1 axis, y = scan direction, x = coverslip pixel axis

The lab view is ONE affine resample of the raw PSF (the inverse of the model's geometry), equivalent
to PetaKit's shear + rotate up to interpolation. FWHMs are line profiles through the global maximum
with linearly interpolated half-max crossings (the same method as the T04 analysis of this run).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from psf_tools.synthetic_opm_psf import THETA_DEG, XY_UM

LAB_STEP_UM = 0.068  # half a camera pixel: fine enough to read FWHMs of 0.3-1.6 um
LAB_HALF_UM = (1.768, 5.1, 2.04)  # (z, y, x) half extents of the lab grid

# D02 acceptance gate on the 488 model vs the measured PSF
GATE_FWHM_REL = 0.07
GATE_PEAK_RATIO_MIN = 0.85
GATE_PEARSON_MIN = 0.97
GATE_CORE_FRAC = (
    0.05  # Pearson r over voxels at or above this fraction of the measured peak
)


def lab_axes(half_um=LAB_HALF_UM, step=LAB_STEP_UM):
    n = [round(h / step) for h in half_um]
    return tuple(np.arange(-i, i + 1) * step for i in n)


def to_lab(raw, dz_um, flip_u, xy_um=XY_UM, theta_deg=THETA_DEG, axes=None, order=3):
    """Resample raw (k, u, v) -> lab (z, y, x); 0 outside the raw support. Inverse of the model geometry:
    u_phys = z/(xy sin th), idx_u = cu + s*u_phys, idx_k = ck + (y - z cot th)/dz, idx_v = cv + x/xy,
    s = -1 if flip_u."""
    th = np.radians(theta_deg)
    zs, ys, xs = axes if axes is not None else lab_axes()
    nk, nu, nv = raw.shape
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    s = -1.0 if flip_u else 1.0
    iu = nu // 2 + s * Z / (xy_um * np.sin(th))
    ik = nk // 2 + (Y - Z / np.tan(th)) / dz_um
    iv = nv // 2 + X / xy_um
    return ndi.map_coordinates(
        np.asarray(raw, np.float64),
        [ik, iu, iv],
        order=order,
        mode="constant",
        cval=0.0,
    )


def fwhm_1d(profile, step):
    """FWHM (um) of a 1-D profile through its maximum; nan when a side never falls below half."""
    p = np.asarray(profile, float)
    i0 = int(p.argmax())
    half = p[i0] / 2.0

    def cross(sign):
        i = i0
        while 0 <= i + sign < len(p):
            j = i + sign
            if p[j] < half:
                return (i - i0) * sign + (p[i] - half) / (p[i] - p[j])
            i = j
        return np.nan

    return (cross(+1) + cross(-1)) * step


def lab_fwhm(raw, dz_um, flip_u, xy_um=XY_UM, theta_deg=THETA_DEG) -> dict:
    """Lab FWHM {'z','y','x'} (um) of a raw (k, u, v) PSF, line profiles through the global maximum."""
    lab = to_lab(raw, dz_um, flip_u, xy_um, theta_deg)
    pk = np.unravel_index(int(np.argmax(lab)), lab.shape)
    out = {}
    for ax, name in enumerate("zyx"):
        idx = list(pk)
        idx[ax] = slice(None)
        out[name] = float(fwhm_1d(lab[tuple(idx)], LAB_STEP_UM))
    return out


def upright_angle_deg(raw, dz_um, flip_u, xy_um=XY_UM, theta_deg=THETA_DEG) -> float:
    """Principal-axis angle of the lab (y, z) projection, measured from the y axis, in [0, 90]
    (the PSF's long axis is z, so an upright PSF is near 90; a wrongly handed one is far from it)."""
    lab = to_lab(raw, dz_um, flip_u, xy_um, theta_deg, order=1)
    lab = np.where(lab >= 0.2 * lab.max(), lab, 0.0).sum(
        axis=2
    )  # (z, y) projection of the core only
    zs, ys, _ = lab_axes()
    Z, Y = np.meshgrid(zs, ys, indexing="ij")
    w = lab / lab.sum()
    mz, my = (w * Z).sum(), (w * Y).sum()
    cov = np.array(
        [
            [(w * (Y - my) ** 2).sum(), (w * (Y - my) * (Z - mz)).sum()],
            [(w * (Y - my) * (Z - mz)).sum(), (w * (Z - mz) ** 2).sum()],
        ]
    )
    _, vecs = np.linalg.eigh(cov)
    vy, vz = vecs[:, 1]
    return float(np.degrees(np.arctan2(abs(vz), abs(vy))))


def gate_metrics(
    model_raw, meas_raw, dz_um, flip_u, xy_um=XY_UM, theta_deg=THETA_DEG
) -> dict:
    """D02 gate numbers of a model against the measured PSF, both raw (k, u, v), same shape, sum 1."""
    fm = lab_fwhm(model_raw, dz_um, flip_u, xy_um, theta_deg)
    fd = lab_fwhm(meas_raw, dz_um, flip_u, xy_um, theta_deg)
    sel = meas_raw >= GATE_CORE_FRAC * meas_raw.max()
    r = float(
        np.corrcoef(
            model_raw[sel].astype(np.float64), meas_raw[sel].astype(np.float64)
        )[0, 1]
    )
    rel = {a: fm[a] / fd[a] - 1.0 for a in "zyx"}
    peak = float(model_raw.max() / meas_raw.max())
    ok = (
        all(abs(v) <= GATE_FWHM_REL for v in rel.values())
        and peak >= GATE_PEAK_RATIO_MIN
        and r >= GATE_PEARSON_MIN
    )
    return {
        "fwhm_model_um": fm,
        "fwhm_measured_um": fd,
        "fwhm_rel_err": rel,
        "peak_ratio": peak,
        "pearson_r_ge_0.05peak": r,
        "core_voxels": int(sel.sum()),
        "thresholds": {
            "fwhm_rel": GATE_FWHM_REL,
            "peak_ratio_min": GATE_PEAK_RATIO_MIN,
            "pearson_min": GATE_PEARSON_MIN,
        },
        "passed": bool(ok),
    }


def psf_gen_new_edge_row_loss(psf_file) -> dict:
    """Mass PetaKit's `psf_gen_new` removes from a PSF file (k, rows, cols), as fractions of its sum.

    MATLAB reads the tif as (ny, nx, nz) = (rows, cols, k). PK `microscopeDataProcessing/decon/psf_gen_new.m`
    line 59 (method 'masked', the production one; T01 section Q2): `psf_raw = psf_raw .* BW -
    mean(psf_raw([1:10, end-9:end], :, :), [1, 3])` then line 60 `psf_raw(psf_raw<0) = 0`: a
    per-column (cols) background taken from the first and last 10 ROWS and all k planes, subtracted
    from every voxel, then clamped. The mask BW is all-true for a sum-1 PSF (T01: `a` ~ 30 from the
    raw-count `-100` term makes `psf_med - a` negative everywhere, so `L(peakInd) = 0` and BW = (L == 0)).
    Returns {'subtracted': mass the background takes off before the clamp, 'lost': 1 - (mass after the
    clamp) / (mass before)}. The measured 20260910 PSF: 0.268 / 0.103 (T01: "removes 27 % before the clamp")."""
    p = np.asarray(psf_file, np.float64)  # (k, rows, cols)
    rows = p.shape[1]
    edge = np.concatenate([p[:, :10, :], p[:, rows - 10 :, :]], axis=1)  # (k, 20, cols)
    bg = edge.mean(axis=(0, 1))  # per column
    sub = p - bg[None, None, :]
    return {
        "subtracted": float(1.0 - sub.sum() / p.sum()),
        "lost": float(1.0 - np.clip(sub, 0.0, None).sum() / p.sum()),
    }
