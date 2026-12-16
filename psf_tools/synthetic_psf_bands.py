#!/usr/bin/env python3
"""Per-laser-band synthetic OPM PSF set for decon, written from a fit of `synthetic_opm_psf.OPMPSFModel`.

Decisions D01/D02 of run decon-crispness: the model lives here (bioimaging `psf_tools`), is fitted to the
measured 20260910 bead PSF at 488 / 517 nm in LINEAR intensity (`fit_synthetic_psf --loss linear`, residual
blur <= 0.5 px, pupil and Zernikes free) and is then scaled per band:

    detection (pupil)  wavelength = emission; fitted Zernike radians UNSCALED (`--zern-scaling radians`, the default, D04)
                       or x lambda_fit / lambda_em, a constant optical path error (`--zern-scaling opd`, D02)
    excitation (sheet) sheet sigma, tail length, lobe offset and lobe sigma x lambda_laser / 488

Why radians is the default (D04): every gate-passing fit at 488 explains the measured x width (0.597 um against
0.39-0.41 um from the optics) with fitted aberration plus residual blur, and the constant-OPD rule then makes x
NON-monotone with wavelength (405 nm 0.709, 488 0.607, 561 0.611, 638 0.640 um) while the unscaled radians give
monotone x, y and z close to the diffraction ratios the measured PSF implies. The default fit is the blur-free
linear-loss fit (`DEFAULT_FIT`; best gate: FWHM -0.2/-0.5/+1.4 %, peak 0.915, r 0.983). RISK: no bead PSF exists
beyond 488 nm, so neither rule is verified at 561 / 638 / 405; a 561 (and 638) bead PSF at adequate SNR would settle it.

One PSF per laser line found in the data (T03 inventory). The emission filters are NOT recorded anywhere, so
the emission wavelength is the fluorophore's emission PEAK; these are ASSUMPTIONS, repeated in every sidecar:

    laser nm  assumed emission nm  fluorophores seen on that line
    405       450                  Electra, CalceinViolet
    488       517                  mNeonGreen (517; GFP 510 is within 7 nm)
    561       594                  mScarlet
    638       665                  CF647 (peak ~665)

Output per band, `syn_ex<laser>_em<em>_dz<dz>.tif`: float32 ImageJ TIFF (k, rows, cols) in the measured PSF's
OWN frame (rows = coverslip axis v, cols = the sheet-tilted axis u, i.e. `raw.transpose(0, 2, 1)`; the staged
rot90 frame, see opym `orient_zyx_for_decon_tiff`), sum 1, peak at the array centre, ImageJ `spacing` = dz_psf
(0.1 um, common to the whole set, read back by opym `petakit.resolve_psf_dz`), outer 15 % tapered to zero like
the measured PSF, plus a sidecar `<stem>.json` (laser, emission, fluorophores, assumptions, dz, xy, angle, frame
tag, model, fit file, gate result, lab FWHM, psf_gen_new edge-row loss). `psf_map.json` (opym `psf_map`, key
`excitation_nm`) and `set_summary.json` are written next to them.

D05 (decon support): the model is computed on a wide support (`--support`, default 101^3) but the DECON files, the ones
`psf_map.json` points to, are that PSF cropped to `--decon-crop` (default 81 x 31 x 31, file order k, rows, cols) around the
peak voxel and renormalised to sum 1: the measured PSF's own support, so PetaKit's `psf_gen_new` treats it like the measured
PSF (its edge-row background removes ~27 % of the mass of either; reported per file, no longer gated). The 101^3 wing is
extrapolation outside the fit's crop and its 34 % of the mass beyond 2 um halves the DC-normalised OTF at mid k (T13), so
the full-support files are NOT for decon; `--keep-full` also writes them as `<stem>_full.tif` (+ sidecar), not in the map.
The sidecar records the model support, the crop, the mass the crop removed and the edge-row loss of the written file.
`--max-edge-loss` now gates only the `--keep-full` files (the full-support files must still keep that loss small).

  python -m psf_tools.synthetic_psf_bands --out-dir psf/syn_20261204_final     # default fit, radians
  python -m psf_tools.synthetic_psf_bands --fit fit.json --zern-scaling opd --out-dir <dir>   # D02 rule

(A `__main__` entry rather than a function in make_synthetic_psfs.py: that script writes the old fixed 488/561
files and keeps doing so; this one has a different file layout, sidecar and band set.)
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from psf_tools import psf_lab_metrics as lm
from psf_tools.fit_synthetic_psf import load_measured, to_model
from psf_tools.make_synthetic_psfs import recentre, taper
from psf_tools.synthetic_opm_psf import OPMPSFModel, raw_psf

MEASURED_PSF = (
    "/mmfs2/scratch/SDSMT.LOCAL/bscott/DataUpload/PSF/20260910_averaged_psf.tif"
)
DEFAULT_FIT = (
    "/mmfs2/scratch/SDSMT.LOCAL/bscott/decon_sweeps/20261204_crispness/psf/"
    "fit_20261204_blurfree.json"
)  # D04: blur-free linear-loss fit of the 20260910 bead PSF at 488 / 517 nm
DEFAULT_ZERN_SCALING = "radians"  # D04; "opd" is the D02 constant-OPD rule
DZ_PSF_UM = 0.1
REF_LASER_NM = 488
# raw (k, u, v) support: k scan planes, u tilted pixels, v coverslip pixels (= file rows)
DEFAULT_SUPPORT = (101, 101, 101)
DEFAULT_DECON_CROP = (
    81,
    31,
    31,
)  # D05: the measured PSF's support, file order (k, rows=v, cols=u)
FWHM_SUPPORT = (
    81,
    31,
    31,
)  # support used to read a model's expected lab FWHM (the fit's crop)
FRAME_TAG = "file(k, rows=v coverslip, cols=u tilted) = raw(k,u,v).transpose(0,2,1); measured-PSF frame (staged rot90)"

# laser nm -> assumed emission nm and the fluorophores found on that line (T03); emission filters unknown
BANDS = {
    405: {"em_nm": 450, "fluorophores": ["Electra", "CalceinViolet"]},
    488: {"em_nm": 517, "fluorophores": ["mNeonGreen", "GFP"]},
    561: {"em_nm": 594, "fluorophores": ["mScarlet"]},
    638: {"em_nm": 665, "fluorophores": ["CF647"]},
}
ASSUMPTIONS = (
    "Emission filters are not recorded: emission wavelength = the fluorophore emission peak "
    "(405: 450, 488: 517, 561: 594, 638: 665 nm). Sheet scales with laser line / 488; pupil with emission."
)


def band_model(
    base: OPMPSFModel,
    fit_wavelength_um: float,
    laser_nm: float,
    em_nm: float,
    zern_scaling: str = DEFAULT_ZERN_SCALING,
) -> OPMPSFModel:
    """The fitted model moved to one band: emission wavelength in the pupil, sheet parameters x laser/488, and the
    Zernike radians either kept ("radians", the default, D04: the fitted 488 aberration also absorbs a pupil/clipping
    effect, and a constant-OPD extrapolation of it makes x non-monotone in wavelength) or x lambda_fit/lambda_em
    ("opd", the D02 rule: a constant optical path error). The fit's sub-voxel centre offsets are KEPT (they place the
    model's peak where the measured peak sits, so the 488 band reproduces the gated model); `make_band_psf` then
    integer-rolls the peak to the array centre, which is what `psf_gen_new` does to any PSF anyway (line 118)."""
    if zern_scaling not in ("opd", "radians"):
        raise ValueError(
            f"zern_scaling must be 'radians' (D04) or 'opd' (D02), not {zern_scaling!r}"
        )
    ratio = laser_nm / REF_LASER_NM
    sc = fit_wavelength_um / (em_nm / 1000.0) if zern_scaling == "opd" else 1.0
    return replace(
        base,
        wavelength_um=em_nm / 1000.0,
        zern={j: c * sc for j, c in base.zern.items()},
        sheet_sigma_um=base.sheet_sigma_um * ratio,
        tail_len_um=base.tail_len_um * ratio,
        lobe_off_um=base.lobe_off_um * ratio,
        lobe_sigma_um=base.lobe_sigma_um * ratio,
    )


def model_from_json(d: dict) -> OPMPSFModel:
    d = dict(d)
    d["zern"] = {int(j): float(c) for j, c in d.get("zern", {}).items()}
    return OPMPSFModel(**d)


def make_band_psf(
    m: OPMPSFModel, support=DEFAULT_SUPPORT, taper_frac: float = 0.15
) -> np.ndarray:
    """File-frame PSF (k, rows=v, cols=u), float32, sum 1, peak at the array centre, outer taper_frac tapered."""
    psf = taper(recentre(raw_psf(m, support)), taper_frac)
    psf = psf / psf.sum()
    return np.ascontiguousarray(psf.transpose(0, 2, 1), dtype=np.float32)


def file_to_raw(psf_file: np.ndarray) -> np.ndarray:
    """File frame (k, v, u) -> the model's raw frame (k, u, v)."""
    return np.asarray(psf_file, np.float64).transpose(0, 2, 1)


def expected_fwhm(m: OPMPSFModel) -> dict:
    """Lab FWHM {'z','y','x'} (um) a model gives, read on the fit's crop (81 x 31 x 31) with no taper."""
    return lm.lab_fwhm(
        raw_psf(m, FWHM_SUPPORT), m.dz_um, m.flip_u, m.xy_um, m.theta_deg
    )


def crop_to_peak(
    psf_file: np.ndarray, shape=DEFAULT_DECON_CROP
) -> tuple[np.ndarray, dict]:
    """D05: crop a file-frame PSF (k, rows, cols) to `shape` centred on its peak voxel (odd sizes put the peak at the
    centre voxel) and renormalise to sum 1 (float32). Returns (crop, info) with the origin, shape and the mass removed."""
    psf = np.asarray(psf_file)
    peak = np.unravel_index(int(np.argmax(psf)), psf.shape)
    start = tuple(p - s // 2 for p, s in zip(peak, shape))
    if any(st < 0 or st + s > n for st, s, n in zip(start, shape, psf.shape)):
        raise ValueError(
            f"crop {tuple(shape)} around the peak {peak} does not fit the support {psf.shape}"
        )
    crop = psf[tuple(slice(st, st + s) for st, s in zip(start, shape))].astype(
        np.float64
    )
    full_sum = float(np.asarray(psf, np.float64).sum())
    kept = float(crop.sum())
    out = np.ascontiguousarray(crop / kept, dtype=np.float32)
    return out, {
        "crop_kuv": [int(x) for x in shape],
        "crop_origin_kuv": [int(x) for x in start],
        "peak_kuv": [int(x) for x in peak],
        "crop_removed_mass": 1.0 - kept / full_sum,
    }


def sidecar_path(path: Path) -> Path:
    return Path(path).with_suffix(".json")


def write_psf(
    path: Path,
    psf_file: np.ndarray,
    m: OPMPSFModel,
    laser_nm: int,
    em_nm: int,
    fluorophores,
    fit_ref: str | None,
    gate: dict | None,
    support,
    extra: dict | None = None,
) -> dict:
    """Write the tif (ImageJ `spacing` = dz) and its sidecar; returns the sidecar dict."""
    import tifffile

    path = Path(path)
    tifffile.imwrite(
        path,
        np.asarray(psf_file, np.float32),
        imagej=True,
        metadata={"spacing": m.dz_um, "unit": "um"},
    )
    fw = lm.lab_fwhm(file_to_raw(psf_file), m.dz_um, m.flip_u, m.xy_um, m.theta_deg)
    side = {
        "kind": "synthetic_opm_psf",
        "file": path.name,
        "laser_nm": laser_nm,
        "emission_nm": em_nm,
        "fluorophores": list(fluorophores),
        "assumptions": ASSUMPTIONS,
        "dz_psf": m.dz_um,
        "xy_um": m.xy_um,
        "theta_deg": m.theta_deg,
        "frame": FRAME_TAG,
        "shape": list(psf_file.shape),
        "support_kuv": list(support),
        "sum": float(np.asarray(psf_file, np.float64).sum()),
        "model": m.to_json(),
        "fit_file": fit_ref,
        "gate": gate,
        "gate_status": (gate or {}).get("status", "not_checked"),
        "lab_fwhm_um": fw,
        "edge_row_loss": lm.psf_gen_new_edge_row_loss(psf_file),
        **(extra or {}),
    }
    sidecar_path(path).write_text(json.dumps(side, indent=1))
    return side


def check_band(psf_file: np.ndarray, sidecar: dict, rel_tol: float = 0.04) -> dict:
    """Do the PSF's lab widths match the band its sidecar names? The expected widths are regenerated from the
    sidecar's own model (laser and emission baked in), so a 488 PSF under a 561 sidecar fails."""
    m = model_from_json(sidecar["model"])
    wl_ok = abs(m.wavelength_um * 1000.0 - sidecar["emission_nm"]) < 0.5
    got = lm.lab_fwhm(file_to_raw(psf_file), m.dz_um, m.flip_u, m.xy_um, m.theta_deg)
    exp = expected_fwhm(m)
    rel = {a: got[a] / exp[a] - 1.0 for a in "zyx"}
    return {
        "ok": bool(wl_ok and all(abs(v) <= rel_tol for v in rel.values())),
        "wavelength_consistent": wl_ok,
        "fwhm_um": got,
        "expected_um": exp,
        "rel_err": rel,
        "rel_tol": rel_tol,
    }


def check_widths_grow_with_wavelength(widths_by_em: dict, axes="zyx") -> bool:
    """{emission_nm: {'z','y','x'}} -> True when every lab width grows strictly with the emission wavelength."""
    ems = sorted(widths_by_em)
    return all(
        widths_by_em[a][ax] < widths_by_em[b][ax]
        for a, b in itertools.pairwise(ems)
        for ax in axes
    )


def drift_u_per_k(psf_file: np.ndarray) -> float:
    """Slope of the tilted-axis (file axis 2) centroid against the scan plane k, px per plane, from the core
    (>= 5 % of the peak). The staged data and the measured PSF drift POSITIVE on axis 2 as k grows (T04,
    `fit_synthetic_psf.load_measured`: walk drift +1 px/plane on axis2); a streak seen in the thick-sheet limit."""
    k, v, u = np.nonzero(psf_file > 0.05 * psf_file.max())
    w = psf_file[k, v, u]
    kk, uu = k - np.average(k, weights=w), u - np.average(u, weights=w)
    return float(np.average(kk * uu, weights=w) / np.average(kk * kk, weights=w))


def _variants(a: np.ndarray):
    """The 16 axis flips x (axis 1, 2) transposes of a (k, rows, cols) volume, identity first."""
    for tr, flips in itertools.product(
        (False, True), itertools.product((False, True), repeat=3)
    ):
        v = a.transpose(0, 2, 1) if tr else a
        for ax, f in enumerate(flips):
            if f:
                v = np.flip(v, axis=ax)
        yield (tr, flips), v


def centre_crop(a: np.ndarray, shape) -> np.ndarray:
    sl = tuple(
        slice(n // 2 - s // 2, n // 2 - s // 2 + s) for n, s in zip(a.shape, shape)
    )
    return a[sl]


def frame_vs_measured(psf_file: np.ndarray, measured_file: np.ndarray) -> dict:
    """Correlate the PSF with the measured PSF under all 16 flips/transposes; the identity must win.
    A larger PSF is centre-cropped to the measured shape first."""
    ref = np.asarray(measured_file, np.float64)
    a = centre_crop(np.asarray(psf_file, np.float64), ref.shape)
    scores = {}
    for key, v in _variants(a):
        scores[str(key)] = float(np.corrcoef(v.ravel(), ref.ravel())[0, 1])
    best = max(scores, key=scores.get)
    ident = str((False, (False, False, False)))
    others = max(s for k, s in scores.items() if k != ident)
    # a PSF that is mirror symmetric in v (coverslip) ties with its v-flip: v handedness is not testable that
    # way, so a tie (within 1e-6) with the best variant passes
    return {
        "ok": bool(scores[ident] >= others - 1e-6),
        "best": best,
        "r_identity": scores[ident],
        "r_best_other": others,
        "scores": scores,
    }


def frame_upright(
    psf_file: np.ndarray, m: OPMPSFModel, min_angle_deg: float = 75.0
) -> dict:
    """Deskew-rotate the PSF with the model's geometry; a correctly framed PSF stands upright (long axis along
    lab z). A mirrored or mis-rotated file leans ~40 degrees."""
    ang = lm.upright_angle_deg(
        file_to_raw(psf_file), m.dz_um, m.flip_u, m.xy_um, m.theta_deg
    )
    return {
        "ok": ang >= min_angle_deg,
        "angle_deg": ang,
        "min_angle_deg": min_angle_deg,
    }


def write_set(
    out_dir: Path,
    base: OPMPSFModel,
    fit_wavelength_um: float,
    support=DEFAULT_SUPPORT,
    fit_ref: str | None = None,
    gate: dict | None = None,
    bands=None,
    max_edge_loss: float = 0.02,
    measured_file: np.ndarray | None = None,
    fit_note: str | None = None,
    zern_scaling: str = DEFAULT_ZERN_SCALING,
    decon_crop=DEFAULT_DECON_CROP,
    keep_full: bool = False,
) -> dict:
    """Write one decon PSF (the model support cropped to `decon_crop` around the peak, D05) + sidecar per band,
    `psf_map.json` (pointing at the cropped files) and `set_summary.json`; with `keep_full` also the full-support
    files `<stem>_full.tif`, not in the map. Returns the summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bands = bands if bands is not None else BANDS
    decon_crop = tuple(int(x) for x in decon_crop)
    psfs, summary = (
        {},
        {
            "support_kuv": list(support),
            "decon_crop_kuv": list(decon_crop),
            "keep_full": keep_full,
            "dz_psf": base.dz_um,
            "zern_scaling": zern_scaling,
            "bands": {},
        },
    )
    full_loss = 0.0
    for laser, b in sorted(bands.items()):
        m = band_model(base, fit_wavelength_um, laser, b["em_nm"], zern_scaling)
        full = make_band_psf(m, support)
        psf, crop_info = crop_to_peak(full, decon_crop)
        path = out_dir / f"syn_ex{laser}_em{b['em_nm']}_dz{base.dz_um:g}.tif"
        fr = (
            frame_vs_measured(psf, measured_file) if measured_file is not None else None
        )
        extra = {
            "zern_scaling": zern_scaling,
            "model_support_kuv": list(support),
            **crop_info,
            **(
                {
                    "frame_vs_measured": {
                        k: fr[k] for k in ("ok", "best", "r_identity", "r_best_other")
                    }
                }
                if fr
                else {}
            ),
        }
        side = write_psf(
            path,
            psf,
            m,
            laser,
            b["em_nm"],
            b["fluorophores"],
            fit_ref,
            gate,
            support,
            extra,
        )
        if keep_full:
            fpath = path.with_name(path.stem + "_full.tif")
            fside = write_psf(
                fpath,
                full,
                m,
                laser,
                b["em_nm"],
                b["fluorophores"],
                fit_ref,
                gate,
                support,
                {
                    "zern_scaling": zern_scaling,
                    "full_support_not_for_decon": True,
                    "decon_file": path.name,
                },
            )
            fside["fit_note"] = fit_note
            sidecar_path(fpath).write_text(json.dumps(fside, indent=1))
            full_loss = max(full_loss, max(fside["edge_row_loss"].values()))
        if fit_note:
            side["fit_note"] = fit_note
            sidecar_path(path).write_text(json.dumps(side, indent=1))
        chk = check_band(psf, side)
        loss = side["edge_row_loss"]
        summary["bands"][str(laser)] = {
            "file": str(path),
            "emission_nm": b["em_nm"],
            "lab_fwhm_um": side["lab_fwhm_um"],
            "crop_removed_mass": side["crop_removed_mass"],
            "edge_row_loss": loss,
            "band_check_ok": chk["ok"],
            "frame_vs_measured_r": fr["r_identity"] if fr else None,
        }
        psfs[str(laser)] = str(path.resolve())
        print(
            f"{path.name}: shape {psf.shape} lab FWHM z/y/x {side['lab_fwhm_um']['z']:.3f}/{side['lab_fwhm_um']['y']:.3f}/"
            f"{side['lab_fwhm_um']['x']:.3f} um; psf_gen_new edge-row loss subtracted {loss['subtracted']:.4f} "
            f"lost {loss['lost']:.4f}; crop removed {side['crop_removed_mass']:.4f} of the model mass; "
            f"band check {'ok' if chk['ok'] else 'FAILED'}",
            flush=True,
        )
    grows = check_widths_grow_with_wavelength(
        {b["em_nm"]: summary["bands"][str(k)]["lab_fwhm_um"] for k, b in bands.items()}
    )
    summary["widths_grow_with_emission"] = grows
    summary["fit_note"] = fit_note
    summary["warnings"] = []
    if not grows:
        bad = [
            f"{ax}: "
            + " , ".join(
                f"{summary['bands'][str(k)]['lab_fwhm_um'][ax]:.3f}"
                for k in sorted(bands)
            )
            for ax in "zyx"
            if not check_widths_grow_with_wavelength(
                {
                    b["em_nm"]: summary["bands"][str(k)]["lab_fwhm_um"]
                    for k, b in bands.items()
                },
                (ax,),
            )
        ]
        summary["warnings"].append(
            "lab FWHM does NOT grow with emission wavelength (405, 488, 561, 638 order) in "
            + "; ".join(bad)
        )
    summary["max_edge_loss"] = max(
        max(v["edge_row_loss"].values()) for v in summary["bands"].values()
    )
    # D05: the cropped decon files are like the measured PSF (~27 % subtracted): reported, not gated; only the
    # --keep-full files must keep the loss small
    summary["max_edge_loss_full"] = full_loss if keep_full else None
    summary["edge_loss_ok"] = (full_loss < max_edge_loss) if keep_full else True
    (out_dir / "psf_map.json").write_text(
        json.dumps(
            {
                "version": 1,
                "key": "excitation_nm",
                "tolerance_nm": 5,
                "psfs": psfs,
                "default": None,
            },
            indent=1,
        )
    )
    (out_dir / "set_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--fit",
        type=Path,
        default=Path(DEFAULT_FIT),
        help="fit json from `fit_synthetic_psf --loss linear` (default: the D04 blur-free fit)",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--measured",
        type=Path,
        default=Path(MEASURED_PSF),
        help="the PSF the fit used (gate + frame check)",
    )
    ap.add_argument(
        "--support",
        type=int,
        nargs=3,
        metavar=("K", "U", "V"),
        default=list(DEFAULT_SUPPORT),
    )
    ap.add_argument(
        "--decon-crop",
        type=int,
        nargs=3,
        metavar=("K", "ROWS", "COLS"),
        default=list(DEFAULT_DECON_CROP),
        help="D05: the decon files are the model support cropped to this (file order k, rows, cols) around "
        "the peak voxel and renormalised (default 81 31 31 = the measured PSF's support)",
    )
    ap.add_argument(
        "--keep-full",
        action="store_true",
        help="also write the full-support PSFs as <stem>_full.tif (+ sidecar), not referenced by psf_map.json",
    )
    ap.add_argument(
        "--max-edge-loss",
        type=float,
        default=0.02,
        help="psf_gen_new edge-row loss bound, applied only to the --keep-full files (D05)",
    )
    ap.add_argument(
        "--fit-note",
        default=None,
        help="free text stored in every sidecar (e.g. which D02 variant this fit is)",
    )
    ap.add_argument(
        "--zern-scaling",
        choices=("radians", "opd"),
        default=DEFAULT_ZERN_SCALING,
        help="band Zernike scaling: radians = fitted radians unscaled (D04, default); "
        "opd = radians x lambda_fit/lambda_em (D02, constant optical path error)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit 3 when the widths do not grow with the emission wavelength",
    )
    a = ap.parse_args(argv)
    d = json.loads(a.fit.read_text())
    r = d["results"][0]
    base = to_model(
        np.array(r["x"]),
        OPMPSFModel(
            wavelength_um=d["wavelength_um"],
            dz_um=d["dz"],
            flip_u=r["flip_u"],
            flip_k=r["flip_k"],
        ),
    )
    gate = None
    if a.measured.exists():
        meas = load_measured(a.measured)
        gate = lm.gate_metrics(
            raw_psf(base, meas.shape),
            meas,
            base.dz_um,
            base.flip_u,
            base.xy_um,
            base.theta_deg,
        )
        gate = {"status": "passed" if gate["passed"] else "failed", **gate}
    if gate is None or gate["status"] != "passed":
        print(
            "!"
            * 78
            + f"\n!!! D02 GATE {'NOT CHECKED (no measured PSF)' if gate is None else 'FAILED'}: "
            "the PSFs are written with `gate: failed` in their sidecars; do not use them as a pass.\n"
            + "!"
            * 78
        )
        if gate is None:
            gate = {"status": "not_checked"}
    else:
        print(
            f"D02 gate passed: {json.dumps(gate['fwhm_rel_err'])} peak {gate['peak_ratio']:.3f} "
            f"r {gate['pearson_r_ge_0.05peak']:.4f}"
        )
    summary = write_set(
        a.out_dir,
        base,
        d["wavelength_um"],
        tuple(a.support),
        str(a.fit),
        gate,
        max_edge_loss=a.max_edge_loss,
        fit_note=a.fit_note,
        zern_scaling=a.zern_scaling,
        decon_crop=tuple(a.decon_crop),
        keep_full=a.keep_full,
        measured_file=meas.transpose(0, 2, 1) if a.measured.exists() else None,
    )
    if not summary["edge_loss_ok"]:
        print(
            f"!!! psf_gen_new edge-row loss {summary['max_edge_loss_full']:.4f} >= {a.max_edge_loss} on a --keep-full file: widen the support"
        )
        return 2
    for w in summary["warnings"]:
        print(f"!!! WARNING: {w}")
    return 3 if (a.strict and summary["warnings"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
