"""One-off diagnostic (not a library, not on any production path): Gaussian-fit
the three axis profiles through the peak of a PSF TIFF and print the sigmas.

The first axis is the RAW scan axis of a skewed (z, y, x) stack, so its sigma in
microns is `sigma_px * dz_um` along the scan, NOT corrected for the skew angle
and not a true axial width (PSF-13). Paths and the step are arguments, not
hard-coded.

  uv run python -m psf_tools.measure_psf --psf <psf.tif> --dz-um 0.1
"""

import argparse
from pathlib import Path

import tifffile
import numpy as np
from scipy.optimize import curve_fit

from opym.store import XY_PIXEL_SIZE_UM


def gaussian_1d(x, a, x0, sigma, offset):
    return a * np.exp(-((x - x0) ** 2) / (2 * sigma**2)) + offset


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--psf",
        type=Path,
        required=True,
        help="PSF TIFF, (z, y, x) or with leading singleton axes",
    )
    ap.add_argument(
        "--dz-um",
        type=float,
        required=True,
        help="step along the first (scan) axis, microns",
    )
    args = ap.parse_args(argv)

    psf = tifffile.imread(args.psf)
    while psf.ndim > 3:
        psf = psf[0]

    z_idx, y_idx, x_idx = np.unravel_index(np.argmax(psf), psf.shape)
    print(f"Center at Z={z_idx}, Y={y_idx}, X={x_idx}")

    z_prof = psf[:, y_idx, x_idx]
    y_prof = psf[z_idx, :, x_idx]
    x_prof = psf[z_idx, y_idx, :]

    try:
        popt_z, _ = curve_fit(
            gaussian_1d,
            np.arange(len(z_prof)),
            z_prof,
            p0=[np.max(z_prof), z_idx, 2.0, 0],
        )
        popt_y, _ = curve_fit(
            gaussian_1d,
            np.arange(len(y_prof)),
            y_prof,
            p0=[np.max(y_prof), y_idx, 2.0, 0],
        )
        popt_x, _ = curve_fit(
            gaussian_1d,
            np.arange(len(x_prof)),
            x_prof,
            p0=[np.max(x_prof), x_idx, 2.0, 0],
        )

        print(
            f"PSF Sigmas (pixels): Z={abs(popt_z[2]):.2f}, Y={abs(popt_y[2]):.2f}, X={abs(popt_x[2]):.2f}"
        )
        print(
            f"PSF Sigmas (microns; Z is along the raw scan axis, not skew-corrected): "
            f"Z={abs(popt_z[2]) * args.dz_um:.2f}, Y={abs(popt_y[2]) * XY_PIXEL_SIZE_UM:.2f}, "
            f"X={abs(popt_x[2]) * XY_PIXEL_SIZE_UM:.2f}"
        )
    except Exception as e:
        print(e)


if __name__ == "__main__":
    main()
