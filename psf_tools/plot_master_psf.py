#!/usr/bin/env python3
"""Plot the XY and YZ maximum-intensity projections of a master PSF TIFF to a PNG.

Run:  python psf_tools/plot_master_psf.py --psf <psf.tif> [--out <psf.png>]
With no --out the PNG is written next to the PSF, with the PSF's name and a .png suffix.
"""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--psf", required=True, type=Path, help="master PSF TIFF")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output PNG (default: next to the PSF, same name, .png)",
    )
    args = parser.parse_args(argv)

    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile

    data = tifffile.imread(args.psf)

    while data.ndim > 3:
        data = data[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(np.max(data, axis=0), cmap="magma")
    axes[0].set_title("Master PSF XY MIP")
    axes[0].axis("off")

    axes[1].imshow(np.max(data, axis=2), cmap="magma")
    axes[1].set_title("Master PSF YZ MIP (showing shear)")
    axes[1].axis("off")

    out_png = args.out if args.out is not None else args.psf.with_suffix(".png")
    fig.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved Master PSF visualization to {out_png}")


if __name__ == "__main__":
    main()
