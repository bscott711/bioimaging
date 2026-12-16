#!/usr/bin/env python3
"""One-off experiment (NOT library code, not imported by production or tests): deskew
one timepoint of one cell at sheet angles 5..85 deg with a given PSF, one pipeline job
per angle.

Hard-wired to one dataset (below) and it writes its `AngleSweep_v2` output directory
INSIDE that raw dataset folder, so it needs editing for any other use (review PSF-08).
Tickets go through the backfill admission lane (`psf_tools._sweep_common`), never around
a live run.

  uv run python -m psf_tools.sweep_deskew_angles --psf <psf.tif>
      --psf-dz-um <z-step of that PSF>

The PSF is a required argument: this script used to default to the 20260622 PSF while
production decon uses a newer one (OR-04). The PSF's own z-step is also required (a PSF
file without a `spacing` tag cannot say it).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr
from opym import lanes
from opym.metadata import GUESSED_Z_STEP_UM, parse_z_step
from opym.petakit import submit_pipeline_job, wait_for_job
from opym.roi_detect import auto_detect_rois
from opym.utils import orient_zyx_for_dsr

from psf_tools._sweep_common import submit_admitted

target_path = Path(
    "/mmfs1/scratch/SDSMT.LOCAL/bscott/DataUpload/20260402_py_FLM_2XFyve_mSca_mem_NG/cell/cell_MMStack_Pos0.ome.tif"
)
# _v2: the pipeline fix (dz_psf resampling, axis-order correction, GPU
# concurrency lock) landed after the original AngleSweep/ results were
# collected, so those are stale/pre-fix. Writing to a new directory rather
# than overwriting them.
output_dir_base = Path(
    "/mmfs1/scratch/SDSMT.LOCAL/bscott/DataUpload/20260402_py_FLM_2XFyve_mSca_mem_NG/cell/cell_MMStack_Pos0/Decon/AngleSweep_v2"
)


def main(psf_path, psf_dz_um):
    print(f"Reading target: {target_path}")
    store = tifffile.imread(str(target_path), aszarr=True)
    z = zarr.open(store, mode="r")

    z_step_um = parse_z_step(target_path, default_z_step=GUESSED_Z_STEP_UM)

    top_roi, bot_roi = auto_detect_rois(z)
    roi = top_roi if top_roi else bot_roi
    if not roi:
        roi = (slice(None), slice(None))

    t, c = 0, 0
    c_axis = 1 if z.shape[1] < z.shape[2] else 2

    print(f"Extracting T={t}, C={c} with ROI={roi}...")
    if z.ndim == 5:
        if c_axis == 1:
            cropped = np.array(z[t, c, :, roi[0], roi[1]])
        else:
            cropped = np.array(z[t, :, c, roi[0], roi[1]])
    else:
        raise ValueError("Expected 5D data")
    cropped = orient_zyx_for_dsr(cropped)

    angles = range(5, 90, 5)  # 5 to 85

    # Submitted sequentially (submit -> wait -> next) rather than all at once.
    # The server now enforces its own one-job-per-GPU lock, but doing it here
    # too gives an explicit per-angle pass/fail record instead of silently
    # missing directories if something still goes wrong (e.g. GPU OOM from
    # some other job on the node) -- a burst submission previously dropped
    # 2 of 17 angles to OOM with no obvious sign in compare_angles_napari.py.
    succeeded = []
    failed = []
    for angle in angles:
        angle = float(angle)
        print(f"Submitting job for angle {angle}...")

        shm_path = Path(f"/dev/shm/opym_jobs/sweep_{angle}.zarr")
        shm_path.parent.mkdir(exist_ok=True, parents=True)
        zarr.save(shm_path, cropped)

        # run_gpu_pipeline outputs .zarr
        output_file = output_dir_base / f"Angle_{angle}" / "DSR" / f"sweep_{angle}.zarr"
        output_file.parent.mkdir(parents=True, exist_ok=True)

        job_path = submit_admitted(
            submit_pipeline_job,
            output_file=output_file,
            shm_path=shm_path,
            psf_paths=[psf_path],
            z_step_um=z_step_um,
            sheet_angle_deg=angle,
            dz_psf=psf_dz_um,
            save_zarr=True,
            queue_dir=lanes.backfill_queue_dir(),
        )

        ok = wait_for_job(job_path, poll_interval=2)
        if ok:
            succeeded.append(angle)
        else:
            failed.append(angle)
            print(
                f"WARNING: angle {angle} FAILED -- check {lanes.jobs_dir() / 'failed'}/"
            )

    print(f"\nSweep complete: {len(succeeded)} succeeded, {len(failed)} failed.")
    if failed:
        print(
            "Failed angles (missing/stale output, do not trust these in "
            f"compare_angles_napari.py): {failed}"
        )
    print(f"Succeeded angles: {succeeded}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--psf", type=Path, required=True, help="PSF TIFF to deconvolve with"
    )
    ap.add_argument(
        "--psf-dz-um",
        type=float,
        required=True,
        help="z-step the PSF was acquired at, microns (the matching bead stack's step)",
    )
    a = ap.parse_args()
    if not a.psf.is_file():
        raise SystemExit(f"PSF not found: {a.psf}")
    main(str(a.psf), a.psf_dz_um)
