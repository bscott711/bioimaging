"""One-off experiment (NOT library code, not imported by production or tests; review
PSF-08): 2 x 25 decon iteration counts on one hard-wired dataset, then a deskew of each.

Its Decon_* result folders are written INSIDE that raw dataset. Tickets go through the
backfill admission lane (`psf_tools._sweep_common`), and completion is watched in the
real jobs directory (it used to watch `~/petakit_jobs`, which does not exist). The PSF
and its z-step are required arguments (OR-04: the old 20260622 default was superseded).

  uv run python -m psf_tools.decon_iteration_sweep --psf <psf.tif> --dz-psf <step>
"""

import argparse
import time
import sys
from pathlib import Path
from opym import lanes
from opym.petakit import submit_remote_decon_job, submit_remote_deskew_job

from psf_tools._sweep_common import jobs_base, submit_admitted


def main(psf_path, dz_psf):
    target_dir = Path(
        "/mmfs2/scratch/SDSMT.LOCAL/bscott/DataUpload/20260402_py_FLM_2XFyve_mSca_mem_NG/20260402_py_FLM_2XFyve_mSca_mem_NG/cell/cell_MMStack_Pos0_test"
    )
    psf_path = Path(psf_path)
    # Both z-steps are required by the decon jobType: psf_gen_new decimates the
    # PSF's z by z_step_um/dz_psf, so a guessed default shrinks it silently.
    z_step_um = 0.3  # this dataset's scan step, same value the deskew below uses
    # dz_psf: the PSF file's own z-step, passed in
    base_dir = jobs_base()

    # Ensure opym is in path if this script runs directly from bioimaging

    tif_files = list(target_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"No TIF files found in {target_dir}")

    first_tif = tif_files[0].name
    import re

    match = re.match(r"(.*?)_T\d+\.tif", first_tif)
    if match:
        channel_pattern = match.group(1)
    else:
        channel_pattern = first_tif.replace(".tif", "")

    print(f"✅ Auto-detected channel pattern: {channel_pattern}")

    decon_tickets = []

    print("🚀 Queuing 50 Decon sweep jobs...")

    # Submit 50 decon jobs
    for method in ["simplified", "omw"]:
        for iters in range(1, 26):
            result_dir = f"Decon_{method}_Iter{iters:02d}"

            ticket = submit_admitted(
                submit_remote_decon_job,
                input_target=target_dir,
                psf_paths=psf_path,
                iterations=iters,
                gpu_job=True,
                skewed=True,
                result_dir_name=result_dir,
                channel_patterns=[channel_pattern],
                rl_method=method,
                z_step_um=z_step_um,
                dz_psf=dz_psf,
                queue_dir=lanes.backfill_queue_dir(),
            )
            decon_tickets.append((ticket, result_dir))
            # Sleep 5ms to guarantee unique timestamps for the ticket filenames
            time.sleep(0.005)

    print(f"✅ Dispatched {len(decon_tickets)} Decon jobs concurrently!")

    # Wait for decon jobs
    start_time = time.time()
    while True:
        elapsed = int(time.time() - start_time)
        completed = 0
        failed = 0

        for t, _ in decon_tickets:
            if (base_dir / "completed" / t.name).exists():
                completed += 1
            elif (base_dir / "failed" / t.name).exists():
                failed += 1

        sys.stdout.write(
            f"\r⏱️  Decon Sweep Elapsed: {elapsed}s "
            f"| Completed: {completed}/50 | Failed: {failed}/50{' ' * 5}"
        )
        sys.stdout.flush()

        if failed > 0:
            print(f"\n❌ Decon jobs started failing. Check logs for details.")
            break

        if completed == len(decon_tickets):
            print(f"\n✅ All {len(decon_tickets)} Decon jobs completed in {elapsed}s!")
            break

        time.sleep(2)

    print("\n🚀 Queuing 50 Deskew sweep jobs...")
    deskew_tickets = []

    # Submit 50 deskew jobs
    for t, result_dir in decon_tickets:
        decon_output_dir = target_dir / result_dir

        ticket = submit_admitted(
            submit_remote_deskew_job,
            input_target=decon_output_dir,
            sheet_angle_deg=60.0,
            z_step_um=0.3,
            rotate=True,
            reverse=True,
            queue_dir=lanes.backfill_queue_dir(),
        )
        deskew_tickets.append(ticket)

    print(f"✅ Dispatched {len(deskew_tickets)} Deskew jobs concurrently!")

    # Wait for deskew jobs
    start_time = time.time()
    while True:
        elapsed = int(time.time() - start_time)
        completed = 0
        failed = 0

        for t in deskew_tickets:
            if (base_dir / "completed" / t.name).exists():
                completed += 1
            elif (base_dir / "failed" / t.name).exists():
                failed += 1

        sys.stdout.write(
            f"\r⏱️  Deskew Sweep Elapsed: {elapsed}s "
            f"| Completed: {completed}/50 | Failed: {failed}/50{' ' * 5}"
        )
        sys.stdout.flush()

        if failed > 0:
            print(f"\n❌ Deskew jobs started failing. Check logs for details.")
            break

        if completed == len(deskew_tickets):
            print(
                f"\n✅ All {len(deskew_tickets)} Deskew jobs completed in {elapsed}s!"
            )
            break

        time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--psf", type=Path, required=True, help="PSF TIFF to deconvolve with"
    )
    ap.add_argument(
        "--dz-psf",
        type=float,
        required=True,
        help="z-step the PSF was acquired at, microns",
    )
    a = ap.parse_args()
    if not a.psf.is_file():
        raise SystemExit(f"PSF not found: {a.psf}")
    main(a.psf, a.dz_psf)
