#!/usr/bin/env python3
"""Entry point: opym-backfill -- bulk crop/zarr/deskew/MIP backfill.

Deconvolution is opt-in via --decon-psf; without it this is the
deskew-only pipeline it has always been.

Thin orchestrator, matching the run_pipeline_cli.py convention: business logic lives in backfill/, this just parses args.
"""

import argparse
import errno
import fcntl
import os
import sys
from pathlib import Path

from opym.registry import StatusRegistry

from backfill.cli import DEFAULT_REGISTRY_PATH, run_backfill, watch_backfill
from backfill.pipeline import resolve_decon_psf

DEFAULT_ROOTS = [
    Path("/mmfs1/scratch/jacks.local/microscopy"),
    Path("/mmfs1/scratch/SDSMT.LOCAL/bscott/DataUpload"),
    Path("/mmfs2/scratch/SDSMT.LOCAL/bscott/DataUpload"),
]


LOCK_NAME = ".opym-backfill.lock"


class AlreadyRunningError(RuntimeError):
    """Another opym-backfill orchestrator holds the lock beside the registry."""


def acquire_single_instance_lock(registry_path: Path):
    """Take a non-blocking exclusive flock on ``<registry dir>/.opym-backfill.lock``.

    Two orchestrators on one registry share its pool, tickets and stage
    transitions, so a manual one-shot or ``--retry-failed`` run while the
    ``opym-backfill`` service is mid-pass must not start. The lock is held for
    as long as the returned file object stays open (keep a reference for the
    life of the process); the kernel drops it when the process exits, so a
    crashed service never leaves a stale lock behind. Returns None (after a
    warning on stderr) if the lock itself cannot be taken for a reason other
    than a live holder. ``flock`` is node-local on GPFS, which is enough: only
    micro001 runs the backfill.
    """
    lock_path = Path(registry_path).expanduser().parent / LOCK_NAME
    handle = None
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path, "a+")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if handle is not None:
            handle.close()
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise AlreadyRunningError(
                f"another opym-backfill is already running on this registry (lock {lock_path}). "
                "Stop it first (systemctl --user stop opym-backfill) before a manual run "
                "or --retry-failed; --dry-run is allowed while it runs."
            ) from None
        # Any other failure (ENOLCK, EOPNOTSUPP, EIO, an unwritable dir...) is not
        # "already running": exiting 1 would put the service in a restart loop.
        name = errno.errorcode.get(exc.errno, str(exc.errno))
        print(
            f"[backfill] WARNING: single-instance lock unavailable ({name}): "
            "running WITHOUT the guard",
            file=sys.stderr,
        )
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Bulk backfill: crop -> channel-remap -> zarr -> [optional decon] "
            "-> deskew/rotate -> MIP, across every raw OPM acquisition found "
            "under the given data roots. Decon is off unless --decon-psf is given."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=DEFAULT_ROOTS,
        help="Data roots to walk independently (no cross-root deduplication -- see the plan doc).",
    )
    parser.add_argument(
        "--registry-path",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="SQLite status registry path (also read by the opym-dashboard repo).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Crop-stage worker processes (default: min(8, cpu_count//2)).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only run discovery and print what would be processed -- no writes, no submissions.",
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help=(
            "Run real discovery and register every dataset as pending in the "
            "status registry (so the dashboard shows the real backlog), but "
            "stop before any crop/deskew/MIP work or MATLAB ticket submission."
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=30.0,
        help="Seconds between deskew-ticket resolution checks once cropping is done.",
    )
    parser.add_argument(
        "--mip-fps",
        type=float,
        default=12.0,
        help="Frame rate for encoded MIP movies.",
    )
    parser.add_argument(
        "--decon-psf",
        type=Path,
        default=None,
        help=(
            "Deconvolve with this PSF before deskewing, writing to DSR_decon/ "
            "instead of DSR_nodecon/ so existing no-decon output is preserved. "
            "Omit for deskew-only (the default, unchanged). The PSF must be a "
            "measured, skewed-space PSF whose 3rd MATLAB dimension is the scan "
            "axis; see backfill/pipeline.py's build_decon_staging_dir."
        ),
    )
    parser.add_argument(
        "--reprocess-legacy-decon",
        action="store_true",
        help=(
            "Also re-deconvolve datasets whose output predates decon-parameter "
            "provenance (a NULL decon_params fingerprint). Off by default: those "
            "were made with unknown -- in practice pre-super4 -- OMW settings, so "
            "treating them as stale re-submits the entire legacy corpus at once. "
            "Turn it on deliberately, when you mean to run that batch."
        ),
    )
    parser.add_argument(
        "--watch",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Run forever instead of once, re-scanning the data roots every SECONDS "
            "so new uploads are picked up without a manual re-run. Intended for a "
            "persistent service (see deploy/opym-backfill.service)."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Before starting, let datasets the backfill gave up on (a stage "
            "failed several times in a row) be retried. Use after fixing the "
            "cause; they are skipped otherwise."
        ),
    )
    args = parser.parse_args()

    # Before anything writes to the registry (including --retry-failed). A
    # dry run is a read-only preview and may run beside the service. Bound to
    # a name so the lock lives as long as the process.
    if not args.dry_run:
        try:
            _instance_lock = acquire_single_instance_lock(args.registry_path)
        except AlreadyRunningError as exc:
            print(f"[backfill] {exc}", file=sys.stderr)
            sys.exit(1)

    # Exported rather than threaded through as an argument: the backfill fans
    # datasets out across a process pool, and an env var reaches every worker
    # without changing any worker signature -- the same mechanism
    # OPYM_ZARR_MAX_TIMEPOINTS / OPYM_ZARR_ALLOW_DEFAULT_Z_STEP already use.
    # backfill.pipeline.resolve_decon_psf() reads it.
    if args.decon_psf is not None:
        psf = args.decon_psf.expanduser().resolve()
        if not psf.is_file():
            parser.error(f"--decon-psf {psf} is not a file")
        os.environ["OPYM_DECON_PSF"] = str(psf)
        print(f"[backfill] Deconvolution ENABLED with PSF {psf}")
        print("[backfill] Output -> DSR_decon/ (DSR_nodecon/ left untouched)")

    if args.watch is None:
        # One-shot: a missing PSF would make run_backfill skip every pass and
        # return normally. Fail loudly instead (the watch service retries).
        try:
            resolve_decon_psf()
        except FileNotFoundError as e:
            parser.exit(2, f"[backfill] ERROR: {e}\n")

    # Same env-var rationale as --decon-psf above;
    # backfill.pipeline.reprocess_legacy_decon() reads it.
    if args.reprocess_legacy_decon:
        os.environ["OPYM_DECON_REPROCESS_LEGACY"] = "1"
        print(
            "[backfill] Legacy (unknown-parameter) decon output WILL be "
            "re-deconvolved with the current settings"
        )

    if args.retry_failed and not args.dry_run:
        with StatusRegistry(args.registry_path) as registry:
            cleared = registry.clear_gave_up()
        print(f"[backfill] --retry-failed: {cleared} given-up stage(s) will be retried")

    if args.watch is not None:
        watch_backfill(
            roots=args.roots,
            registry_path=args.registry_path,
            workers=args.workers,
            dry_run=args.dry_run,
            discover_only=args.discover_only,
            poll_interval_s=args.poll_interval,
            mip_fps=args.mip_fps,
            watch_interval_s=args.watch,
        )
    else:
        run_backfill(
            roots=args.roots,
            registry_path=args.registry_path,
            workers=args.workers,
            dry_run=args.dry_run,
            discover_only=args.discover_only,
            poll_interval_s=args.poll_interval,
            mip_fps=args.mip_fps,
        )


if __name__ == "__main__":
    main()
