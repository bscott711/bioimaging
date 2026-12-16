"""Shared by the one-off PSF/decon sweep scripts in this package (not production code).

The sweeps put tickets in the BACKFILL queue (`<jobs>/queue`). Production backfill
only queues through `lanes.backfill_admission` (no ticket while a live acquisition
holds the lease, and no more than a cap in flight); these helpers give the sweeps the
same rule, so a 50-ticket sweep cannot starve a live run or flood the queue (PSF-08).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from opym import lanes

# In-flight cap for a sweep when OPYM_BACKFILL_MAX_INFLIGHT is unset (a manual run;
# the backfill unit sets that variable and the sweep then follows it).
DEFAULT_SWEEP_MAX_INFLIGHT = 4


def sweep_max_inflight() -> int:
    raw = os.environ.get("OPYM_BACKFILL_MAX_INFLIGHT", "").strip()
    return int(raw) if raw else DEFAULT_SWEEP_MAX_INFLIGHT


def jobs_base() -> Path:
    """The jobs directory the queue, `completed/` and `failed/` live in.

    Honours PETAKIT_JOBS_DIR.
    """
    return lanes.jobs_dir()


def submit_admitted(submit, /, *args, poll_s: float = 10.0, **kwargs):
    """Call ``submit(*args, **kwargs)`` once the backfill lane is open, under the
    admission lock, and return its result. Blocks (polling every ``poll_s``) while a
    live lease is fresh or the lane is at its cap."""
    cap = sweep_max_inflight()
    announced = False
    while True:
        with lanes.backfill_admission(cap) as admitted:
            if admitted:
                return submit(*args, **kwargs)
        if not announced:
            print(
                "backfill lane closed (live acquisition or queue full); "
                "waiting to submit...",
                flush=True,
            )
            announced = True
        time.sleep(poll_s)
