"""The once roll: every in-scope dataset gets the `once_prod` product (D11).

`python -m backfill.once_roll {run,plan,status,release-old,retry}`. The unit
`deploy/opym-once-roll.service` runs `run`; README "Once roll" has the commands.

Per dataset (one worker process per GPU, `OPYM_ONCE_GPUS`):

1. write: `opym.dealias_lane.run_once_prod` builds `viewer/.once/<leaf>_dsr.ome.zarr`
   (the final folder name, so its name fields are already production's), resumable
   per timepoint, on CUDA only (`device="cuda"`): a worker whose process sees no usable
   CUDA, or cannot read its GPU's free memory, starts no dataset and waits; the CUDA
   device's name and index go in the ledger and the provenance;
2. verify: the marker reads back through `opym.store.once_product` with this
   route_version, every (t, c) of the n_t_used prefix is recorded and its level-0
   volume has chunks, and the product holds every channel and timepoint the old
   product holds (`coverage_refusal`; else `skipped`, sticky, the temporary kept);
3. busy re-check (no session, live work, ticket, registry stage or raw write for it),
   coverage again, and the triage label re-read: `delete` now means state `held`,
   nothing renamed or removed after that (also re-read before the mips and the release);
4. swap, only while `swap_held` is None (`OPYM_ONCE_SWAP`, and D10's deploy order:
   opym-backfill restarted with the guard, `swap_gate`; else the row waits at
   `written`), intent recorded first: `<leaf>_dsr.ome.zarr` -> `<leaf>_dsr_prod.ome.zarr`,
   then `.once/<leaf>_dsr.ome.zarr` -> `<leaf>_dsr.ome.zarr`; the standard path's
   marker must equal the verified one; then `mip_movies/` is rebuilt with
   bioimaging's own call (`backfill.cli`'s processed-store branch);
5. release: the old product, by the exact path recorded in the ledger, after the
   checks in `release_refusals`; `OPYM_ONCE_KEEP_OLD=1` or `OPYM_ONCE_HOLD` keeps it
   (state `hold_old`, `release-old <key>` removes it later). Nothing else is removed:
   DSR_decon TIFFs, `.cxc`, raw data and mirrors are listed (`left_paths`), never
   touched.

The ledger (SQLite, WAL, `OPYM_ONCE_LEDGER`) is the source of truth: one transaction
per state change, events (the manifest) for every rename and removal. On start every
non-terminal row is reconciled with the disk before any work: disk alone never
removes anything, the ledger alone never skips a dataset. SIGTERM: the lane's `gate`
returns False after the timepoint in flight, renames finish, a release stops between
directories (redone with the same checks on the next start), workers exit 0. A pause
(live or warm lease, stream session, queued live ticket) also makes the gate return
False: the worker frees its GPU memory, waits for idle, then for free VRAM as before a
new dataset, and resumes the same dataset.

Queue: labels re-read from the dashboard's `triage.sqlite3` (read only) at each pick;
keep, then interrogate, then no label, newest acquisition first within each; a
dataset whose run was interrupted goes first. `delete` is dropped, a done dataset is
left as it is.

OME-TIFF raw (old Micro-Manager MMStack acquisitions, read through
`opym.dealias_tiff.open_tiff_raw`) is opt-in per dataset and held by default:
only a `keep` or `interrogate` dataset whose key is in `OPYM_ONCE_TIFF_KEYS` (or
`*`) is claimed, never an unlabelled one (`plan` lists those apart). Its once grid
must equal the old product's (else `skipped`), and before its swap the once product
must pass `orientation_check` against the old one (else `held`, nothing renamed);
`OPYM_ONCE_TIFF_HOLD` (default 1) keeps its old product (`hold_old`).
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LEDGER = Path(
    "/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill/once_roll/ledger.sqlite3"
)
LOCK_NAME = ".once-roll.lock"
STATUS_NAME = "status.json"
# bioimaging's .venv-once records the omw_torch commit it installed here
# (scripts/build_once_venv.sh).
VENV_RECORD = "once-venv.json"

MIN_STEP_UM = 0.4  # D11 scope: scan step >= 0.4 um
SETTLE_S = 900.0  # opym.stream.bfill.DEFAULT_SETTLE_S: nothing written for 15 min
LOCK_STALE_S = 600.0  # opym.stream.bfill.LOCK_STALE_S
MIP_FPS = 12.0  # backfill.cli's default mip_fps; the backfill unit passes no override
MAX_ATTEMPTS = 3
# Projection only: a once product holds about 0.71 apparent bytes per level-0 voxel
# (330 MB per channel-volume at 419x1458x759, pyramid and MIP included; T44 sec. 3).
ONCE_BYTES_PER_L0_VOXEL = 0.71

LABEL_RANK = {"keep": 0, "interrogate": 1}  # no label: 2; delete: never queued
NO_LABEL_RANK = 2

# OME-TIFF raw: opt-in per key (`OPYM_ONCE_TIFF_KEYS`), keep / interrogate only
RAW_ZARR = "zarr"
RAW_TIFF = "ome-tiff"
TIFF_SUFFIXES = (".ome.tif", ".ome.tiff")
TIFF_LABELS = ("keep", "interrogate")
TIFF_ALL = "*"
TIFF_SKIP = "OME-TIFF raw"  # every TIFF-only skip reason starts with this
TIFF_UNLABELLED = f"{TIFF_SKIP}, unlabelled (needs the user's word)"
TIFF_NOT_KEYED = f"{TIFF_SKIP}, held (key not in OPYM_ONCE_TIFF_KEYS)"
GRID_SKIP = "grid differs from old product"
ORIENT_HELD = "orientation check failed"

# The orientation check (`orientation_check`): Pearson r of the once product against the
# old product per (t, c), on pyramid level 2 (4x downsampled by means: a low pass), of
# the detail finer than a 3-voxel box (1.6 um), over the voxels both hold; and of the
# once product y-mirrored, z-mirrored and transposed (y, x), which must score lower.
# Calibrated on 24 real volumes (T62; README "Once roll"): correct products r 0.580 to
# 0.969, the controls at most 0.382 (a z-mirror of a cell centred in z), margins >= 0.418.
ORIENT_R_MIN = 0.5
ORIENT_MARGIN = 0.25
ORIENT_LEVEL = 2
ORIENT_BOX = 3
ORIENT_TIMES = 3  # timepoints compared: first, middle, last
STATES = (
    "queued",
    "running",
    "written",
    "swapping",
    "swapped",
    "releasing",
    "done",
    "hold_old",
    "held",
    "skipped",
    "failed",
)
TERMINAL = ("done", "hold_old", "held", "skipped", "failed")
LANE_SKIP = "lane: "  # a skip the lane found (scans do not clear it)
COVER_SKIP = (
    "coverage: "  # the product does not cover the old one (scans do not clear it)
)
STICKY_SKIPS = (LANE_SKIP, COVER_SKIP)  # `retry` re-queues these
HELD_DELETE = "label changed to delete"  # state `held`: nothing touched after this
CONFIG_ERROR = (
    2  # exit status the unit does not restart on (RestartPreventExitStatus=2)
)
_DATE = re.compile(r"/(\d{8})[-_]")

# FU12 asked the status to list the datasets processed deskew-only 2026-09-24..28 in the
# old mirrored handedness (their old product differs from the once product; their qc/
# boxes and .align.json were measured in the mirrored frame). That cohort is empty: no
# served product is mirrored (resolved 2026-11-07, opym docs/handedness-rerun.md; T43).
# `status` and `plan` print this line so the list is shown as checked, not left out.
MIRRORED_HANDEDNESS = "none (resolved 2026-11-07, see opym docs/handedness-rerun.md)"

# D10's deploy order: the MATLAB backfill must run the once-product guard before any swap
# (a backfill that predates it can export over, or clean, a swapped once product).
BACKFILL_UNIT = "opym-backfill.service"


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str, who: str = "once-roll") -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} [{who}] {msg}", flush=True)


# --- configuration -------------------------------------------------------------------


def _csv(value: str | None) -> list[str]:
    return [p.strip() for p in (value or "").split(",") if p.strip()]


@dataclass
class Config:
    """Everything the roll reads from the environment (README "Once roll")."""

    ledger: Path = DEFAULT_LEDGER
    registry: Path | None = None
    triage: Path | None = None
    psf: Path | None = None
    gpus: list[str] = field(default_factory=lambda: ["0", "1"])
    min_free_vram_gb: float = 40.0
    min_free_disk_gb: float = 2000.0
    keep_old: bool = False
    hold: set[str] = field(default_factory=set)
    only: set[str] | None = None
    swap: bool = True
    tiff_keys: set[str] = field(
        default_factory=set
    )  # TIFF_ALL: every keep/interrogate one
    tiff_hold: bool = True
    settle_s: float = SETTLE_S
    scan_every_s: float = 600.0
    status_every_s: float = 30.0
    idle_s: float = 60.0
    pause_poll_s: float = 5.0

    @property
    def status_path(self) -> Path:
        return self.ledger.parent / STATUS_NAME

    @classmethod
    def from_env(cls) -> Config:
        from opym.registry import registry_path

        env = os.environ
        reg = registry_path()
        return cls(
            ledger=Path(env.get("OPYM_ONCE_LEDGER") or DEFAULT_LEDGER),
            registry=reg,
            # the dashboard's own rule (opym-dashboard app/triage_store.py db_path)
            triage=Path(
                env.get("OPYM_TRIAGE_DB_PATH") or reg.parent / "triage.sqlite3"
            ),
            psf=Path(env["OPYM_DECON_PSF"]) if env.get("OPYM_DECON_PSF") else None,
            gpus=_csv(env.get("OPYM_ONCE_GPUS", "0,1")),
            min_free_vram_gb=float(env.get("OPYM_ONCE_MIN_FREE_GB", 40)),
            min_free_disk_gb=float(env.get("OPYM_ONCE_MIN_FREE_DISK_GB", 2000)),
            keep_old=env.get("OPYM_ONCE_KEEP_OLD", "") == "1",
            hold=set(_csv(env.get("OPYM_ONCE_HOLD"))),
            only=set(_csv(env.get("OPYM_ONCE_ONLY"))) or None,
            swap=env.get("OPYM_ONCE_SWAP", "1") != "0",
            tiff_keys=set(_csv(env.get("OPYM_ONCE_TIFF_KEYS"))),
            tiff_hold=env.get("OPYM_ONCE_TIFF_HOLD", "1") != "0",
            settle_s=float(env.get("OPYM_ONCE_SETTLE_S", SETTLE_S)),
        )

    def tiff_claimed(self, key: str) -> bool:
        """`key` may be claimed if it is a keep/interrogate OME-TIFF dataset."""
        return TIFF_ALL in self.tiff_keys or key in self.tiff_keys


# --- the ledger ----------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    key TEXT PRIMARY KEY,
    leaf TEXT NOT NULL,
    label TEXT,
    label_at_pick TEXT,
    acq_date TEXT,
    state TEXT NOT NULL,
    reason TEXT,
    error TEXT,
    failed_state TEXT,
    owner TEXT,
    gpu TEXT,
    device_name TEXT,
    device_index INTEGER,
    attempts INTEGER NOT NULL DEFAULT 0,
    defer_until REAL,
    n_t_declared INTEGER,
    n_t_used INTEGER,
    n_c INTEGER,
    z_step REAL,
    short INTEGER NOT NULL DEFAULT 0,
    progress_t INTEGER NOT NULL DEFAULT 0,
    last_t INTEGER,
    raw_stores TEXT,
    raw_kind TEXT,
    orient_check TEXT,
    std_path TEXT,
    tmp_path TEXT,
    prod_path TEXT,
    old_existed INTEGER,
    old_t INTEGER,
    old_layout TEXT,
    old_bytes INTEGER,
    new_bytes INTEGER,
    est_bytes INTEGER,
    marker_sha1 TEXT,
    route_version TEXT,
    provenance TEXT,
    verified INTEGER NOT NULL DEFAULT 0,
    left_paths TEXT,
    queued_at TEXT,
    started_at TEXT,
    written_at TEXT,
    swapped_at TEXT,
    released_at TEXT,
    done_at TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    src TEXT,
    dst TEXT,
    bytes INTEGER,
    note TEXT
);
CREATE TABLE IF NOT EXISTS timepoints (
    key TEXT NOT NULL,
    t INTEGER NOT NULL,
    n_c INTEGER NOT NULL,
    gpu TEXT,
    at REAL NOT NULL,
    PRIMARY KEY (key, t)
);
CREATE TABLE IF NOT EXISTS workers (
    worker TEXT PRIMARY KEY,
    gpu TEXT,
    pid INTEGER,
    state TEXT,
    key TEXT,
    t INTEGER,
    since TEXT,
    updated_at REAL
);
"""


class Ledger:
    """The roll's record. Autocommit connection; every state change is one
    `BEGIN IMMEDIATE` transaction (`txn`), so two workers never interleave a claim.
    One connection per process; a lock serialises its use by the lane's threads
    (`on_progress` may be called from a writer thread)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.path), timeout=60.0, isolation_level=None, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA busy_timeout=60000")
        with self.txn():
            for stmt in _SCHEMA.split(";"):
                if stmt.strip():
                    self.conn.execute(stmt)
            # columns added after a ledger may have been created
            have = {r[1] for r in self.conn.execute("PRAGMA table_info(datasets)")}
            for col, kind in (
                ("device_name", "TEXT"),
                ("device_index", "INTEGER"),
                ("raw_kind", "TEXT"),
                ("orient_check", "TEXT"),
            ):
                if col not in have:
                    self.conn.execute(f"ALTER TABLE datasets ADD COLUMN {col} {kind}")

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def txn(self):
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params)]

    def get(self, key: str) -> dict | None:
        r = self.query("SELECT * FROM datasets WHERE key = ?", (key,))
        return r[0] if r else None

    def rows(self, *states: str) -> list[dict]:
        if states:
            return self.query(
                f"SELECT * FROM datasets WHERE state IN ({','.join('?' * len(states))})",
                states,
            )
        return self.query("SELECT * FROM datasets")

    def events(self, key: str | None = None) -> list[dict]:
        if key is None:
            return self.query("SELECT * FROM events ORDER BY id")
        return self.query("SELECT * FROM events WHERE key = ? ORDER BY id", (key,))

    def _set(self, conn, key: str, fields: dict) -> None:
        fields = dict(fields, updated_at=_now_iso())
        cols = ", ".join(f"{k} = ?" for k in fields)
        conn.execute(
            f"UPDATE datasets SET {cols} WHERE key = ?", (*fields.values(), key)
        )

    @staticmethod
    def _event(conn, key, kind, src=None, dst=None, nbytes=None, note=None) -> None:
        conn.execute(
            "INSERT INTO events (key, at, kind, src, dst, bytes, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                _now_iso(),
                kind,
                None if src is None else str(src),
                None if dst is None else str(dst),
                nbytes,
                note,
            ),
        )

    def update(self, key: str, *, event: tuple | None = None, **fields) -> None:
        """One transaction: the fields, plus an event row `(kind, src, dst, bytes, note)`."""
        with self.txn() as c:
            if fields:
                self._set(c, key, fields)
            if event:
                self._event(c, key, *event)

    def event(
        self, key: str, kind: str, src=None, dst=None, nbytes=None, note=None
    ) -> None:
        with self.txn() as c:
            self._event(c, key, kind, src, dst, nbytes, note)

    def timepoint(self, key: str, t: int, n_c: int, gpu: str | None) -> None:
        with self.txn() as c:
            c.execute(
                "INSERT OR REPLACE INTO timepoints (key, t, n_c, gpu, at) VALUES (?, ?, ?, ?, ?)",
                (key, int(t), int(n_c), gpu, time.time()),
            )
            n = c.execute(
                "SELECT COUNT(*) FROM timepoints WHERE key = ?", (key,)
            ).fetchone()[0]
            self._set(c, key, {"progress_t": n, "last_t": int(t)})

    def heartbeat(
        self, worker: str, gpu: str | None, state: str, key=None, t=None
    ) -> None:
        with self.txn() as c:
            old = c.execute(
                "SELECT state, key, since FROM workers WHERE worker = ?", (worker,)
            ).fetchone()
            same = old is not None and old["state"] == state and old["key"] == key
            c.execute(
                "INSERT OR REPLACE INTO workers (worker, gpu, pid, state, key, t, since, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    worker,
                    gpu,
                    os.getpid(),
                    state,
                    key,
                    t,
                    old["since"] if same else _now_iso(),
                    time.time(),
                ),
            )


# --- reading the outside world (read only) -------------------------------------------


def read_labels(triage: Path | None) -> dict[str, str]:
    """dataset_key -> label from the dashboard's triage store, opened read only."""
    if triage is None:
        return {}
    from opym.registry import connect_ro

    try:
        with connect_ro(triage) as conn:
            if conn is None:
                return {}
            return {
                r["dataset_key"]: r["label"]
                for r in conn.execute("SELECT dataset_key, label FROM triage")
            }
    except sqlite3.Error as e:
        log(f"triage labels unreadable ({e}); treating every dataset as unlabelled")
        return {}


def read_label(triage: Path | None, key: str) -> str | None:
    """One dataset's label, read now (mode=ro). Unlike `read_labels`, an unreadable
    store raises `sqlite3.Error`: the swap and the release wait rather than guess."""
    if triage is None:
        return None
    from opym.registry import connect_ro

    with connect_ro(triage) as conn:
        if conn is None:
            return None
        r = conn.execute(
            "SELECT label FROM triage WHERE dataset_key = ?", (key,)
        ).fetchone()
    return r["label"] if r else None


def _registry_rows(registry: Path | None) -> tuple[list[dict], set[str]]:
    """Every dataset row, and the keys with a stage running or pending."""
    from opym.registry import connect_ro

    with connect_ro(registry) as conn:
        if conn is None:
            return [], set()
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT dataset_key, leaf_dir, master_file, discovered_at FROM datasets"
            )
        ]
        busy = {
            r[0]
            for r in conn.execute(
                "SELECT dataset_key FROM stage_status WHERE status IN ('running', 'pending')"
            )
        }
    return rows, busy


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


@dataclass
class Activity:
    """One read of the pipeline's activity files (T43 sec. 3)."""

    live_lease: bool = False
    warm_lease: bool = False
    sessions: list[dict] = field(default_factory=list)
    live_queued: int = 0
    live_latest: dict | None = None
    live_running: bool = False
    tickets: list[dict] = field(default_factory=list)
    registry_busy: set[str] = field(default_factory=set)

    def pause_reason(self) -> str | None:
        """Why the roll yields to acquisition now, or None."""
        if self.live_lease:
            return "live lease held"
        if self.warm_lease:
            return "warm lease held (acquisition being set up)"
        if self.sessions:
            return f"{len(self.sessions)} stream session(s) open"
        if self.live_queued:
            return f"{self.live_queued} live ticket(s) queued"
        return None


def read_activity(registry: Path | None = None, *, tickets: bool = True) -> Activity:
    from opym import lanes
    from opym.store import leaf_for_store
    from opym.stream import outcome
    from opym.stream.live_status import (
        live_status_is_fresh,
        read_live_latest,
        read_live_status,
    )

    jobs = lanes.jobs_dir()
    a = Activity(
        live_lease=lanes.live_lease_active(jobs),
        warm_lease=lanes.warm_lease_active(jobs),
    )
    health = outcome.read_health(outcome.health_path(jobs))
    if (
        health
        and time.time() - float(health.get("updated_at") or 0) <= outcome.HEALTH_STALE_S
    ):
        a.sessions = [s for s in health.get("sessions") or [] if isinstance(s, dict)]
    live_q = lanes.live_queue_dir(jobs)
    a.live_queued = sum(1 for _ in live_q.glob("*.json")) if live_q.is_dir() else 0
    latest = read_live_latest(jobs)
    if latest:
        status = (
            read_live_status(latest.get("dsr_dir") or "")
            if latest.get("dsr_dir")
            else None
        )
        a.live_running = bool(
            status and status.get("state") == "running" and live_status_is_fresh(status)
        )
        store = latest.get("store")
        a.live_latest = dict(latest, leaf=leaf_for_store(store) if store else None)
    if tickets:
        for q in (lanes.backfill_queue_dir(jobs), live_q):
            if not q.is_dir():
                continue
            for p in q.glob("*.json"):  # includes .active_* claims
                rec = _read_json(p)
                if isinstance(rec, dict):
                    params = (
                        rec.get("parameters")
                        if isinstance(rec.get("parameters"), dict)
                        else {}
                    )
                    a.tickets.append(
                        {
                            "dataDir": rec.get("dataDir"),
                            "raw_store": params.get("raw_store"),
                        }
                    )
        if registry is not None:
            a.registry_busy = _registry_rows(registry)[1]
    return a


def _within(p: str | Path | None, root: Path) -> bool:
    if not p:
        return False
    p = Path(p)
    return p == root or root in p.parents


def raw_activity(
    stores: list[Path], settle_s: float, now: float | None = None
) -> str | None:
    """Raw data still arriving: a fresh SSH-backfill lock or a write in the last `settle_s`."""
    from opym.stream.bfill import LOCK_NAME as BF_LOCK

    now = time.time() if now is None else now
    for s in stores:
        try:
            if now - (s / BF_LOCK).stat().st_mtime < LOCK_STALE_S:
                return f"SSH backfill lock on {s.name}"
        except OSError:
            pass
        newest = _newest_write(s)
        if newest is not None and now - newest < settle_s:
            return f"{s.name} written {now - newest:.0f} s ago"
    return None


def _newest_write(store: Path) -> float | None:
    if store.name.lower().endswith(
        TIFF_SUFFIXES
    ):  # an OME-TIFF master: its series' files beside it
        try:
            with os.scandir(store.parent) as it:
                times = [
                    e.stat().st_mtime
                    for e in it
                    if e.name.lower().endswith((".tif", ".tiff"))
                ]
        except OSError:
            return None
        return max(times, default=None)
    p0 = store / "p0"
    try:
        newest = p0.stat().st_mtime
        with os.scandir(p0) as it:
            for e in it:
                if e.name.isdigit():
                    newest = max(newest, e.stat().st_mtime)
    except OSError:
        return None
    return newest


def dataset_busy(
    key: str, leaf: Path, stores: list[Path], act: Activity, settle_s: float
) -> str | None:
    """Why `key` is being acquired or worked on now (T43 sec. 3), or None."""
    from opym.utils import resolve_output_base

    for s in act.sessions:
        if (
            s.get("raw_root")
            and s.get("base_name")
            and Path(s["raw_root"]) / s["base_name"] == leaf
        ):
            return "stream session open"
    if (
        act.live_running
        and act.live_latest
        and act.live_latest.get("leaf") == leaf.name
    ):
        store = act.live_latest.get("store")
        if store and Path(store).parent.parent == resolve_output_base(leaf):
            return "live lane running on it"
    if key in act.registry_busy:
        return "backfill stage running or pending"
    base = resolve_output_base(leaf)
    raw = {str(s) for s in stores}
    for t in act.tickets:
        if _within(t.get("dataDir"), base) or (
            t.get("raw_store") and str(t["raw_store"]) in raw
        ):
            return "MATLAB ticket queued or claimed"
    return raw_activity(stores, settle_s)


# --- scope -----------------------------------------------------------------------------


@dataclass
class Candidate:
    key: str
    leaf: Path
    label: str | None
    acq_date: str
    stores: list[Path] = field(default_factory=list)
    reason: str | None = None  # None: in scope and ready
    z_step: float | None = None
    n_t_declared: int | None = None
    n_t_used: int | None = None
    n_c: int = 0
    short: bool = False
    est_bytes: int = 0
    std: Path | None = None
    tmp: Path | None = None
    prod: Path | None = None
    old_exists: bool = False
    old_t: int | None = None
    old_layout: str | None = None
    old_is_once: bool = False
    left: list[str] = field(default_factory=list)
    raw_kind: str = RAW_ZARR
    crop_source: str | None = (
        None  # OME-TIFF: the crop PetaKit read (pipeline or hand crop)
    )

    @property
    def rank(self) -> int:
        return LABEL_RANK.get(self.label or "", NO_LABEL_RANK)


def _acq_date(key: str, discovered_at: str | None) -> str:
    m = _DATE.search(key + "/")
    if m:
        return m.group(1)
    return (discovered_at or "")[:10].replace("-", "")


def product_paths(leaf: Path) -> tuple[Path, Path, Path]:
    """(standard, temporary, old) product paths of a dataset."""
    from opym.store import viewer_store_path
    from opym.utils import resolve_output_base

    std = viewer_store_path(resolve_output_base(leaf), leaf.name)
    return (
        std,
        std.parent / ".once" / std.name,
        std.parent / f"{leaf.name}_dsr_prod.ome.zarr",
    )


def store_t(store: Path) -> int | None:
    """Timepoints in a product: the progress record's complete ones, else level 0's T."""
    from opym.store import complete_timepoints, read_progress

    prog = read_progress(store)
    if isinstance(prog, dict) and prog.get("done") is not None:
        return len(complete_timepoints(prog))
    meta = _level0_meta(store)
    return int(meta["shape"][0]) if meta else None


def _level0_meta(store: Path) -> dict | None:
    """Level 0's `.zarray` (zarr v2) of a legacy or processed product, else None."""
    from opym.store import read_attrs

    attrs = read_attrs(store)
    ms = attrs.get("multiscales")
    rel = None
    if ms:
        rel = ms[0]["datasets"][0]["path"]
    elif attrs.get("bioformats2raw.layout"):
        rel = "0/0"
    meta = _read_json(store / rel / ".zarray") if rel else None
    return meta if isinstance(meta, dict) else None


def old_coverage(store: Path) -> tuple[int, int]:
    """(T, C) the existing product at `store` holds: from its progress record's (t, c)
    set (highest t + 1; C at least the record's n_c), else level 0's shape
    (T, C, Z, Y, X). `VerifyError` when neither reads (a zarr v3 or other layout)."""
    from opym.store import read_progress

    prog = read_progress(store)
    try:
        if isinstance(prog, dict) and isinstance(prog.get("done"), list):
            done = [(int(t), int(c)) for t, c in prog["done"]]
            n_t = max((t for t, _ in done), default=-1) + 1
            return n_t, max([int(prog.get("n_c") or 0)] + [c + 1 for _, c in done])
        meta = _level0_meta(store)
        shape = meta.get("shape") if meta else None
        if isinstance(shape, list) and len(shape) == 5:
            return int(shape[0]), int(shape[1])
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise VerifyError(f"{store}: {type(e).__name__}: {e}") from None
    raise VerifyError(f"{store}: no progress record and no 5-D zarr v2 level 0")


def coverage_refusal(std: Path, n_t: int, n_c: int) -> str | None:
    """Why a verified once product (every (t, c) of n_t x n_c) must not replace the
    product at `std`, or None: it must hold every channel and every timepoint the old
    one holds, and an old product whose T or C cannot be read is never replaced. No
    old product: None."""
    if not std.exists():
        return None
    try:
        old_t, old_c = old_coverage(std)
    except VerifyError as e:
        return f"the old product's T or C cannot be read ({e}); not swapped"
    if old_c > n_c:
        return f"fewer channels than the old product ({n_c} < {old_c}); not swapped"
    if old_t > n_t:
        return f"fewer timepoints than the old product ({n_t} < {old_t}); not swapped"
    return None


def _store_layout(store: Path) -> str | None:
    from opym.store import is_processed_store, read_attrs

    if not store.exists():
        return None
    if is_processed_store(store):
        return "processed"
    return "legacy" if "multiscales" in read_attrs(store) else "other"


def _complete_timepoints(store: Path) -> tuple[int, set[int], dict] | None:
    """(declared T, timepoints with every plane on disk, p0 meta), or None without p0.
    One chunk per plane with `/` keys (the receiver's layout): a t-dir with nz
    z-entries counts, and the caller confirms the last one exactly; any other
    layout is checked chunk by chunk (`raw_timepoint_present`)."""
    meta = _read_json(store / "p0" / ".zarray")
    if not isinstance(meta, dict) or len(meta.get("shape", [])) != 4:
        return None
    shape, chunks = meta["shape"], meta["chunks"]
    n_t, nz = int(shape[0]), int(shape[1])
    complete: set[int] = set()
    if meta.get("dimension_separator") == "/" and chunks[0] == 1 and chunks[1] == 1:
        try:
            with os.scandir(store / "p0") as it:
                tdirs = [e for e in it if e.name.isdigit() and e.is_dir()]
            for e in tdirs:
                with os.scandir(e.path) as zt:
                    if sum(1 for z in zt if z.name.isdigit()) >= nz:
                        complete.add(int(e.name))
        except OSError:
            return None
    else:
        from opym.dealias_lane import raw_timepoint_present

        complete = {t for t in range(n_t) if raw_timepoint_present(store, t, meta)}
    return n_t, {t for t in complete if t < n_t}, meta


def _product_state(c: Candidate) -> None:
    """The candidate's product paths, its old product, and the paths left alone."""
    from opym.store import once_product

    c.std, c.tmp, c.prod = product_paths(c.leaf)
    c.old_exists = c.std.exists() or c.std.is_symlink()
    if c.old_exists:
        c.old_layout = _store_layout(c.std)
        c.old_t = store_t(c.std)
        c.old_is_once = once_product(c.std) is not None
    base = c.std.parent.parent
    for p in (
        base / "decon_stage" / "Decon" / "DSR_decon",
        c.std.parent / f"{c.leaf.name}_dsr.cxc",
        c.std.parent / "viewer_export.json",
        c.std.parent / f"{c.leaf.name}_dsr.align.json",
        base / "zarr_mirror",
    ):
        if p.exists():
            c.left.append(str(p))


def is_tiff_stores(stores) -> bool:
    """The raw input is one OME-TIFF master file (not channel zarr stores)."""
    return len(stores) == 1 and str(stores[0]).lower().endswith(TIFF_SUFFIXES)


_TIFF_SOURCES: dict[
    str, tuple[tuple, object, str | None]
] = {}  # master -> (stat, source, refusal)


def open_tiff_source(master: Path, *, cached: bool = True):
    """`opym.dealias_tiff.open_tiff_raw(master)`: the crop from the directory PetaKit
    read, its product-grid check on; `TiffRefused` when ambiguous. `cached`: kept per
    process while the master file is unchanged (opening parses every file's IndexMap,
    1-22 s), refusals too, so a rescan does not open the series again."""
    from opym.dealias_tiff import TiffRefused, open_tiff_raw

    st = master.stat()
    sig = (st.st_mtime_ns, st.st_size)
    hit = _TIFF_SOURCES.get(str(master)) if cached else None
    if hit is not None and hit[0] == sig:
        _, src, refused = hit
    else:
        src = refused = None
        try:
            src = open_tiff_raw(master)
        except TiffRefused as e:
            refused = str(e)
        if cached:
            _TIFF_SOURCES[str(master)] = (sig, src, refused)
    if refused is not None:
        raise TiffRefused(refused)
    return src


def product_grid(store: Path) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    """Level 0's (Z, Y, X) and voxel size in um (z, y, x) of a legacy or processed
    product, from its JSON (no zarr), or None when either cannot be read."""
    from opym.store import is_processed_store, read_attrs

    base = store / "0" if is_processed_store(store) else store
    try:
        ds = read_attrs(base)["multiscales"][0]["datasets"][0]
        scale = next(
            tr["scale"]
            for tr in ds["coordinateTransformations"]
            if tr.get("type") == "scale"
        )
        meta = _read_json(base / ds["path"] / ".zarray")
        return tuple(int(s) for s in meta["shape"][-3:]), tuple(
            float(s) for s in scale[-3:]
        )
    except (KeyError, IndexError, TypeError, ValueError, StopIteration):
        return None


def _tiff_dry_run(c: Candidate) -> None:
    """What an OME-TIFF dataset the roll does not claim would cost, for `plan`: the
    step from `AcqSettings.txt` (None if unreadable), T, C and the projected bytes from
    its old product's level 0 (T60's rule). JSON reads only."""
    from opym.dealias_tiff import TiffRefused, acq_z_step_um

    try:
        c.z_step = acq_z_step_um(c.stores[0].parent)
    except TiffRefused:
        c.z_step = None
    std = product_paths(c.leaf)[0]
    meta = _level0_meta(std) if std.is_dir() else None
    shape = meta.get("shape") if meta else None
    if isinstance(shape, list) and len(shape) == 5:
        c.n_t_declared, c.n_c = int(shape[0]), int(shape[1])
        c.est_bytes = int(math.prod(int(s) for s in shape) * ONCE_BYTES_PER_L0_VOXEL)


def _evaluate_tiff(
    c: Candidate, master: Path, tiff_keys: set[str], act: Activity, settle_s: float
) -> Candidate:
    """An OME-TIFF dataset against the scope: keep or interrogate, its key in
    `OPYM_ONCE_TIFF_KEYS` (or `*`), then the zarr rules (step, F1 prefix, busy), an
    old product to check against, and the once grid equal to the old product's."""
    from opym.dealias_tiff import TiffRefused, acq_z_step_um
    from opym.store import DSR_VOXEL_UM
    from opym.utils import dsr_shape_zyx

    c.raw_kind, c.stores = RAW_TIFF, [master]
    if c.label not in TIFF_LABELS or not (TIFF_ALL in tiff_keys or c.key in tiff_keys):
        c.reason = TIFF_NOT_KEYED if c.label in TIFF_LABELS else TIFF_UNLABELLED
        _tiff_dry_run(c)
        return c
    try:
        c.z_step = acq_z_step_um(master.parent)
    except TiffRefused as e:
        c.reason = f"unknown step ({e})"
        return c
    if c.z_step < MIN_STEP_UM:
        c.reason = f"finer step ({c.z_step:g} um < {MIN_STEP_UM} um)"
        return c
    _product_state(c)
    if c.std.is_symlink():
        c.reason = "standard product path is a symlink"
        return c
    if not c.old_exists:
        c.reason = f"{TIFF_SKIP}: no old product to check the orientation against"
        return c
    try:
        src = open_tiff_source(master)
    except TiffRefused as e:
        c.reason = f"{TIFF_SKIP} refused: {e}"
        return c
    c.crop_source = src.provenance.get("crop_source")
    n_t = int(src.shape_tzyx[0])
    c.n_c, c.n_t_declared = src.n_c, n_t
    zyx = tuple(int(s) for s in dsr_shape_zyx(tuple(src.shape_tzyx[1:]), src.dz_um))
    old = product_grid(c.std)
    if (
        old is None
        or old[0] != zyx
        or not all(math.isclose(v, DSR_VOXEL_UM, rel_tol=1e-6) for v in old[1])
    ):
        was = f"{old[0]} at {old[1]} um" if old else "unreadable"
        c.reason = (
            f"{GRID_SKIP} (once {zyx} at {DSR_VOXEL_UM} um, old {was}; {c.crop_source})"
        )
        return c
    n = next((t for t in range(n_t) if not src.present(t)), n_t)
    later = [t for t in range(n + 1, n_t) if src.present(t)]
    if later:
        c.reason = (
            f"gap inside the prefix ({master.name}: t={n} missing, later ones present)"
        )
        return c
    if n == 0:
        c.reason = "no complete timepoint"
        return c
    c.n_t_used, c.short = n, n < n_t
    c.est_bytes = int(n * c.n_c * math.prod(zyx) * ONCE_BYTES_PER_L0_VOXEL)
    busy = dataset_busy(c.key, c.leaf, c.stores, act, settle_s)
    if busy:
        c.reason = f"waiting: {busy}"
    return c


def evaluate(
    row: dict,
    label: str | None,
    act: Activity,
    settle_s: float,
    store_groups: dict,
    tiff_keys: set[str] | None = None,
) -> Candidate:
    """One registry row against D11's scope. `reason` None means ready to process.
    `tiff_keys`: `Config.tiff_keys` (OME-TIFF datasets that may be claimed)."""
    from opym.dealias_lane import raw_timepoint_present
    from opym.discovery import group_channel_zarr_stores
    from opym.metadata import resolve_zarr_z_step
    from opym.utils import dsr_shape_zyx

    key = row["dataset_key"]
    leaf, master = Path(row["leaf_dir"]), Path(row["master_file"])
    c = Candidate(
        key=key,
        leaf=leaf,
        label=label,
        acq_date=_acq_date(key, row.get("discovered_at")),
    )
    if master.name.lower().endswith(TIFF_SUFFIXES):
        c.raw_kind = RAW_TIFF
    if label == "delete":
        c.reason = "delete"
        return c
    if c.raw_kind == RAW_TIFF:
        return _evaluate_tiff(c, master, tiff_keys or set(), act, settle_s)
    if not master.name.endswith(".ome.zarr"):
        c.reason = f"unsupported raw ({master.name} is neither OME-Zarr nor OME-TIFF)"
        return c
    raw_dir = master.parent
    if raw_dir not in store_groups:
        store_groups[raw_dir] = (
            group_channel_zarr_stores(raw_dir) if raw_dir.is_dir() else {}
        )
    c.stores = sorted(store_groups[raw_dir].get(leaf.name, []))
    c.n_c = len(c.stores)
    if not c.stores:
        c.reason = "raw missing (no channel store)"
        return c
    tps = [_complete_timepoints(s) for s in c.stores]
    if any(tp is None for tp in tps):
        c.reason = "raw missing (a channel store has no p0)"
        return c
    shapes = {tuple(tp[2]["shape"]) for tp in tps}
    if len(shapes) != 1:
        c.reason = f"channel stores differ in shape {sorted(shapes)}"
        return c
    step, _src = resolve_zarr_z_step(
        c.stores, raw_dir / "MDA_settings.yaml", default_z_step=None
    )
    if step is None:
        c.reason = "unknown step (no z array)"
        return c
    c.z_step = float(step)
    if c.z_step < MIN_STEP_UM:
        c.reason = f"finer step ({c.z_step:g} um < {MIN_STEP_UM} um)"
        return c
    c.n_t_declared = tps[0][0]
    prefix = []
    for (n_t, done, _meta), s in zip(tps, c.stores, strict=True):
        k = next((t for t in range(n_t) if t not in done), n_t)
        if any(t >= k for t in done):
            c.reason = (
                f"gap inside the prefix ({s.name}: t={k} missing, later ones present)"
            )
            return c
        prefix.append(k)
    n = min(prefix)
    # the last timepoint of the prefix, chunk by chunk (a z-dir can exist before its chunk)
    while n > 0 and not all(
        raw_timepoint_present(s, n - 1, tp[2])
        for s, tp in zip(c.stores, tps, strict=True)
    ):
        n -= 1
    if n == 0:
        c.reason = "no complete timepoint"
        return c
    c.n_t_used, c.short = n, n < c.n_t_declared
    _product_state(c)
    raw_zyx = tps[0][2]["shape"][1:]
    zyx = dsr_shape_zyx(tuple(raw_zyx), c.z_step)
    c.est_bytes = int(n * c.n_c * zyx[0] * zyx[1] * zyx[2] * ONCE_BYTES_PER_L0_VOXEL)
    if c.std.is_symlink():
        c.reason = "standard product path is a symlink"
        return c
    busy = dataset_busy(key, leaf, c.stores, act, settle_s)
    if busy:
        c.reason = f"waiting: {busy}"
    return c


def scan(
    cfg: Config, labels: dict | None = None, act: Activity | None = None
) -> list[Candidate]:
    """Every registry dataset, evaluated; ready ones in queue order first. Read only."""
    rows, busy = _registry_rows(cfg.registry)
    labels = read_labels(cfg.triage) if labels is None else labels
    if act is None:
        act = read_activity(None)
        act.registry_busy = busy
    groups: dict = {}
    out = []
    for r in rows:
        try:
            out.append(
                evaluate(
                    r,
                    labels.get(r["dataset_key"]),
                    act,
                    cfg.settle_s,
                    groups,
                    cfg.tiff_keys,
                )
            )
        except Exception as e:  # noqa: BLE001 - one unreadable dataset must not stop the scan
            c = Candidate(
                r["dataset_key"], Path(r["leaf_dir"]), labels.get(r["dataset_key"]), ""
            )
            c.reason = f"scan error: {type(e).__name__}: {e}"
            out.append(c)
    # one raw store set, one dataset (T44: two registry rows can claim the same stores)
    seen: dict[tuple, str] = {}
    for c in sorted(
        out, key=lambda c: (c.reason is not None, c.rank, -int(c.acq_date or 0), c.key)
    ):
        if c.stores and c.reason is None:
            sig = tuple(str(s) for s in c.stores)
            if sig in seen:
                c.reason = f"duplicate of {seen[sig]}"
            else:
                seen[sig] = c.key
    return sorted(
        out, key=lambda c: (c.reason is not None, c.rank, -int(c.acq_date or 0), c.key)
    )


# --- the lane --------------------------------------------------------------------------


@dataclass
class LaneOutcome:
    complete: bool
    missing: list = field(default_factory=list)


def _git(path: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(path), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ProdLane:
    """`opym.dealias_lane.run_once_prod` with the production decon (`load_decon`,
    omw_torch), loaded once per worker. GPU only: `run` passes `device="cuda"`, so
    an unusable CUDA is an error, never a silent CPU run."""

    device = "cuda"

    def __init__(self, psf: Path, preset: str = "prod"):
        if psf is None or not Path(psf).is_file():
            raise SystemExit(f"OPYM_DECON_PSF is not a file: {psf}")
        self.psf_path = Path(psf)
        self.preset = preset
        self._loaded = None

    def cuda_device(self) -> dict | None:
        """`{"name", "index"}` of the CUDA device `run` will use, or None when
        `torch.cuda.is_available()` is False in this process (or its init fails)."""
        import torch

        if not torch.cuda.is_available():
            return None
        try:
            i = torch.cuda.current_device()
            return {"name": torch.cuda.get_device_name(i), "index": int(i)}
        except RuntimeError:
            return None

    @property
    def route_version(self) -> str:
        from opym.dealias_lane import ROUTE_VERSION

        return ROUTE_VERSION

    def provenance(self) -> dict:
        import opym
        from opym.dealias_lane import ROUTE_SETTINGS, ROUTE_VERSION

        opym_dir = Path(opym.__file__).resolve().parent
        record = _read_json(Path(sys.prefix) / VENV_RECORD) or {}
        here = Path(__file__).resolve().parent
        return {
            "runner": "bioimaging backfill.once_roll",
            "route_version": ROUTE_VERSION,
            "route_settings": dict(ROUTE_SETTINGS),
            "decon_preset": self.preset,
            "psf_path": str(self.psf_path),
            "psf_sha1": _sha1_file(self.psf_path),
            "opym_commit": _git(opym_dir, "rev-parse", "HEAD"),
            "opym_dirty": bool(
                _git(opym_dir, "status", "--porcelain", "--untracked-files=no")
            ),
            "bioimaging_commit": _git(here, "rev-parse", "HEAD"),
            "omw_torch_commit": record.get("omw_torch_commit"),
            "venv": sys.prefix,
        }

    def _load(self):
        if self._loaded is None:
            from opym.dealias_lane import load_decon

            got = load_decon(self.psf_path, preset=self.preset)
            # (psf, decon) as the CLI builds them
            self._loaded = (
                tuple(got) if isinstance(got, tuple | list) else (got.psf, got.decon)
            )
        return self._loaded

    def run(
        self,
        raw_stores,
        out_store,
        *,
        out_root,
        n_timepoints,
        gate,
        on_progress,
        provenance,
    ) -> LaneOutcome:
        """`raw_stores`: the channel stores, or one OME-TIFF master (`is_tiff_stores`),
        opened here (`open_tiff_source`, not cached) and passed as the lane's source."""
        from opym.dealias_lane import run_once_prod

        psf, decon = self._load()
        src = (
            open_tiff_source(Path(raw_stores[0]), cached=False)
            if is_tiff_stores(raw_stores)
            else None
        )
        try:
            res = run_once_prod(
                raw_stores if src is None else src,
                out_store,
                psf=psf,
                decon=decon,
                out_root=out_root,
                allow_dataset_tree=True,
                n_timepoints=n_timepoints,
                gate=gate,
                on_progress=on_progress,
                provenance=provenance,
                device=self.device,
            )
        finally:
            if src is not None:
                src.close()
        return LaneOutcome(complete=bool(res.complete), missing=list(res.missing))

    def free_memory(self, *, drop: bool = False) -> None:
        """Return the caching allocator's free blocks to the driver. `drop` (a pause):
        also drop the loaded decon, so nothing of this worker stays on the GPU; the
        route plans are `run_once_prod`'s locals, gone once it has returned, and the
        resumed run prepares everything again."""
        if drop:
            import gc

            self._loaded = None
            gc.collect()
        torch = sys.modules.get("torch")
        if (
            torch is not None
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            torch.cuda.empty_cache()

    def own_vram_gb(self) -> float:
        torch = sys.modules.get("torch")
        if (
            torch is not None
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            return torch.cuda.memory_reserved() / 1e9
        return 0.0


def nvidia_free_gb(gpu: str) -> float | None:
    """Free memory of physical GPU `gpu` (nvidia-smi index; workers set
    CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA agrees), or None if it cannot be read."""
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return (
            float(r.stdout.strip().splitlines()[0]) / 1024.0
            if r.returncode == 0
            else None
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def systemctl_show(unit: str = BACKFILL_UNIT) -> str:
    """`systemctl --user show <unit>`: ActiveState and ActiveEnterTimestamp (as `@<unix s>`),
    or "" when it cannot be asked."""
    cmd = [
        "systemctl",
        "--user",
        "show",
        unit,
        "-p",
        "ActiveState",
        "-p",
        "ActiveEnterTimestamp",
        "--timestamp=unix",
    ]
    try:
        r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout if r.returncode == 0 else ""


def _iso_local(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def swap_gate(show: Callable[[], str] = systemctl_show) -> str | None:
    """Why swaps must wait for D10's deploy order, or None when both hold:
    (a) `backfill.pipeline.honour_once_product` imports from this checkout, and the
        pipeline uses opym's `once_product` (not its fallback for an older opym);
    (b) opym-backfill is active and entered that state after this checkout's
        `backfill/pipeline.py` (and the imported opym's `store.py`) last changed, so the
        running backfill has the guard and will not export over a swapped product.
    `show` is `systemctl_show` (injectable for tests). Read only."""
    here = Path(__file__).resolve().parent
    try:
        from opym import store as opym_store

        from backfill import pipeline
    except Exception as e:  # noqa: BLE001 - any import failure means the guard is not there
        return f"backfill.pipeline does not import ({type(e).__name__}: {e})"
    if not callable(getattr(pipeline, "honour_once_product", None)):
        return "backfill.pipeline has no honour_once_product (the D10 guard)"
    pfile = Path(pipeline.__file__).resolve()
    if pfile.parent != here:
        return f"backfill.pipeline is imported from {pfile}, not from this checkout ({here})"
    if getattr(pipeline, "once_product", None) is not getattr(
        opym_store, "once_product", None
    ):
        return "backfill.pipeline uses its fallback once_product (opym without opym.store.once_product)"
    fields = dict(line.split("=", 1) for line in show().splitlines() if "=" in line)
    if fields.get("ActiveState") != "active":
        return f"{BACKFILL_UNIT} is not active (ActiveState={fields.get('ActiveState') or 'unknown'})"
    try:
        started = float(fields.get("ActiveEnterTimestamp", "").lstrip("@"))
    except ValueError:
        return f"{BACKFILL_UNIT}: ActiveEnterTimestamp unreadable ({fields.get('ActiveEnterTimestamp')!r})"
    changed = max(pfile.stat().st_mtime, Path(opym_store.__file__).stat().st_mtime)
    if started <= changed:
        return (
            f"{BACKFILL_UNIT} started {_iso_local(started)}, before its guard code last changed "
            f"({_iso_local(changed)}); restart it first"
        )
    return None


def rebuild_mip_movies(leaf: Path, store: Path, fps: float = MIP_FPS) -> Path:
    """`mip_movies/` from a processed store, exactly as `backfill.cli` does for one."""
    from opym.ome_zarr_writer import mip_stacks
    from opym.store import mip_movies_dir
    from opym.utils import resolve_output_base

    from backfill.mip_movie import (
        build_mip_movies_from_stacks,
        build_poster_from_frames,
    )

    movies_dir = mip_movies_dir(resolve_output_base(leaf))
    stacks = mip_stacks(store)
    if not stacks:
        raise FileNotFoundError(f"No complete timepoints in {store}")
    n = len(next(iter(stacks.values())))
    if n > 1:
        build_mip_movies_from_stacks(stacks, leaf.name, movies_dir, fps=fps)
    else:
        build_poster_from_frames({f"C{c}": s[0] for c, s in stacks.items()}, movies_dir)
    return movies_dir


# --- per-dataset steps -----------------------------------------------------------------


class VerifyError(RuntimeError):
    pass


def tree_bytes(path: Path) -> int:
    """Apparent bytes under `path` (symlinks not followed)."""
    total = 0
    for root, dirs, files in os.walk(path):
        for n in files + dirs:
            try:
                total += os.lstat(os.path.join(root, n)).st_size
            except OSError:
                pass
    return total


def marker_sha1(store: Path) -> str | None:
    from opym.store import ONCE_MARKER

    try:
        return hashlib.sha1((store / ONCE_MARKER).read_bytes()).hexdigest()
    except OSError:
        return None


def _volume_has_chunks(level0: Path, t: int, c: int) -> bool:
    d = level0 / str(t) / str(c)
    try:
        for _root, _dirs, files in os.walk(d):
            if files:
                return True
    except OSError:
        return False
    return False


def verify_product(store: Path, *, route_version: str, n_t: int, n_c: int) -> str:
    """D11 step 2 on the product itself; the marker's sha1, or `VerifyError`. Against
    the old product: `coverage_refusal`."""
    from opym.store import DSR_SERIES, once_product, read_progress

    marker = once_product(store)
    if marker is None:
        raise VerifyError(
            f"{store}: the marker does not read back through once_product"
        )
    if marker.get("route_version") != route_version:
        raise VerifyError(
            f"{store}: route_version {marker.get('route_version')!r}, expected {route_version!r}"
        )
    if marker.get("n_t_used") is not None and int(marker["n_t_used"]) != n_t:
        raise VerifyError(
            f"{store}: marker n_t_used {marker['n_t_used']}, expected {n_t}"
        )
    prog = read_progress(store) or {}
    if (prog.get("n_t"), prog.get("n_c")) != (n_t, n_c):
        raise VerifyError(
            f"{store}: progress grid {prog.get('n_t')}x{prog.get('n_c')}, expected {n_t}x{n_c}"
        )
    done = {(int(t), int(c)) for t, c in prog.get("done", [])}
    missing = [(t, c) for t in range(n_t) for c in range(n_c) if (t, c) not in done]
    if missing:
        raise VerifyError(f"{store}: (t, c) not recorded: {missing[:5]}")
    level0 = store / DSR_SERIES / "0"
    empty = [
        (t, c)
        for t in range(n_t)
        for c in range(n_c)
        if not _volume_has_chunks(level0, t, c)
    ]
    if empty:
        raise VerifyError(f"{store}: level-0 volumes without chunks: {empty[:5]}")
    sha = marker_sha1(store)
    if sha is None:
        raise VerifyError(f"{store}: marker unreadable")
    return sha


def _pyramid(store: Path):
    """(zarr group, [(level path, shape), ...] finest first) of a product's DSR image,
    legacy or processed layout."""
    from opym.store import image_group

    g = image_group(store)
    levels = []
    for ds in g.attrs["multiscales"][0]["datasets"]:
        levels.append((ds["path"], tuple(int(s) for s in g[ds["path"]].shape)))
    return g, levels


def _detail(v, box: int):
    """`v` (float32) minus its `box`-wide box mean: what is left is the structure finer
    than `box` voxels, so a large blob (a cell centred in z) does not decide r."""
    import numpy as np
    from scipy.ndimage import uniform_filter

    v = np.asarray(v, dtype=np.float32)
    return v - uniform_filter(v, box, mode="nearest")


def _pearson(a, b, da, db, box: int) -> float | None:
    """Pearson r of the details `da`, `db` over the voxels both volumes `a`, `b` hold
    (> 0), at least `box` // 2 voxels inside that support (the edge's own detail
    left out); None if fewer than 64 voxels remain."""
    import numpy as np
    from scipy.ndimage import uniform_filter

    m = (
        uniform_filter(((a > 0) & (b > 0)).astype(np.float32), box, mode="constant")
        > 0.999
    )
    if int(m.sum()) < 64:
        return None
    x = da[m] - da[m].mean()
    y = db[m] - db[m].mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.dot(x, y) / den) if den > 0 else 0.0


def _shift_zyx(a, b) -> list[int]:
    """Integer shift of `a` relative to `b` at the cross-correlation peak (FFT)."""
    import numpy as np

    fa = np.fft.rfftn(a - a.mean())
    fb = np.fft.rfftn(b - b.mean())
    cc = np.fft.irfftn(fa * np.conj(fb), s=a.shape, axes=tuple(range(a.ndim)))
    peak = np.unravel_index(int(np.argmax(cc)), cc.shape)
    return [
        int(p if p <= s // 2 else p - s) for p, s in zip(peak, cc.shape, strict=True)
    ]


def orientation_numbers(
    new: Path,
    old: Path,
    timepoints,
    *,
    level: int = ORIENT_LEVEL,
    box: int = ORIENT_BOX,
) -> dict:
    """The once product `new` against the old product `old` on the same grid, per
    (t, c) for `timepoints` and every channel, at pyramid `level` (each level a 2x
    mean of the one above, so a low-passed, downsampled view): Pearson r of the
    detail finer than `box` voxels (`_detail`, `_pearson`) for the true pairing and
    for the negative controls, the once volume y-mirrored, z-mirrored and transposed
    (y, x) (on the centred square in y, x, whose true r is also given), plus the
    cross-correlation shift (information only). `margin` per volume: the smallest gap
    between the true r and a control's r on the same voxels."""
    g_new, lv_new = _pyramid(new)
    g_old, lv_old = _pyramid(old)
    if (
        level >= min(len(lv_new), len(lv_old))
        or lv_new[level][1][2:] != lv_old[level][1][2:]
    ):
        return {
            "error": f"no pyramid level {level} of the same shape in both (new {lv_new}, old {lv_old})"
        }
    a_new, a_old = g_new[lv_new[level][0]], g_old[lv_old[level][0]]
    n_c = min(int(a_new.shape[1]), int(a_old.shape[1]))
    rows = []
    for t in timepoints:
        for c in range(n_c):
            v, o = a_new[int(t), c], a_old[int(t), c]
            dv, do = _detail(v, box), _detail(o, box)
            s = min(v.shape[1], v.shape[2])
            y0, x0 = (v.shape[1] - s) // 2, (v.shape[2] - s) // 2
            sq = (slice(None), slice(y0, y0 + s), slice(x0, x0 + s))
            ym, zm = (slice(None), slice(None, None, -1)), slice(None, None, -1)
            r = {
                "t": int(t),
                "c": c,
                "r_true": _pearson(v, o, dv, do, box),
                "r_true_square": _pearson(v[sq], o[sq], dv[sq], do[sq], box),
                "r_ymirror": _pearson(v[ym], o, dv[ym], do, box),
                "r_zmirror": _pearson(v[zm], o, dv[zm], do, box),
                "r_transpose": _pearson(
                    v[sq].transpose(0, 2, 1),
                    o[sq],
                    dv[sq].transpose(0, 2, 1),
                    do[sq],
                    box,
                ),
                "shift_zyx": _shift_zyx(dv, do),
            }
            gaps = [
                ref - r[k]
                for k, ref in (
                    ("r_ymirror", r["r_true"]),
                    ("r_zmirror", r["r_true"]),
                    ("r_transpose", r["r_true_square"]),
                )
                if r[k] is not None and ref is not None
            ]
            r["margin"] = min(gaps) if gaps and r["r_true"] is not None else None
            rows.append(r)
    return {
        "level": level,
        "level_shape_zyx": list(lv_new[level][1][2:]),
        "detail_box": box,
        "timepoints": [int(t) for t in timepoints],
        "n_c": n_c,
        "volumes": rows,
    }


def orientation_check(new: Path, old: Path, n_t: int) -> dict:
    """Required before an OME-TIFF dataset's swap: `orientation_numbers` at the first,
    middle and last timepoint both products hold, judged by `ORIENT_R_MIN` and
    `ORIENT_MARGIN` on the worst volume. The numbers plus `passed` and `summary`."""
    from opym.store import frame_count

    n = min(int(n_t), frame_count(old) or 0)
    ts = sorted({0, (n - 1) // 2, n - 1}) if n > 0 else []
    res = {"r_min": ORIENT_R_MIN, "margin_min": ORIENT_MARGIN}
    if not ts:
        return dict(
            res, passed=False, summary=f"the old product has no timepoint ({old})"
        )
    res.update(
        orientation_numbers(
            new, old, ts[:ORIENT_TIMES], level=ORIENT_LEVEL, box=ORIENT_BOX
        )
    )
    if "error" in res:
        return dict(res, passed=False, summary=res["error"])
    vols = res["volumes"]
    r_true = [v["r_true"] for v in vols]
    margins = [v["margin"] for v in vols]
    if not vols or any(x is None for x in r_true + margins):
        return dict(
            res,
            passed=False,
            summary="too few shared voxels to correlate in some volume",
        )
    worst = min(vols, key=lambda v: v["margin"])
    negs = ", ".join(
        f"{k[2:]} {worst[k]:.3f}"
        for k in ("r_ymirror", "r_zmirror", "r_transpose")
        if worst[k] is not None
    )
    res["r_true_worst"] = min(r_true)
    res["margin_worst"] = min(margins)
    res["passed"] = min(r_true) >= ORIENT_R_MIN and min(margins) >= ORIENT_MARGIN
    res["summary"] = (
        f"r_true {min(r_true):.3f} (worst of {len(vols)} volumes, level {res['level']}), "
        f"margin {min(margins):.3f} (t={worst['t']} c={worst['c']}: true {worst['r_true']:.3f}, {negs}); "
        f"need r_true >= {ORIENT_R_MIN} and margin >= {ORIENT_MARGIN}"
    )
    return res


def release_refusals(row: dict, act: Activity, settle_s: float) -> list[str]:
    """Every reason not to remove `row['prod_path']` (D11 step 5); empty means go."""
    from opym.store import once_product
    from opym.utils import resolve_output_base

    out = []
    leaf = Path(row["leaf"])
    prod = Path(row["prod_path"] or "")
    std = Path(row["std_path"] or "")
    viewer = resolve_output_base(leaf) / "viewer"
    if not row["prod_path"]:
        return ["no old-product path recorded in the ledger"]
    if prod.is_symlink():
        out.append(f"{prod} is a symlink")
    if (
        not prod.name.endswith("_dsr_prod.ome.zarr")
        or prod.name != f"{leaf.name}_dsr_prod.ome.zarr"
    ):
        out.append(f"{prod.name} is not {leaf.name}_dsr_prod.ome.zarr")
    if prod.parent != viewer or os.path.realpath(prod.parent) != os.path.realpath(
        viewer
    ):
        out.append(f"{prod} is not directly inside the dataset's viewer/ ({viewer})")
    if std != viewer / f"{leaf.name}_dsr.ome.zarr":
        out.append(f"recorded standard path {std} is not the dataset's")
    if once_product(std) is None or marker_sha1(std) != row["marker_sha1"]:
        out.append(f"{std} is not the verified once product")
    if row["state"] not in ("swapped", "releasing", "hold_old") or not row["verified"]:
        out.append(
            f"ledger state {row['state']} (verified={row['verified']}) is not swapped and verified"
        )
    stores = [Path(s) for s in json.loads(row["raw_stores"] or "[]")]
    busy = dataset_busy(row["key"], leaf, stores, act, settle_s)
    if busy:
        out.append(f"busy: {busy}")
    return out


def remove_tree(path: Path, stop: threading.Event | None = None) -> bool:
    """Remove the directory `path` (the exact path, never a glob), bottom up,
    without following symlinks. False if `stop` was set before it finished
    (the rest is removed when the release is redone)."""
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{path} is not a real directory")
    for root, dirs, files in os.walk(path, topdown=False):
        for n in files:
            os.unlink(os.path.join(root, n))
        for n in dirs:
            p = os.path.join(root, n)
            os.unlink(p) if os.path.islink(p) else os.rmdir(p)
        if stop is not None and stop.is_set():
            return False
    os.rmdir(path)
    return True


# --- the runner -------------------------------------------------------------------------


class Runner:
    """Reconcile, scan and the per-dataset steps over one ledger. A worker process
    calls `work`; tests drive it in-process with a fake lane."""

    def __init__(
        self,
        cfg: Config,
        lane=None,
        *,
        gpu: str | None = None,
        ledger: Ledger | None = None,
        rebuild_mips: Callable[[Path, Path], object] | None = None,
        free_vram_gb: Callable[[], float | None] | None = None,
        activity: Callable[[bool], Activity] | None = None,
        disk_free_gb: Callable[[Path], float] | None = None,
        rename: Callable[[Path, Path], None] | None = None,
        remove: Callable[[Path, threading.Event], bool] | None = None,
        systemctl: Callable[[], str] | None = None,
        cuda_probe: Callable[[], dict | None] | None = None,
    ):
        self.cfg = cfg
        self.lane = lane
        self.gpu = gpu
        self.worker = f"gpu{gpu}" if gpu is not None else f"pid{os.getpid()}"
        self.ledger = ledger or Ledger(cfg.ledger)
        self.stop = threading.Event()
        self._rebuild = rebuild_mips or rebuild_mip_movies
        self._free_vram = free_vram_gb or (
            lambda: nvidia_free_gb(gpu) if gpu is not None else None
        )
        # cuda_probe(): {"name", "index"} of this process's CUDA device, or None when CUDA
        # is unusable (no dataset is started then). A lane without one (tests) is not probed.
        self._cuda_probe = cuda_probe or getattr(lane, "cuda_device", None)
        # activity(tickets): False reads only what the gate needs (leases, sessions, live queue)
        self._activity = activity or (
            lambda tickets=True: read_activity(
                cfg.registry if tickets else None, tickets=tickets
            )
        )
        self._disk_free = disk_free_gb or _disk_free_gb
        self._rename = rename
        self._remove = remove or remove_tree
        self._show = (
            systemctl or systemctl_show
        )  # opym-backfill's state, for `swap_gate`
        self._prov: dict | None = None
        self._paused: tuple[int, str] | None = None  # set by the gate: (t, why)
        self._held_said: str | None = None

    def _log(self, msg: str) -> None:
        log(msg, f"once-roll {self.worker}")

    def _do_rename(self, a: Path, b: Path) -> None:
        (self._rename or os.rename)(a, b)

    # -- scan and reconcile -----------------------------------------------------------

    def sync_scan(self, candidates: list[Candidate] | None = None) -> list[Candidate]:
        """Write the scan into the ledger: new datasets get a row; queued and skipped
        rows follow the scan (a label changed to delete, raw that arrived, a wait that
        ended); rows in any other state keep their state and only get the label."""
        cands = scan(self.cfg) if candidates is None else candidates
        now = _now_iso()
        with self.ledger.txn() as c:
            known = {
                r["key"]: dict(r)
                for r in c.execute("SELECT key, state, reason FROM datasets")
            }
            for cand in cands:
                fields = {
                    "leaf": str(cand.leaf),
                    "label": cand.label,
                    "acq_date": cand.acq_date,
                    "z_step": cand.z_step,
                    "n_c": cand.n_c,
                    "raw_stores": json.dumps([str(s) for s in cand.stores]),
                    "raw_kind": cand.raw_kind,
                }
                if cand.n_t_used is not None:
                    fields.update(
                        n_t_declared=cand.n_t_declared,
                        n_t_used=cand.n_t_used,
                        short=int(cand.short),
                        est_bytes=cand.est_bytes,
                        std_path=str(cand.std),
                        tmp_path=str(cand.tmp),
                        prod_path=str(cand.prod),
                        old_t=cand.old_t,
                        old_layout=cand.old_layout,
                        left_paths=json.dumps(cand.left),
                    )
                if cand.reason is None and cand.old_is_once:
                    state, reason, ev = (
                        "done",
                        None,
                        (
                            "adopted",
                            cand.std,
                            None,
                            None,
                            "standard path is a once product",
                        ),
                    )
                elif cand.reason is None:
                    state, reason, ev = "queued", None, None
                else:
                    state, reason, ev = "skipped", cand.reason, None
                old = known.get(cand.key)
                if old is None:
                    c.execute(
                        "INSERT INTO datasets (key, leaf, state, queued_at) VALUES (?, ?, ?, ?)",
                        (cand.key, str(cand.leaf), state, now),
                    )
                    self.ledger._set(
                        c, cand.key, dict(fields, state=state, reason=reason)
                    )
                    self.ledger._event(
                        c,
                        cand.key,
                        "scan",
                        note=f"{state}{': ' + reason if reason else ''}",
                    )
                    if ev:
                        self.ledger._event(c, cand.key, *ev)
                elif old["state"] == "queued" or (
                    old["state"] == "skipped"
                    and not (old["reason"] or "").startswith(STICKY_SKIPS)
                ):
                    self.ledger._set(
                        c, cand.key, dict(fields, state=state, reason=reason)
                    )
                    if ev:
                        self.ledger._event(c, cand.key, *ev)
                else:
                    self.ledger._set(c, cand.key, {"label": cand.label})
            seen = {cand.key for cand in cands}
            for key, old in known.items():
                if key not in seen and old["state"] == "queued":
                    self.ledger._set(
                        c,
                        key,
                        {"state": "skipped", "reason": "not in the registry any more"},
                    )
        return cands

    def reconcile(self) -> None:
        """Every non-terminal row against the disk (D11 "Start/stop"), before any work."""
        from opym.store import once_product

        with self.ledger.txn() as c:
            c.execute("DELETE FROM workers")
        for row in self.ledger.rows():
            key, state = row["key"], row["state"]
            std = Path(row["std_path"]) if row["std_path"] else None
            tmp = Path(row["tmp_path"]) if row["tmp_path"] else None
            prod = Path(row["prod_path"]) if row["prod_path"] else None
            sha = row["marker_sha1"]
            if row["owner"]:
                self.ledger.update(key, owner=None)
            if state == "running":
                self.ledger.update(
                    key,
                    state="queued",
                    event=("reconcile", tmp, None, None, "running -> queued (resume)"),
                )
            elif state == "written":
                if not (tmp and marker_sha1(tmp) == sha and once_product(tmp)):
                    self.ledger.update(
                        key,
                        state="queued",
                        verified=0,
                        event=(
                            "reconcile",
                            tmp,
                            None,
                            None,
                            "written, but the temporary store does not verify",
                        ),
                    )
            elif state == "swapping":
                self._reconcile_swap(row, std, tmp, prod)
            elif state in ("swapped", "releasing") and not (
                std and marker_sha1(std) == sha and once_product(std)
            ):
                self._fail(
                    row,
                    f"reconcile: {state}, but {std} is not the verified once product",
                )
            elif state == "done" and std is not None and once_product(std) is None:
                self.ledger.update(
                    key,
                    state="queued",
                    verified=0,
                    event=(
                        "reconcile",
                        std,
                        None,
                        None,
                        "done in the ledger, but no once product at the standard path",
                    ),
                )

    def _reconcile_swap(self, row, std: Path, tmp: Path, prod: Path) -> None:
        key, sha = row["key"], row["marker_sha1"]
        std_new = std.exists() and marker_sha1(std) == sha
        if std_new and not tmp.exists():
            note = "swap had finished"
            self.ledger.update(
                key,
                state="swapped",
                swapped_at=_now_iso(),
                event=("reconcile", std, None, None, note),
            )
            return
        if tmp.exists() and marker_sha1(tmp) == sha and not std.exists():
            if prod.exists() or not row["old_existed"]:
                self._do_rename(tmp, std)  # complete the second rename
                self.ledger.update(
                    key,
                    state="swapped",
                    swapped_at=_now_iso(),
                    event=(
                        "rename",
                        tmp,
                        std,
                        row["new_bytes"],
                        "reconcile: second rename completed",
                    ),
                )
                return
            return self._fail(
                row, "reconcile: swap interrupted and the old product is missing"
            )
        if (
            tmp.exists()
            and marker_sha1(tmp) == sha
            and std.exists()
            and not prod.exists()
        ):
            note = "swap had not started; back to written"
            self.ledger.update(
                key, state="written", event=("reconcile", None, None, None, note)
            )
            return
        self._fail(
            row,
            f"reconcile: swap state unclear (std {std.exists()}, tmp {tmp.exists()}, prod {prod.exists()})",
        )

    def _fail(self, row: dict, error: str) -> None:
        self._log(f"{row['key']}: FAILED: {error}")
        self.ledger.update(
            row["key"],
            state="failed",
            failed_state=row["state"],
            error=error,
            owner=None,
            event=("failed", None, None, None, error),
        )

    # -- claiming ---------------------------------------------------------------------

    def claim(self, *, finishing: bool) -> dict | None:
        """One dataset for this worker, in one transaction. `finishing`: a written,
        swapped or releasing row (no GPU needed); else a queued one, after re-reading
        the labels (delete drops it from the queue)."""
        labels = None if finishing else read_labels(self.cfg.triage)
        # a written row is claimable only while swaps may happen (else it waits at written)
        swap_ok = finishing and self.swap_held() is None
        now = time.time()
        with self.ledger.txn() as c:
            if finishing:
                states = ["releasing", "swapped"] + (["written"] if swap_ok else [])
                q = (
                    f"SELECT * FROM datasets WHERE owner IS NULL AND state IN ({','.join('?' * len(states))}) "
                    "AND (defer_until IS NULL OR defer_until <= ?)"
                )
                rows = [dict(r) for r in c.execute(q, (*states, now))]
                rows.sort(key=lambda r: (states.index(r["state"]), r["key"]))
            else:
                rows = [
                    dict(r)
                    for r in c.execute(
                        "SELECT * FROM datasets WHERE state = 'queued' AND owner IS NULL"
                    )
                ]
                for r in rows:
                    lab = labels.get(r["key"])
                    if lab != r["label"]:
                        self.ledger._set(c, r["key"], {"label": lab})
                        self.ledger._event(
                            c, r["key"], "label", note=f"{r['label']} -> {lab}"
                        )
                        r["label"] = lab
                    if lab == "delete":
                        self.ledger._set(
                            c, r["key"], {"state": "skipped", "reason": "delete"}
                        )
                rows = [
                    r
                    for r in rows
                    if r["label"] != "delete" and (r["defer_until"] or 0) <= now
                ]
                rows.sort(
                    key=lambda r: (
                        r["progress_t"] == 0,
                        LABEL_RANK.get(r["label"] or "", NO_LABEL_RANK),
                        -int(r["acq_date"] or 0),
                        r["key"],
                    )
                )
            if self.cfg.only is not None:
                rows = [r for r in rows if r["key"] in self.cfg.only]
            if not rows:
                return None
            row = rows[0]
            fields = {"owner": self.worker, "defer_until": None}
            if not finishing:
                fields.update(
                    state="running",
                    gpu=self.gpu,
                    label_at_pick=row["label"],
                    started_at=_now_iso(),
                )
            self.ledger._set(c, row["key"], fields)
            self.ledger._event(
                c, row["key"], "claim", note=f"{self.worker} ({row['state']})"
            )
        return self.ledger.get(row["key"])

    def _defer(
        self, row: dict, why: str, seconds: float, state: str | None = None
    ) -> None:
        self._log(f"{row['key']}: deferred {seconds:.0f} s: {why}")
        fields = {
            "owner": None,
            "defer_until": time.time() + seconds,
            "reason": f"waiting: {why}",
        }
        if state:
            fields["state"] = state
        self.ledger.update(
            row["key"], event=("deferred", None, None, None, why), **fields
        )

    def swap_held(self) -> str | None:
        """Why no swap may happen now (`OPYM_ONCE_SWAP=0`, or D10's deploy order,
        `swap_gate`), or None. Asked at each claim and before each swap, so datasets
        held at written swap once it clears. Logged when the answer changes."""
        why = "OPYM_ONCE_SWAP=0" if not self.cfg.swap else swap_gate(self._show)
        if why != self._held_said:
            self._log(f"swaps held: {why}" if why else "swaps allowed")
            self._held_said = why
        return why

    def _label_is_delete(self, row: dict) -> bool | None:
        """The triage label re-read now (mode=ro) is `delete`. None: unreadable (the
        caller waits; it never swaps or removes on a guess)."""
        try:
            return read_label(self.cfg.triage, row["key"]) == "delete"
        except sqlite3.Error as e:
            self._defer(row, f"triage label unreadable ({e})", 300)
            return None

    def _hold_delete(self, row: dict) -> None:
        """State `held` (label changed to delete): nothing renamed or removed after this;
        `retry` puts it back to the state it was held in."""
        self._log(
            f"{row['key']}: held in {row['state']}: {HELD_DELETE}; nothing more is touched"
        )
        self.ledger.update(
            row["key"],
            state="held",
            reason=HELD_DELETE,
            failed_state=row["state"],
            label="delete",
            owner=None,
            event=(
                "held",
                None,
                None,
                None,
                f"{HELD_DELETE} (in {row['state']}); nothing touched",
            ),
        )

    def _wait_idle(self, key: str, t: int) -> bool:
        """After a pause: wait, holding no GPU memory, until acquisition is idle
        (`write` then waits for VRAM, `_wait_vram`). False if a stop came first."""
        said = None
        while not self.stop.is_set():
            why = self._activity(False).pause_reason()
            if why is None:
                return True
            if why != said:
                self.ledger.heartbeat(self.worker, self.gpu, f"paused: {why}", key, t)
                said = why
            self.stop.wait(self.cfg.pause_poll_s)
        return False

    # -- the steps --------------------------------------------------------------------

    def provenance(self) -> dict:
        if self._prov is None:
            self._prov = (
                self.lane.provenance() if hasattr(self.lane, "provenance") else {}
            )
        return self._prov

    def _gate(self, key: str):
        """The lane's `gate(t)`. A stop or a pause both return False: the lane stops
        cleanly and the store stays resumable. A pause never blocks inside the lane
        (its plans and the allocator's cache would stay on the GPU); `write` frees the
        memory, waits for idle and resumes the same dataset."""

        def gate(t, *_):
            if self.stop.is_set():
                self.ledger.heartbeat(self.worker, self.gpu, "stopping", key, t)
                return False
            why = self._activity(False).pause_reason()
            if why is None:
                self.ledger.heartbeat(self.worker, self.gpu, "running", key, t)
                return True
            self._paused = (int(t), why)
            self.ledger.heartbeat(self.worker, self.gpu, f"pausing: {why}", key, t)
            return False

        return gate

    def _on_progress(self, key: str, n_c: int):
        def on_progress(t, *_):
            self.ledger.timepoint(key, int(t), n_c, self.gpu)

        return on_progress

    def write(self, row: dict) -> bool:
        """Step 1. True when the temporary product is complete."""
        key = row["key"]
        tmp = Path(row["tmp_path"])
        need = row["est_bytes"] or 0
        free = self._disk_free(tmp.parent.parent)
        if free * 1e9 < need + self.cfg.min_free_disk_gb * 1e9:
            self._defer(
                row,
                f"disk: {free:.0f} GB free, need {need / 1e9:.0f} GB + reserve",
                600,
                "queued",
            )
            self.ledger.heartbeat(self.worker, self.gpu, "waiting: disk space", key)
            return False
        dev = self._cuda_probe() if self._cuda_probe is not None else None
        if self._cuda_probe is not None and dev is None:
            # `work` waits for CUDA before claiming; this catches it lost since: never failed
            self._defer(row, "CUDA unavailable in this worker", 600, "queued")
            self.ledger.heartbeat(
                self.worker, self.gpu, "waiting: CUDA unavailable", key
            )
            return False
        if not tmp.exists():
            with self.ledger.txn() as c:
                c.execute("DELETE FROM timepoints WHERE key = ?", (key,))
                self.ledger._set(c, key, {"progress_t": 0, "last_t": None})
        tmp.parent.mkdir(parents=True, exist_ok=True)
        stores = json.loads(row["raw_stores"])
        # the current provenance, also on a resume: the lane keeps the store's original and
        # appends this one to its record's `provenance_resumes` (commits are not pixels)
        prov = dict(
            self.provenance(),
            dataset_key=key,
            n_t_used=row["n_t_used"],
            n_t_declared=row["n_t_declared"],
        )
        if dev is not None:
            prov["cuda_device"] = {"name": dev["name"], "index": int(dev["index"])}
        event = None
        try:
            old = json.loads(row.get("provenance") or "null")
        except ValueError:
            old = None
        if isinstance(old, dict):
            old.pop(
                "orientation_check", None
            )  # added after a write (OME-TIFF), not a lane input
        if tmp.exists() and isinstance(old, dict) and old != prov:
            keys = sorted(
                k for k in old.keys() | prov.keys() if old.get(k) != prov.get(k)
            )
            changed = ", ".join(f"{k}: {old.get(k)} -> {prov.get(k)}" for k in keys)
            event = ("provenance-resume", tmp, None, None, changed)
            self._log(f"{key}: resuming {tmp} under another provenance ({changed})")
        if dev is not None:
            dev_fields = {"device_name": dev["name"], "device_index": int(dev["index"])}
        else:
            dev_fields = {}
        self.ledger.update(
            key,
            provenance=json.dumps(prov),
            route_version=self.lane.route_version,
            event=event,
            **dev_fields,
        )
        self._log(
            f"{key}: writing {tmp} (t 0..{row['n_t_used'] - 1} of {row['n_t_declared']}, {row['n_c']} ch)"
        )
        while True:
            self._paused = None
            try:
                res = self.lane.run(
                    stores,
                    tmp,
                    out_root=tmp.parent,
                    n_timepoints=row["n_t_used"],
                    gate=self._gate(key),
                    on_progress=self._on_progress(key, row["n_c"]),
                    provenance=prov,
                )
            except Exception as e:
                # opym.dealias_lane.LaneRefused, or a subclass (opym.dealias_tiff.TiffRefused)
                if not any(k.__name__ == "LaneRefused" for k in type(e).__mro__):
                    raise
                # a half-written store with other pixel inputs (route version, settings, PSF, decon
                # parameters, T) or not the lane's: never mixed, never removed. Other commits resume.
                self._fail(
                    row, f"lane refused (temporary store left for the operator): {e}"
                )
                return False
            if res.complete:
                return True
            if res.missing:
                # sticky (a rescan's directory count would queue it again); `retry` re-queues
                err = f"{LANE_SKIP}gap inside the prefix, t={res.missing[:5]} absent"
                self.ledger.update(
                    key,
                    state="skipped",
                    reason=err,
                    owner=None,
                    event=("skipped", tmp, None, None, err),
                )
                return False
            if self._paused is None or self.stop.is_set():
                break
            # a pause: the lane has returned (its plans are gone); free the rest of this
            # worker's GPU memory, wait for idle, then run the same dataset again
            t, why = self._paused
            self._log(f"{key}: paused before t={t}: {why}; GPU memory freed")
            self.ledger.update(
                key,
                event=(
                    "paused",
                    tmp,
                    None,
                    None,
                    f"before t={t}: {why}; GPU memory freed",
                ),
            )
            if hasattr(self.lane, "free_memory"):
                self.lane.free_memory(drop=True)
            t0 = time.monotonic()
            if not self._wait_idle(key, t):
                break
            # the memory was given back: take it again only as a new dataset would
            # (usable CUDA, `min_free_vram_gb` free); a stop meanwhile leaves it queued
            if not self._wait_vram():
                break
            self._log(f"{key}: resumed at t={t} after {time.monotonic() - t0:.0f} s")
            self.ledger.update(key, event=("resumed", tmp, None, None, f"at t={t}"))
        note = "stopped" if self.stop.is_set() else "lane returned incomplete"
        self._log(f"{key}: {note} at t={self.ledger.get(key)['last_t']}; resumable")
        self.ledger.update(
            key, state="queued", owner=None, event=("stopped", tmp, None, None, note)
        )
        return False

    def verify(self, row: dict) -> dict | None:
        """Step 2: state `written` and the row, or None (the row is failed, or skipped
        when the product does not cover the old one; the temporary store is kept)."""
        key = row["key"]
        tmp = Path(row["tmp_path"])
        std = Path(row["std_path"])
        old_t = store_t(std) if std.exists() and not std.is_symlink() else None
        try:
            sha = verify_product(
                tmp,
                route_version=self.lane.route_version,
                n_t=row["n_t_used"],
                n_c=row["n_c"],
            )
        except VerifyError as e:
            self._fail(row, str(e))
            return None
        if self._skip_uncovered(row, std, tmp):
            return None
        nbytes = tree_bytes(tmp)
        self.ledger.update(
            key,
            state="written",
            verified=1,
            marker_sha1=sha,
            new_bytes=nbytes,
            old_t=old_t,
            written_at=_now_iso(),
            event=("written", tmp, None, nbytes, f"verified, marker sha1 {sha}"),
        )
        self._log(f"{key}: written and verified ({nbytes / 1e9:.1f} GB)")
        row = self.ledger.get(key)
        if row.get("raw_kind") == RAW_TIFF and not self._orientation_ok(row, tmp, std):
            return None
        return row

    def _orientation_ok(self, row: dict, tmp: Path, std: Path) -> bool:
        """OME-TIFF only, before any swap: the once product at `tmp` against the old
        product at `std` (`orientation_check`). The numbers go in the ledger
        (`orient_check`, the `provenance` column's `orientation_check`, an event); a
        failure holds the dataset (`held`, reason `orientation check failed: ...`,
        nothing renamed, the temporary kept; `retry` checks again). A pass recorded for
        this marker is not recomputed."""
        key, sha = row["key"], row["marker_sha1"]
        try:
            done = json.loads(row.get("orient_check") or "null")
        except ValueError:
            done = None
        if (
            isinstance(done, dict)
            and done.get("passed") is True
            and done.get("marker_sha1") == sha
        ):
            return True
        self.ledger.heartbeat(self.worker, self.gpu, "checking orientation", key)
        if not std.is_dir() or std.is_symlink():
            res = {
                "passed": False,
                "summary": f"no old product at {std} to check against",
            }
        else:
            res = orientation_check(tmp, std, row["n_t_used"])
        res = dict(res, marker_sha1=sha, new=str(tmp), old=str(std), at=_now_iso())
        try:
            prov = json.loads(row.get("provenance") or "null")
        except ValueError:
            prov = None
        prov = dict(prov if isinstance(prov, dict) else {}, orientation_check=res)
        verdict = "passed" if res["passed"] else "FAILED"
        self._log(f"{key}: orientation check {verdict}: {res['summary']}")
        fields = {"orient_check": json.dumps(res), "provenance": json.dumps(prov)}
        event = ("orientation-check", tmp, std, None, f"{verdict}: {res['summary']}")
        if res["passed"]:
            self.ledger.update(key, event=event, **fields)
            return True
        why = f"{ORIENT_HELD}: {res['summary']}"
        self.ledger.update(
            key,
            state="held",
            reason=why,
            failed_state="written",
            owner=None,
            event=event,
            **fields,
        )
        self.ledger.event(
            key, "held", None, None, None, f"{why}; nothing renamed, {tmp} kept"
        )
        return False

    def _skip_uncovered(self, row: dict, std: Path, tmp: Path) -> bool:
        """True (and the row skipped, sticky, nothing renamed) when the once product
        lacks a channel or timepoint the old product at `std` holds, or the old one's
        T or C cannot be read."""
        why = coverage_refusal(std, row["n_t_used"], row["n_c"])
        if why is None:
            return False
        err = f"{COVER_SKIP}{why}"
        self._log(f"{row['key']}: skipped: {err} (temporary store kept)")
        self.ledger.update(
            row["key"],
            state="skipped",
            reason=err,
            owner=None,
            event=("skipped", tmp, std, None, err),
        )
        return True

    def swap(self, row: dict) -> dict | None:
        """Steps 3-4 up to the renames and the read-back. The row, or None (deferred or failed)."""
        key = row["key"]
        std, tmp, prod = (
            Path(row["std_path"]),
            Path(row["tmp_path"]),
            Path(row["prod_path"]),
        )
        if marker_sha1(tmp) != row["marker_sha1"]:
            self._fail(row, f"{tmp} changed since it was verified")
            return None
        stores = [Path(s) for s in json.loads(row["raw_stores"])]
        busy = dataset_busy(
            key, Path(row["leaf"]), stores, self._activity(), self.cfg.settle_s
        )
        if busy:
            self._defer(row, busy, 300)
            return None
        if std.is_symlink():
            self._fail(row, f"{std} is a symlink")
            return None
        if prod.exists() or prod.is_symlink():
            self._fail(row, f"{prod} already exists; refusing to swap over it")
            return None
        # the old product as it is now (it may have changed while the row waited at written)
        if self._skip_uncovered(row, std, tmp):
            return None
        if row.get("raw_kind") == RAW_TIFF and not self._orientation_ok(row, tmp, std):
            return None
        deleted = self._label_is_delete(row)  # re-read immediately before the swap
        if deleted is None:
            return None
        if deleted:
            self._hold_delete(row)
            return None
        old = std.exists()
        old_bytes = tree_bytes(std) if old else None
        # the critical section: renames only, no stop checks inside
        self.ledger.update(
            key,
            state="swapping",
            old_existed=int(old),
            old_bytes=old_bytes,
            event=(
                "swap-intent",
                std if old else None,
                prod if old else None,
                old_bytes,
                f"then {tmp} -> {std}",
            ),
        )
        if old:
            self._do_rename(std, prod)
            self.ledger.event(key, "rename", std, prod, old_bytes, "old product aside")
        self._do_rename(tmp, std)
        self.ledger.event(
            key,
            "rename",
            tmp,
            std,
            row["new_bytes"],
            "once product to the standard name",
        )
        from opym.store import once_product

        if once_product(std) is None or marker_sha1(std) != row["marker_sha1"]:
            self._fail(
                dict(row, state="swapping"),
                f"{std} does not read back as the verified product after the swap",
            )
            return None
        self.ledger.update(
            key,
            state="swapped",
            reason=None,
            swapped_at=_now_iso(),
            event=("swapped", std, None, None, None),
        )
        try:
            tmp.parent.rmdir()  # viewer/.once, only if empty
        except OSError:
            pass
        self._log(
            f"{key}: swapped ({'old kept as ' + prod.name if old else 'there was no old product'})"
        )
        return self.ledger.get(key)

    def finish(self, row: dict) -> None:
        """After the swap: rebuild mip_movies, then release or hold the old product."""
        key = row["key"]
        if self.stop.is_set():
            self.ledger.update(key, owner=None)
            return
        if row["state"] == "swapped":
            deleted = self._label_is_delete(row)
            if deleted is None:
                return
            if deleted:
                self._hold_delete(row)
                return
            self.ledger.heartbeat(self.worker, self.gpu, "rebuilding mip_movies", key)
            movies = self._rebuild(Path(row["leaf"]), Path(row["std_path"]))
            self.ledger.event(
                key, "mip_movies", None, movies, None, "rebuilt from the once product"
            )
            if not row["old_existed"]:
                self.ledger.update(
                    key,
                    state="done",
                    owner=None,
                    done_at=_now_iso(),
                    event=("done", None, None, None, None),
                )
                return
            tiff_hold = self.cfg.tiff_hold and row.get("raw_kind") == RAW_TIFF
            if self.cfg.keep_old or key in self.cfg.hold or tiff_hold:
                if key in self.cfg.hold:
                    why = "OPYM_ONCE_HOLD"
                else:
                    why = (
                        "OPYM_ONCE_KEEP_OLD"
                        if self.cfg.keep_old
                        else "OPYM_ONCE_TIFF_HOLD"
                    )
                self.ledger.update(
                    key,
                    state="hold_old",
                    owner=None,
                    event=("hold_old", row["prod_path"], None, None, why),
                )
                self._log(f"{key}: old product kept ({why}); `release-old` removes it")
                return
        self.ledger.heartbeat(self.worker, self.gpu, "releasing the old product", key)
        self.release(self.ledger.get(key))

    def release(self, row: dict, *, operator: bool = False) -> bool:
        """Step 5. True when the old product is gone."""
        key = row["key"]
        prod = Path(row["prod_path"])
        if row["state"] != "releasing":
            self.ledger.update(
                key,
                state="releasing",
                event=("release-intent", prod, None, row["old_bytes"], None),
            )
            row = self.ledger.get(key)
        refusals = release_refusals(row, self._activity(), self.cfg.settle_s)
        if refusals:
            note = "; ".join(refusals)
            self.ledger.event(key, "release-refused", prod, None, None, note)
            self._log(f"{key}: release refused: {note}")
            if all(r.startswith("busy:") for r in refusals):
                if operator:
                    self.ledger.update(key, state="hold_old")
                else:
                    self._defer(row, refusals[0], 300)
                return False
            self._fail(row, f"release refused: {note}")
            return False
        if not operator:  # `release-old <key>` is the operator's own call
            deleted = self._label_is_delete(
                row
            )  # re-read immediately before the removal
            if deleted is None:
                return False
            if deleted:
                self._hold_delete(row)
                return False
        if not self._remove(prod, self.stop):
            self.ledger.update(
                key,
                owner=None,
                event=("release-paused", prod, None, None, "stop requested"),
            )
            return False
        self.ledger.update(
            key,
            state="done",
            owner=None,
            released_at=_now_iso(),
            done_at=_now_iso(),
            event=("removed", prod, None, row["old_bytes"], None),
        )
        self._log(
            f"{key}: old product removed ({(row['old_bytes'] or 0) / 1e9:.1f} GB): done"
        )
        return True

    def process(self, row: dict) -> None:
        """Take a claimed row from its state to the next resting state. Each step
        names itself in the workers row (`status`); the lane's gate refreshes it per
        timepoint while writing."""
        state = row["state"]
        if state == "running":
            self.ledger.heartbeat(self.worker, self.gpu, "preparing", row["key"])
            if not self.write(row):
                return
            self.ledger.heartbeat(self.worker, self.gpu, "verifying", row["key"])
            row = self.verify(self.ledger.get(row["key"]))
            if row is None:
                return
            state = "written"
        if state == "written":
            if self.stop.is_set():
                self.ledger.update(row["key"], owner=None)
                return
            held = self.swap_held()
            if held:
                self._log(f"{row['key']}: left at written, swaps held: {held}")
                self.ledger.update(
                    row["key"],
                    owner=None,
                    reason=f"swap held: {held}",
                    event=("swap-held", None, None, None, held),
                )
                return
            self.ledger.heartbeat(self.worker, self.gpu, "swapping", row["key"])
            row = self.swap(row)
            if row is None:
                return
            state = "swapped"
        if state in ("swapped", "releasing"):
            self.finish(row)

    def _on_error(self, row: dict, exc: BaseException) -> None:
        key = row["key"]
        cur = self.ledger.get(key) or row
        attempts = (cur["attempts"] or 0) + 1
        err = f"{type(exc).__name__}: {exc}"
        self._log(
            f"{key}: error in {cur['state']} (attempt {attempts}): {err}\n{traceback.format_exc()}"
        )
        if cur["state"] == "swapping":
            # a rename failed: settle the names now, as a restart would
            self.ledger.update(
                key,
                attempts=attempts,
                error=err,
                event=("error", None, None, None, err),
            )
            cur = self.ledger.get(key)
            self._reconcile_swap(
                cur,
                Path(cur["std_path"]),
                Path(cur["tmp_path"]),
                Path(cur["prod_path"]),
            )
            return
        if attempts >= MAX_ATTEMPTS:
            self.ledger.update(key, attempts=attempts)
            self._fail(cur, err)
            return
        back = "queued" if cur["state"] == "running" else cur["state"]
        self.ledger.update(
            key,
            attempts=attempts,
            state=back,
            owner=None,
            error=err,
            defer_until=time.time() + 600,
            event=("error", None, None, None, err),
        )

    def _wait_vram(self) -> bool:
        """Wait until this process sees a usable CUDA device and the GPU has
        `min_free_vram_gb` free (an unreadable free memory is not enough); False if
        stopped meanwhile. Nothing is claimed while waiting, so nothing is failed."""
        said = None
        while not self.stop.is_set():
            if self._cuda_probe is not None and self._cuda_probe() is None:
                kind, why = (
                    "cuda",
                    "CUDA unavailable in this process (torch.cuda.is_available() is False)",
                )
                short = "waiting: CUDA unavailable"
            else:
                free = self._free_vram()
                own = (
                    self.lane.own_vram_gb()
                    if hasattr(self.lane, "own_vram_gb")
                    else 0.0
                )
                if free is not None and free + own >= self.cfg.min_free_vram_gb:
                    return True
                if free is None:
                    kind, why = (
                        "unknown",
                        f"free VRAM of GPU {self.gpu} unknown (nvidia-smi unreadable)",
                    )
                    short = "waiting for VRAM (free unknown)"
                else:
                    kind, why = (
                        "low",
                        f"{free:.1f} GB VRAM free < {self.cfg.min_free_vram_gb:g} GB",
                    )
                    short = f"waiting for VRAM ({free:.0f} GB free)"
            if kind != said:
                self._log(f"not starting a dataset: {why}")
                self.ledger.heartbeat(self.worker, self.gpu, short)
                said = kind
            self.stop.wait(30)
        return False

    def work(self, *, until_idle: bool = False) -> None:
        """Claim and process until stopped (or, with `until_idle`, until nothing is claimable)."""
        self.ledger.heartbeat(self.worker, self.gpu, "idle")
        while not self.stop.is_set():
            row = self.claim(finishing=True)
            if row is None:
                if not self._wait_vram():
                    break
                row = self.claim(finishing=False)
            if row is None:
                if until_idle:
                    break
                self.ledger.heartbeat(self.worker, self.gpu, "idle (queue empty)")
                self.stop.wait(self.cfg.idle_s)
                continue
            try:
                self.process(row)
            except Exception as e:  # noqa: BLE001 - one dataset's failure must not stop the roll
                self._on_error(row, e)
            finally:
                if hasattr(self.lane, "free_memory"):
                    self.lane.free_memory()
                cur = self.ledger.get(row["key"])
                if cur and cur["owner"] == self.worker:
                    self.ledger.update(row["key"], owner=None)
                # between datasets: not the last one's line (a VRAM or queue wait says so next)
                self.ledger.heartbeat(
                    self.worker, self.gpu, "idle: claiming the next dataset"
                )
        self.ledger.heartbeat(self.worker, self.gpu, "stopped")

    def release_old(self, key: str) -> bool:
        row = self.ledger.get(key)
        if row is None or row["state"] != "hold_old":
            raise SystemExit(
                f"{key}: not held (state {row['state'] if row else 'unknown'})"
            )
        return self.release(row, operator=True)

    def retry(self, key: str) -> None:
        """A failed or held dataset back to the step it stopped in (a swap that failed
        is settled by the next start's reconcile; a held one is held again if its label
        is still delete); a lane-found or coverage skip back to queued."""
        row = self.ledger.get(key)
        sticky = (
            row is not None
            and row["state"] == "skipped"
            and (row["reason"] or "").startswith(STICKY_SKIPS)
        )
        if row is None or (row["state"] not in ("failed", "held") and not sticky):
            raise SystemExit(
                f"{key}: not failed or held (state {row['state'] if row else 'unknown'})"
            )
        back = "queued" if sticky else (row["failed_state"] or "queued")
        back = "queued" if back in ("running", "queued") else back
        self.ledger.update(
            key,
            state=back,
            attempts=0,
            error=None,
            reason=None,
            event=("retry", None, None, None, f"-> {back}"),
        )


def _disk_free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize / 1e9


# --- status ------------------------------------------------------------------------------


def build_status(ledger: Ledger, cfg: Config) -> dict:
    rows = ledger.rows()
    labels = ("keep", "interrogate", "none")
    counts = {lab: dict.fromkeys(STATES, 0) for lab in (*labels, "delete")}
    per_label: dict[str, dict[str, list]] = {lab: {} for lab in (*labels, "delete")}
    for r in rows:
        lab = r["label"] or "none"
        counts.setdefault(lab, dict.fromkeys(STATES, 0))[r["state"]] += 1
        item = {"key": r["key"]}
        if r["state"] in ("skipped", "held", "failed") or (
            r["state"] == "written" and r["reason"]
        ):
            item["why"] = r["error"] if r["state"] == "failed" else r["reason"]
        per_label.setdefault(lab, {}).setdefault(r["state"], []).append(item)
    now = time.time()
    vol_30 = ledger.query(
        "SELECT COALESCE(SUM(n_c), 0) AS n FROM timepoints WHERE at > ?", (now - 1800,)
    )[0]["n"]
    vol_done = ledger.query("SELECT COALESCE(SUM(n_c), 0) AS n FROM timepoints")[0]["n"]
    left = sum(
        max(0, (r["n_t_used"] or 0) - (r["progress_t"] or 0)) * (r["n_c"] or 0)
        for r in rows
        if r["state"] in ("queued", "running")
    )
    est_left = sum(
        int(
            (r["est_bytes"] or 0)
            * (1 - (r["progress_t"] or 0) / max(1, r["n_t_used"] or 1))
        )
        for r in rows
        if r["state"] in ("queued", "running")
    )
    workers = ledger.query("SELECT * FROM workers ORDER BY worker")
    for w in workers:
        w["age_s"] = round(now - (w.pop("updated_at") or now))
        row = next((r for r in rows if r["key"] == w["key"]), None)
        if row:
            w["progress"] = f"{row['progress_t']}/{row['n_t_used']} t"
    versions: dict[str, int] = {}
    for r in rows:
        if (
            r["state"] in ("done", "hold_old", "swapped", "releasing")
            and r["route_version"]
        ):
            versions[r["route_version"]] = versions.get(r["route_version"], 0) + 1
    return {
        "updated_at": _now_iso(),
        "ledger": str(ledger.path),
        "config": {
            "gpus": cfg.gpus,
            "keep_old": cfg.keep_old,
            "hold": sorted(cfg.hold),
            "only": sorted(cfg.only) if cfg.only else None,
            "swap": cfg.swap,
            "tiff_keys": sorted(cfg.tiff_keys),
            "tiff_hold": cfg.tiff_hold,
            "min_free_vram_gb": cfg.min_free_vram_gb,
        },
        "counts": counts,
        "workers": workers,
        "volumes_per_min_30min": round(vol_30 / 30.0, 2),
        "volumes_done": vol_done,
        "volumes_left": left,
        "bytes_written": sum(
            r["new_bytes"] or 0
            for r in rows
            if r["state"] in ("done", "hold_old", "swapped")
        ),
        "bytes_freed": sum(r["old_bytes"] or 0 for r in rows if r["released_at"]),
        "bytes_projected_left": est_left,
        "route_versions": versions,
        "mirrored_handedness_datasets": MIRRORED_HANDEDNESS,
        "datasets": per_label,
    }


def write_status(ledger: Ledger, cfg: Config) -> dict:
    st = build_status(ledger, cfg)
    path = cfg.status_path
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, path)
    return st


def format_status(st: dict) -> str:
    cols = (
        "queued",
        "running",
        "written",
        "swapped",
        "releasing",
        "hold_old",
        "done",
        "held",
        "skipped",
        "failed",
    )
    lines = [f"once roll  {st['updated_at']}  ledger {st['ledger']}"]
    lines.append(f"{'label':12s}" + "".join(f"{c:>10s}" for c in cols))
    for lab, cnt in st["counts"].items():
        cnt = dict(cnt)
        cnt["swapped"] = cnt.get("swapped", 0) + cnt.get("swapping", 0)
        lines.append(f"{lab:12s}" + "".join(f"{cnt.get(c, 0):>10d}" for c in cols))
    for w in st["workers"]:
        prog = f" {w['progress']}" if w.get("progress") else ""
        lines.append(
            f"{w['worker']} (pid {w['pid']}): {w['state']} {w['key'] or ''}{prog}  ({w['age_s']} s ago)"
        )
    lines.append(
        f"rate {st['volumes_per_min_30min']} volumes/min (last 30 min); "
        f"volumes done {st['volumes_done']}, left {st['volumes_left']}"
    )
    lines.append(
        f"disk: written {st['bytes_written'] / 1e12:.2f} TB, freed {st['bytes_freed'] / 1e12:.2f} TB, "
        f"projected still to write {st['bytes_projected_left'] / 1e12:.2f} TB"
    )
    lines.append(f"route versions: {st['route_versions'] or 'none yet'}")
    lines.append(f"mirrored-handedness datasets: {st['mirrored_handedness_datasets']}")
    reasons: dict[str, int] = {}
    for lab in ("keep", "interrogate", "none"):
        for item in st["datasets"].get(lab, {}).get("skipped", []):
            reasons[item["why"]] = reasons.get(item["why"], 0) + 1
    held_at_written: dict[str, int] = {}
    for by_state in st["datasets"].values():
        for item in by_state.get("written", []):
            if item.get("why"):
                held_at_written[item["why"]] = held_at_written.get(item["why"], 0) + 1
    lines += [
        f"written, not swapped: {n} ({why})" for why, n in held_at_written.items()
    ]
    if reasons:
        lines.append("skipped (not delete), by reason:")
        lines += [
            f"  {n:4d}  {why}"
            for why, n in sorted(reasons.items(), key=lambda kv: -kv[1])
        ]
    for lab, by_state in st["datasets"].items():
        for item in by_state.get("held", []):
            lines.append(f"HELD [{lab}] {item['key']}: {item['why']}")
        for item in by_state.get("failed", []):
            lines.append(f"FAILED [{lab}] {item['key']}: {item['why']}")
    return "\n".join(lines)


# --- plan (dry run) -----------------------------------------------------------------------


def plan(
    cfg: Config, out=sys.stdout, systemctl: Callable[[], str] = systemctl_show
) -> dict:
    """What `run` would do per dataset, totals, and the skip list. Writes nothing."""
    from opym.registry import connect_ro

    done = {}
    if cfg.ledger.exists():
        with connect_ro(cfg.ledger) as conn:
            if conn is not None:
                done = {
                    r["key"]: r["state"]
                    for r in conn.execute("SELECT key, state FROM datasets")
                }
    cands = scan(cfg)
    todo = [
        c
        for c in cands
        if c.reason is None
        and not c.old_is_once
        and done.get(c.key) not in ("done", "hold_old")
    ]
    skipped = [c for c in cands if c.reason is not None]

    def p(s: str = "") -> None:
        print(s, file=out)

    p(
        f"once roll plan (dry run; nothing written)  registry {cfg.registry}  triage {cfg.triage}"
    )
    for i, c in enumerate(todo, 1):
        tiff = c.raw_kind == RAW_TIFF
        hold = cfg.keep_old or c.key in cfg.hold or (tiff and cfg.tiff_hold)
        short = f" finished short: {c.n_t_used} of {c.n_t_declared}" if c.short else ""
        raw = f"  OME-TIFF raw ({c.crop_source})" if tiff else ""
        size = f"{c.n_c} ch x {c.n_t_used} t{short}, ~{c.est_bytes / 1e9:.1f} GB"
        p(f"{i:4d}. [{c.label or 'none'}] {c.key}{raw}  {size}")
        p(f"      write   {c.tmp}")
        uncovered = coverage_refusal(c.std, c.n_t_used, c.n_c) if c.old_exists else None
        if uncovered:
            p(f"      STOP    {uncovered}: written, never swapped")
            continue
        if tiff:
            need = f"r >= {ORIENT_R_MIN}, margin >= {ORIENT_MARGIN}"
            p(f"      check   orientation against {c.std.name} ({need}; else held)")
        if c.old_exists:
            p(f"      swap    {c.std} -> {c.prod.name}  ({c.old_layout}, {c.old_t} t)")
        p(f"      swap    {c.tmp} -> {c.std.name}")
        if c.old_exists:
            p(f"      {'hold   ' if hold else 'release'} {c.prod}")
        for left in c.left:
            p(f"      leave   {left}")
    vols = sum(c.n_t_used * c.n_c for c in todo)
    nbytes = sum(c.est_bytes for c in todo)
    p()
    p(
        f"totals: {len(todo)} datasets, {vols} volumes, ~{nbytes / 1e12:.2f} TB projected (once products)"
    )
    by_label: dict[str, int] = {}
    by_raw: dict[str, dict[str, int]] = {}
    for c in todo:
        by_label[c.label or "none"] = by_label.get(c.label or "none", 0) + 1
        per = by_raw.setdefault(c.label or "none", {})
        per[c.raw_kind] = per.get(c.raw_kind, 0) + 1
    p(f"by label: {by_label}")
    p(f"by label and raw: {by_raw}")
    held = "OPYM_ONCE_SWAP=0" if not cfg.swap else swap_gate(systemctl)
    p(f"swaps: {'held now: ' + held if held else 'allowed now'}")
    p(f"mirrored-handedness datasets: {MIRRORED_HANDEDNESS}")
    adopted = [
        c
        for c in cands
        if c.reason is None
        and (c.old_is_once or done.get(c.key) in ("done", "hold_old"))
    ]
    if adopted:
        p(f"already once products: {len(adopted)}")
    reasons: dict[str, list[str]] = {}
    for c in skipped:
        reasons.setdefault(re.sub(r" \(.*", "", c.reason), []).append(c.key)
    p(f"skipped: {len(skipped)}")
    for why, keys in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        p(f"  {len(keys):4d}  {why}")
    for c in skipped:
        if c.reason != "delete" and c.raw_kind != RAW_TIFF:
            p(f"        [{c.label or 'none'}] {c.key}: {c.reason}")
    _plan_tiff(cfg, cands, p)
    return {
        "datasets": len(todo),
        "volumes": vols,
        "bytes": nbytes,
        "skipped": len(skipped),
    }


def _plan_tiff(cfg: Config, cands: list[Candidate], p: Callable[[str], None]) -> None:
    """`plan`'s OME-TIFF section: the keep/interrogate ones the roll does not take (each
    with its reason), and the unlabelled ones apart, as totals for the user's word."""
    keys = (
        "every keep/interrogate one (*)"
        if TIFF_ALL in cfg.tiff_keys
        else (sorted(cfg.tiff_keys) or "none")
    )
    tiff = [c for c in cands if c.raw_kind == RAW_TIFF and c.reason != "delete"]
    p()
    p(
        f"OME-TIFF raw: {len(tiff)} datasets; OPYM_ONCE_TIFF_KEYS {keys}; old product kept (hold_old): {cfg.tiff_hold}"
    )
    labelled = [c for c in tiff if c.label in TIFF_LABELS]
    ready = [c for c in labelled if c.reason is None]
    p(
        f"  keep/interrogate: {len(labelled)}; queued above: {len(ready)}; not taken: {len(labelled) - len(ready)}"
    )
    for c in labelled:
        if c.reason is not None:
            step = f"{c.z_step:g} um" if c.z_step else "step ?"
            size = (
                f"{c.n_c} ch x {c.n_t_declared} t, ~{c.est_bytes / 1e9:.0f} GB"
                if c.n_t_declared
                else "size not read"
            )
            p(f"        [{c.label}] {c.key}  ({step}, {size}): {c.reason}")
    unl = [c for c in tiff if c.label not in TIFF_LABELS]
    for name, group in (
        (
            f"step >= {MIN_STEP_UM} um",
            [c for c in unl if c.z_step is not None and c.z_step >= MIN_STEP_UM],
        ),
        (
            "finer or unknown step",
            [c for c in unl if c.z_step is None or c.z_step < MIN_STEP_UM],
        ),
    ):
        grid = [c for c in group if c.n_t_declared]
        vols = sum(c.n_t_declared * c.n_c for c in grid)
        nbytes = sum(c.est_bytes for c in grid)
        p(
            f"  unlabelled, {name} (never taken; needs the user's word): {len(group)} datasets "
            f"({len(grid)} with an old product grid), {vols} volumes, ~{nbytes / 1e12:.2f} TB projected"
        )


# --- the service ---------------------------------------------------------------------------


def acquire_lock(ledger_path: Path):
    """Non-blocking flock beside the ledger: one `run` per ledger (as opym-backfill)."""
    lock = Path(ledger_path).parent / LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock, "a+")  # noqa: SIM115 - held open for the life of the process
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise SystemExit(
                f"another once roll holds {lock}; stop it first (systemctl --user stop opym-once-roll)"
            )
        raise
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def run_service(cfg: Config) -> int:
    """Reconcile, scan, then one worker process per GPU; rescan and rewrite the status
    file until SIGTERM."""
    if cfg.psf is None or not cfg.psf.is_file():
        log(
            f"OPYM_DECON_PSF is not a file ({cfg.psf}); not starting (exit {CONFIG_ERROR})"
        )
        return CONFIG_ERROR
    if not cfg.gpus:
        log(f"OPYM_ONCE_GPUS is empty; not starting (exit {CONFIG_ERROR})")
        return CONFIG_ERROR
    _lock = acquire_lock(cfg.ledger)  # held for the life of the process
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    runner = Runner(cfg)
    log(
        f"start: ledger {cfg.ledger}, GPUs {cfg.gpus}, swap {cfg.swap}, keep_old {cfg.keep_old}, "
        f"hold {sorted(cfg.hold)}, OME-TIFF keys {sorted(cfg.tiff_keys) or 'none'} (hold old {cfg.tiff_hold})"
    )
    runner.reconcile()
    cands = runner.sync_scan()
    log(
        f"scan: {sum(c.reason is None for c in cands)} ready of {len(cands)} registry datasets"
    )
    runner.swap_held()  # logs whether swaps are held, and why
    write_status(runner.ledger, cfg)
    procs = {}
    for gpu in cfg.gpus:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            OPYM_ONCE_WORKER_GPU=gpu,
        )
        procs[gpu] = subprocess.Popen(
            [sys.executable, "-m", "backfill.once_roll", "worker"], env=env
        )
        log(f"worker for GPU {gpu}: pid {procs[gpu].pid}")
    rc = 0
    last_scan = last_status = time.monotonic()
    while not stop.is_set():
        dead = {g: p.returncode for g, p in procs.items() if p.poll() is not None}
        if dead:
            log(
                f"worker(s) exited: {dead}; stopping the others (the unit restarts on failure)"
            )
            rc = 1
            break
        t = time.monotonic()
        if t - last_scan >= cfg.scan_every_s:
            try:
                runner.sync_scan()
            except Exception as e:  # noqa: BLE001 - a failed scan is retried at the next one
                log(f"scan failed: {type(e).__name__}: {e}")
            last_scan = t
        if t - last_status >= cfg.status_every_s:
            write_status(runner.ledger, cfg)
            last_status = t
        stop.wait(1.0)
    for p in procs.values():
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    for g, p in procs.items():
        code = p.wait()
        log(f"worker GPU {g} exited {code}")
        rc = rc or (1 if code else 0)
    write_status(runner.ledger, cfg)
    log(f"stopped (exit {rc})")
    return rc


def worker_main(cfg: Config) -> int:
    gpu = os.environ.get("OPYM_ONCE_WORKER_GPU", "0")
    runner = Runner(cfg, ProdLane(cfg.psf), gpu=gpu)
    signal.signal(signal.SIGTERM, lambda *_: runner.stop.set())
    signal.signal(signal.SIGINT, lambda *_: runner.stop.set())
    runner._log(
        f"started (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})"
    )
    runner.work()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m backfill.once_roll", description=__doc__.split("\n\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="the service: reconcile, scan, one worker per GPU")
    sub.add_parser("plan", help="dry run over the whole queue; writes nothing")
    s = sub.add_parser("status", help="counts, GPUs, rate, what is left")
    s.add_argument("--json", action="store_true")
    r = sub.add_parser(
        "release-old", help="remove the kept old product of held datasets"
    )
    r.add_argument("keys", nargs="+")
    rt = sub.add_parser(
        "retry", help="put failed datasets back at the step they failed in"
    )
    rt.add_argument("keys", nargs="+")
    sub.add_parser("worker", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cfg = Config.from_env()
    if a.cmd == "run":
        return run_service(cfg)
    if a.cmd == "worker":
        return worker_main(cfg)
    if a.cmd == "plan":
        plan(cfg)
        return 0
    if a.cmd == "status":
        if not cfg.ledger.exists():
            print(f"no ledger at {cfg.ledger} (the roll has not run)")
            return 1
        st = build_status(Ledger(cfg.ledger), cfg)
        print(json.dumps(st, indent=1) if a.json else format_status(st))
        return 0
    runner = Runner(cfg)
    for key in a.keys:
        if a.cmd == "release-old":
            ok = runner.release_old(key)
            print(
                f"{key}: {'released' if ok else 'not released (see the log line above)'}"
            )
        else:
            runner.retry(key)
            print(f"{key}: back to {runner.ledger.get(key)['state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
