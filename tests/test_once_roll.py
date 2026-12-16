"""The once roll (`backfill.once_roll`, D11): scope, queue order, the ledger, stop and
restart, the swap and its crashes, the release checks, HOLD and the dry run.

CPU only. Raw stores are real receiver stores (`opym.stream.rawmirror`), products real
processed stores (`opym.ome_zarr_writer`); the lane is a fake that writes a tiny once
product the way `run_once_prod` does (resumable per timepoint, `gate`, `on_progress`,
marker, progress `complete` last). Registry and triage are sqlite files in tmp.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from opym import lanes
from opym.ome_zarr_writer import create_processed_store, write_progress, write_timepoint
from opym.registry import StatusRegistry
from opym.store import ONCE_CREATED_BY, ONCE_MARKER, once_product, read_progress
from opym.stream import rawmirror

from backfill import once_roll as roll

ROUTE = "once-test-1"
RAW_ZYX = (12, 48, 16)  # big enough for dsr_shape_zyx
PRODUCT_ZYX = (8, 8, 8)
CHANNELS = ("mNG_488nm", "mScarlet_561nm")


class Crash(BaseException):
    """A kill at that line: nothing after it runs, no handler catches it."""


class FakeLane:
    """`run_once_prod`'s contract on a tiny grid: resumes from the progress record,
    calls `gate(t)` before and `on_progress(t)` after each timepoint, marks the store
    complete only when every (t, c) of `n_timepoints` is recorded."""

    route_version = ROUTE

    def __init__(self, after_t=None):
        self.calls: list[dict] = []
        self.written: list[tuple[str, int]] = []
        self.after_t = after_t

    def provenance(self):
        return {"runner": "test", "route_version": ROUTE}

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
    ):
        out = Path(out_store)
        assert out.parent == Path(out_root)
        n_c = len(raw_stores)
        self.calls.append({"out": out, "n_t": n_timepoints, "n_c": n_c})
        if not out.exists():
            create_processed_store(
                out, n_t=n_timepoints, n_c=n_c, shape_zyx=PRODUCT_ZYX
            )
            marker = {
                "created_by": ONCE_CREATED_BY,
                "route_version": ROUTE,
                "n_t_used": n_timepoints,
                "provenance": provenance,
            }
            (out / ONCE_MARKER).write_text(json.dumps(marker))
            write_progress(out, n_t=n_timepoints, n_c=n_c, done=[], state="running")
        done = {tuple(d) for d in read_progress(out)["done"]}
        for t in range(n_timepoints):
            if all((t, c) in done for c in range(n_c)):
                continue
            if not gate(t):
                return roll.LaneOutcome(complete=False)
            for c in range(n_c):
                write_timepoint(out, t, c, np.full(PRODUCT_ZYX, 1 + t, np.uint16))
                done.add((t, c))
            write_progress(
                out,
                n_t=n_timepoints,
                n_c=n_c,
                done=sorted(list(d) for d in done),
                state="running",
            )
            self.written.append((out.name, t))
            on_progress(t)
            if self.after_t:
                self.after_t(t)
        write_progress(
            out,
            n_t=n_timepoints,
            n_c=n_c,
            done=sorted(list(d) for d in done),
            state="complete",
        )
        return roll.LaneOutcome(complete=True)


def backfill_restarted() -> str:
    """`systemctl --user show opym-backfill` after a restart with the guard (D10)."""
    return f"ActiveState=active\nActiveEnterTimestamp=@{time.time():.0f}\n"


def _backdate(path: Path, seconds: float = 3600) -> None:
    t = time.time() - seconds
    for root, dirs, files in os.walk(path):
        for n in dirs + files:
            os.utime(os.path.join(root, n), (t, t))
    os.utime(path, (t, t))


def _tree(root: Path) -> dict[str, tuple]:
    out = {}
    for dirpath, dirs, files in os.walk(root):
        for n in dirs + files:
            p = os.path.join(dirpath, n)
            st = os.lstat(p)
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


class World:
    """A data root, a registry, a triage store and a ledger under tmp."""

    def __init__(self, tmp: Path):
        self.root = tmp / "data"
        self.root.mkdir()
        self.registry_path = tmp / "reg" / "registry.sqlite3"
        self.registry = StatusRegistry(self.registry_path)
        self.triage = tmp / "reg" / "triage.sqlite3"
        with sqlite3.connect(self.triage) as c:
            c.execute(
                "CREATE TABLE triage (dataset_key TEXT PRIMARY KEY, label TEXT NOT NULL, "
                "updated_at TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'human')"
            )
        self.ledger = tmp / "once_roll" / "ledger.sqlite3"
        self.mips: list[tuple[Path, Path]] = []

    def label(self, key: str, label: str | None) -> None:
        with sqlite3.connect(self.triage) as c:
            if label is None:
                c.execute("DELETE FROM triage WHERE dataset_key = ?", (key,))
            else:
                c.execute(
                    "INSERT OR REPLACE INTO triage VALUES (?, ?, 'now', 'human')",
                    (key, label),
                )

    def add(
        self,
        name: str,
        *,
        date: str = "20261101",
        label: str | None = "keep",
        n_t: int = 3,
        written=None,
        z_step: float = 0.5,
        channels=CHANNELS,
        old: str | None = "processed",
        old_t: int | None = None,
        settled: bool = True,
    ) -> str:
        raw_dir = self.root / f"{date}_exp"
        raw_dir.mkdir(exist_ok=True)
        stores = []
        for ch in channels:
            sp = raw_dir / f"{name}_{ch}.ome.zarr"
            arr = rawmirror.create_channel_store(
                sp,
                num_timepoints=n_t,
                shape_zyx=RAW_ZYX,
                dtype="uint16",
                z_step_um=z_step,
            )
            for t in range(n_t) if written is None else written:
                rawmirror.write_timepoint(arr, t, np.full(RAW_ZYX, 100 + t, np.uint16))
            stores.append(sp)
            if settled:
                _backdate(sp)
        leaf = raw_dir / name
        key = str(leaf)
        self.registry.register_dataset(
            key, root=str(self.root), leaf_dir=key, master_file=str(stores[0])
        )
        if label:
            self.label(key, label)
        if old:
            self.old_product(key, old, n_t if old_t is None else old_t, len(channels))
        return key

    def old_product(self, key: str, kind: str, t_old: int, n_c: int) -> Path:
        """The dataset's existing product at the standard path: `processed` (with a
        progress record), `legacy` (multiscales at the root, no record) or `v3`
        (zarr.json only: its T and C cannot be read)."""
        std = self.std(key)
        std.parent.mkdir(parents=True, exist_ok=True)
        if kind == "processed":
            create_processed_store(std, n_t=t_old, n_c=n_c, shape_zyx=PRODUCT_ZYX)
            for t in range(t_old):
                for c in range(n_c):
                    write_timepoint(std, t, c, np.full(PRODUCT_ZYX, 7, np.uint16))
            done = [[t, c] for t in range(t_old) for c in range(n_c)]
            write_progress(std, n_t=t_old, n_c=n_c, done=done, state="complete")
        elif kind == "legacy":  # multiscales at the root
            std.mkdir()
            (std / ".zattrs").write_text(
                json.dumps({"multiscales": [{"datasets": [{"path": "0"}]}]})
            )
            (std / "0").mkdir()
            shape = [t_old, n_c, *PRODUCT_ZYX]
            (std / "0" / ".zarray").write_text(json.dumps({"shape": shape}))
            (std / "0" / "0.0.0.0.0").write_bytes(b"x" * 100)
        else:  # zarr v3: no .zattrs / .zarray to read T and C from
            std.mkdir()
            attrs = {"ome": {"multiscales": [{"datasets": [{"path": "0"}]}]}}
            (std / "zarr.json").write_text(
                json.dumps(
                    {"zarr_format": 3, "node_type": "group", "attributes": attrs}
                )
            )
            (std / "0").mkdir()
            (std / "0" / "zarr.json").write_text(
                json.dumps({"zarr_format": 3, "shape": [t_old, n_c, *PRODUCT_ZYX]})
            )
        return std

    @staticmethod
    def std(key: str) -> Path:
        leaf = Path(key)
        return leaf / "viewer" / f"{leaf.name}_dsr.ome.zarr"

    @staticmethod
    def prod(key: str) -> Path:
        leaf = Path(key)
        return leaf / "viewer" / f"{leaf.name}_dsr_prod.ome.zarr"

    @staticmethod
    def tmp(key: str) -> Path:
        leaf = Path(key)
        return leaf / "viewer" / ".once" / f"{leaf.name}_dsr.ome.zarr"

    def cfg(self, **kw) -> roll.Config:
        base = {
            "ledger": self.ledger,
            "registry": self.registry_path,
            "triage": self.triage,
            "gpus": ["0"],
            "idle_s": 0,
            "pause_poll_s": 0.01,
            "min_free_disk_gb": 0,
        }
        return roll.Config(**(base | kw))

    def runner(self, lane=None, gpu="0", **kw) -> roll.Runner:
        rename = kw.pop("rename", None)
        remove = kw.pop("remove", None)
        activity = kw.pop("activity", None)
        systemctl = kw.pop("systemctl", backfill_restarted)
        cuda_probe = kw.pop("cuda_probe", None)

        def rebuild(leaf, store):
            self.mips.append((leaf, store))
            return Path(leaf) / "mip_movies"

        return roll.Runner(
            self.cfg(**kw),
            lane or FakeLane(),
            gpu=gpu,
            rebuild_mips=rebuild,
            free_vram_gb=lambda: 100.0,
            rename=rename,
            remove=remove,
            activity=activity,
            systemctl=systemctl,
            cuda_probe=cuda_probe,
        )


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path / "jobs"))
    return World(tmp_path)


def _start(w: World, lane=None, **kw) -> roll.Runner:
    r = w.runner(lane, **kw)
    r.reconcile()
    r.sync_scan()
    return r


def _state(r: roll.Runner, key: str) -> str:
    return r.ledger.get(key)["state"]


# --- scope ---------------------------------------------------------------------------


def test_scope_and_skip_reasons(world):
    ok = world.add("Cell_001")
    fine = world.add("Cell_002", z_step=0.1)
    tif_leaf = world.root / "20261101_tif" / "Cell_003"
    tif_leaf.mkdir(parents=True)
    (tif_leaf / "Cell_003.ome.tif").write_bytes(b"")
    world.registry.register_dataset(
        str(tif_leaf),
        root=str(world.root),
        leaf_dir=str(tif_leaf),
        master_file=str(tif_leaf / "Cell_003.ome.tif"),
    )
    gone = str(world.root / "20261101_exp" / "Cell_004")
    world.registry.register_dataset(
        gone,
        root=str(world.root),
        leaf_dir=gone,
        master_file=f"{gone}_mNG_488nm.ome.zarr",
    )
    nostep = world.add("Cell_005")
    for ch in CHANNELS:
        z = world.root / "20261101_exp" / f"Cell_005_{ch}.ome.zarr" / "z"
        for f in z.iterdir():
            f.unlink()
        z.rmdir()
    deleted = world.add("Cell_006", label="delete")
    gap = world.add("Cell_007", n_t=4, written=[0, 1, 3])
    short = world.add("Cell_008", n_t=5, written=[0, 1, 2], old_t=3)
    arriving = world.add("Cell_009", n_t=4, written=[0, 1], settled=False)

    got = {c.key: c for c in roll.scan(world.cfg())}
    assert got[ok].reason is None and got[ok].n_t_used == 3 and not got[ok].short
    assert got[fine].reason.startswith("finer step")
    assert got[str(tif_leaf)].reason.startswith("OME-TIFF")
    assert got[gone].reason.startswith("raw missing")
    assert got[nostep].reason.startswith("unknown step")
    assert got[deleted].reason == "delete"
    assert got[gap].reason.startswith("gap inside the prefix")
    assert got[short].reason is None and got[short].short
    assert (got[short].n_t_used, got[short].n_t_declared) == (3, 5)
    assert (
        got[arriving].reason.startswith("waiting:")
        and "written" in got[arriving].reason
    )
    # ready ones first
    assert [c.reason is None for c in roll.scan(world.cfg())][:2] == [True, True]


def test_finished_short_is_processed_over_its_prefix(world):
    key = world.add("Cell_001", n_t=5, written=[0, 1, 2], old_t=3)
    lane = FakeLane()
    r = _start(world, lane)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "done"
    assert (row["n_t_used"], row["n_t_declared"], row["short"]) == (3, 5, 1)
    assert lane.calls[0]["n_t"] == 3
    marker = once_product(world.std(key))
    assert marker["n_t_used"] == 3
    assert json.loads(row["provenance"])["n_t_declared"] == 5


# --- queue order and labels ----------------------------------------------------------


def test_queue_order_and_label_reread(world):
    keep_old = world.add("A", date="20261001", label="keep")
    keep_new = world.add("B", date="20261102", label="keep")
    interrogate = world.add("C", date="20261103", label="interrogate")
    unlabelled = world.add("D", date="20261104", label=None)
    later = world.add("E", date="20261020", label="interrogate")
    r = _start(world)

    order = []
    row = r.claim(finishing=False)
    order.append(row["key"])
    r.process(row)
    assert _state(r, keep_new) == "done"
    # mid-roll: the done one and a queued one are marked delete on the dashboard
    world.label(keep_new, "delete")
    world.label(interrogate, "delete")
    while (row := r.claim(finishing=False)) is not None:
        order.append(row["key"])
        r.process(row)
    assert order == [keep_new, keep_old, later, unlabelled]
    assert _state(r, interrogate) == "skipped"
    assert r.ledger.get(interrogate)["reason"] == "delete"
    assert (
        not world.tmp(interrogate).exists()
        and once_product(world.std(interrogate)) is None
    )
    assert (
        _state(r, keep_new) == "done" and once_product(world.std(keep_new)) is not None
    )
    assert r.ledger.get(keep_new)["label_at_pick"] == "keep"


# --- the whole step chain ------------------------------------------------------------


def test_end_to_end_swap_mips_release_and_manifest(world):
    key = world.add("Cell_001", old="legacy")
    leaf = Path(key)
    dsr = leaf / "decon_stage" / "Decon" / "DSR_decon"
    dsr.mkdir(parents=True)
    (dsr / "Cell_001_C0_T0.tif").write_bytes(b"tiff")
    cxc = leaf / "viewer" / "Cell_001_dsr.cxc"
    cxc.write_text("open")
    left_before = _tree(dsr) | {str(cxc): os.lstat(cxc).st_mtime_ns}

    r = _start(world)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "done" and row["verified"] == 1
    assert once_product(world.std(key))["route_version"] == ROUTE
    assert not world.prod(key).exists() and not world.tmp(key).exists()
    assert not (leaf / "viewer" / ".once").exists()
    assert world.mips == [(leaf, world.std(key))]
    assert json.loads(row["left_paths"]) == [str(dsr), str(cxc)]
    assert (
        _tree(dsr) | {str(cxc): os.lstat(cxc).st_mtime_ns}
    ) == left_before  # listed, never touched
    kinds = [(e["kind"], e["src"], e["dst"]) for e in r.ledger.events(key)]
    std, prod, tmp = str(world.std(key)), str(world.prod(key)), str(world.tmp(key))
    assert ("rename", std, prod) in kinds and ("rename", tmp, std) in kinds
    assert kinds.index(("rename", std, prod)) < kinds.index(("rename", tmp, std))
    assert (
        next(e for e in r.ledger.events(key) if e["kind"] == "removed")["bytes"]
        == row["old_bytes"]
        > 0
    )
    # the status file and command see it
    st = roll.write_status(r.ledger, r.cfg)
    assert st["counts"]["keep"]["done"] == 1 and st["route_versions"] == {ROUTE: 1}
    assert json.loads(r.cfg.status_path.read_text())["counts"]["keep"]["done"] == 1
    assert "keep" in roll.format_status(st)


def test_no_old_product_is_swapped_without_a_release(world):
    key = world.add("Cell_001", old=None)
    r = _start(world)
    r.work(until_idle=True)
    assert _state(r, key) == "done"
    assert once_product(world.std(key)) is not None and not world.prod(key).exists()


def test_fewer_timepoints_than_the_old_product_is_never_swapped(world):
    key = world.add("Cell_001", n_t=5, written=[0, 1, 2, 3], old_t=5)
    renames = []
    r = _start(world, rename=lambda a, b: renames.append((a, b)))
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "skipped" and row["reason"].startswith(roll.COVER_SKIP)
    assert "fewer timepoints than the old product (4 < 5)" in row["reason"]
    assert renames == []
    assert (
        once_product(world.std(key)) is None
        and read_progress(world.std(key))["n_t"] == 5
    )
    assert not world.prod(key).exists()
    assert (
        once_product(world.tmp(key)) is not None
    )  # left in place, listed in the ledger
    r.sync_scan()  # sticky: a rescan does not queue it again
    assert _state(r, key) == "skipped"


def test_existing_prod_name_is_never_overwritten_or_removed(world):
    key = world.add("Cell_001")
    stray = world.prod(key)
    stray.mkdir()
    (stray / "keep_me").write_text("x")
    r = _start(world)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "failed" and "already exists" in row["error"]
    assert (stray / "keep_me").read_text() == "x"  # disk alone never removes anything
    assert (
        once_product(world.std(key)) is None
    )  # old product still at the standard name


@pytest.mark.parametrize("old", ["processed", "legacy", "v3"])
def test_a_product_with_fewer_channels_or_an_unreadable_old_one_is_never_swapped(
    world, old
):
    """R1: one channel store left (or not grouped), so the once product has one channel;
    the old product has two (or its T and C cannot be read). Never swapped, never released."""
    key = world.add("Cell_001", channels=CHANNELS[:1], old=None)
    std = world.old_product(key, old, 3, 2)
    before = _tree(std)
    renames = []
    # swaps off: refused at verify already (not left at written for the swap to catch)
    r = _start(world, swap=False, rename=lambda a, b: renames.append((a, b)))
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "skipped" and row["reason"].startswith(roll.COVER_SKIP)
    want = (
        "cannot be read"
        if old == "v3"
        else "fewer channels than the old product (1 < 2)"
    )
    assert want in row["reason"]
    assert renames == [] and _tree(std) == before and not world.prod(key).exists()
    assert once_product(world.tmp(key)) is not None  # the temporary store is kept
    r.sync_scan()
    assert _state(r, key) == "skipped"  # sticky
    r.retry(key)
    assert _state(r, key) == "queued"
    r2 = world.runner(
        rename=lambda a, b: renames.append((a, b))
    )  # swaps on: the same answer
    r2.work(until_idle=True)
    assert _state(r2, key) == "skipped" and renames == [] and _tree(std) == before


def test_the_old_product_is_checked_again_just_before_the_swap(world):
    """Covered at verify, then the old product grows (a re-export while the row waited
    at written): the swap re-checks and skips."""
    key = world.add("Cell_001", n_t=3, old_t=3)
    r = _start(world, swap=False)
    r.work(until_idle=True)
    assert _state(r, key) == "written"
    shutil.rmtree(world.std(key))
    world.old_product(key, "processed", 4, 2)
    renames = []
    r2 = world.runner(rename=lambda a, b: renames.append((a, b)))
    r2.work(until_idle=True)
    row = r2.ledger.get(key)
    assert (
        row["state"] == "skipped"
        and "fewer timepoints than the old product (3 < 4)" in row["reason"]
    )
    assert renames == [] and read_progress(world.std(key))["n_t"] == 4


def test_a_busy_dataset_is_not_swapped(world):
    """The busy re-check just before the swap (a backfill stage started after the write)."""
    key = world.add("Cell_001")
    r = _start(world, swap=False)
    r.work(until_idle=True)
    assert _state(r, key) == "written"
    world.registry.start_stage(key, "mip_encode")
    renames = []
    r2 = world.runner(rename=lambda a, b: renames.append((a, b)))
    r2.work(until_idle=True)
    row = r2.ledger.get(key)
    assert renames == [] and row["state"] == "written"
    assert (
        row["reason"] == "waiting: backfill stage running or pending"
        and row["defer_until"] > time.time()
    )
    assert once_product(world.std(key)) is None


@pytest.mark.parametrize("flaw", ["not_recorded", "no_chunks"])
def test_verify_refuses_an_unrecorded_or_empty_volume(world, flaw):
    """The roll's own F1 line: every (t, c) recorded, and each level-0 volume has chunks."""
    from opym.store import DSR_SERIES

    key = world.add("Cell_001")

    class Flawed(FakeLane):
        def run(self, raw_stores, out_store, **kw):
            res = super().run(raw_stores, out_store, **kw)
            out = Path(out_store)
            prog = read_progress(out)
            if flaw == "not_recorded":
                done = [d for d in prog["done"] if tuple(d) != (1, 1)]
                write_progress(
                    out, n_t=prog["n_t"], n_c=prog["n_c"], done=done, state="complete"
                )
            else:
                vol = out / DSR_SERIES / "0" / "1" / "1"
                for d, _, fs in os.walk(vol):
                    for f in fs:
                        os.unlink(os.path.join(d, f))
            return res

    renames = []
    r = _start(world, Flawed(), rename=lambda a, b: renames.append((a, b)))
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "failed" and renames == []
    assert (
        "not recorded: [(1, 1)]"
        if flaw == "not_recorded"
        else "without chunks: [(1, 1)]"
    ) in row["error"]
    assert once_product(world.std(key)) is None


def test_a_gap_the_lane_finds_is_a_sticky_skip(world):
    """`missing` from the lane: skipped, never re-queued by a scan (else the worker
    would loop on it); `retry` puts it back."""
    key = world.add("Cell_001")
    r = None

    class Gappy(FakeLane):
        def run(self, raw_stores, out_store, **kw):
            self.calls.append(out_store)
            if len(self.calls) >= 3:
                r.stop.set()  # a hot loop: stop it so the test ends
            return roll.LaneOutcome(complete=False, missing=[2])

    lane = Gappy()
    r = _start(world, lane)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert len(lane.calls) == 1
    assert (
        row["state"] == "skipped"
        and row["reason"].startswith(roll.LANE_SKIP)
        and "[2]" in row["reason"]
    )
    r.sync_scan()
    assert _state(r, key) == "skipped"
    r.retry(key)
    assert _state(r, key) == "queued"


def test_the_swap_is_read_back_before_anything_follows(world):
    """The standard path does not read back as the verified product after the renames:
    failed in swapping, no mips, no release (the old product stays as _dsr_prod)."""
    key = world.add("Cell_001")
    std = world.std(key)

    def rename(a, b):
        os.rename(a, b)
        if Path(b) == std:  # something else lands at the standard name
            (std / ONCE_MARKER).write_text((std / ONCE_MARKER).read_text() + " ")

    r = _start(world, rename=rename)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert (
        row["state"] == "failed"
        and row["failed_state"] == "swapping"
        and "read back" in row["error"]
    )
    assert world.mips == [] and "swapped" not in [
        e["kind"] for e in r.ledger.events(key)
    ]
    assert world.prod(key).is_dir() and read_progress(world.prod(key))["n_t"] == 3


# --- stop and restart ----------------------------------------------------------------


def test_stop_and_restart_mid_dataset(world):
    key = world.add("Cell_001", n_t=4, old_t=4)
    r1 = None

    def stop_after_1(t):
        if t == 1:
            r1.stop.set()

    lane1 = FakeLane(after_t=stop_after_1)
    r1 = _start(world, lane1)
    r1.work(until_idle=True)  # returns once stopped
    row = r1.ledger.get(key)
    assert row["state"] == "queued" and row["progress_t"] == 2 and row["last_t"] == 1
    assert once_product(world.tmp(key)) is None and once_product(world.std(key)) is None

    lane2 = FakeLane()
    r2 = _start(world, lane2)
    r2.work(until_idle=True)
    assert _state(r2, key) == "done"
    assert [t for _, t in lane1.written + lane2.written] == [
        0,
        1,
        2,
        3,
    ]  # each timepoint once


def test_resume_after_a_commit_change_passes_the_new_provenance_and_records_it(world):
    key = world.add("Cell_001", n_t=4, old_t=4)
    r1 = None

    class Committed(FakeLane):
        def __init__(self, commit, **kw):
            super().__init__(**kw)
            self.commit = commit
            self.seen: list[dict] = []

        def provenance(self):
            return dict(super().provenance(), opym_commit=self.commit)

        def run(self, raw_stores, out_store, **kw):
            self.seen.append(kw["provenance"])
            return super().run(raw_stores, out_store, **kw)

    def stop_after_1(t):
        if t == 1:
            r1.stop.set()

    lane1 = Committed("aaa", after_t=stop_after_1)
    r1 = _start(world, lane1)
    r1.work(until_idle=True)
    assert _state(r1, key) == "queued"
    assert not [
        e for e in r1.ledger.events(key) if e["kind"] == "provenance-resume"
    ]  # a fresh start

    lane2 = Committed("bbb")  # a deploy that changed only commits
    r2 = _start(world, lane2)
    r2.work(until_idle=True)
    assert _state(r2, key) == "done"
    assert lane2.seen[0]["opym_commit"] == "bbb" and lane2.seen[0]["dataset_key"] == key
    assert json.loads(r2.ledger.get(key)["provenance"])["opym_commit"] == "bbb"
    (ev,) = [e for e in r2.ledger.events(key) if e["kind"] == "provenance-resume"]
    assert ev["note"] == "opym_commit: aaa -> bbb" and ev["src"] == str(world.tmp(key))
    assert [t for _, t in lane1.written + lane2.written] == [
        0,
        1,
        2,
        3,
    ]  # finished, not redone


def test_kill_mid_dataset_then_reconcile(world):
    key = world.add("Cell_001", n_t=3)

    def kill(t):
        if t == 0:
            raise Crash

    lane1 = FakeLane(after_t=kill)
    r1 = _start(world, lane1)
    with pytest.raises(Crash):
        r1.work(until_idle=True)
    assert _state(r1, key) == "running"  # as a SIGKILL leaves it

    lane2 = FakeLane()
    r2 = _start(world, lane2)
    assert _state(r2, key) == "queued"
    r2.work(until_idle=True)
    assert _state(r2, key) == "done"
    assert [t for _, t in lane1.written + lane2.written] == [0, 1, 2]


def test_ledger_alone_never_skips_a_dataset(world):
    key = world.add("Cell_001")
    r = _start(world)
    r.work(until_idle=True)
    assert _state(r, key) == "done"
    # the product disappears behind the ledger's back
    std = world.std(key)
    std.rename(std.with_name("moved_away"))
    r2 = _start(world)
    assert _state(r2, key) == "queued"


@pytest.mark.parametrize("crash_after", [0, 1, 2])
def test_crash_at_each_point_of_the_swap_then_reconcile(world, crash_after):
    key = world.add("Cell_001")
    done_renames = []

    def rename(a, b):
        if len(done_renames) == crash_after:
            raise Crash
        os.rename(a, b)
        done_renames.append((a, b))
        if len(done_renames) == crash_after == 2:
            raise Crash  # both renames done, the ledger not yet told

    r1 = _start(world, rename=rename)
    with pytest.raises(Crash):
        r1.work(until_idle=True)
    assert _state(r1, key) == "swapping"
    if crash_after == 1:
        assert (
            not world.std(key).exists()
            and world.prod(key).exists()
            and world.tmp(key).exists()
        )

    r2 = _start(world)
    expected = {0: "written", 1: "swapped", 2: "swapped"}[crash_after]
    assert _state(r2, key) == expected
    r2.work(until_idle=True)
    row = r2.ledger.get(key)
    assert row["state"] == "done"
    assert (
        once_product(world.std(key)) is not None
        and roll.marker_sha1(world.std(key)) == row["marker_sha1"]
    )
    assert not world.prod(key).exists() and not world.tmp(key).exists()


def test_crash_mid_release_then_reconcile(world):
    key = world.add("Cell_001")

    def remove(path, stop):
        files = [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs]
        for f in files[: len(files) // 2]:
            os.unlink(f)
        raise Crash

    r1 = _start(world, remove=remove)
    with pytest.raises(Crash):
        r1.work(until_idle=True)
    assert _state(r1, key) == "releasing" and world.prod(key).exists()

    r2 = _start(world)
    assert _state(r2, key) == "releasing"
    r2.work(until_idle=True)
    assert _state(r2, key) == "done" and not world.prod(key).exists()
    assert once_product(world.std(key)) is not None


def test_stop_during_release_leaves_it_to_be_redone(world):
    key = world.add("Cell_001")
    r = _start(world)

    def remove(path, stop):
        r.stop.set()
        return roll.remove_tree(path, stop)

    r._remove = remove
    r.work(until_idle=True)
    assert _state(r, key) == "releasing"
    r2 = _start(world)
    r2.work(until_idle=True)
    assert _state(r2, key) == "done" and not world.prod(key).exists()


# --- two workers ---------------------------------------------------------------------


def test_two_workers_never_take_the_same_dataset(world):
    keys = {world.add(f"Cell_{i:03d}", date=f"202611{i:02d}") for i in range(1, 9)}
    _start(world)
    runners = [world.runner(gpu="0"), world.runner(gpu="1")]
    got: dict[str, list[str]] = {"0": [], "1": []}
    barrier = threading.Barrier(2)

    def worker(r):
        barrier.wait()
        while (row := r.claim(finishing=False)) is not None:
            got[r.gpu].append(row["key"])

    threads = [threading.Thread(target=worker, args=(r,)) for r in runners]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not set(got["0"]) & set(got["1"])
    assert set(got["0"]) | set(got["1"]) == keys
    assert len(got["0"]) + len(got["1"]) == len(keys)


def test_two_workers_stopped_mid_dataset_both_resume(world):
    """FU15: SIGTERM (the stop event) with two workers each mid-dataset: both exit
    cleanly, the ledger resumes both, every timepoint is written exactly once and no
    product is lost."""
    keys = [
        world.add(f"Cell_{i:03d}", date=f"202611{i:02d}", n_t=3) for i in range(1, 5)
    ]
    _start(world)
    runners: list[roll.Runner] = []

    def stop_all():
        for r in runners:
            r.stop.set()

    barrier = threading.Barrier(2, action=stop_all, timeout=20)
    lanes1 = [FakeLane(after_t=lambda t: t == 0 and barrier.wait()) for _ in range(2)]
    runners += [world.runner(lanes1[0], gpu="0"), world.runner(lanes1[1], gpu="1")]
    errors = []

    def run(r):
        try:
            r.work(until_idle=True)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=run, args=(r,)) for r in runners]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and not any(t.is_alive() for t in threads)  # both exited cleanly
    led = runners[0].ledger
    in_flight = [k for k in keys if led.get(k)["progress_t"] == 1]
    assert len(in_flight) == 2 and all(
        led.get(k)["state"] == "queued" for k in in_flight
    )
    assert {w["state"] for w in led.query("SELECT state FROM workers")} == {"stopped"}
    for k in keys:  # nothing swapped or removed yet: every old product where it was
        assert read_progress(world.std(k))["n_t"] == 3 and not world.prod(k).exists()

    lanes2 = [FakeLane(), FakeLane()]
    _start(world)
    runners2 = [world.runner(lanes2[0], gpu="0"), world.runner(lanes2[1], gpu="1")]
    threads = [
        threading.Thread(target=r.work, kwargs={"until_idle": True}) for r in runners2
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    written = [w for lane in lanes1 + lanes2 for w in lane.written]
    assert sorted(written) == sorted(
        (world.tmp(k).name, t) for k in keys for t in range(3)
    )  # exactly once
    for k in keys:
        assert _state(runners2[0], k) == "done"
        assert (
            once_product(world.std(k)) is not None
            and not world.prod(k).exists()
            and not world.tmp(k).exists()
        )


def test_negative_control_without_the_ledger_a_dataset_is_repeated(world):
    """Without a shared ledger each worker takes the head of its own scan: both
    run the same dataset. With the ledger they take two different ones."""
    for i in range(1, 4):
        world.add(f"Cell_{i:03d}", date=f"202611{i:02d}")
    cfg = world.cfg()
    no_ledger = [
        next(c for c in roll.scan(cfg) if c.reason is None).key for _gpu in ("0", "1")
    ]
    assert no_ledger[0] == no_ledger[1]  # repeated
    _start(world)
    with_ledger = [
        world.runner(gpu=g).claim(finishing=False)["key"] for g in ("0", "1")
    ]
    assert with_ledger[0] != with_ledger[1]


# --- release checks, HOLD, release-old -----------------------------------------------


def _held(world, monkeypatch=None):
    key = world.add("Cell_001")
    r = _start(world, hold={key})
    r.work(until_idle=True)
    assert _state(r, key) == "hold_old" and world.prod(key).is_dir()
    return key, r


def test_hold_then_release_old(world):
    key, r = _held(world)
    other = world.add("Cell_002", date="20261005")
    r.sync_scan()
    r.work(until_idle=True)
    assert (
        _state(r, other) == "done" and not world.prod(other).exists()
    )  # not held: released
    assert world.prod(key).is_dir()
    assert r.release_old(key) is True
    assert _state(r, key) == "done" and not world.prod(key).exists()


def test_keep_old_holds_everything(world):
    key = world.add("Cell_001")
    r = _start(world, keep_old=True)
    r.work(until_idle=True)
    assert _state(r, key) == "hold_old" and world.prod(key).is_dir()


@pytest.mark.parametrize(
    "bad", ["symlink", "wrong_name", "outside_viewer", "standard_not_once", "busy"]
)
def test_release_refuses_each_bad_path(world, bad, tmp_path):
    key, r = _held(world)
    prod = world.prod(key)
    target = prod
    if bad == "symlink":
        target = tmp_path / "elsewhere.ome.zarr"
        prod.rename(target)
        prod.symlink_to(target)
    elif bad == "wrong_name":
        target = prod.with_name("Cell_001_dsr_old.ome.zarr")
        prod.rename(target)
        r.ledger.update(key, prod_path=str(target))
    elif bad == "outside_viewer":
        target = prod.parent.parent / prod.name
        prod.rename(target)
        r.ledger.update(key, prod_path=str(target))
    elif bad == "standard_not_once":
        (world.std(key) / ONCE_MARKER).write_text("{}")
    elif bad == "busy":
        world.registry.start_stage(key, "mip_encode")
    before = _tree(target) if target.is_dir() else None
    assert r.release_old(key) is False
    assert target.exists() and (before is None or _tree(target) == before)
    assert prod.exists() or prod.is_symlink() or bad in ("wrong_name", "outside_viewer")
    row = r.ledger.get(key)
    assert row["state"] == ("hold_old" if bad == "busy" else "failed")
    assert any(e["kind"] == "release-refused" for e in r.ledger.events(key))


def test_release_refuses_a_row_not_swapped_and_verified(world):
    key, r = _held(world)
    r.ledger.update(key, verified=0)
    before = _tree(world.prod(key))
    assert r.release_old(key) is False
    assert _tree(world.prod(key)) == before
    row = r.ledger.get(key)
    assert row["state"] == "failed" and "is not swapped and verified" in row["error"]
    good = dict(r.ledger.get(key), state="hold_old", verified=1)
    assert roll.release_refusals(good, roll.Activity(), 0) == []
    for state in ("written", "swapping", "done", "queued"):
        refusals = roll.release_refusals(dict(good, state=state), roll.Activity(), 0)
        assert refusals == [
            f"ledger state {state} (verified=1) is not swapped and verified"
        ]


# --- a label changed to delete after the pick (FU14) ---------------------------------


@pytest.mark.parametrize("when", ["running", "written", "after_swap", "before_release"])
def test_a_label_changed_to_delete_holds_the_dataset_and_touches_nothing(world, when):
    key = world.add("Cell_001")
    renames, removed = [], []
    hooks = {}

    def rename(a, b):
        os.rename(a, b)
        renames.append((a, b))
        if when == "after_swap" and Path(b) == world.std(key):
            world.label(key, "delete")

    def remove(path, stop):
        removed.append(path)
        return roll.remove_tree(path, stop)

    lane = FakeLane(
        after_t=lambda t: when == "running" and t == 1 and world.label(key, "delete")
    )
    if when == "written":
        r0 = _start(world, swap=False)
        r0.work(until_idle=True)
        assert _state(r0, key) == "written"
        world.label(key, "delete")
    r = _start(world, lane, rename=rename, remove=remove)
    if when == "before_release":
        r._rebuild = lambda leaf, store: hooks.setdefault(
            "mips", world.label(key, "delete")
        )
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert (
        row["state"] == "held"
        and row["reason"] == roll.HELD_DELETE
        and row["label"] == "delete"
    )
    assert removed == [] and "removed" not in [e["kind"] for e in r.ledger.events(key)]
    if when in ("running", "written"):
        assert renames == [] and row["failed_state"] == "written"
        assert (
            once_product(world.std(key)) is None
            and once_product(world.tmp(key)) is not None
        )
    else:
        assert row["failed_state"] == (
            "swapped" if when == "after_swap" else "releasing"
        )
        assert world.prod(key).is_dir() and once_product(world.std(key)) is not None
        assert world.mips == [] if when == "after_swap" else True
    st = roll.build_status(r.ledger, r.cfg)
    assert st["counts"]["delete"]["held"] == 1
    assert f"HELD [delete] {key}: {roll.HELD_DELETE}" in roll.format_status(st)
    # nothing more happens to it, also after a restart
    r2 = _start(world)
    r2.work(until_idle=True)
    assert _state(r2, key) == "held" and removed == []
    # the user changes their mind: retry takes it from where it was held
    world.label(key, "keep")
    r2.retry(key)
    r2.work(until_idle=True)
    assert _state(r2, key) == "done" and not world.prod(key).exists()


# --- yielding to acquisition ---------------------------------------------------------


def test_gate_returns_false_on_a_pause_and_on_a_stop(world):
    """A pause never blocks inside the lane (its plans would stay on the GPU): the gate
    returns False and says why; `write` frees the memory and waits outside the lane."""
    world.add("Cell_001")
    r = _start(world)
    gate = r._gate("k")
    jobs = lanes.jobs_dir()
    lanes.write_lease(["session"], jobs)
    t0 = time.monotonic()
    assert gate(5) is False and time.monotonic() - t0 < 1.0  # returns at once
    assert r._paused == (5, "live lease held")
    lanes.release_lease(jobs)
    r._paused = None
    assert gate(6) is True and r._paused is None
    r.stop.set()
    assert gate(7) is False and r._paused is None  # a stop is not a pause


class Freeing(FakeLane):
    """A lane that records `free_memory` calls (`drop`: a pause dropped everything)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.frees: list[bool] = []

    def free_memory(self, *, drop=False):
        self.frees.append(drop)


def test_a_pause_frees_the_gpu_and_resumes_the_same_dataset(world):
    key = world.add("Cell_001", n_t=3)
    gate_calls = []

    def activity(tickets=True):
        if tickets:
            return roll.Activity()
        gate_calls.append(1)
        # a stream session opens before t=1 and closes after two polls of the wait
        return roll.Activity(
            sessions=[{"raw_root": "/x", "base_name": "y"}]
            if len(gate_calls) in (2, 3, 4)
            else []
        )

    lane = Freeing()
    r = _start(world, lane, activity=activity)
    r.work(until_idle=True)
    assert _state(r, key) == "done"
    assert len(lane.calls) == 2 and lane.calls[0]["out"] == lane.calls[1][
        "out"
    ] == world.tmp(key)
    assert [t for _, t in lane.written] == [0, 1, 2]  # each timepoint once
    assert lane.frees[0] is True  # the pause dropped the plans and emptied the cache
    kinds = [e["kind"] for e in r.ledger.events(key)]
    assert kinds.count("claim") == 1  # the same claim: resumed, not re-queued
    assert kinds.index("paused") < kinds.index("resumed") < kinds.index("written")
    paused = next(e for e in r.ledger.events(key) if e["kind"] == "paused")
    assert paused["note"].startswith("before t=1: 1 stream session(s) open")


def test_a_resume_after_a_pause_waits_for_free_vram(world):
    """The pause gave the GPU back; free VRAM drops to 5 GB (40 GB minimum) meanwhile:
    the lane is not run again until it rises, as before any new dataset."""
    key = world.add("Cell_001", n_t=3)
    gate_calls = []

    def activity(tickets=True):
        if tickets:
            return roll.Activity()
        gate_calls.append(1)
        return roll.Activity(
            sessions=[{"raw_root": "/x", "base_name": "y"}]
            if len(gate_calls) in (2, 3)
            else []
        )

    lane = Freeing()
    r = _start(world, lane, activity=activity)
    free = iter([100.0, 5.0])
    asks = []  # (free VRAM answered, lane runs so far)

    def free_vram():
        v = next(free, 100.0)
        asks.append((v, len(lane.calls)))
        return v

    r._free_vram = free_vram
    r.cfg.min_free_vram_gb = 40
    r.stop.wait = lambda s: None  # no real waiting
    r.work(until_idle=True)
    assert _state(r, key) == "done" and lane.frees[0] is True
    # before the claim; after the pause, 5 GB: wait; 100 GB: run again; the idle check
    assert asks == [(100.0, 0), (5.0, 1), (100.0, 1), (100.0, 2)]
    assert [t for _, t in lane.written] == [0, 1, 2]
    kinds = [e["kind"] for e in r.ledger.events(key)]
    assert kinds.count("claim") == 1 and kinds.index("paused") < kinds.index("resumed")


def test_stop_versus_pause_a_stop_while_paused_leaves_it_queued(world):
    key = world.add("Cell_001", n_t=3)
    r = None
    polls = []

    def activity(tickets=True):
        if tickets:
            return roll.Activity()
        polls.append(1)
        if len(polls) >= 4:
            r.stop.set()  # SIGTERM while the worker waits out the pause
        return roll.Activity(live_lease=len(polls) >= 2)

    lane = Freeing()
    r = _start(world, lane, activity=activity)
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "queued" and row["progress_t"] == 1
    kinds = [e["kind"] for e in r.ledger.events(key)]
    assert "paused" in kinds and "resumed" not in kinds and kinds[-1] == "stopped"
    assert len(lane.calls) == 1 and lane.frees[0] is True

    # a stop alone: no pause recorded, nothing freed by a pause
    key2 = world.add("Cell_002", n_t=3, date="20261001")
    r2 = None

    def stop_after_0(t):
        r2.stop.set()

    lane2 = Freeing(after_t=stop_after_0)
    r2 = _start(world, lane2, only={key2})
    r2.work(until_idle=True)
    assert _state(r2, key2) == "queued"
    assert (
        "paused" not in [e["kind"] for e in r2.ledger.events(key2)]
        and True not in lane2.frees
    )

    # both resume where they stopped
    lane3 = FakeLane()
    r3 = _start(world, lane3)
    r3.work(until_idle=True)
    assert _state(r3, key) == "done" and _state(r3, key2) == "done"
    assert sorted(lane3.written) == sorted(
        [(world.tmp(key).name, 1), (world.tmp(key).name, 2)]
        + [(world.tmp(key2).name, 1), (world.tmp(key2).name, 2)]
    )


def test_vram_wait_does_not_crash_and_stops(world):
    world.add("Cell_001")
    r = _start(world)
    free = iter([10.0, 10.0, 80.0])
    r._free_vram = lambda: next(free)
    r.cfg.min_free_vram_gb = 40
    sleeps = []
    r.stop.wait = lambda s: sleeps.append(s)  # no real waiting
    assert r._wait_vram() is True and len(sleeps) == 2


def test_unknown_free_vram_is_not_enough(world):
    """nvidia-smi unreadable (`free is None`): the worker waits, it does not start."""
    world.add("Cell_001")
    r = _start(world)
    free = iter([None, None, 80.0])
    r._free_vram = lambda: next(free)
    r.cfg.min_free_vram_gb = 40
    sleeps = []
    r.stop.wait = lambda s: sleeps.append(s)
    assert r._wait_vram() is True and len(sleeps) == 2
    (w,) = r.ledger.query("SELECT state FROM workers WHERE worker = ?", (r.worker,))
    assert w["state"] == "waiting for VRAM (free unknown)"


GPU = {"name": "NVIDIA RTX A6000", "index": 0}


def test_no_cuda_in_the_worker_starts_no_dataset_and_records_the_device(world):
    """An injected probe says CUDA is unusable twice: nothing is claimed or failed
    meanwhile (the row stays queued, unowned); then the dataset runs and the device's
    name and index are in the ledger and in the provenance the lane receives."""
    key = str(world.add("Cell_001"))
    seen = []
    answers = iter([None, None])

    def probe():
        dev = next(answers, GPU)
        if dev is None:
            row = r.ledger.get(key)
            seen.append((row["state"], row["owner"], row["attempts"]))
        return dev

    lane = FakeLane()
    r = _start(world, lane, cuda_probe=probe)
    sleeps = []
    r.stop.wait = lambda s: sleeps.append(s)
    r.work(until_idle=True)
    assert seen == [("queued", None, 0), ("queued", None, 0)] and len(sleeps) == 2
    kinds = [e["kind"] for e in r.ledger.events(key)]
    assert "error" not in kinds and "failed" not in kinds
    row = r.ledger.get(key)
    assert row["state"] == "done" and row["attempts"] == 0
    assert (row["device_name"], row["device_index"]) == (GPU["name"], GPU["index"])
    assert json.loads(row["provenance"])["cuda_device"] == GPU
    assert (
        lane.calls
        and json.loads((world.std(key) / ONCE_MARKER).read_text())["provenance"][
            "cuda_device"
        ]
        == GPU
    )


def test_cuda_lost_after_the_claim_defers_and_never_fails(world):
    """CUDA usable at the wait, gone at the write: the row goes back to queued with a
    defer, the lane is not called, nothing counts as an attempt."""
    key = str(world.add("Cell_001"))
    answers = iter([GPU, None])
    lane = FakeLane()
    r = _start(world, lane, cuda_probe=lambda: next(answers, GPU))
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "queued" and row["owner"] is None and row["attempts"] == 0
    assert row["defer_until"] > time.time() and "CUDA unavailable" in row["reason"]
    assert not lane.calls and row["device_name"] is None


def test_prod_lane_runs_on_cuda_only(tmp_path, monkeypatch):
    """`ProdLane.run` passes device="cuda": `run_once_prod` never falls back to CPU."""
    import types

    from opym import dealias_lane

    got = {}

    def fake_run_once_prod(raw, out, **kw):
        got.update(kw)
        return types.SimpleNamespace(complete=True, missing=[])

    monkeypatch.setattr(dealias_lane, "run_once_prod", fake_run_once_prod)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    lane = roll.ProdLane(psf)
    lane._loaded = ("psf", "decon")
    out = lane.run(
        ["a"],
        tmp_path / "o",
        out_root=tmp_path,
        n_timepoints=1,
        gate=None,
        on_progress=None,
        provenance={},
    )
    assert got["device"] == "cuda" and out.complete


def test_ledger_gains_the_device_columns(tmp_path):
    """A ledger created before the device columns gets them on open."""
    path = tmp_path / "ledger.sqlite3"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE datasets (key TEXT PRIMARY KEY, leaf TEXT NOT NULL, state TEXT NOT NULL)"
    )
    con.commit()
    con.close()
    cols = {r[1] for r in roll.Ledger(path).conn.execute("PRAGMA table_info(datasets)")}
    assert {"device_name", "device_index"} <= cols


# --- the dry run -----------------------------------------------------------------------


def test_plan_writes_nothing(world):
    world.add("Cell_001", label="keep")
    world.add("Cell_002", label="delete")
    world.add("Cell_003", z_step=0.1, label=None)
    world.add("Cell_004", n_t=5, written=[0, 1, 2], old_t=3, label="interrogate")
    world.add("Cell_005", n_t=5, written=[0, 1, 2], old_t=5, label=None)
    root = world.root.parent
    before = _tree(root)
    out = io.StringIO()
    totals = roll.plan(world.cfg(hold={"x"}), out=out, systemctl=backfill_restarted)
    after = _tree(root)
    assert after == before
    assert not world.ledger.exists() and not world.ledger.parent.exists()
    text = out.getvalue()
    assert totals == {
        "datasets": 3,
        "volumes": 3 * (2 * 3),
        "bytes": totals["bytes"],
        "skipped": 2,
    }
    assert "fewer timepoints than the old product (3 < 5)" in text
    assert (
        "write" in text
        and "swap" in text
        and "release" in text
        and "finer step" in text
    )
    assert "finished short: 3 of 5" in text


# --- production pieces ---------------------------------------------------------------


def test_lane_refusal_fails_the_dataset_and_keeps_the_store(world):
    from opym.dealias_lane import LaneRefused

    key = world.add("Cell_001")

    class Refusing(FakeLane):
        def run(self, raw_stores, out_store, **kw):
            Path(out_store).mkdir(parents=True)
            (Path(out_store) / "half").write_text("x")
            raise LaneRefused(
                f"{out_store} was created by an earlier run with other inputs"
            )

    r = _start(world, Refusing())
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "failed" and row["error"].startswith("lane refused")
    assert (world.tmp(key) / "half").read_text() == "x"
    assert once_product(world.std(key)) is None and not world.prod(key).exists()


def test_prod_lane_provenance_is_plain_json_and_stable(tmp_path):
    from opym.dealias_lane import ROUTE_SETTINGS, ROUTE_VERSION

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf bytes")
    lane = roll.ProdLane(psf)
    a, b = lane.provenance(), lane.provenance()
    assert (
        a == b
    )  # no timestamps: a resume under the same code records no provenance change
    assert json.loads(json.dumps(a)) == a
    assert a["route_version"] == ROUTE_VERSION == lane.route_version
    assert a["route_settings"] == dict(ROUTE_SETTINGS)
    assert a["psf_sha1"] == hashlib.sha1(b"psf bytes").hexdigest()
    assert len(a["opym_commit"] or "") == 40 and isinstance(a["opym_dirty"], bool)
    assert len(a["bioimaging_commit"] or "") == 40
    with pytest.raises(SystemExit):
        roll.ProdLane(tmp_path / "missing.tif")


def test_rebuild_mip_movies_is_backfills_call(world):
    key = world.add("Cell_001")
    r = _start(world)
    r._rebuild = (
        roll.rebuild_mip_movies
    )  # the real one: backfill.mip_movie from the store's MIP series
    r.work(until_idle=True)
    assert _state(r, key) == "done"
    movies = Path(key) / "mip_movies"
    names = sorted(p.name for p in movies.iterdir())
    assert "Cell_001_C0.webm" in names and "Cell_001_composite.webm" in names
    assert any(
        e["kind"] == "mip_movies" and e["dst"] == str(movies)
        for e in r.ledger.events(key)
    )


# --- D10's deploy order, the handedness line ------------------------------------------


def _work_bounded(r: roll.Runner, timeout: float = 10.0) -> None:
    """`work(until_idle=True)` that fails, rather than hangs, on a claim loop."""
    th = threading.Thread(target=r.work, kwargs={"until_idle": True})
    th.start()
    th.join(timeout)
    if th.is_alive():
        r.stop.set()
        th.join(10)
        r.stop.clear()
        pytest.fail("work() did not go idle: the same row is claimed again and again")


def test_swaps_wait_for_opym_backfill_to_run_the_guard(world):
    """R6: written and verified, but held at written until opym-backfill is active and
    entered that state after this checkout's backfill/pipeline.py changed."""
    from backfill import pipeline

    key = world.add("Cell_001")
    changed = Path(pipeline.__file__).stat().st_mtime
    show = {"out": "ActiveState=inactive\nActiveEnterTimestamp=\n"}
    renames = []

    def rename(a, b):
        renames.append((a, b))
        os.rename(a, b)

    r = _start(world, rename=rename, systemctl=lambda: show["out"])
    _work_bounded(r)  # a held written row is not claimed again and again
    row = r.ledger.get(key)
    assert (
        row["state"] == "written"
        and renames == []
        and once_product(world.std(key)) is None
    )
    assert (
        row["reason"]
        == "swap held: opym-backfill.service is not active (ActiveState=inactive)"
    )
    assert [e for e in r.ledger.events(key) if e["kind"] == "swap-held"]
    assert "written, not swapped: 1 (swap held:" in roll.format_status(
        roll.build_status(r.ledger, r.cfg)
    )

    show["out"] = (
        f"ActiveState=active\nActiveEnterTimestamp=@{changed - 60:.0f}\n"  # started before the change
    )
    _work_bounded(r)
    assert _state(r, key) == "written" and renames == []
    assert "restart it first" in roll.swap_gate(lambda: show["out"])

    show["out"] = (
        f"ActiveState=active\nActiveEnterTimestamp=@{time.time():.0f}\n"  # restarted with it
    )
    r.work(until_idle=True)
    assert _state(r, key) == "done" and len(renames) == 2


def test_swap_gate_needs_the_guard_in_this_checkout(monkeypatch):
    from backfill import pipeline

    assert roll.swap_gate(backfill_restarted) is None
    assert "unreadable" in roll.swap_gate(
        lambda: "ActiveState=active\nActiveEnterTimestamp=n/a\n"
    )
    assert "not active (ActiveState=unknown)" in roll.swap_gate(lambda: "")
    monkeypatch.setattr(
        pipeline, "once_product", lambda store: None
    )  # opym without once_product
    assert "fallback once_product" in roll.swap_gate(backfill_restarted)
    monkeypatch.delattr(pipeline, "honour_once_product")
    assert "no honour_once_product" in roll.swap_gate(backfill_restarted)


def test_swap_gate_holds_when_opym_changed_after_the_backfill_started(
    tmp_path, monkeypatch
):
    """D10's other order: bioimaging pulled and opym-backfill restarted while opym was
    old (its fallback once_product, guard off), opym pulled after. The backfill started
    after backfill/pipeline.py changed but before opym's store.py did: swaps held."""
    from opym import store as opym_store

    from backfill import pipeline

    started = Path(pipeline.__file__).resolve().stat().st_mtime + 60
    store_py = tmp_path / "store.py"
    store_py.write_text("")
    monkeypatch.setattr(opym_store, "__file__", str(store_py))

    def show():
        return f"ActiveState=active\nActiveEnterTimestamp=@{started:.0f}\n"

    os.utime(store_py, (started + 60, started + 60))  # opym pulled after the restart
    why = roll.swap_gate(show)
    assert why is not None and "restart it first" in why
    os.utime(
        store_py, (started - 60, started - 60)
    )  # opym was already new at the restart
    assert roll.swap_gate(show) is None


def test_status_and_plan_list_the_mirrored_handedness_datasets(world):
    world.add("Cell_001")
    r = _start(world)
    st = roll.build_status(r.ledger, r.cfg)
    line = "mirrored-handedness datasets: none (resolved 2026-11-07, see opym docs/handedness-rerun.md)"
    assert st["mirrored_handedness_datasets"] == roll.MIRRORED_HANDEDNESS
    assert line in roll.format_status(st)
    out = io.StringIO()
    roll.plan(world.cfg(), out=out, systemctl=backfill_restarted)
    assert line in out.getvalue() and "swaps: allowed now" in out.getvalue()


def test_status_names_the_step_and_shows_idle_between_datasets(world):
    """T59: the workers row was refreshed only per timepoint, so verify, swap, movies
    and release, and the gap before the next claim, showed the last dataset's
    `running` line with an ever older time. Each step now names itself, and a worker
    between datasets shows no dataset."""
    k1, k2 = world.add("Cell_001"), world.add("Cell_002")
    r = _start(world)
    seen: list[tuple[str, str | None]] = []

    def worker_row():
        (w,) = roll.build_status(r.ledger, r.cfg)["workers"]
        seen.append((w["state"], w["key"]))
        return w

    rebuild = r._rebuild

    def rebuild_and_look(leaf, store):
        worker_row()
        return rebuild(leaf, store)

    r._rebuild = rebuild_and_look
    r._free_vram = lambda: (worker_row(), 100.0)[1]  # asked before each new claim
    beats: list[tuple[str, str | None]] = []
    heartbeat = r.ledger.heartbeat

    def record(w, g, state, key=None, t=None):
        beats.append((state, key))
        heartbeat(w, g, state, key, t)

    r.ledger.heartbeat = record
    r.work(until_idle=True)

    assert _state(r, k1) == "done" and _state(r, k2) == "done"
    assert ("rebuilding mip_movies", k1) in seen and (
        "rebuilding mip_movies",
        k2,
    ) in seen
    first_done = seen.index(("rebuilding mip_movies", k1))
    between = seen[first_done + 1]  # the next claim, after k1 finished
    assert between == ("idle: claiming the next dataset", None)
    steps = [s for s, k in beats if k == k1 and s != "running"]
    assert steps == [
        "preparing",
        "verifying",
        "swapping",
        "rebuilding mip_movies",
        "releasing the old product",
    ]
    idle = {
        "worker": "gpu0",
        "pid": 1,
        "state": "idle: claiming the next dataset",
        "key": None,
        "age_s": 0,
    }
    text = roll.format_status({**roll.build_status(r.ledger, r.cfg), "workers": [idle]})
    assert (
        "gpu0 (pid 1): idle: claiming the next dataset   (0 s ago)" in text
    )  # no dataset, no progress
