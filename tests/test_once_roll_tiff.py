"""The once roll's OME-TIFF raw input (T62): opt-in per key (`OPYM_ONCE_TIFF_KEYS`), keep
and interrogate only, the grid rule, the orientation check before the swap (with its
negative controls), the old product held by default (`OPYM_ONCE_TIFF_HOLD`), and `plan`'s
OME-TIFF section.

CPU only. The OME-TIFF source is a fake with `opym.dealias_tiff.TiffRaw`'s interface
(`roll.open_tiff_source` is patched; opym's own tests cover the reader); old products are
real legacy stores (multiscales at the root, as `viewer_export` wrote them) and once
products real processed stores, both with pixels, so the orientation check runs for real.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from opym.ome_zarr_writer import (
    create_processed_store,
    level_shapes,
    write_progress,
    write_timepoint,
)
from opym.store import ONCE_CREATED_BY, ONCE_MARKER, once_product, read_progress
from opym.utils import dsr_shape_zyx
from test_once_roll import (
    FakeLane,
    World,
    _backdate,
    _start,
    _state,
    _tree,
    backfill_restarted,
)

from backfill import once_roll as roll

TIFF_RAW_ZYX = (20, 40, 24)  # one output channel's raw crop (Z, Y, X)
DZ = 1.0
ROUTE = FakeLane.route_version


class FakeTiff:
    """`opym.dealias_tiff.TiffRaw`'s interface, as the roll uses it."""

    kind = "ome-tiff"

    def __init__(
        self,
        master: Path,
        n_t: int,
        n_c: int,
        dz: float,
        raw_zyx,
        missing=(),
        crop="pipeline crop",
    ):
        self.master = Path(master)
        self.paths = [self.master]
        self.shape_tzyx = (n_t, *raw_zyx)
        self.out_channels = list(range(n_c))
        self.dz_um = dz
        self.missing = set(missing)
        self.provenance = {"crop_source": crop}
        self.closed = False

    @property
    def n_c(self) -> int:
        return len(self.out_channels)

    def present(self, t: int) -> bool:
        return 0 <= t < self.shape_tzyx[0] and t not in self.missing

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path / "jobs"))
    return World(tmp_path)


@pytest.fixture
def tiffs(monkeypatch):
    """The fake sources by master path; `opened` records each open, `refuse` maps a
    master to a TiffRefused message. The check runs on level 0 of these tiny grids."""
    from opym.dealias_tiff import TiffRefused

    class Tiffs:
        sources: dict[str, FakeTiff]
        refuse: dict[str, str]
        opened: list[tuple[str, bool]]

    t = Tiffs()
    t.sources, t.refuse, t.opened = {}, {}, []

    def open_source(master, *, cached=True):
        t.opened.append((str(master), cached))
        if str(master) in t.refuse:
            raise TiffRefused(t.refuse[str(master)])
        return t.sources[str(master)]

    monkeypatch.setattr(roll, "open_tiff_source", open_source)
    monkeypatch.setattr(roll, "ORIENT_LEVEL", 0)
    return t


def content(grid, t: int, c: int) -> np.ndarray:
    """A volume with structure at every scale and nothing symmetric about it."""
    from scipy.ndimage import uniform_filter

    rng = np.random.default_rng(1000 * t + c)
    v = uniform_filter(rng.uniform(0, 1000, grid).astype(np.float32), 2)
    return (v + 100).astype(np.uint16)


def legacy_product(
    std: Path, n_t: int, n_c: int, grid, *, voxel: float = 0.136, seed: int = 7
) -> Path:
    """An old product as `viewer_export.write_ome_zarr` left it: multiscales at the root,
    three levels, the content plus noise (a different route of the same data)."""
    import zarr

    std.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(std), mode="w")
    datasets = []
    for i, shape in enumerate(level_shapes(n_t, n_c, grid)):
        root.create_dataset(
            str(i), shape=shape, chunks=(1, 1, *shape[2:]), dtype="uint16", fill_value=0
        )
        scale = [1.0, 1.0] + [voxel * 2**i] * 3
        datasets.append(
            {
                "path": str(i),
                "coordinateTransformations": [{"type": "scale", "scale": scale}],
            }
        )
    root.attrs["multiscales"] = [{"version": "0.4", "datasets": datasets}]
    rng = np.random.default_rng(seed)
    for t in range(n_t):
        for c in range(n_c):
            noisy = content(grid, t, c).astype(np.int32) + rng.integers(-20, 20, grid)
            write_timepoint(std, t, c, noisy.clip(1, 65535).astype(np.uint16))
    return std


def add_tiff(
    w: World,
    tiffs,
    name: str,
    *,
    date: str = "20250917",
    label: str | None = "keep",
    n_t: int = 3,
    n_c: int = 1,
    dz: float = DZ,
    raw_zyx=TIFF_RAW_ZYX,
    old: bool = True,
    old_grid=None,
    old_voxel: float = 0.136,
    missing=(),
    crop: str = "pipeline crop",
    settled: bool = True,
) -> str:
    """An OME-TIFF dataset: master and one continuation, AcqSettings.txt, a registry row
    whose master is the .ome.tif, its label, its fake source, and its old product."""
    leaf = w.root / f"{date}_tif" / name
    leaf.mkdir(parents=True)
    master = leaf / f"{name}_MMStack_Pos0.ome.tif"
    master.write_bytes(b"II*\x00")
    (leaf / f"{name}_MMStack_Pos0_1.ome.tif").write_bytes(b"II*\x00")
    (leaf / "AcqSettings.txt").write_text(json.dumps({"stepSizeUm": dz}))
    key = str(leaf)
    tiffs.sources[str(master)] = FakeTiff(master, n_t, n_c, dz, raw_zyx, missing, crop)
    if old:
        grid = dsr_shape_zyx(raw_zyx, dz) if old_grid is None else old_grid
        legacy_product(World.std(key), n_t, n_c, grid, voxel=old_voxel)
    if settled:
        _backdate(leaf)
    w.registry.register_dataset(
        key, root=str(w.root), leaf_dir=key, master_file=str(master)
    )
    if label:
        w.label(key, label)
    return key


def master_of(key: str) -> Path:
    leaf = Path(key)
    return leaf / f"{leaf.name}_MMStack_Pos0.ome.tif"


class TiffLane(FakeLane):
    """`run_once_prod` on an OME-TIFF source: the product on the once grid, holding
    `transform(content)` (the identity: a correct product; a mirror: a wrong one)."""

    def __init__(self, transform=None, **kw):
        super().__init__(**kw)
        self.transform = transform or (lambda v: v)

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
        assert roll.is_tiff_stores(raw_stores)
        src = roll.open_tiff_source(Path(raw_stores[0]), cached=False)
        grid = dsr_shape_zyx(src.shape_tzyx[1:], src.dz_um)
        out, n_c = Path(out_store), src.n_c
        assert out.parent == Path(out_root)
        self.calls.append(
            {"out": out, "n_t": n_timepoints, "n_c": n_c, "raw": list(raw_stores)}
        )
        if not out.exists():
            create_processed_store(out, n_t=n_timepoints, n_c=n_c, shape_zyx=grid)
            marker = {
                "created_by": ONCE_CREATED_BY,
                "route_version": ROUTE,
                "n_t_used": n_timepoints,
            }
            (out / ONCE_MARKER).write_text(
                json.dumps(dict(marker, provenance=provenance))
            )
            write_progress(out, n_t=n_timepoints, n_c=n_c, done=[], state="running")
        done = {tuple(d) for d in read_progress(out)["done"]}
        for t in range(n_timepoints):
            if all((t, c) in done for c in range(n_c)):
                continue
            if not gate(t):
                return roll.LaneOutcome(complete=False)
            for c in range(n_c):
                write_timepoint(
                    out, t, c, np.ascontiguousarray(self.transform(content(grid, t, c)))
                )
                done.add((t, c))
            write_progress(
                out,
                n_t=n_timepoints,
                n_c=n_c,
                done=sorted(list(d) for d in done),
                state="running",
            )
            on_progress(t)
        write_progress(
            out,
            n_t=n_timepoints,
            n_c=n_c,
            done=sorted(list(d) for d in done),
            state="complete",
        )
        return roll.LaneOutcome(complete=True)


def _renames(r: roll.Runner, key: str) -> list:
    return [e for e in r.ledger.events(key) if e["kind"] == "rename"]


# --- opt-in and scope --------------------------------------------------------------------


def test_a_tiff_dataset_is_not_claimed_without_its_key(world, tiffs):
    key = add_tiff(world, tiffs, "DMSO_S1")
    lane = TiffLane()
    r = _start(world, lane)  # OPYM_ONCE_TIFF_KEYS empty: the default
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "skipped" and row["reason"] == roll.TIFF_NOT_KEYED
    assert row["raw_kind"] == roll.RAW_TIFF
    assert lane.calls == [] and tiffs.opened == []  # the series is not even opened
    assert not world.tmp(key).exists() and once_product(world.std(key)) is None
    # another key does not claim it either
    other = _start(world, lane, tiff_keys={"/some/other/key"})
    assert [c.reason for c in roll.scan(other.cfg) if c.key == key] == [
        roll.TIFF_NOT_KEYED
    ]


@pytest.mark.parametrize("keys", ["own", "*"])
def test_with_its_key_it_is_claimed_written_verified_checked_and_held(
    world, tiffs, keys
):
    key = add_tiff(world, tiffs, "DMSO_S1")
    leaf = Path(key)
    lane = TiffLane()
    r = _start(world, lane, tiff_keys={key if keys == "own" else "*"})
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "hold_old" and row["verified"] == 1
    assert lane.calls[0]["raw"] == [str(master_of(key))] and lane.calls[0]["n_c"] == 1
    assert (row["n_t_used"], row["n_c"], row["raw_kind"]) == (3, 1, roll.RAW_TIFF)
    assert json.loads(row["raw_stores"]) == [str(master_of(key))]
    # swapped: the once product is standard, the old one kept under _dsr_prod
    assert once_product(world.std(key)) is not None and world.prod(key).is_dir()
    assert not world.tmp(key).exists() and world.mips == [(leaf, world.std(key))]
    # the check's numbers: in the ledger and in the provenance
    check = json.loads(row["orient_check"])
    assert check["passed"] is True and check["marker_sha1"] == row["marker_sha1"]
    assert (
        check["r_true_worst"] >= roll.ORIENT_R_MIN
        and check["margin_worst"] >= roll.ORIENT_MARGIN
    )
    assert check["timepoints"] == [0, 1, 2] and len(check["volumes"]) == 3
    assert json.loads(row["provenance"])["orientation_check"] == check
    kinds = [e["kind"] for e in r.ledger.events(key)]
    assert kinds.index("orientation-check") < kinds.index("swap-intent")
    held = next(e for e in r.ledger.events(key) if e["kind"] == "hold_old")
    assert held["note"] == "OPYM_ONCE_TIFF_HOLD" and held["src"] == str(world.prod(key))
    # release-old after the user's word removes it
    assert (
        r.release_old(key) and _state(r, key) == "done" and not world.prod(key).exists()
    )


def test_tiff_hold_off_releases_the_old_product(world, tiffs):
    key = add_tiff(world, tiffs, "DMSO_S1")
    r = _start(world, TiffLane(), tiff_keys={key}, tiff_hold=False)
    r.work(until_idle=True)
    assert _state(r, key) == "done" and not world.prod(key).exists()
    assert once_product(world.std(key)) is not None


def test_unlabelled_tiff_is_never_claimed_and_is_listed_in_plan(world, tiffs):
    unl = add_tiff(world, tiffs, "Unl_1", label=None, n_t=4, n_c=2)
    fine = add_tiff(world, tiffs, "Unl_fine", label=None, dz=0.1)
    gone = add_tiff(world, tiffs, "Unl_noproduct", label=None, old=False)
    keep = add_tiff(world, tiffs, "Keep_1", label="keep")
    lane = TiffLane()
    r = _start(world, lane, tiff_keys={"*", unl})
    r.work(until_idle=True)
    for k in (unl, fine, gone):
        row = r.ledger.get(k)
        assert row["state"] == "skipped" and row["reason"] == roll.TIFF_UNLABELLED
    assert [c["raw"] for c in lane.calls] == [[str(master_of(keep))]]
    assert {m for m, _ in tiffs.opened} == {str(master_of(keep))}

    world2_root = world.root.parent
    before = _tree(world2_root)
    out = io.StringIO()
    roll.plan(world.cfg(tiff_keys=set()), out=out, systemctl=backfill_restarted)
    assert _tree(world2_root) == before  # plan writes nothing
    text = out.getvalue()
    grid = dsr_shape_zyx(TIFF_RAW_ZYX, DZ)
    vol_bytes = int(4 * 2 * np.prod(grid) * roll.ONCE_BYTES_PER_L0_VOXEL)
    assert (
        "unlabelled, step >= 0.4 um (never taken; needs the user's word): 2 datasets "
        f"(1 with an old product grid), 8 volumes, ~{vol_bytes / 1e12:.2f} TB projected"
    ) in text
    assert (
        "unlabelled, finer or unknown step (never taken; needs the user's word): 1 datasets"
        in text
    )
    assert "OME-TIFF raw: 4 datasets; OPYM_ONCE_TIFF_KEYS none" in text
    assert f"[keep] {keep}  (1 um, 1 ch x 3 t" in text and roll.TIFF_NOT_KEYED in text
    assert (
        unl
        not in text.split("OME-TIFF raw: 4 datasets")[1].split("unlabelled, step")[0]
    )


def test_queue_order_tiff_runs_within_its_label_before_unlabelled_zarr(world, tiffs):
    zarr_none = world.add("Z_none", date="20261104", label=None)
    zarr_keep = world.add("Z_keep", date="20261001", label="keep")
    tif_keep = add_tiff(world, tiffs, "T_keep", date="20250917", label="keep")
    tif_inter = add_tiff(world, tiffs, "T_inter", date="20250905", label="interrogate")
    cands = [c for c in roll.scan(world.cfg(tiff_keys={"*"})) if c.reason is None]
    assert [c.key for c in cands] == [zarr_keep, tif_keep, tif_inter, zarr_none]

    class Both:
        route_version = ROUTE

        def __init__(self):
            self.zarr, self.tiff, self.order = FakeLane(), TiffLane(), []

        def provenance(self):
            return self.zarr.provenance()

        def run(self, raw_stores, out_store, **kw):
            self.order.append(Path(out_store).name)
            lane = self.tiff if roll.is_tiff_stores(raw_stores) else self.zarr
            return lane.run(raw_stores, out_store, **kw)

    lane = Both()
    r = _start(world, lane, tiff_keys={"*"})
    r.work(until_idle=True)
    assert lane.order == [
        f"{Path(k).name}_dsr.ome.zarr"
        for k in (zarr_keep, tif_keep, tif_inter, zarr_none)
    ]
    assert [_state(r, k) for k in (zarr_keep, tif_keep, tif_inter, zarr_none)] == [
        "done",
        "hold_old",
        "hold_old",
        "done",
    ]


def test_a_tiff_dataset_follows_the_zarr_rules(world, tiffs):
    fine = add_tiff(world, tiffs, "Fine", dz=0.3)
    gap = add_tiff(world, tiffs, "Gap", n_t=4, missing={1})
    short = add_tiff(world, tiffs, "Short", n_t=4, missing={3})
    arriving = add_tiff(world, tiffs, "Arriving", settled=False)
    noold = add_tiff(world, tiffs, "NoOld", old=False)
    refused = add_tiff(world, tiffs, "Refused")
    tiffs.refuse[str(master_of(refused))] = (
        "both a processing log and petakit_settings.json"
    )
    deleted = add_tiff(world, tiffs, "Deleted", label="delete")
    got = {c.key: c for c in roll.scan(world.cfg(tiff_keys={"*"}))}
    assert got[fine].reason.startswith("finer step (0.3 um")
    assert (
        got[gap].reason.startswith("gap inside the prefix")
        and "t=1 missing" in got[gap].reason
    )
    assert got[short].reason is None and (
        got[short].n_t_used,
        got[short].n_t_declared,
    ) == (3, 4)
    assert (
        got[arriving].reason.startswith("waiting:")
        and "written" in got[arriving].reason
    )
    assert (
        got[noold].reason
        == f"{roll.TIFF_SKIP}: no old product to check the orientation against"
    )
    assert (
        got[refused].reason
        == f"{roll.TIFF_SKIP} refused: both a processing log and petakit_settings.json"
    )
    assert got[deleted].reason == "delete" and got[deleted].raw_kind == roll.RAW_TIFF
    # the short one would lack a timepoint the old product holds: written, never swapped
    out = io.StringIO()
    roll.plan(world.cfg(tiff_keys={short}), out=out, systemctl=backfill_restarted)
    assert "fewer timepoints than the old product (3 < 4)" in out.getvalue()


# --- the grid rule -------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["shape", "voxel", "hand crop"])
def test_a_grid_mismatch_is_skipped(world, tiffs, what):
    grid = dsr_shape_zyx(TIFF_RAW_ZYX, DZ)
    kw = {
        "shape": {"old_grid": (grid[0], grid[1], grid[2] - 9)},
        "voxel": {"old_voxel": 0.1},
        "hand crop": {
            "old_grid": (grid[0] - 2, grid[1] + 6, grid[2]),
            "crop": "matlab hand crop",
        },
    }[what]
    key = add_tiff(world, tiffs, "Grid", **kw)
    lane = TiffLane()
    r = _start(world, lane, tiff_keys={key})
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "skipped" and row["reason"].startswith(roll.GRID_SKIP)
    assert f"once {tuple(grid)} at 0.136 um" in row["reason"]
    assert lane.calls == [] and not world.tmp(key).exists()
    out = io.StringIO()
    roll.plan(world.cfg(tiff_keys={key}), out=out, systemctl=backfill_restarted)
    assert (
        f"[keep] {key}" in out.getvalue() and roll.GRID_SKIP in out.getvalue()
    )  # listed
    if what == "hand crop":
        assert "matlab hand crop" in row["reason"]


def test_a_hand_crop_on_the_old_grid_is_claimed(world, tiffs):
    key = add_tiff(world, tiffs, "Hand", crop="matlab hand crop")
    r = _start(world, TiffLane(), tiff_keys={key})
    out = io.StringIO()
    roll.plan(r.cfg, out=out, systemctl=backfill_restarted)
    assert (
        "OME-TIFF raw (matlab hand crop)" in out.getvalue()
        and "check   orientation against" in out.getvalue()
    )
    r.work(until_idle=True)
    assert _state(r, key) == "hold_old"


# --- the orientation check -------------------------------------------------------------------


def _product(path: Path, grid, transform=None) -> Path:
    """A processed product on `grid` holding `transform(content)` for 3 t x 1 c."""
    transform = transform or (lambda v: v)
    create_processed_store(path, n_t=3, n_c=1, shape_zyx=grid)
    for t in range(3):
        write_timepoint(
            path, t, 0, np.ascontiguousarray(transform(content(grid, t, 0)))
        )
    return path


@pytest.mark.parametrize(
    "flaw",
    [None, "ymirror", "zmirror", "transpose"],
)
def test_the_orientation_check_passes_a_correct_product_and_fails_a_mirror_or_transpose(
    tmp_path, tiffs, flaw
):
    grid = (16, 32, 32)  # square in y, x so a transposed product fits the grid
    old = legacy_product(tmp_path / "old.ome.zarr", 3, 1, grid)
    transform = {
        None: None,
        "ymirror": lambda v: v[:, ::-1, :],
        "zmirror": lambda v: v[::-1],
        "transpose": lambda v: v.transpose(0, 2, 1),
    }[flaw]
    new = _product(tmp_path / "new.ome.zarr", grid, transform)
    res = roll.orientation_check(new, old, 3)
    assert res["timepoints"] == [0, 1, 2] and res["level"] == 0
    if flaw is None:
        assert res["passed"] is True, res["summary"]
        assert all(v["shift_zyx"] == [0, 0, 0] for v in res["volumes"])
    else:
        assert res["passed"] is False, res["summary"]
        assert (
            res["r_true_worst"] < roll.ORIENT_R_MIN
        )  # the wrong product does not match
        own = {
            "ymirror": "r_ymirror",
            "zmirror": "r_zmirror",
            "transpose": "r_transpose",
        }[flaw]
        assert all(
            v[own] > 0.9 for v in res["volumes"]
        )  # undoing the flaw matches again


def test_the_orientation_check_refuses_other_grids_and_empty_old_products(
    tmp_path, tiffs
):
    old = legacy_product(tmp_path / "old.ome.zarr", 3, 1, (16, 32, 32))
    new = _product(tmp_path / "new.ome.zarr", (16, 32, 30))
    res = roll.orientation_check(new, old, 3)
    assert (
        res["passed"] is False
        and "no pyramid level 0 of the same shape" in res["summary"]
    )
    assert roll.orientation_check(new, old, 0)["passed"] is False


def test_a_mirrored_product_is_held_never_swapped_and_retry_holds_it_again(
    world, tiffs
):
    key = add_tiff(world, tiffs, "Mirrored")
    old_tree = _tree(world.std(key))
    r = _start(world, TiffLane(transform=lambda v: v[:, ::-1, :]), tiff_keys={key})
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert row["state"] == "held" and row["reason"].startswith(
        roll.ORIENT_HELD + ": r_true "
    )
    assert row["failed_state"] == "written"
    check = json.loads(row["orient_check"])
    assert check["passed"] is False and check["r_true_worst"] < roll.ORIENT_R_MIN
    assert json.loads(row["provenance"])["orientation_check"]["passed"] is False
    # nothing renamed: the old product untouched at the standard path, the temporary kept
    assert _renames(r, key) == [] and _tree(world.std(key)) == old_tree
    assert once_product(world.std(key)) is None and not world.prod(key).exists()
    assert once_product(world.tmp(key)) is not None
    text = roll.format_status(roll.build_status(r.ledger, r.cfg))
    assert f"HELD [keep] {key}: {roll.ORIENT_HELD}" in text
    r.retry(key)  # back to written; the swap checks again and holds again
    assert _state(r, key) == "written"
    r.work(until_idle=True)
    assert _state(r, key) == "held" and _renames(r, key) == []


def test_a_pass_is_not_recomputed_but_a_changed_marker_is_checked_again(
    world, tiffs, monkeypatch
):
    key = add_tiff(world, tiffs, "Again")
    r = _start(world, TiffLane(), tiff_keys={key}, swap=False)  # stops at written
    r.work(until_idle=True)
    assert (
        _state(r, key) == "written"
        and json.loads(r.ledger.get(key)["orient_check"])["passed"]
    )
    calls = []
    real = roll.orientation_check
    monkeypatch.setattr(
        roll, "orientation_check", lambda *a: calls.append(a) or real(*a)
    )
    r.cfg.swap = True
    r.work(until_idle=True)
    assert (
        _state(r, key) == "hold_old" and calls == []
    )  # the pass for this marker stands
    # a recorded pass for another marker does not count
    row = r.ledger.get(key)
    assert (
        r._orientation_ok(
            dict(row, marker_sha1="other"), world.std(key), world.prod(key)
        )
        is True
    )
    assert len(calls) == 1


# --- production pieces -----------------------------------------------------------------------


def test_prod_lane_passes_the_tiff_source_and_closes_it(tmp_path, monkeypatch):
    import types

    from opym import dealias_lane

    master = tmp_path / "Cell_MMStack_Pos0.ome.tif"
    master.write_bytes(b"II*\x00")
    src = FakeTiff(master, 2, 1, DZ, TIFF_RAW_ZYX)
    opened = []
    got = {}

    def fake_open(m, *, cached=True):
        opened.append((m, cached))
        return src

    def fake_run_once_prod(raw, out, **kw):
        got.update(raw=raw, **kw)
        return types.SimpleNamespace(complete=True, missing=[])

    monkeypatch.setattr(roll, "open_tiff_source", fake_open)
    monkeypatch.setattr(dealias_lane, "run_once_prod", fake_run_once_prod)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    lane = roll.ProdLane(psf)
    lane._loaded = ("psf", "decon")
    out = lane.run(
        [str(master)],
        tmp_path / "o",
        out_root=tmp_path,
        n_timepoints=2,
        gate=None,
        on_progress=None,
        provenance={},
    )
    assert out.complete and got["raw"] is src and got["device"] == "cuda"
    assert (
        opened == [(master, False)] and src.closed
    )  # opened fresh in the worker, closed after
    got.clear()
    zarr_stores = ["a.ome.zarr", "b.ome.zarr"]
    lane.run(
        zarr_stores,
        tmp_path / "o",
        out_root=tmp_path,
        n_timepoints=1,
        gate=None,
        on_progress=None,
        provenance={},
    )
    assert got["raw"] == ["a.ome.zarr", "b.ome.zarr"] and len(opened) == 1


def test_a_tiff_refusal_in_the_lane_fails_the_dataset(world, tiffs):
    from opym.dealias_tiff import TiffRefused

    key = add_tiff(world, tiffs, "Refuse")

    class Refusing(TiffLane):
        def run(self, raw_stores, out_store, **kw):
            raise TiffRefused("the crop record changed since the scan")

    r = _start(world, Refusing(), tiff_keys={key})
    r.work(until_idle=True)
    row = r.ledger.get(key)
    assert (
        row["state"] == "failed"
        and row["error"].startswith("lane refused")
        and row["attempts"] == 0
    )


def test_open_tiff_source_caches_per_master_until_it_changes(tmp_path, monkeypatch):
    from opym import dealias_tiff

    master = tmp_path / "Cell_MMStack_Pos0.ome.tif"
    master.write_bytes(b"II*\x00")
    calls = []

    def fake_open(m):
        calls.append(m)
        if len(calls) == 2:
            raise dealias_tiff.TiffRefused("ambiguous crop")
        return f"source {len(calls)}".split()  # any object

    monkeypatch.setattr(dealias_tiff, "open_tiff_raw", fake_open)
    monkeypatch.setattr(roll, "_TIFF_SOURCES", {})
    first = roll.open_tiff_source(master)
    assert (
        roll.open_tiff_source(master) is first
        and first == ["source", "1"]
        and len(calls) == 1
    )
    st = master.stat()
    os.utime(master, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the master changed
    for _ in range(2):  # the refusal is cached too
        with pytest.raises(dealias_tiff.TiffRefused, match="ambiguous crop"):
            roll.open_tiff_source(master)
    assert len(calls) == 2
    assert roll.open_tiff_source(master, cached=False) == [
        "source",
        "3",
    ]  # the worker's own open


def test_config_reads_the_tiff_variables(monkeypatch):
    monkeypatch.delenv("OPYM_ONCE_TIFF_KEYS", raising=False)
    monkeypatch.delenv("OPYM_ONCE_TIFF_HOLD", raising=False)
    cfg = roll.Config.from_env()
    assert (
        cfg.tiff_keys == set() and cfg.tiff_hold is True and not cfg.tiff_claimed("/a")
    )
    monkeypatch.setenv("OPYM_ONCE_TIFF_KEYS", "/a, /b")
    monkeypatch.setenv("OPYM_ONCE_TIFF_HOLD", "0")
    cfg = roll.Config.from_env()
    assert (
        cfg.tiff_keys == {"/a", "/b"}
        and cfg.tiff_hold is False
        and cfg.tiff_claimed("/b")
    )
    monkeypatch.setenv("OPYM_ONCE_TIFF_KEYS", "*")
    assert roll.Config.from_env().tiff_claimed("/anything")


def test_ledger_gains_the_tiff_columns(tmp_path):
    import sqlite3

    path = tmp_path / "ledger.sqlite3"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE datasets (key TEXT PRIMARY KEY, leaf TEXT NOT NULL, state TEXT NOT NULL)"
    )
    con.commit()
    con.close()
    cols = {r[1] for r in roll.Ledger(path).conn.execute("PRAGMA table_info(datasets)")}
    assert {"raw_kind", "orient_check"} <= cols
