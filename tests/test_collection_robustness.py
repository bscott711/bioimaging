"""Collecting finished tickets and finishing a dataset must survive one bad
dataset, a missing PSF and housekeeping errors (ROADMAP item 3, collection side).

Review rows: CL-04, PL-11/CL-06/PR-03, PL-12, PL-15, CL-15, CL-05, PL-10.
Real `StatusRegistry` on tmp_path (the `env` fixture of test_ticket_collection);
no MATLAB, no GPU, nothing under /mmfs or /dev/shm.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_ticket_collection as _ttc
from opym.decon_config import decon_params_fingerprint
from opym.discovery import KIND_ZARR_PRECROPPED
from opym.registry import StatusRegistry
from test_ticket_collection import CURRENT_PARAMS, _collect, _dataset, _finish

from backfill import cli, live_index

# The shared fixture, re-exported so pytest finds it here. An assignment, not an
# import, so the tests' own `env` parameters do not redefine an import.
env = _ttc.env


def _stage(env, key):
    return env.registry.get_stage(key, "deskew")


# --- CL-04 ----------------------------------------------------------------


def test_one_bad_dataset_does_not_stop_the_drain(env, monkeypatch):
    a, ticket_a = _dataset(env, "Cell_A")
    b, ticket_b = _dataset(env, "Cell_B")
    _finish(env, ticket_a, CURRENT_PARAMS)
    _finish(env, ticket_b, CURRENT_PARAMS)

    def dsr_dir(ds, psf=cli._CURRENT_PSF):
        if ds.dataset_key == "Cell_A":
            raise FileNotFoundError("crop dirs are gone")
        return env.tmp / "DSR_decon"

    monkeypatch.setattr(cli, "_dsr_dir_for", dsr_dir)
    pending = cli._inflight_tickets(env.registry, {"Cell_A": a, "Cell_B": b})
    cli._drain_resolved_tickets(pending, {"Cell_A": a, "Cell_B": b}, env.registry, 12.0)

    assert not pending
    assert _stage(env, "Cell_A")["status"] == "failed"
    assert "crop dirs are gone" in _stage(env, "Cell_A")["error_message"]
    assert _stage(env, "Cell_B")["status"] == "done"
    assert env.encoded == ["Cell_B"]


def test_mip_encode_records_a_dsr_dir_error_instead_of_raising(env, monkeypatch):
    ds, _ticket = _dataset(env)

    def boom(ds, psf=cli._CURRENT_PSF):
        raise FileNotFoundError("no crop dir")

    monkeypatch.setattr(cli, "_dsr_dir_for", boom)
    cli._run_mip_encode_locked(ds, env.registry, 12.0, None)

    row = env.registry.get_stage(ds.dataset_key, "mip_encode")
    assert row["status"] == "failed" and "no crop dir" in row["error_message"]


# --- PL-15 ----------------------------------------------------------------


def test_missing_psf_drains_nothing_and_keeps_pending(env):
    ds, ticket = _dataset(env)
    _finish(env, ticket, CURRENT_PARAMS)
    Path(env.psf).unlink()

    pending = _collect(env, ds)

    assert pending == {ds.dataset_key: ticket}
    assert _stage(env, ds.dataset_key)["status"] == "running"
    assert env.encoded == []


def test_run_backfill_with_a_missing_psf_skips_the_pass(env, tmp_path):
    Path(env.psf).unlink()
    root = tmp_path / "root"
    root.mkdir()

    cli.run_backfill([root], registry_path=tmp_path / "pass.sqlite3")  # does not raise


def test_superseded_output_path_is_the_dir_of_the_settings_it_was_made_with(
    env, monkeypatch
):
    ds, ticket = _dataset(env)
    _finish(
        env, ticket, {"psf_path": None, "run_decon": False}
    )  # made deskew-only; now decon is on

    def dsr_dir(ds, psf=cli._CURRENT_PSF):
        decon = Path(env.psf) if psf is cli._CURRENT_PSF else psf
        return env.tmp / ("DSR_decon" if decon else "DSR_nodecon")

    monkeypatch.setattr(cli, "_dsr_dir_for", dsr_dir)
    _collect(env, ds)

    row = _stage(env, ds.dataset_key)
    assert row["status"] == "done" and row["output_path"] == str(
        env.tmp / "DSR_nodecon"
    )


# --- PL-12 ----------------------------------------------------------------


def _zarr_dataset(env, tmp_frames=(0, 1, 2), channels=2, match=True):
    """A zarr dataset whose ticket is in no queue directory, with `tmp_frames`
    timepoints of DSR output on disk for each channel."""
    ds, _ticket = _dataset(env)
    ds = SimpleNamespace(
        dataset_key=ds.dataset_key,
        kind=KIND_ZARR_PRECROPPED,
        channel_zarr_paths=tuple(f"s{c}.zarr" for c in range(channels)),
    )
    dsr = env.tmp / "DSR_decon"
    dsr.mkdir()
    for c in range(channels):
        for t in tmp_frames:
            (dsr / f"cell_C{c}_T{t:03d}.tif").write_bytes(b"x")
    env.registry.set_decon_psf(ds.dataset_key, env.psf)
    env.registry.set_decon_params(
        ds.dataset_key, decon_params_fingerprint() if match else "a0.02_o?_h?_d?"
    )
    return ds, dsr


@pytest.fixture
def zarr_env(env, monkeypatch):
    monkeypatch.setattr(cli, "dataset_timepoints", lambda ds: 3)
    monkeypatch.setattr(
        cli, "_dsr_dir_for", lambda ds, psf=cli._CURRENT_PSF: env.tmp / "DSR_decon"
    )
    return env


def test_a_lost_ticket_with_complete_output_is_collected(zarr_env):
    ds, dsr = _zarr_dataset(zarr_env)

    assert not _collect(zarr_env, ds)

    row = _stage(zarr_env, ds.dataset_key)
    assert row["status"] == "done" and row["output_path"] == str(dsr)
    assert zarr_env.encoded == [ds.dataset_key]


def test_a_lost_ticket_with_partial_output_stays_lost(zarr_env):
    ds, dsr = _zarr_dataset(zarr_env)
    (dsr / "cell_C1_T002.tif").unlink()

    _collect(zarr_env, ds)

    row = _stage(zarr_env, ds.dataset_key)
    assert row["status"] == "failed" and "ticket lost" in row["error_message"]
    assert zarr_env.encoded == []


def test_a_lost_ticket_with_complete_output_of_other_settings_is_requeued(zarr_env):
    ds, _dsr = _zarr_dataset(zarr_env, match=False)

    _collect(zarr_env, ds)

    assert _stage(zarr_env, ds.dataset_key)["status"] == "done"
    assert (
        zarr_env.registry.get_stage(ds.dataset_key, "mip_encode")["status"] == "pending"
    )
    assert zarr_env.encoded == []


# --- PL-11 / CL-06 / PR-03 --------------------------------------------------


def _tiff_ds(env):
    ds, _ticket = _dataset(env)
    return SimpleNamespace(
        dataset_key=ds.dataset_key,
        kind="tiff",
        master_file=Path("m.ome.tif"),
        leaf_dir=env.tmp / "leaf",
        channel_zarr_paths=(),
    )


@pytest.fixture
def encodable(env, monkeypatch):
    """`_run_mip_encode_locked` for a TIFF dataset up to the finished stage."""
    monkeypatch.setattr(cli, "processed_store_for", lambda ds: None)
    monkeypatch.setattr(cli, "build_mip_movies_for_dataset", lambda *a, **k: None)
    (env.tmp / "DSR_decon").mkdir()
    return env


def test_a_reap_error_leaves_the_stage_done_and_the_export_runs(encodable, monkeypatch):
    env = encodable
    ds = _tiff_ds(env)
    exported = []

    def reap(ds):
        raise OSError("GPFS stale handle")

    monkeypatch.setattr(cli, "_reap_decon_intermediates", reap)
    monkeypatch.setattr(
        cli, "_export_for_viewers", lambda ds, d, registry=None: exported.append(d)
    )

    cli._run_mip_encode_locked(ds, env.registry, 12.0, None)

    assert env.registry.get_stage(ds.dataset_key, "mip_encode")["status"] == "done"
    assert exported == [env.tmp / "DSR_decon"]


def test_reap_removes_what_it_can_when_one_file_fails(env, monkeypatch):
    ds = SimpleNamespace(dataset_key="Cell_1", kind=KIND_ZARR_PRECROPPED)
    staged = env.tmp / "decon_stage"
    staged.mkdir()
    for name in ("a.tif", "b.tif", "c.tif"):
        (staged / name).write_bytes(b"x")
    monkeypatch.setattr(cli, "resolve_decon_psf", lambda: None)
    monkeypatch.setattr(cli, "zarr_deskew_data_dir", lambda ds, psf: staged)
    real_unlink = Path.unlink

    def flaky(self, missing_ok=False):
        if self.name == "a.tif":
            raise OSError("GPFS error")
        return real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", flaky)
        cli._reap_decon_intermediates(ds)

    assert sorted(p.name for p in staged.glob("*.tif")) == ["a.tif"]


def _ds_with_dsr(env):
    ds = _tiff_ds(env)
    dsr = env.tmp / "DSR_decon"
    dsr.mkdir()
    return ds, dsr


def _mip_note(env, ds):
    return env.registry.get_stage(ds.dataset_key, "mip_encode")["error_message"]


def test_a_failed_export_is_recorded_in_the_row(env, monkeypatch):
    ds, dsr = _ds_with_dsr(env)
    env.registry.finish_stage(
        ds.dataset_key, "mip_encode", status="done", output_path="/movies"
    )

    def boom(*a, **k):
        raise RuntimeError("zarr write failed")

    monkeypatch.setattr(cli, "export_for_viewers", boom)
    cli._export_for_viewers(ds, dsr, env.registry)

    row = env.registry.get_stage(ds.dataset_key, "mip_encode")
    assert row["status"] == "done" and row["output_path"] == "/movies"
    assert row["error_message"] == "viewer export failed: zarr write failed"
    assert not list(dsr.iterdir())  # no marker file


def test_a_successful_export_marks_pending_while_it_runs_then_clears_the_row(
    env, monkeypatch
):
    ds, dsr = _ds_with_dsr(env)
    env.registry.finish_stage(
        ds.dataset_key, "mip_encode", status="done", output_path="/movies"
    )
    seen = []

    def export(*a, **k):
        seen.append(_mip_note(env, ds))  # held while it runs
        return {"frames": 1, "stamped": 1}

    monkeypatch.setattr(cli, "export_for_viewers", export)
    cli._export_for_viewers(ds, dsr, env.registry)

    assert seen == [cli.VIEWER_EXPORT_PENDING]
    row = env.registry.get_stage(ds.dataset_key, "mip_encode")
    assert row["error_message"] is None and row["output_path"] == "/movies"
    assert not list(dsr.iterdir())


def test_a_failed_export_is_not_rerun_every_pass(env, monkeypatch):
    ds, dsr = _ds_with_dsr(env)
    env.registry.finish_stage(
        ds.dataset_key, "mip_encode", status="done", output_path="/movies"
    )
    runs = []

    def boom(*a, **k):
        runs.append(1)
        raise RuntimeError("bad channel counts")

    monkeypatch.setattr(cli, "export_for_viewers", boom)
    cli._export_for_viewers(ds, dsr, env.registry)  # the original attempt
    for _ in range(3):
        cli._retry_pending_viewer_export(ds, env.registry)

    assert runs == [1]
    assert _mip_note(env, ds) == "viewer export failed: bad channel counts"


def test_an_export_interrupted_by_a_restart_is_rerun_and_clears_the_row(
    env, monkeypatch
):
    ds, dsr = _ds_with_dsr(env)
    # What a restart mid-export leaves: done, with the pending note.
    env.registry.finish_stage(
        ds.dataset_key,
        "mip_encode",
        status="done",
        output_path="/movies",
        error=cli.VIEWER_EXPORT_PENDING,
    )
    calls = []
    monkeypatch.setattr(
        cli,
        "export_for_viewers",
        lambda *a, **k: calls.append(1) or {"frames": 1, "stamped": 1},
    )

    cli._retry_pending_viewer_export(ds, env.registry)
    cli._retry_pending_viewer_export(ds, env.registry)  # now clear: no second run

    assert calls == [1]
    assert _mip_note(env, ds) is None


def test_a_restart_inside_the_tiff_removal_never_rebuilds_the_ome_zarr_store(
    env, monkeypatch
):
    """PR-01: in `ome-zarr` mode the export removes the DSR TIFFs after the store
    is complete. A stop part-way leaves the store as the only copy of some
    volumes; the retry must not rebuild it from the surviving frames."""
    import numpy as np
    import tifffile
    import zarr
    from opym.utils import resolve_output_base

    from backfill import viewer_export

    monkeypatch.setenv("OPYM_OUTPUT_FORMAT", "ome-zarr")
    ds, dsr = _ds_with_dsr(env)
    rng = np.random.default_rng(0)
    for c in range(2):
        for t in range(3):
            tifffile.imwrite(
                dsr / f"cell_C{c}_T{t}.tif",
                rng.integers(0, 4000, (4, 8, 8), dtype=np.uint16),
            )
    env.registry.finish_stage(
        ds.dataset_key, "mip_encode", status="done", output_path="/movies"
    )

    real_unlink, unlinked = Path.unlink, []

    def stop_after_the_first_channel(self, missing_ok=False):
        if self.suffix == ".tif" and len(unlinked) == 4:
            raise SystemExit("service stopped")  # channel 0 (3 frames) + 1 more
        unlinked.append(self.name)
        return real_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", stop_after_the_first_channel)
        with pytest.raises(SystemExit):
            cli._export_for_viewers(ds, dsr, env.registry)
    assert _mip_note(env, ds) == cli.VIEWER_EXPORT_PENDING

    store = resolve_output_base(ds.leaf_dir) / "viewer" / "leaf_dsr.ome.zarr"
    mtime = store.stat().st_mtime_ns
    before = sorted(p.name for p in dsr.glob("*.tif"))
    assert len(before) == 2  # 4 of 6 removed
    monkeypatch.setattr(
        viewer_export, "write_ome_zarr", lambda *a, **k: pytest.fail("rebuilt")
    )

    cli._retry_pending_viewer_export(ds, env.registry)

    assert store.stat().st_mtime_ns == mtime
    assert sorted(p.name for p in dsr.glob("*.tif")) == before
    level0 = zarr.open_group(str(store), mode="r")["0"]
    assert level0.shape[:2] == (3, 2)  # every (t, c) volume is still in the store
    for c in range(2):
        for t in range(3):
            assert level0[t, c].any() or (dsr / f"cell_C{c}_T{t}.tif").exists()
    assert _mip_note(env, ds).startswith(cli.VIEWER_EXPORT_FAILED_PREFIX)


def test_a_row_without_a_note_is_not_exported_and_touches_no_filesystem(
    env, monkeypatch
):
    ds, _dsr = _ds_with_dsr(env)
    env.registry.finish_stage(
        ds.dataset_key, "mip_encode", status="done", output_path="/movies"
    )
    monkeypatch.setattr(
        cli, "_dsr_dir_for", lambda *a, **k: pytest.fail("looked at the filesystem")
    )
    monkeypatch.setattr(
        cli, "export_for_viewers", lambda *a, **k: pytest.fail("exported")
    )

    cli._retry_pending_viewer_export(ds, env.registry)


def test_a_pass_reruns_the_export_of_an_encoded_dataset_left_pending(
    env, monkeypatch, tmp_path
):
    """The hook in run_backfill's Phase A loop, with a synchronous pool."""
    ds = SimpleNamespace(
        dataset_key="Cell_1",
        kind=KIND_ZARR_PRECROPPED,
        root=tmp_path,
        leaf_dir=tmp_path / "leaf",
        master_file=tmp_path / "m.zarr",
        channel_zarr_paths=(),
    )
    dsr = env.tmp / "DSR_decon"
    dsr.mkdir()
    reg = env.registry
    reg.register_dataset(
        "Cell_1",
        root=str(tmp_path),
        leaf_dir=str(ds.leaf_dir),
        master_file=str(ds.master_file),
    )
    reg.finish_stage("Cell_1", "deskew", status="done")
    reg.finish_stage(
        "Cell_1",
        "mip_encode",
        status="done",
        output_path="/movies",
        error=cli.VIEWER_EXPORT_PENDING,
    )

    class SyncPool:
        def submit(self, fn, *args):
            f = Future()
            f.set_result(fn(*args))
            return f

        def shutdown(self, **kw):
            pass

    calls = []
    monkeypatch.setattr(cli, "discover_leaf_datasets", lambda roots: [ds])
    monkeypatch.setattr(cli, "_new_pool", lambda n: SyncPool())
    monkeypatch.setattr(
        cli, "_crop_worker", lambda ds, path, legacy: (ds.dataset_key, None)
    )
    monkeypatch.setattr(
        cli,
        "export_for_viewers",
        lambda *a, **k: calls.append(1) or {"frames": 1, "stamped": 1},
    )

    cli.run_backfill(
        [tmp_path], registry_path=tmp_path / "registry.sqlite3", wait_for_pending=False
    )

    assert calls == [1]


def test_mip_encode_with_a_missing_psf_records_nothing(encodable, monkeypatch):
    env = encodable
    ds = _tiff_ds(env)
    Path(env.psf).unlink()
    before = env.registry.get_stage(ds.dataset_key, "mip_encode")

    for _ in range(3):
        cli._run_mip_encode_locked(ds, env.registry, 12.0, None)

    assert env.registry.get_stage(ds.dataset_key, "mip_encode") == before
    assert ds.dataset_key not in env.registry.gave_up_datasets()


def test_collection_failure_after_the_ticket_finished_says_so(env, monkeypatch):
    ds, ticket = _dataset(env)
    _finish(env, ticket, CURRENT_PARAMS)
    monkeypatch.setattr(
        cli, "_dsr_dir_for", lambda ds, psf=cli._CURRENT_PSF: env.tmp / "DSR_decon"
    )

    def boom(*a, **k):
        raise RuntimeError("registry busy")

    monkeypatch.setattr(cli, "_run_mip_encode", boom)
    _collect(env, ds)

    row = _stage(env, ds.dataset_key)
    assert row["status"] == "failed"
    assert row["error_message"] == "ticket finished, collection failed: registry busy"


def test_collection_failure_before_the_ticket_is_recorded_keeps_the_old_wording(
    env, monkeypatch
):
    ds, ticket = _dataset(env)
    _finish(env, ticket, CURRENT_PARAMS)

    def boom(*a, **k):
        raise FileNotFoundError("crop dirs are gone")

    monkeypatch.setattr(cli, "_dsr_dir_for", boom)
    _collect(env, ds)

    msg = _stage(env, ds.dataset_key)["error_message"]
    assert msg.startswith("collecting ") and "crop dirs are gone" in msg


# --- CL-15 ----------------------------------------------------------------


def test_watch_with_a_missing_psf_skips_passes_and_starts_the_live_index_later(
    env, monkeypatch
):
    started, passes, sleeps = [], [], []
    Path(env.psf).unlink()
    monkeypatch.setattr(
        live_index, "start_live_index_thread", lambda *a, **k: started.append(k)
    )
    monkeypatch.setattr(cli, "run_backfill", lambda *a, **k: passes.append(1))
    monkeypatch.setattr(cli.lanes, "live_lease_active", lambda: False)

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 1:
            Path(env.psf).write_bytes(b"psf")  # the PSF reappears
        elif len(sleeps) >= 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        cli.watch_backfill([Path("/nowhere")], registry_path=env.tmp / "reg.sqlite3")

    assert len(started) == 1  # once, after the PSF resolved
    assert len(passes) == 1  # the first pass was skipped, the second ran


def test_watch_starts_the_live_index_while_a_live_lease_is_held(env, monkeypatch):
    """A service that (re)starts under a held lease still follows the acquisition."""
    started = []
    monkeypatch.setattr(
        live_index, "start_live_index_thread", lambda *a, **k: started.append(k)
    )
    monkeypatch.setattr(
        cli, "run_backfill", lambda *a, **k: pytest.fail("a pass ran under the lease")
    )
    monkeypatch.setattr(cli.lanes, "live_lease_active", lambda: True)

    def sleep(s):
        raise KeyboardInterrupt  # the lease pause: one loop iteration is enough

    monkeypatch.setattr(cli.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        cli.watch_backfill([Path("/nowhere")], registry_path=env.tmp / "reg.sqlite3")

    assert len(started) == 1


def test_the_one_shot_cli_exits_non_zero_when_the_env_psf_is_missing(
    env, monkeypatch, capsys
):
    import run_backfill_cli

    Path(env.psf).unlink()
    ran = []
    monkeypatch.setattr(run_backfill_cli, "run_backfill", lambda **k: ran.append(k))
    monkeypatch.setattr("sys.argv", ["run_backfill_cli.py", "--roots", str(env.tmp)])

    with pytest.raises(SystemExit) as exc:
        run_backfill_cli.main()

    assert exc.value.code == 2 and ran == []
    assert "is not a file" in capsys.readouterr().err


# --- CL-05 ----------------------------------------------------------------


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the fake tick ends the thread
def test_live_index_thread_survives_a_registry_error_at_start(monkeypatch, tmp_path):
    opened, ticks = [], threading.Event()

    def registry(path):
        opened.append(path)
        if len(opened) == 1:
            raise RuntimeError("database is locked")
        return object()

    class FakeIndex:
        def __init__(self, registry, roots, **kw):
            pass

        def tick(self):
            ticks.set()
            raise SystemExit  # ends the daemon thread after the proof

    monkeypatch.setattr(live_index, "StatusRegistry", registry)
    monkeypatch.setattr(live_index, "LiveIndex", FakeIndex)
    monkeypatch.setattr(live_index, "LIVE_TICK_S", 0.01)
    thread = live_index.start_live_index_thread(
        tmp_path / "r.sqlite3", [], decon_psf=None, mip_fps=12.0
    )

    assert ticks.wait(5), "the thread gave up after the first registry error"
    thread.join(5)
    assert len(opened) == 2


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the fake tick ends the thread
def test_live_index_thread_says_so_when_it_stops(monkeypatch, tmp_path, capsys):
    class FakeIndex:
        def __init__(self, *a, **kw):
            pass

        def tick(self):
            raise SystemExit

    monkeypatch.setattr(live_index, "StatusRegistry", lambda path: object())
    monkeypatch.setattr(live_index, "LiveIndex", FakeIndex)
    live_index.start_live_index_thread(
        tmp_path / "r.sqlite3", [], decon_psf=None, mip_fps=12.0
    ).join(5)

    assert "ERROR: the live index thread has stopped" in capsys.readouterr().out


# --- PL-10 give-up ----------------------------------------------------------


def _gave_up_registry(tmp_path, errors):
    """key -> three failed deskew rows with that error; `blocked` flagged."""
    reg = StatusRegistry(tmp_path / "gave_up.sqlite3")
    for key, error in errors.items():
        reg.register_dataset(key, root="r", leaf_dir="l", master_file="m")
        for _ in range(3):
            reg.finish_stage(key, "deskew", status="failed", error=error)
    return reg


def test_a_blocked_dataset_is_offered_after_three_failures(tmp_path):
    from backfill.pipeline import Z_STEP_GUARD_PREFIX  # absent on main: fail, not skip

    guard = f"{Z_STEP_GUARD_PREFIX}: no 'z' coordinate array in any channel store"
    reg = _gave_up_registry(tmp_path, {"blocked": guard, "broken": "x"})
    try:
        reg.set_signal_flag("blocked", "blocked")
        datasets = [
            SimpleNamespace(dataset_key=k) for k in ("blocked", "broken", "fine")
        ]

        kept = [ds.dataset_key for ds in cli._without_gave_up(datasets, reg)]
    finally:
        reg.close()

    assert kept == ["blocked", "fine"]


def test_a_once_blocked_dataset_failing_for_another_reason_is_given_up(tmp_path):
    reg = _gave_up_registry(tmp_path, {"k": "MATLAB job failed -- see /x/failed/t"})
    try:
        reg.set_signal_flag("k", "blocked")  # left over from an earlier z-step block

        kept = cli._without_gave_up([SimpleNamespace(dataset_key="k")], reg)
    finally:
        reg.close()

    assert kept == []


def test_mip_encode_start_stage_error_is_recorded_not_raised(encodable, monkeypatch):
    env = encodable
    ds = _tiff_ds(env)
    real_start = env.registry.start_stage
    calls = []

    def start_stage(key, stage, **kw):
        calls.append(stage)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return real_start(key, stage, **kw)

    monkeypatch.setattr(env.registry, "start_stage", start_stage)

    cli._run_mip_encode_locked(ds, env.registry, 12.0, None)  # must not raise

    row = env.registry.get_stage(ds.dataset_key, "mip_encode")
    assert row["status"] == "failed" and "database is locked" in row["error_message"]


# --- set-aside copies: deleted only when a new ticket is accepted as done ------


def _aside_beside(env, monkeypatch):
    """A set-aside copy of an old `Decon/` for the dataset, found through the
    stale dirs `cli` asks for (the fixture datasets have no leaf dir)."""
    stale = env.tmp / "Decon"
    aside = env.tmp / "Decon.superseded-20261201T000000Z-4242"
    (aside / "DSR_decon").mkdir(parents=True)
    (aside / "DSR_decon" / "old.tif").write_bytes(b"old output")
    monkeypatch.setattr(cli, "stale_output_dirs_for", lambda ds, psf: [stale])
    return aside


def test_a_lost_ticket_with_complete_output_deletes_the_set_aside_copy(
    zarr_env, monkeypatch
):
    ds, dsr = _zarr_dataset(zarr_env)
    aside = _aside_beside(zarr_env, monkeypatch)

    _collect(zarr_env, ds)

    assert _stage(zarr_env, ds.dataset_key)["status"] == "done"
    assert not aside.exists()
    assert dsr.exists()


def test_a_lost_ticket_with_partial_output_keeps_the_copy_and_names_it(
    zarr_env, monkeypatch
):
    ds, dsr = _zarr_dataset(zarr_env)
    (dsr / "cell_C1_T002.tif").unlink()
    aside = _aside_beside(zarr_env, monkeypatch)

    _collect(zarr_env, ds)

    row = _stage(zarr_env, ds.dataset_key)
    assert row["status"] == "failed" and str(aside) in row["error_message"]
    assert (aside / "DSR_decon" / "old.tif").read_bytes() == b"old output"


def test_a_lost_ticket_whose_output_is_of_other_settings_keeps_the_copy(
    zarr_env, monkeypatch
):
    ds, _dsr = _zarr_dataset(zarr_env, match=False)
    aside = _aside_beside(zarr_env, monkeypatch)

    _collect(zarr_env, ds)

    assert (aside / "DSR_decon" / "old.tif").exists()
