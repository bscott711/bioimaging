"""Submit side of the deskew ticket: nothing is deleted before the ticket is
admitted, a ticket already in flight is never staged under or duplicated, and a
dataset's own exception is recorded (ROADMAP item 3: PL-01, PL-02, PL-05, PL-10,
PL-13, and the queue_dir leftover from item 1).

A real `StatusRegistry` (not `_FakeRegistry`) so a recorded error can be read back.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from opym import lanes
from opym.discovery import KIND_ZARR_PRECROPPED
from opym.registry import StatusRegistry

from backfill import pipeline
from backfill.tickets import find_inflight_ticket, ticket_in_flight
from test_decon_staging import _tiff_dataset, two_channel_store  # noqa: F401 (fixture)

OLD_PARAMS = "a0.02_o0.9_h0.8-1.0_d1"


class Env(SimpleNamespace):
    pass


def _registry(tmp_path, psf, *, status="done", ticket="old.json"):
    reg = StatusRegistry(tmp_path / "reg.sqlite3")
    reg.register_dataset(
        "k", root=str(tmp_path), leaf_dir=str(tmp_path), master_file="m"
    )
    if status == "done":
        reg.finish_stage("k", "deskew", status="done", ticket_path=ticket)
    else:
        reg.start_stage("k", "deskew", ticket_path=ticket)
    reg.set_decon_psf("k", str(psf.resolve()))
    reg.set_decon_params("k", OLD_PARAMS)
    reg.finish_stage("k", "mip_encode", status="done", output_path="/old/mip")
    return reg


def _fake_submit(env):
    def submit(**kw):
        env.submitted.append(kw)
        env.during.append(
            {
                "old_output_present": env.old_output.exists(),
                "aside": sorted(
                    p.name for p in env.old_output_parent.parent.glob("*.superseded-*")
                ),
            }
        )
        if env.submit_error:
            raise env.submit_error
        queue = kw["queue_dir"]
        queue.mkdir(parents=True, exist_ok=True)
        ticket = queue / f"DESKEW_new_{len(env.submitted)}.json"
        ticket.write_text(
            json.dumps({"dataDir": str(kw["input_target"]), "parameters": {}})
        )
        return ticket

    return submit


@pytest.fixture
def zarr_env(two_channel_store, monkeypatch):  # noqa: F811
    """A `done` zarr dataset whose decon params changed, with its old output on disk."""
    stores, _volumes, tmp_path = two_channel_store
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    stage = tmp_path / "decon_stage"
    old_output = stage / "Decon" / "DSR_decon" / "cell_001_C0_T000.tif"
    old_output.parent.mkdir(parents=True)
    old_output.write_bytes(b"old output")
    (stage / "Decon" / "Masks").mkdir()
    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=tmp_path,
        raw_dir=tmp_path,
        dataset_key="k",
        master_file=tmp_path / "raw.ome.tif",
        channel_zarr_paths=tuple(stores),
    )
    reg = _registry(tmp_path, psf)
    env = Env(
        tmp=tmp_path,
        psf=psf,
        ds=ds,
        reg=reg,
        stage=stage,
        old_output=old_output,
        old_output_parent=stage / "Decon",
        submitted=[],
        during=[],
        submit_error=None,
        submit=lambda: pipeline.submit_zarr_deskew_ticket(ds, reg),
    )
    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake_submit(env))
    yield env
    reg.close()


@pytest.fixture
def tiff_env(tmp_path, monkeypatch):
    ds, work = _tiff_dataset(tmp_path)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    old_output = work / "Decon" / "DSR_decon" / "old.tif"
    old_output.parent.mkdir(parents=True)
    old_output.write_bytes(b"old output")
    reg = _registry(tmp_path, psf)
    env = Env(
        tmp=tmp_path,
        psf=psf,
        ds=ds,
        reg=reg,
        work=work,
        old_output=old_output,
        old_output_parent=work / "Decon",
        submitted=[],
        during=[],
        submit_error=None,
        submit=lambda: pipeline.submit_deskew_ticket(ds, work, reg),
    )
    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake_submit(env))
    yield env
    reg.close()


@pytest.fixture(params=["zarr", "tiff"])
def any_env(request):
    return request.getfixturevalue(f"{request.param}_env")


def _superseded(env):
    return list(env.old_output_parent.parent.glob("*.superseded-*"))


@contextmanager
def _refused(*_a, **_k):
    yield False


# --- PL-01 -----------------------------------------------------------------


def test_admission_refused_after_the_precheck_changes_nothing_on_disk(
    any_env, monkeypatch
):
    """The pre-check passes, the locked check does not (another worker took the
    last slot). The old result and its `done` row must survive untouched."""
    monkeypatch.setattr(lanes, "backfill_admission", _refused)
    assert lanes.backfill_admission_open(None)

    assert any_env.submit() is None
    assert any_env.submitted == []
    assert any_env.old_output.read_bytes() == b"old output"
    assert any_env.old_output_parent.exists()
    assert _superseded(any_env) == []
    assert any_env.reg.get_stage("k", "deskew")["status"] == "done"


def test_a_failed_submit_puts_the_old_output_back_and_records_the_failure(any_env):
    any_env.submit_error = OSError("queue disk full")

    with pytest.raises(OSError, match="queue disk full"):
        any_env.submit()

    assert (
        any_env.during[0]["old_output_present"] is False
    )  # it WAS set aside for the write
    assert any_env.old_output.read_bytes() == b"old output"
    assert _superseded(any_env) == []
    row = any_env.reg.get_stage("k", "deskew")
    assert row["status"] == "failed" and "queue disk full" in row["error_message"]


def test_an_admitted_resubmit_replaces_the_old_output_after_recording(any_env):
    ticket = any_env.submit()

    assert ticket is not None and ticket.parent == lanes.backfill_queue_dir()
    # During the write the old output was aside (so PetaKit cannot reuse it) ...
    assert any_env.during[0]["old_output_present"] is False
    assert len(any_env.during[0]["aside"]) == 1
    # ... and afterwards it is gone for good, with no copy left.
    assert not any_env.old_output_parent.exists()
    assert _superseded(any_env) == []
    row = any_env.reg.get_stage("k", "deskew")
    assert row["status"] == "running" and row["ticket_path"] == str(ticket)
    assert any_env.reg.get_stage("k", "mip_encode")["status"] == "pending"
    assert any_env.reg.get_decon_params("k") == pipeline.decon_params_fingerprint()


def _leftover(env, name, *, age_s):
    leftover = env.old_output_parent.parent / name
    (leftover / "DSR_decon").mkdir(parents=True)
    (leftover / "DSR_decon" / "f.tif").write_bytes(b"leftover")
    when = time.time() - age_s
    os.utime(leftover, (when, when))
    return leftover


def test_a_crash_leftover_superseded_copy_is_swept(any_env):
    leftover = _leftover(any_env, "Decon.superseded-20260101T000000Z-1", age_s=2 * 3600)

    assert any_env.submit() is not None
    assert not leftover.exists()


def test_a_fresh_superseded_copy_of_another_process_is_not_swept(any_env):
    """Another process's aside copy that it may still have to restore."""
    fresh = _leftover(any_env, "Decon.superseded-20260101T000000Z-99", age_s=5)

    assert any_env.submit() is not None
    assert fresh.exists()
    assert not any_env.old_output_parent.exists()  # this caller's own copy is gone


def test_a_deskew_only_resubmit_clears_only_its_own_dsr_directory(
    zarr_env, monkeypatch
):
    monkeypatch.delenv("OPYM_DECON_PSF")
    dsr = zarr_env.stage / "DSR_nodecon"
    dsr.mkdir()
    (dsr / "x.tif").write_bytes(b"old deskew-only")

    assert zarr_env.submit() is not None
    assert not dsr.exists()
    assert zarr_env.old_output.exists(), (
        "deskew-only submit deleted an earlier Decon/ result"
    )


def test_symlinked_output_is_never_followed_or_moved(zarr_env, tmp_path):
    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "keep.tif").write_bytes(b"not ours")
    shutil.rmtree(zarr_env.stage / "Decon")
    (zarr_env.stage / "Decon").symlink_to(real, target_is_directory=True)

    zarr_env.submit()

    assert (real / "keep.tif").exists()
    assert (zarr_env.stage / "Decon").is_symlink()


# --- PL-02 -----------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["{n}", ".active_{n}", ".requeue_{n}"])
def test_a_running_ticket_with_other_settings_is_left_alone(zarr_env, spelling):
    queue = lanes.backfill_queue_dir()
    queue.mkdir(parents=True)
    running = queue / "DESKEW_running.json"
    (queue / spelling.format(n=running.name)).write_text("{}")
    zarr_env.reg.start_stage("k", "deskew", ticket_path=str(running))
    before = sorted(p.name for p in zarr_env.stage.iterdir())

    assert zarr_env.submit() == running

    assert zarr_env.submitted == []
    assert sorted(p.name for p in zarr_env.stage.iterdir()) == before  # no staging
    assert zarr_env.old_output.exists()
    assert zarr_env.reg.get_stage("k", "deskew")["status"] == "running"


def test_a_running_ticket_finished_but_uncollected_is_left_alone(zarr_env):
    jobs = lanes.jobs_dir()
    (jobs / "completed").mkdir(parents=True)
    ticket = jobs / "queue" / "DESKEW_done.json"
    (jobs / "completed" / ticket.name).write_text("{}")
    zarr_env.reg.start_stage("k", "deskew", ticket_path=str(ticket))

    assert zarr_env.submit() == ticket
    assert zarr_env.submitted == []


def test_a_lost_running_ticket_is_resubmitted(zarr_env):
    zarr_env.reg.start_stage(
        "k", "deskew", ticket_path=str(lanes.backfill_queue_dir() / "gone.json")
    )

    ticket = zarr_env.submit()

    assert ticket is not None and len(zarr_env.submitted) == 1
    assert zarr_env.reg.get_stage("k", "deskew")["ticket_path"] == str(ticket)


# --- PL-13 -----------------------------------------------------------------


def _unrecorded_ticket(data_dir, name="DESKEW_orphan.json", prefix="", params=None):
    queue = lanes.backfill_queue_dir()
    queue.mkdir(parents=True, exist_ok=True)
    (queue / f"{prefix}{name}").write_text(
        json.dumps(
            {"dataDir": str(data_dir), "parameters": params or {"psf_path": None}}
        )
    )
    return queue / name


@pytest.mark.parametrize("prefix", ["", ".active_", ".requeue_"])
def test_an_unrecorded_in_flight_ticket_is_adopted_not_duplicated(zarr_env, prefix):
    """A pass died after writing the ticket and before recording it: the row
    is still `done`, the ticket sits in the queue."""
    orphan = _unrecorded_ticket(zarr_env.stage, prefix=prefix)
    before = sorted(p.name for p in zarr_env.stage.iterdir())

    assert zarr_env.submit() == orphan

    assert zarr_env.submitted == []
    assert sorted(p.name for p in zarr_env.stage.iterdir()) == before  # not re-staged
    assert zarr_env.old_output.exists()
    row = zarr_env.reg.get_stage("k", "deskew")
    assert row["status"] == "running" and row["ticket_path"] == str(orphan)
    # recorded with what the ticket was made with (deskew-only), not the current
    # settings, so the next pass sees the mismatch
    assert zarr_env.reg.get_decon_psf("k") is None
    assert zarr_env.reg.get_stage("k", "mip_encode")["status"] == "pending"


def test_adopting_a_psf_map_ticket_records_its_psf_ref_not_channel_0s_psf(zarr_env):
    """A PSF-map ticket's `psf_path` is channel 0's mapped PSF; the dataset's
    recorded decon PSF must be its `psf_ref` (the `OPYM_DECON_PSF` file), or the
    next pass reads a provenance mismatch and re-submits it."""
    mapped = zarr_env.tmp / "psf_488.tif"
    orphan = _unrecorded_ticket(
        zarr_env.stage,
        params={"psf_path": str(mapped), "psf_ref": str(zarr_env.psf.resolve())},
    )

    assert zarr_env.submit() == orphan

    assert zarr_env.submitted == []
    assert zarr_env.reg.get_decon_psf("k") == str(zarr_env.psf.resolve())
    assert zarr_env.reg.get_decon_psf("k") != str(mapped)


def test_the_ticket_written_between_precheck_and_lock_is_adopted(zarr_env, monkeypatch):
    """A second worker's ticket appears after this one staged: the locked
    re-check still adopts it instead of writing a second."""
    real = pipeline.find_inflight_ticket
    calls = []

    def late(queue_dir, data_dir):
        calls.append(1)
        if len(calls) == 1:
            return None  # the unlocked look, before staging
        _unrecorded_ticket(data_dir)
        return real(queue_dir, data_dir)

    monkeypatch.setattr(pipeline, "find_inflight_ticket", late)

    assert zarr_env.submit().name == "DESKEW_orphan.json"
    assert zarr_env.submitted == []
    assert zarr_env.old_output.exists()  # nothing was set aside either


def test_adoption_on_the_tiff_path_matches_the_crop_working_dir(tiff_env):
    orphan = _unrecorded_ticket(tiff_env.work)

    assert tiff_env.submit() == orphan
    assert tiff_env.submitted == []
    assert tiff_env.old_output.exists()


def test_a_ticket_for_another_dataset_is_not_adopted(zarr_env, tmp_path):
    _unrecorded_ticket(tmp_path / "somewhere_else")
    assert zarr_env.submit() is not None
    assert len(zarr_env.submitted) == 1


# --- PL-05 -----------------------------------------------------------------


def test_tiff_deskew_only_resubmit_keeps_an_earlier_decon_result(tiff_env, monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF")
    dsr = tiff_env.work / "DSR_nodecon"
    dsr.mkdir()
    (dsr / "x.tif").write_bytes(b"old deskew-only")

    assert tiff_env.submit() is not None
    assert not dsr.exists()
    assert tiff_env.old_output.exists(), "deskew-only resubmit deleted Decon/"


def test_tiff_decon_without_a_row_refuses_over_an_existing_decon_dir(
    tiff_env, tmp_path
):
    reg = StatusRegistry(tmp_path / "other.sqlite3")  # no deskew row at all
    reg.register_dataset(
        "k", root=str(tmp_path), leaf_dir=str(tmp_path), master_file="m"
    )

    assert pipeline.submit_deskew_ticket(tiff_env.ds, tiff_env.work, reg) is None

    assert tiff_env.submitted == []
    assert tiff_env.old_output.read_bytes() == b"old output"
    row = reg.get_stage("k", "deskew")
    assert row["status"] == "failed" and "never submitted" in row["error_message"]
    reg.close()


def test_tiff_row_without_a_ticket_sets_the_old_output_aside(tiff_env):
    """Production has `done` rows with no `ticket_path` (predating the column)
    but with an `output_path`: that means the pipeline owns the output, so a
    retune sets it aside (it is not refused): the old `Decon/` is aside during
    the submit, never deleted before it, and discarded once the new ticket is
    recorded."""
    with tiff_env.reg._cursor() as cur:  # finish_stage cannot clear a ticket
        cur.execute(
            "UPDATE stage_status SET ticket_path=NULL, output_path='/old/deskew' "
            "WHERE stage='deskew'"
        )
    row = tiff_env.reg.get_stage("k", "deskew")
    assert row["status"] == "done" and not row["ticket_path"] and row["output_path"]

    assert tiff_env.submit() is not None

    assert len(tiff_env.submitted) == 1
    during = tiff_env.during[0]
    assert during["old_output_present"] is False
    assert len(during["aside"]) == 1, "old Decon/ was not set aside for the submit"
    assert tiff_env.reg.get_stage("k", "deskew")["status"] == "running"
    assert not tiff_env.old_output.exists()
    assert _superseded(tiff_env) == []  # discarded once the new ticket is recorded


def test_tiff_failed_row_without_paths_does_not_make_a_hand_run_decon_ours(
    tiff_env, tmp_path
):
    """A never-processed dataset whose first pass failed before submitting (a
    PSF-map error) has a `failed` deskew row with no ticket and no output path
    (`finish_stage` COALESCEs both): that row proves nothing about the
    hand-run `Decon/`, so it is refused, not set aside."""
    reg = StatusRegistry(tmp_path / "other.sqlite3")
    reg.register_dataset(
        "k", root=str(tmp_path), leaf_dir=str(tmp_path), master_file="m"
    )
    reg.finish_stage("k", "deskew", status="failed", error="psf map: unmapped channel")
    row = reg.get_stage("k", "deskew")
    assert not row["ticket_path"] and not row["output_path"]

    assert pipeline.submit_deskew_ticket(tiff_env.ds, tiff_env.work, reg) is None

    assert tiff_env.submitted == []
    assert tiff_env.old_output.read_bytes() == b"old output"
    assert _superseded(tiff_env) == []
    row = reg.get_stage("k", "deskew")
    assert row["status"] == "failed" and "never submitted" in row["error_message"]
    reg.close()


def test_tiff_decon_refusal_persists_on_the_next_pass(tiff_env, tmp_path):
    """The refusal's own `failed` row (it records no ticket) must not make the
    hand-run `Decon/` ours on the following pass."""
    reg = StatusRegistry(tmp_path / "other.sqlite3")
    reg.register_dataset(
        "k", root=str(tmp_path), leaf_dir=str(tmp_path), master_file="m"
    )

    for _ in range(2):
        assert pipeline.submit_deskew_ticket(tiff_env.ds, tiff_env.work, reg) is None

    assert tiff_env.submitted == []
    assert tiff_env.old_output.read_bytes() == b"old output"
    assert _superseded(tiff_env) == []
    row = reg.get_stage("k", "deskew")
    assert (
        row["consecutive_failures"] == 2 and "never submitted" in row["error_message"]
    )
    reg.close()


def test_the_blocked_flag_is_cleared_once_the_z_step_resolves(zarr_env):
    zarr_env.reg.finish_stage(
        "k",
        "deskew",
        status="failed",
        error=f"{pipeline.Z_STEP_GUARD_PREFIX}: no 'z' array",
    )
    zarr_env.reg.set_signal_flag("k", "blocked")

    assert zarr_env.submit() is not None

    assert zarr_env.reg.get_dataset("k")["signal_flag"] == "unknown"


def test_an_unblocked_flag_is_left_alone_by_a_submit(zarr_env):
    zarr_env.reg.set_signal_flag("k", "dud")

    assert zarr_env.submit() is not None

    assert zarr_env.reg.get_dataset("k")["signal_flag"] == "dud"


# --- PL-10 -----------------------------------------------------------------


def test_a_staging_exception_is_recorded_as_a_failed_deskew(zarr_env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("zarr chunk unreadable")

    monkeypatch.setattr(pipeline, "build_decon_staging_dir", boom)

    with pytest.raises(RuntimeError):
        zarr_env.submit()

    row = zarr_env.reg.get_stage("k", "deskew")
    assert row["status"] == "failed" and "zarr chunk unreadable" in row["error_message"]
    assert row["consecutive_failures"] == 1
    assert zarr_env.old_output.exists()  # and it cost the old result nothing


def test_the_worker_entry_point_records_and_does_not_raise(zarr_env, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "build_decon_staging_dir",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("bad")),
    )
    zarr_env.ds.root = zarr_env.tmp

    assert pipeline.process_zarr_precropped_dataset(zarr_env.ds, zarr_env.reg) is None
    assert zarr_env.reg.get_stage("k", "deskew")["status"] == "failed"


def test_a_missing_psf_is_a_config_error_and_is_not_recorded(
    zarr_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("OPYM_DECON_PSF", str(tmp_path / "no_such_psf.tif"))

    with pytest.raises(FileNotFoundError):
        zarr_env.submit()

    assert zarr_env.reg.get_stage("k", "deskew")["status"] == "done"  # untouched


def test_a_missing_psf_is_not_recorded_on_the_tiff_path_either(
    tiff_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("OPYM_DECON_PSF", str(tmp_path / "no_such_psf.tif"))

    with pytest.raises(FileNotFoundError):
        tiff_env.submit()

    assert tiff_env.reg.get_stage("k", "deskew")["status"] == "done"


# --- queue_dir (item 1 leftover) --------------------------------------------


def test_the_ticket_is_written_to_the_lane_admission_counts(
    any_env, monkeypatch, tmp_path
):
    other = tmp_path / "elsewhere" / "petakit_jobs"
    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(other))

    any_env.submit()

    assert (
        any_env.submitted[0]["queue_dir"]
        == lanes.backfill_queue_dir()
        == other / "queue"
    )


# --- backfill.tickets --------------------------------------------------------


def test_ticket_in_flight_follows_the_ticket_through_its_states(tmp_path):
    jobs = tmp_path / "jobs"
    for d in ("queue", "queue_live", "completed", "failed"):
        (jobs / d).mkdir(parents=True)
    ticket = jobs / "queue" / "T.json"
    assert not ticket_in_flight(ticket)  # lost
    ticket.write_text("{}")
    assert ticket_in_flight(ticket)
    ticket.rename(jobs / "queue" / ".active_T.json")
    assert ticket_in_flight(ticket)
    (jobs / "queue" / ".active_T.json").rename(jobs / "completed" / "T.json")
    assert not ticket_in_flight(ticket)  # finished, not in flight


def test_find_inflight_ticket_ignores_unreadable_partial_and_tmp_files(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (queue / "bad.json").write_text("{not json")
    (queue / "nokey.json").write_text("{}")
    (queue / ".DESKEW_x.json.tmp").write_text(json.dumps({"dataDir": str(data)}))
    assert find_inflight_ticket(queue, data) is None
    (queue / ".active_DESKEW_y.json").write_text(
        json.dumps({"dataDir": str(data / ".." / "data")})
    )
    assert find_inflight_ticket(queue, data) == queue / "DESKEW_y.json"


# --- PL-15 (settle parse) -----------------------------------------------------


def test_a_bad_settle_value_falls_back_to_the_default(monkeypatch, capsys):
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "fifteen")
    assert pipeline._zarr_settle_seconds() == pipeline.DEFAULT_SETTLE_S
    assert "OPYM_ZARR_SETTLE_SECONDS" in capsys.readouterr().out
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "2.5")
    assert pipeline._zarr_settle_seconds() == 2.5
