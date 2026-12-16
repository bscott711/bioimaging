"""Contract for `build_decon_staging_dir` -- the zarr-path decon input.

Deconvolution cannot read the symlink mirror: PetaKit5D's decon path has no
axis-order parameter and convolves the array exactly as stored, while the
mirror presents (z, y, x). This step rewrites the pixels into the
(ny, nx, nz) layout decon requires, which is also the layout the legacy
OME-TIFF path has always used and the layout the measured PSF matches.

Pure Python -- builds tiny fake OME-NGFF stores in tmp_path, no MATLAB, no
GPU, no real data.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import zarr

from opym.discovery import KIND_ZARR_PRECROPPED
from opym.registry import StatusRegistry
from opym.testing.stream import LOCK_NAME, MARKER_FORMAT, MARKER_NAME
from backfill.pipeline import (
    build_decon_staging_dir,
    build_zarr_pyramid_mirror,
    dsr_dir_name_for,
    dsr_output_dir,
    resolve_decon_psf,
)
from opym.utils import orient_zyx_for_decon_tiff


def _make_4d_store(path: Path, data: np.ndarray) -> Path:
    """Minimal stand-in for a pymmcore MDA store: pixels under `p0/`, with
    the multiscales metadata `_read_ome_zarr_dataset_path` reads."""
    root = zarr.open(str(path), mode="w")
    # `dimension_separator="/"` matches what the real pymmcore writer emits
    # (verified against a live store's .zarray), which is what makes each
    # timepoint a directory `p0/<t>/` -- the thing both this staging step and
    # `build_zarr_pyramid_mirror` use to tell a WRITTEN timepoint from one the
    # store merely declares. With `fill_value: 0`, an unwritten timepoint
    # would otherwise read back as silent zeros.
    arr = root.create_dataset(
        "p0",
        shape=data.shape,
        chunks=(1, 1) + data.shape[2:],
        dtype=data.dtype,
        dimension_separator="/",
    )
    arr[:] = data
    root.attrs["multiscales"] = [
        {
            "axes": [{"name": n} for n in "tzyx"],
            "datasets": [
                {
                    "path": "p0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [1, 1, 1, 1]}
                    ],
                }
            ],
        }
    ]
    return path


@pytest.fixture
def two_channel_store(tmp_path):
    """2 channels x 3 timepoints, with 3 distinct spatial extents so a wrong
    permutation cannot coincidentally pass."""
    nt, nz, ny_tilted, nx_coverslip = 3, 7, 5, 11
    stores, volumes = [], {}
    rng = np.random.default_rng(0)
    for c in range(2):
        data = rng.integers(
            0, 4000, size=(nt, nz, ny_tilted, nx_coverslip), dtype=np.uint16
        )
        p = _make_4d_store(tmp_path / f"cell_001_ch{c}.ome.zarr", data)
        stores.append(p)
        volumes[c] = data
    return tuple(stores), volumes, tmp_path


def test_staged_frames_are_oriented_for_decon(two_channel_store):
    stores, volumes, tmp_path = two_channel_store
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001"
    )

    staged = tifffile.imread(out / "cell_001_C0_T000.tif")
    assert np.array_equal(staged, orient_zyx_for_decon_tiff(volumes[0][0]))
    # (nz, ny, nx) on disk -> MATLAB readtiff gives (ny, nx, nz)
    assert staged.shape == (7, 11, 5)


def test_staged_names_match_the_channel_patterns_the_ticket_declares(two_channel_store):
    """`submit_zarr_deskew_ticket` declares `_C{i}_T` patterns for a time
    series; PetaKit5D matches them by substring against these filenames."""
    stores, _, tmp_path = two_channel_store
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001"
    )

    names = sorted(p.name for p in out.glob("*.tif"))
    assert names == [f"cell_001_C{c}_T{t:03d}.tif" for c in (0, 1) for t in range(3)]
    for c in (0, 1):
        assert sum(f"_C{c}_T" in n for n in names) == 3


def test_max_timepoints_caps_the_stage(two_channel_store):
    """OPYM_ZARR_MAX_TIMEPOINTS=1 must give a one-timepoint run, the fast
    validation loop."""
    stores, _, tmp_path = two_channel_store
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001", max_timepoints=1
    )
    assert sorted(p.name for p in out.glob("*.tif")) == [
        "cell_001_C0_T000.tif",
        "cell_001_C1_T000.tif",
    ]


def test_explicit_timepoints_stage_exactly_those_frames(two_channel_store):
    """Trial runs need a timepoint that is not the first N (e.g. T023 of a
    cell): `timepoints=` stages exactly the requested frames, named by their
    real index, and the pixels are the requested timepoint's -- not T000's."""
    stores, volumes, tmp_path = two_channel_store
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001", timepoints=[2]
    )
    assert sorted(p.name for p in out.glob("*.tif")) == [
        "cell_001_C0_T002.tif",
        "cell_001_C1_T002.tif",
    ]
    for c in range(2):
        got = tifffile.imread(out / f"cell_001_C{c}_T002.tif")
        np.testing.assert_array_equal(got, orient_zyx_for_decon_tiff(volumes[c][2]))
        assert not np.array_equal(
            got, orient_zyx_for_decon_tiff(volumes[c][0])
        )  # negative control


def test_explicit_timepoint_outside_the_store_raises(two_channel_store):
    """A trial silently staged on the wrong timepoint is worse than none."""
    stores, _, tmp_path = two_channel_store
    with pytest.raises(ValueError, match="not in the store"):
        build_decon_staging_dir(
            stores, tmp_path / "decon_stage", dataset_prefix="cell_001", timepoints=[99]
        )


def test_staging_is_idempotent_and_prunes_stale_frames(two_channel_store):
    """A rebuild clamped to fewer timepoints must remove the extra frames.

    Leaving them behind is the bug class that broke Cell_002's mip_encode:
    a stale frame still matches `_C{c}_T`, gets processed, and the
    per-channel counts diverge.
    """
    stores, _, tmp_path = two_channel_store
    staging = tmp_path / "decon_stage"

    build_decon_staging_dir(stores, staging, dataset_prefix="cell_001")
    assert len(list(staging.glob("*.tif"))) == 6
    mtimes = {p.name: p.stat().st_mtime_ns for p in staging.glob("*.tif")}

    build_decon_staging_dir(stores, staging, dataset_prefix="cell_001")
    assert {p.name: p.stat().st_mtime_ns for p in staging.glob("*.tif")} == mtimes, (
        "an unchanged frame must not be rewritten"
    )

    build_decon_staging_dir(
        stores, staging, dataset_prefix="cell_001", max_timepoints=1
    )
    assert len(list(staging.glob("*.tif"))) == 2
    assert not (staging / "cell_001_C0_T002.tif").exists()


def test_declared_but_unwritten_timepoints_are_skipped(tmp_path):
    """An aborted acquisition declares more timepoints than it wrote.

    Real example: stores declaring 100 while holding 29-80, with the two
    channels disagreeing. Because `fill_value` is 0, staging such a timepoint
    would silently produce an all-zero frame that still matches `_C{c}_T` and
    gets deconvolved and deskewed like real data.
    """
    data = np.ones((4, 7, 5, 11), dtype=np.uint16)
    store = _make_4d_store(tmp_path / "aborted.ome.zarr", data)
    # Simulate the abort: drop the chunk directories for the last two
    # timepoints while leaving the declared shape at 4.
    import shutil

    for t in (2, 3):
        shutil.rmtree(store / "p0" / str(t))

    out = build_decon_staging_dir(
        (store,), tmp_path / "decon_stage", dataset_prefix="ab"
    )
    assert sorted(p.name for p in out.glob("*.tif")) == [
        "ab_C0_T000.tif",
        "ab_C0_T001.tif",
    ]


def test_only_one_real_timepoint_uses_single_timepoint_naming(tmp_path):
    """Regression for a real failure (`.../20260710-YG_PSF/bead_004`): a
    store DECLARES more than one timepoint but only ever wrote one real
    chunk (an acquisition aborted after its very first timepoint). The
    naming decision here must agree with `dataset_timepoints()` (which
    counts real chunks the same way and returns 1 for this store), or the
    caller submits a deskew ticket with the single-timepoint
    `channel_patterns` (`<name>.ome`) while this function actually staged
    `<prefix>_C0_T000.tif` -- a pattern mismatch that made PetaKit5D's
    `getImageSize('')` die with "Index exceeds array bounds" on the real
    dataset. `test_max_timepoints_caps_the_stage` above is the opposite
    case (genuinely multi-timepoint, just capped for a fast test run) and
    must keep multi-style naming -- this asserts the two are told apart by
    the real written-chunk count, not by whichever count happens to be
    small.
    """
    data = np.ones((2, 7, 5, 11), dtype=np.uint16)
    store = _make_4d_store(tmp_path / "bead_004_GFP_488.ome.zarr", data)
    import shutil

    shutil.rmtree(store / "p0" / "1")  # only T000 was ever really written

    out = build_decon_staging_dir(
        (store,), tmp_path / "decon_stage", dataset_prefix="bead_004"
    )
    assert [p.name for p in out.glob("*.tif")] == ["bead_004_GFP_488.ome.tif"]


def test_zarr_mirror_only_one_real_timepoint_uses_single_timepoint_naming(tmp_path):
    """`build_zarr_pyramid_mirror` (the old deskew-only counterpart, no longer
    used by the backfill since 2026-11-05 but kept in the library) has the identical naming decision and the identical bug potential --
    same fix, same reasoning as
    `test_only_one_real_timepoint_uses_single_timepoint_naming` above.
    """
    data = np.ones((2, 7, 5, 11), dtype=np.uint16)
    store = _make_4d_store(tmp_path / "bead_004_GFP_488.ome.zarr", data)
    import shutil

    shutil.rmtree(store / "p0" / "1")

    out = build_zarr_pyramid_mirror(
        (store,), tmp_path / "zarr_mirror", dataset_prefix="bead_004"
    )
    assert [p.name for p in out.iterdir()] == ["bead_004_GFP_488.ome.zarr"]


def test_single_timepoint_keeps_the_ome_bearing_store_name(tmp_path):
    """`_run_mip_encode`'s poster branch matches PetaKit5D's MIP output
    against the store name minus only `.zarr` -- so the `.ome` component
    must survive into the staged filename."""
    data = np.zeros((1, 7, 5, 11), dtype=np.uint16)
    store = _make_4d_store(tmp_path / "cell_003_GFP_488.ome.zarr", data)
    out = build_decon_staging_dir((store,), tmp_path / "decon_stage")
    assert [p.name for p in out.glob("*.tif")] == ["cell_003_GFP_488.ome.tif"]


def test_no_tmp_files_survive(two_channel_store):
    """Frames are written to `.tmp` then renamed -- a surviving partial file
    would be handed straight back by the skip-if-present check and poison
    every retry."""
    stores, _, tmp_path = two_channel_store
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001"
    )
    assert list(out.glob("*.tmp")) == []


# --------------------------------------------------------------------------
# Decon switch / output naming
# --------------------------------------------------------------------------


def test_decon_is_off_by_default(monkeypatch):
    monkeypatch.delenv("OPYM_DECON_PSF", raising=False)
    assert resolve_decon_psf() is None
    assert dsr_dir_name_for(None) == "DSR_nodecon"


def test_decon_psf_enables_a_separate_output_dir(monkeypatch, tmp_path):
    psf = tmp_path / "psf.tif"
    psf.touch()
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    assert resolve_decon_psf() == psf.resolve()
    assert dsr_dir_name_for(psf) == "DSR_decon"
    assert dsr_dir_name_for(psf) != dsr_dir_name_for(None), (
        "deconvolved output must never overwrite the no-decon archive"
    )


def test_a_missing_psf_raises_rather_than_silently_skipping_decon(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OPYM_DECON_PSF", str(tmp_path / "absent.tif"))
    with pytest.raises(FileNotFoundError):
        resolve_decon_psf()


def test_decon_dsr_output_nests_under_decon(tmp_path):
    """PetaKit5D writes DSR inside whatever it gets as `dataDir`, and when
    decon runs the deskew step is handed `<dataDir>/Decon` instead -- so the
    DSR result is one level deeper. Confirmed against a real completed job;
    reading the shallow path is the "No MIP TIFFs found" failure all over again.
    """
    data_dir = tmp_path / "decon_stage"
    psf = tmp_path / "psf.tif"
    psf.touch()
    assert dsr_output_dir(data_dir, None) == data_dir / "DSR_nodecon"
    assert dsr_output_dir(data_dir, psf) == data_dir / "Decon" / "DSR_decon"


def test_reaper_keeps_the_dsr_output(tmp_path, monkeypatch):
    """`_reap_decon_intermediates` used to rmtree `Decon/` wholesale -- but
    PetaKit5D nests the final DSR result INSIDE it, at `Decon/DSR_decon`
    (run_petakit_server.m sets current_input_dir = <dataDir>/Decon before the
    deskew step). So the cleanup deleted the one output it exists to keep,
    on every decon-enabled dataset.
    """
    from backfill import cli

    leaf = tmp_path / "Cell_001"
    stage = leaf / "decon_stage"
    decon = stage / "Decon"
    dsr = decon / "DSR_decon"
    dsr.mkdir(parents=True)
    (decon / "psfgen").mkdir()
    (decon / "psfgen" / "psf_omw.tif").write_bytes(b"psf")
    (decon / "Cell_001_C0_T000.tif").write_bytes(b"decon frame")  # intermediate
    (dsr / "Cell_001_C0_T000.tif").write_bytes(b"final DSR")  # the output
    (stage / "Cell_001_C0_T000.tif").write_bytes(b"staged input")  # intermediate

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"x")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.delenv("OPYM_KEEP_DECON_INTERMEDIATES", raising=False)

    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=leaf,
        dataset_key="k",
        master_file=leaf / "raw.ome.tif",
        channel_zarr_paths=[],
    )
    cli._reap_decon_intermediates(ds)

    assert (dsr / "Cell_001_C0_T000.tif").exists(), "final DSR output was deleted"
    assert not (decon / "Cell_001_C0_T000.tif").exists(), "decon intermediate kept"
    assert not (stage / "Cell_001_C0_T000.tif").exists(), "staged input kept"
    assert (leaf / "decon_qc" / "psf_omw.tif").exists(), "psfgen QC not preserved"


# --------------------------------------------------------------------------
# Re-run safety: stale output must not survive a configuration change
# --------------------------------------------------------------------------


class _FakeRegistry(StatusRegistry):
    """`opym.registry.StatusRegistry` with dict rows instead of sqlite.

    A subclass, not a look-alike: `is_stage_done` is the real method, a method the
    fake does not override reaches for the sqlite connection this never opens and fails
    loudly (so a new accessor on the provenance/submit path cannot be silently missed),
    and `test_fake_registry_signatures_match_the_real_one` pins every override's signature.
    """

    def __init__(self, rows=None):  # no super().__init__(): no sqlite file
        self.rows = rows or {}
        # The real `all_datasets()` selects * from datasets, so every row it
        # returns carries its own key. Mirror that rather than making each
        # test repeat it.
        for key, row in self.rows.items():
            row.setdefault("dataset_key", key)
        self.started = []

    def _row(self, dataset_key):
        return self.rows.setdefault(dataset_key, {"dataset_key": dataset_key})

    def get_stage(self, dataset_key, stage):
        return self._row(dataset_key).get(f"stage:{stage}")

    def get_decon_psf(self, dataset_key):
        return self._row(dataset_key).get("decon_psf")

    def get_decon_params(self, dataset_key):
        return self._row(dataset_key).get("decon_params")

    def set_decon_psf(self, dataset_key, psf_path):
        self._row(dataset_key)["decon_psf"] = psf_path

    def set_decon_params(self, dataset_key, params_fingerprint):
        self._row(dataset_key)["decon_params"] = params_fingerprint

    def register_dataset(self, dataset_key, **kw):
        self._row(dataset_key).update(kw)

    def set_triage(self, dataset_key, **kw):
        self._row(dataset_key)["triage"] = kw

    def start_stage(self, dataset_key, stage, *, ticket_path=None):
        self._row(dataset_key)[f"stage:{stage}"] = {
            "status": "running",
            "ticket_path": ticket_path,
        }
        self.started.append((dataset_key, stage))

    def finish_stage(
        self,
        dataset_key,
        stage,
        *,
        status,
        output_path=None,
        ticket_path=None,
        error=None,
    ):
        self._row(dataset_key)[f"stage:{stage}"] = {
            "status": status,
            "ticket_path": ticket_path,
            "output_path": output_path,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error_message": error,
        }

    def reset_stage(self, dataset_key, stage):
        row = self.get_stage(dataset_key, stage)
        if row:
            row["status"] = "pending"

    def all_datasets(self):
        return list(self.rows.values())


def test_fake_registry_signatures_match_the_real_one():
    """Each override takes only parameters the real method has, under the same names
    (a **kwargs catch-all is fine); a renamed or dropped real parameter fails here."""
    import inspect

    for name, fake in vars(_FakeRegistry).items():
        if name.startswith("_") or not callable(fake):
            continue
        real = getattr(StatusRegistry, name, None)
        assert real is not None, (
            f"_FakeRegistry.{name} does not exist on StatusRegistry"
        )
        real_names = set(inspect.signature(real).parameters)
        fake_names = {
            n
            for n, p in inspect.signature(fake).parameters.items()
            if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        }
        assert fake_names <= real_names, (
            f"{name}: fake takes {fake_names - real_names} the real one lacks"
        )


def test_a_parameter_retune_clears_decon_output_from_the_previous_settings(
    two_channel_store, monkeypatch, capsys
):
    """Regression for the 2026-09-21 failure.

    Locking in the `super4` OMW parameters made `decon_provenance_matches`
    (correctly) reject 13 already-`done` datasets, so they re-submitted. But
    the stale-output cleanup was gated on `status == "failed"`, and these rows
    were `done` -- so the previous run's `Decon/` stayed on disk. Two separate
    ways that bites, both of which this asserts against:

    * `Decon/Masks/<fsname>_eroded.zarr` survives the intermediate reaper, and
      its existence sends XR_RLdeconFrame3D.m:244 into `rmdirs`, which is not a
      function anywhere in the vendored PetaKit5D. All 13 died there.
    * Even with that shimmed, PetaKit5D skips any decon frame whose output
      already exists, so the old-alpha pixels would have been reused and then
      stamped with the NEW provenance fingerprint -- silently wrong data
      reporting itself correct.
    """
    from backfill import pipeline

    stores, _volumes, tmp_path = two_channel_store
    leaf = tmp_path
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)

    submitted = {}

    def _fake_submit(**kw):
        submitted.update(kw)
        ticket = tmp_path / "ticket.json"
        ticket.write_text("{}")
        return ticket

    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake_submit)

    # Output from the PREVIOUS run, at the old parameters.
    data_dir = tmp_path / "decon_stage"
    decon = data_dir / "Decon"
    (decon / "Masks").mkdir(parents=True)
    (decon / "Masks" / "cell_001_C0_T000_eroded.zarr").mkdir()
    (decon / "DSR_decon").mkdir()
    (decon / "DSR_decon" / "cell_001_C0_T000.tif").write_bytes(b"old alpha=0.02 output")
    (decon / "cell_001_C0_T000.tif").write_bytes(b"old decon intermediate")

    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=leaf,
        raw_dir=leaf,
        dataset_key="k",
        master_file=leaf / "raw.ome.tif",
        channel_zarr_paths=tuple(stores),
    )
    registry = _FakeRegistry(
        {
            "k": {
                "dataset_key": "k",
                "stage:deskew": {"status": "done", "ticket_path": "old.json"},
                "decon_psf": str(psf.resolve()),
                "decon_params": "a0.02_o0.9_h0.8-1.0_d1",  # the OLD settings
            }
        }
    )

    ticket = pipeline.submit_zarr_deskew_ticket(ds, registry)

    assert ticket is not None, "a parameter change must re-submit, not skip"
    assert not decon.exists(), (
        "Decon/ from the previous parameter set survived -- the eroded mask "
        "crashes the re-run in rmdirs, and any surviving decon frame is "
        "silently reused instead of recomputed"
    )
    assert submitted["wiener_alpha"] == pipeline.DECON_WIENER_ALPHA
    assert registry.get_decon_params("k") == pipeline.decon_params_fingerprint()


def test_legacy_decon_output_is_grandfathered_unless_opted_in(monkeypatch, tmp_path):
    """A NULL `decon_params` means "deconvolved before the fingerprint column
    existed", not "made with the wrong settings we can prove".

    Reading it as stale re-submits the entire legacy corpus (65 datasets as of
    2026-09-21) the instant the backfill restarts. Held by default; opt in with
    OPYM_DECON_REPROCESS_LEGACY=1.
    """
    from backfill import pipeline

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    registry = _FakeRegistry(
        {
            "legacy": {"decon_psf": str(psf), "decon_params": None},
            "current": {
                "decon_psf": str(psf),
                "decon_params": pipeline.decon_params_fingerprint(),
            },
            "retuned": {
                "decon_psf": str(psf),
                "decon_params": "a0.02_o0.9_h0.8-1.0_d1",
            },
            "other-psf": {"decon_psf": "/some/other.tif", "decon_params": None},
        }
    )

    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    assert pipeline.decon_provenance_matches(registry, "legacy", psf) is True
    assert pipeline.decon_provenance_matches(registry, "current", psf) is True
    assert pipeline.decon_provenance_matches(registry, "retuned", psf) is False, (
        "a known, differing fingerprint is a real mismatch and must still re-run"
    )
    assert pipeline.decon_provenance_matches(registry, "other-psf", psf) is False, (
        "grandfathering must not reach across a PSF change"
    )

    monkeypatch.setenv("OPYM_DECON_REPROCESS_LEGACY", "1")
    assert pipeline.decon_provenance_matches(registry, "legacy", psf) is False
    assert pipeline.decon_provenance_matches(registry, "current", psf) is True


def test_grandfathered_datasets_are_reported_not_silent(monkeypatch, tmp_path, capsys):
    """The whole point of the fingerprint was to stop a parameter change
    looking like a no-op. Holding a cohort back reintroduces exactly that, so
    it has to be said out loud once per pass.
    """
    from backfill import pipeline

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    done = {"status": "done", "ticket_path": "t.json"}
    registry = _FakeRegistry(
        {
            "a": {"decon_psf": str(psf), "decon_params": None, "stage:deskew": done},
            "b": {"decon_psf": str(psf), "decon_params": None, "stage:deskew": done},
            "c": {
                "decon_psf": str(psf),
                "decon_params": pipeline.decon_params_fingerprint(),
                "stage:deskew": done,
            },
            "d": {"decon_psf": None, "decon_params": None},  # never deconvolved
            # NULL fingerprint but no finished deskew: nothing is being held
            # back here, so counting it overstates the exemption (539 vs 65 on
            # the real registry).
            "e": {
                "decon_psf": str(psf),
                "decon_params": None,
                "stage:deskew": {"status": "failed", "ticket_path": "t.json"},
            },
            "f": {"decon_psf": str(psf), "decon_params": None},  # no deskew row at all
        }
    )

    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    assert pipeline.log_grandfathered_decon_datasets(registry, psf) == 2
    assert "2 dataset(s)" in capsys.readouterr().out

    monkeypatch.setenv("OPYM_DECON_REPROCESS_LEGACY", "1")
    assert pipeline.log_grandfathered_decon_datasets(registry, psf) == 0
    assert pipeline.log_grandfathered_decon_datasets(registry, None) == 0


def _tiff_dataset(tmp_path):
    """A legacy OME-TIFF dataset whose crop stage already ran, so
    `resolve_deskew_working_dir` resolves to the master-stem directory."""
    leaf = tmp_path / "Cell_1"
    leaf.mkdir()
    master = leaf / "cell_MMStack_Pos0.ome.tif"
    master.write_bytes(b"raw")
    work = leaf / "cell_MMStack_Pos0"
    work.mkdir()
    (work / "cell_MMStack_Pos0_C0_T000.tif").write_bytes(b"cropped frame")
    return (
        SimpleNamespace(
            kind="tiff",
            leaf_dir=leaf,
            raw_dir=leaf,
            dataset_key="k",
            master_file=master,
            channel_zarr_paths=(),
        ),
        work,
    )


def test_tiff_path_does_not_delete_decon_output_it_never_created(tmp_path, monkeypatch):
    """The crop stage's working dir is also where the older manual `opym` CLI
    wrote its own `Decon/`. With no registry row there is nothing to say that
    output came from this pipeline, so it is not ours to remove -- the
    stale-output cleanup must stay out of a dataset the backfill has never
    submitted for.
    """
    from backfill import pipeline

    ds, work = _tiff_dataset(tmp_path)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setattr(
        pipeline, "submit_remote_deskew_job", lambda **kw: tmp_path / "ticket.json"
    )
    (tmp_path / "ticket.json").write_text("{}")

    hand_run = work / "Decon"
    hand_run.mkdir()
    (hand_run / "precious.tif").write_bytes(b"hand-run result")

    registry = _FakeRegistry({"k": {"dataset_key": "k"}})  # no deskew row at all
    pipeline.submit_deskew_ticket(ds, work, registry)

    assert (hand_run / "precious.tif").exists(), (
        "deleted Decon/ output that this pipeline never produced"
    )


def test_tiff_path_clears_its_own_stale_output_on_a_retune(tmp_path, monkeypatch):
    """Counterpart to the test above: once a registry row exists, the output
    IS this pipeline's, and a provenance mismatch must clear it -- the same
    `done`-row retune case that broke the zarr path on 2026-09-21.
    """
    from backfill import pipeline

    ds, work = _tiff_dataset(tmp_path)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setattr(
        pipeline, "submit_remote_deskew_job", lambda **kw: tmp_path / "ticket.json"
    )
    (tmp_path / "ticket.json").write_text("{}")

    stale = work / "Decon"
    (stale / "Masks").mkdir(parents=True)
    (stale / "Masks" / "cell_MMStack_Pos0_C0_T000_eroded.zarr").mkdir()
    (stale / "old.tif").write_bytes(b"old alpha")

    registry = _FakeRegistry(
        {
            "k": {
                "dataset_key": "k",
                "stage:deskew": {"status": "done", "ticket_path": "old.json"},
                "decon_psf": str(psf.resolve()),
                "decon_params": "a0.02_o0.9_h0.8-1.0_d1",
            }
        }
    )
    pipeline.submit_deskew_ticket(ds, work, registry)

    assert not stale.exists(), "stale Decon/ survived a parameter retune"


# --- priority lanes: backfill admission (opym.lanes) ----------------------


def _resubmission_scenario(two_channel_store, monkeypatch):
    """A `done` dataset whose decon params changed, so the next pass would
    clean its old output and submit (see the test above)."""
    from backfill import pipeline

    stores, _volumes, tmp_path = two_channel_store
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    submitted = []

    def _fake_submit(**kw):
        submitted.append(kw)
        ticket = tmp_path / "ticket.json"
        ticket.write_text("{}")
        return ticket

    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake_submit)
    old_output = (
        tmp_path / "decon_stage" / "Decon" / "DSR_decon" / "cell_001_C0_T000.tif"
    )
    old_output.parent.mkdir(parents=True)
    old_output.write_bytes(b"old output")
    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=tmp_path,
        raw_dir=tmp_path,
        dataset_key="k",
        master_file=tmp_path / "raw.ome.tif",
        channel_zarr_paths=tuple(stores),
    )
    registry = _FakeRegistry(
        {
            "k": {
                "dataset_key": "k",
                "stage:deskew": {"status": "done", "ticket_path": "old.json"},
                "decon_psf": str(psf.resolve()),
                "decon_params": "a0.02_o0.9_h0.8-1.0_d1",
            }
        }
    )
    return pipeline, ds, registry, submitted, old_output


def test_zarr_submit_is_deferred_during_a_live_lease_before_any_cleanup(
    two_channel_store, monkeypatch
):
    from opym import lanes

    pipeline, ds, registry, submitted, old_output = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    lanes.write_lease(["live-session"])

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    # Deferral happens before the stale-output cleanup, so a dataset waiting out
    # a live acquisition doesn't lose its old output with nothing queued.
    assert old_output.exists()
    assert registry.get_stage("k", "deskew")["status"] == "done"


def test_zarr_submit_is_deferred_at_the_inflight_cap(two_channel_store, monkeypatch):
    from opym import lanes

    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    monkeypatch.setenv("OPYM_BACKFILL_MAX_INFLIGHT", "1")
    lanes.backfill_queue_dir().mkdir(parents=True)
    (lanes.backfill_queue_dir() / ".active_other.json").write_text("{}")

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []


def test_zarr_submit_proceeds_under_the_inflight_cap(two_channel_store, monkeypatch):
    from opym import lanes

    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    monkeypatch.setenv("OPYM_BACKFILL_MAX_INFLIGHT", "2")
    lanes.backfill_queue_dir().mkdir(parents=True)
    (lanes.backfill_queue_dir() / "other.json").write_text("{}")

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None
    assert len(submitted) == 1


def test_backfill_tickets_use_the_shared_decon_config(two_channel_store, monkeypatch):
    """Both lanes build tickets from opym.decon_config.deskew_decon_kwargs, so
    live and batch output can't drift apart. Pins the 2026-09-24 switch to
    linear DSR interpolation (cubic took 13.6 s/frame on CPU) and that the
    super4 decon parameters are unchanged by the move."""
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None
    kw = submitted[0]
    assert kw["interp_method"] == "linear"
    assert kw["xy_pixel_size"] == 0.136
    assert kw["dsr_dir_name"] == "DSR_decon"
    assert (kw["wiener_alpha"], kw["otf_cum_thresh"], kw["hann_win_bounds"]) == (
        0.20,
        0.90,
        [0.4, 1.0],
    )
    assert (kw["damp_factor"], kw["edge_erosion"], kw["gpu_decon"]) == (2, 3, True)
    assert pipeline.decon_params_fingerprint() == "a0.2_o0.9_h0.4-1.0_d2"


# --- hand-off from the live lane (opym.stream.live) -----------------------


def _live_output(tmp_path, psf, state, frames, **overrides):
    """What the live lane leaves in the dataset's DSR dir."""
    import json as _json
    import time as _time

    from backfill import pipeline

    dsr = tmp_path / "decon_stage" / "Decon" / "DSR_decon"
    dsr.mkdir(parents=True, exist_ok=True)
    for c, t in frames:
        (dsr / f"cell_001_C{c}_T{t:03d}.tif").write_bytes(b"live dsr")
    status = {
        "state": state,
        "updated_at": _time.time(),
        "decon_psf": str(psf.resolve()),
        "decon_params": pipeline.decon_params_fingerprint(),
        **overrides,
    }
    (dsr / ".live_status.json").write_text(_json.dumps(status))
    return dsr


ALL_FRAMES = [(c, t) for c in range(2) for t in range(3)]


def test_complete_live_output_marks_deskew_done_without_a_ticket(
    two_channel_store, monkeypatch
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    dsr = _live_output(tmp_path, tmp_path / "psf.tif", "complete", ALL_FRAMES)

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    row = registry.get_stage("k", "deskew")
    assert row["status"] == "done" and row["output_path"] == str(dsr)
    assert registry.get_decon_params("k") == pipeline.decon_params_fingerprint()
    assert (dsr / "cell_001_C1_T002.tif").exists()  # live output kept


def test_running_live_lane_defers_the_batch(two_channel_store, monkeypatch):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    _live_output(tmp_path, tmp_path / "psf.tif", "running", ALL_FRAMES[:2])

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    assert registry.get_decon_params("k") != pipeline.decon_params_fingerprint()


@pytest.mark.parametrize(
    "state, frames, overrides",
    [
        ("complete", ALL_FRAMES[:-1], {}),  # a frame missing
        ("failed", ALL_FRAMES, {}),
        ("running", ALL_FRAMES[:2], {"updated_at": 0}),  # stale: receiver died
        ("complete", ALL_FRAMES, {"decon_params": "a0.02_o0.9_h0.8-1.0_d1"}),
    ],
)
def test_unusable_live_output_falls_back_to_batch(
    two_channel_store, monkeypatch, state, frames, overrides
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    dsr = _live_output(tmp_path, tmp_path / "psf.tif", state, frames, **overrides)

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None
    assert len(submitted) == 1
    assert not dsr.exists(), "the batch path's cleanup removes the partial live output"


def _live_processed_store(ds, n_t, n_c, done_t):
    """What the one-format live lane leaves: a processed OME-Zarr under the
    dataset's viewer/ (no DSR TIFFs), progress listing `done_t`."""
    from opym import ome_zarr_writer as w
    from opym.stream.live import live_viewer_store

    store = live_viewer_store(ds.leaf_dir)
    w.create_processed_store(store, n_t=n_t, n_c=n_c, shape_zyx=(4, 8, 8))
    done = [[t, c] for t in done_t for c in range(n_c)]
    w.write_progress(store, n_t=n_t, n_c=n_c, done=done, state="complete")
    return store


def test_complete_live_processed_store_marks_deskew_done(
    two_channel_store, monkeypatch
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    _live_output(tmp_path, tmp_path / "psf.tif", "complete", [])  # status, no TIFFs
    store = _live_processed_store(ds, n_t=3, n_c=2, done_t=range(3))

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    row = registry.get_stage("k", "deskew")
    assert row["status"] == "done" and row["output_path"] == str(store)
    assert pipeline.processed_store_for(ds) == store


def test_incomplete_live_processed_store_falls_back_to_batch(
    two_channel_store, monkeypatch
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    _live_output(tmp_path, tmp_path / "psf.tif", "complete", [])
    _live_processed_store(ds, n_t=3, n_c=2, done_t=range(2))  # T=2 never landed

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None
    assert len(submitted) == 1


def test_mip_encode_builds_movies_from_the_processed_store(
    two_channel_store, monkeypatch
):
    """No MIP TIFFs in the one-format pipeline: movies come from the store's
    MIP series, and the viewer export is skipped (the store is the export)."""
    import zarr

    from backfill import cli

    pipeline, ds, registry, _submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    store = _live_processed_store(ds, n_t=3, n_c=2, done_t=range(3))
    registry.finish_stage("k", "deskew", status="done", output_path=str(store))
    mip = zarr.open(str(store / "1" / "0"), mode="r+")
    mip[:] = np.arange(3 * 2 * 8 * 8, dtype=np.uint16).reshape(mip.shape)
    exported = []
    monkeypatch.setattr(cli, "_export_for_viewers", lambda *a: exported.append(a))

    cli._run_mip_encode(ds, registry, mip_fps=4)

    movies = pipeline.resolve_output_base(ds.leaf_dir) / "mip_movies"
    names = sorted(p.name for p in movies.iterdir())
    assert (
        f"{ds.leaf_dir.name}_C0.webm" in names
        and f"{ds.leaf_dir.name}_composite.webm" in names
    )
    assert registry.get_stage("k", "mip_encode")["status"] == "done"
    assert registry._row("k")["triage"]["actual_timepoints"] == 3
    assert exported == []


def test_mip_encode_ignores_a_stale_live_store_when_batch_deskew_made_the_result(
    two_channel_store, monkeypatch
):
    """2026-10-24: the stream got 0 of 100 timepoints, so its viewer store was
    empty; the SSH backfill brought the run in whole and batch deskew wrote
    DSR TIFFs. mip_encode read the empty store ("No complete timepoints") and
    the card stayed blank. The recorded deskew output decides which to use."""
    from backfill import cli

    pipeline, ds, registry, _submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _live_processed_store(ds, n_t=3, n_c=2, done_t=[])  # the stream's empty store
    dsr = cli._dsr_dir_for(ds)
    registry.finish_stage("k", "deskew", status="done", output_path=str(dsr))
    built, exported = [], []
    monkeypatch.setattr(
        cli, "build_mip_movies_for_dataset", lambda d, *a, **k: built.append(d)
    )
    monkeypatch.setattr(
        cli, "find_mip_files", lambda d: {"C0": [1, 2, 3], "C1": [1, 2, 3]}
    )
    monkeypatch.setattr(cli, "_reap_decon_intermediates", lambda ds: None)
    monkeypatch.setattr(cli, "_export_for_viewers", lambda *a: exported.append(a))

    cli._run_mip_encode(ds, registry, mip_fps=4)

    row = registry.get_stage("k", "mip_encode")
    assert row["status"] == "done", row
    assert built == [dsr]
    assert exported and exported[0][1] == dsr, (
        "the viewer export rebuilds the store from the DSR"
    )
    assert registry._row("k")["triage"]["actual_timepoints"] == 3


def _deskewed_with_current_settings(registry, pipeline, psf, finished_at):
    row = registry._row("k")
    row["decon_psf"] = str(psf.resolve())
    row["decon_params"] = pipeline.decon_params_fingerprint()
    row["stage:deskew"] = {
        "status": "done",
        "ticket_path": "old.json",
        "finished_at": finished_at,
    }
    row["stage:mip_encode"] = {"status": "done"}


def _mark_backfilled(store, finished_at):
    (Path(store) / MARKER_NAME).write_text(
        json.dumps(
            {"format": MARKER_FORMAT, "state": "complete", "finished_at": finished_at}
        )
    )


def test_a_store_completed_by_the_backfill_after_deskew_is_reprocessed(
    two_channel_store, monkeypatch
):
    """2026-10-24: the backfill added the live stream's missing timepoint to 5
    runs in place; their deskew was 'done' from the stream's copy, so nothing
    reprocessed them and the dashboard kept the stream's count."""
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    _deskewed_with_current_settings(
        registry, pipeline, tmp_path / "psf.tif", "2026-10-23T20:11:56+00:00"
    )
    _mark_backfilled(ds.channel_zarr_paths[0], time.time())

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None
    assert len(submitted) == 1
    assert registry.get_stage("k", "mip_encode")["status"] == "pending"


def test_a_store_backfilled_before_its_deskew_is_left_alone(
    two_channel_store, monkeypatch
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    _deskewed_with_current_settings(
        registry, pipeline, tmp_path / "psf.tif", datetime.now(timezone.utc).isoformat()
    )
    _mark_backfilled(ds.channel_zarr_paths[0], time.time() - 3600)

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    assert registry.get_stage("k", "mip_encode")["status"] == "done"


# ---- a store that is still being transferred must not be staged -------------------------
# 2026-10-14: every root-level Cell_0xx dataset was staged while Globus was still copying
# it. Chunks that had not landed read back as fill_value 0, so the staged frames, the
# eroded mask built from the first of them, and all decon output were zeros, recorded
# `done`. write_decon_staged_tiff then kept those frames on every later run.
import os

from backfill.pipeline import _zarr_store_is_ready, store_newest_mtime


def _age(store: Path, seconds: float) -> None:
    """Make every file and dir in the store look `seconds` old."""
    t = time.time() - seconds
    for root, dirs, files in os.walk(store, topdown=False):
        for name in files + dirs:
            os.utime(os.path.join(root, name), (t, t))
    os.utime(store, (t, t))


def test_store_written_a_moment_ago_is_not_ready(two_channel_store, monkeypatch):
    stores, _, _ = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    assert not _zarr_store_is_ready(stores[0])


def test_store_idle_past_the_window_is_ready(two_channel_store, monkeypatch):
    stores, _, _ = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    _age(stores[0], 3600)
    assert _zarr_store_is_ready(stores[0])


def test_staging_refuses_a_store_that_is_still_arriving_and_writes_nothing(
    two_channel_store, monkeypatch
):
    stores, _, tmp_path = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    with pytest.raises(FileNotFoundError, match="mid-Globus-transfer"):
        build_decon_staging_dir(
            stores, tmp_path / "decon_stage", dataset_prefix="cell_001"
        )
    assert not list((tmp_path / "decon_stage").glob("*.tif"))


def test_without_the_window_the_same_store_is_staged_negative_control(
    two_channel_store,
):
    stores, _, tmp_path = two_channel_store  # conftest: window off, the old behaviour
    out = build_decon_staging_dir(
        stores, tmp_path / "decon_stage", dataset_prefix="cell_001"
    )
    assert len(list(out.glob("*.tif"))) == 6


def test_frame_staged_before_the_transfer_finished_is_rebuilt(two_channel_store):
    """A zero frame left behind by an early run is replaced once the store has newer data."""
    stores, volumes, tmp_path = two_channel_store
    stage = tmp_path / "decon_stage"
    build_decon_staging_dir(stores, stage, dataset_prefix="cell_001")
    poisoned = stage / "cell_001_C0_T000.tif"
    tifffile.imwrite(poisoned, np.zeros((7, 11, 5), np.uint16))
    old = (
        store_newest_mtime(stores[0]) - 3600
    )  # staged long before the store's newest chunk
    os.utime(poisoned, (old, old))
    build_decon_staging_dir(stores, stage, dataset_prefix="cell_001")
    got = tifffile.imread(poisoned)
    np.testing.assert_array_equal(got, orient_zyx_for_decon_tiff(volumes[0][0]))


def test_frame_staged_after_the_source_settled_is_kept(two_channel_store):
    """Re-delivery of an already-staged frame stays a safe no-op (the skip-if-present contract)."""
    stores, volumes, tmp_path = two_channel_store
    stage = tmp_path / "decon_stage"
    build_decon_staging_dir(stores, stage, dataset_prefix="cell_001")
    marker = stage / "cell_001_C0_T001.tif"
    tifffile.imwrite(marker, np.full((7, 11, 5), 7, np.uint16))
    future = store_newest_mtime(stores[0]) + 3600
    os.utime(marker, (future, future))
    build_decon_staging_dir(stores, stage, dataset_prefix="cell_001")
    assert tifffile.imread(marker).max() == 7


# ---- a store the SSH backfill finished carries an explicit completion marker ----------------
from backfill.pipeline import store_has_completion_marker


def _mark(store: Path, **kw) -> None:
    body = {"format": MARKER_FORMAT, "state": "complete", **kw}
    (store / MARKER_NAME).write_text(json.dumps(body))


def test_marked_store_is_ready_even_though_it_was_just_written(
    two_channel_store, monkeypatch
):
    stores, _, _ = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    assert not _zarr_store_is_ready(stores[0])  # unmarked and fresh: still waits
    _mark(stores[0])
    assert _zarr_store_is_ready(stores[0])  # marker: no idle window


@pytest.mark.parametrize(
    "body",
    [
        {"format": MARKER_FORMAT + 1, "state": "complete"},
        {"format": MARKER_FORMAT, "state": "writing"},
        {},
    ],
)
def test_a_marker_that_does_not_say_complete_does_not_count(
    two_channel_store, monkeypatch, body
):
    stores, _, _ = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    (stores[0] / MARKER_NAME).write_text(json.dumps(body))
    assert not store_has_completion_marker(stores[0])
    assert not _zarr_store_is_ready(stores[0])


def test_unreadable_marker_does_not_count(two_channel_store, monkeypatch):
    stores, _, _ = two_channel_store
    monkeypatch.setenv("OPYM_ZARR_SETTLE_SECONDS", "900")
    (stores[0] / MARKER_NAME).write_text("{not json")
    assert not _zarr_store_is_ready(stores[0])


# ---- a store an SSH backfill left part-way: skipped before anything is touched -------------
# 2026-10-25: 5 stores the backfill had begun (lock + metadata, no .zattrs yet) got an
# empty decon_stage/ each and an error line every 120 s pass.
def _half_sent(store, lock_age_s):
    (Path(store) / ".zattrs").unlink()
    lock = Path(store) / LOCK_NAME
    lock.write_text("EEP230-OPM")
    t = time.time() - lock_age_s
    os.utime(lock, (t, t))


def test_a_store_the_backfill_left_part_way_is_skipped_and_said_once(
    two_channel_store, monkeypatch, capsys
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    _, _, tmp_path = two_channel_store
    registry._row("k")["stage:deskew"] = {"status": "failed", "ticket_path": None}
    _half_sent(ds.channel_zarr_paths[0], lock_age_s=3600)
    old_output = (
        tmp_path / "decon_stage" / "Decon" / "DSR_decon" / "cell_001_C0_T000.tif"
    )

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None

    assert submitted == []
    assert old_output.exists(), "nothing is cleared for a store that is not ready"
    out = capsys.readouterr().out
    assert out.count("left part-way by an SSH backfill") == 1, out
    assert "z step" not in out


def test_a_store_the_backfill_is_writing_is_skipped_silently(
    two_channel_store, monkeypatch, capsys
):
    pipeline, ds, registry, submitted, _ = _resubmission_scenario(
        two_channel_store, monkeypatch
    )
    registry._row("k")["stage:deskew"] = {"status": "failed", "ticket_path": None}
    _half_sent(ds.channel_zarr_paths[0], lock_age_s=5)

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None
    assert submitted == []
    assert capsys.readouterr().out == ""


def test_log_once_repeats_only_a_changed_notice(capsys):
    from backfill.log import forget, log_once

    assert log_once("k", "a") and not log_once("k", "a")
    assert log_once("k", "b")
    forget("k")
    assert log_once("k", "b")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all(" [backfill] " in ln for ln in lines)


# --- deskew-only zarr path: same handedness as decon and live (2026-11-05) -
#
# The user decided the rot90 convention (measured PSF, legacy TIFF cropper,
# live lane) is correct. Deskew-only used to read the symlink mirror with
# inputAxisOrder='zxy' (a pure transpose), a y-mirror of it. These pin that
# the no-PSF submit now stages the same rot90 TIFFs and tells PetaKit5D not
# to permute them. Each fails on the old mirror behaviour.


def _deskew_only_scenario(two_channel_store, monkeypatch):
    from backfill import pipeline

    stores, volumes, tmp_path = two_channel_store
    monkeypatch.delenv("OPYM_DECON_PSF", raising=False)
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    submitted = []

    def _fake_submit(**kw):
        submitted.append(kw)
        ticket = tmp_path / "ticket.json"
        ticket.write_text("{}")
        return ticket

    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake_submit)
    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=tmp_path,
        raw_dir=tmp_path,
        dataset_key="k",
        master_file=tmp_path / "raw.ome.tif",
        channel_zarr_paths=tuple(stores),
    )
    return pipeline, ds, _FakeRegistry(), submitted, volumes, tmp_path


def test_deskew_only_zarr_submit_stages_rot90_tiffs_and_does_not_permute(
    two_channel_store, monkeypatch
):
    pipeline, ds, registry, submitted, volumes, tmp_path = _deskew_only_scenario(
        two_channel_store, monkeypatch
    )

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None

    kw = submitted[0]
    assert kw["psf_path"] is None
    # zarr_input=True would make input_axis_order 'zxy' (the y-mirror).
    assert kw["zarr_input"] is False
    stage = tmp_path / "decon_stage"
    assert kw["input_target"] == stage
    assert kw["dsr_dir_name"] == "DSR_nodecon"
    assert kw["channel_patterns"] == ["_C0_T", "_C1_T"]
    for c in range(2):
        for t in range(3):
            staged = tifffile.imread(stage / f"{tmp_path.name}_C{c}_T{t:03d}.tif")
            assert np.array_equal(staged, orient_zyx_for_decon_tiff(volumes[c][t]))
    # The symlink mirror is no longer built for deskew-only.
    assert not (tmp_path / "zarr_mirror").exists()


def test_deskew_only_and_decon_stage_identical_pixels(two_channel_store, monkeypatch):
    """Same handedness by construction: the PSF changes the ticket, not the
    staged pixels."""
    pipeline, ds, registry, submitted, _volumes, tmp_path = _deskew_only_scenario(
        two_channel_store, monkeypatch
    )
    pipeline.submit_zarr_deskew_ticket(ds, registry)
    stage = tmp_path / "decon_stage"
    no_psf = {p.name: tifffile.imread(p) for p in stage.glob("*.tif")}
    assert no_psf

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    with_psf = build_decon_staging_dir(
        ds.channel_zarr_paths, tmp_path / "with_psf", dataset_prefix=tmp_path.name
    )
    assert {p.name for p in with_psf.glob("*.tif")} == set(no_psf)
    for name, arr in no_psf.items():
        assert np.array_equal(arr, tifffile.imread(with_psf / name))


def test_deskew_only_resubmit_leaves_an_earlier_decon_result_alone(
    two_channel_store, monkeypatch
):
    """Deskew-only now shares decon_stage/ with decon runs, so turning decon
    off must clear its own DSR_nodecon but not delete a Decon/ result."""
    pipeline, ds, registry, submitted, _volumes, tmp_path = _deskew_only_scenario(
        two_channel_store, monkeypatch
    )
    decon_result = (
        tmp_path / "decon_stage" / "Decon" / "DSR_decon" / "cell_001_C0_T000.tif"
    )
    decon_result.parent.mkdir(parents=True)
    decon_result.write_bytes(b"deconvolved")
    stale = tmp_path / "decon_stage" / "DSR_nodecon" / "parameters.mat"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"half written")

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None

    assert decon_result.exists(), "deskew-only submit deleted an earlier decon result"
    assert not stale.exists(), "stale DSR_nodecon was not cleared"


def test_deskew_only_output_is_looked_up_under_decon_stage(
    two_channel_store, monkeypatch
):
    from backfill import cli

    _pipeline, ds, _registry, _submitted, _volumes, tmp_path = _deskew_only_scenario(
        two_channel_store, monkeypatch
    )
    assert cli._dsr_dir_for(ds) == tmp_path / "decon_stage" / "DSR_nodecon"


def test_reaper_drops_deskew_only_staging_and_keeps_the_dsr_output(
    tmp_path, monkeypatch
):
    """Staging replaced the mirror for deskew-only, so it must be reaped
    after mip_encode too -- without touching DSR_nodecon or a Decon/ result."""
    from backfill import cli

    leaf = tmp_path / "Cell_001"
    stage = leaf / "decon_stage"
    dsr = stage / "DSR_nodecon"
    dsr.mkdir(parents=True)
    (dsr / "Cell_001_C0_T000.tif").write_bytes(b"final DSR")
    (stage / "Cell_001_C0_T000.tif").write_bytes(b"staged input")
    earlier_decon = stage / "Decon" / "DSR_decon"
    earlier_decon.mkdir(parents=True)
    (earlier_decon / "Cell_001_C0_T000.tif").write_bytes(b"earlier decon DSR")

    monkeypatch.delenv("OPYM_DECON_PSF", raising=False)
    monkeypatch.delenv("OPYM_KEEP_DECON_INTERMEDIATES", raising=False)
    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=leaf,
        dataset_key="k",
        master_file=leaf / "raw.ome.tif",
        channel_zarr_paths=[],
    )
    cli._reap_decon_intermediates(ds)

    assert not (stage / "Cell_001_C0_T000.tif").exists(), "staged input kept"
    assert (dsr / "Cell_001_C0_T000.tif").exists(), "DSR_nodecon output was deleted"
    assert (earlier_decon / "Cell_001_C0_T000.tif").exists(), (
        "earlier decon result was deleted"
    )


# --- per-channel PSF map (OPYM_DECON_PSF_MAP) -------------------------------


def _tif_psf(path, fill=1.0):
    """A tiny ImageJ PSF carrying a z spacing, which the map validates."""
    tifffile.imwrite(
        path,
        np.full((5, 4, 4), fill, np.float32),
        imagej=True,
        metadata={"spacing": 0.1, "unit": "um"},
    )
    return path


def _psf_map(tmp_path, monkeypatch, *, default=None):
    """A 488/561/638 map, the default PSF env var and the z-step fallback."""
    psfs = {
        str(nm): str(_tif_psf(tmp_path / f"psf_{nm}.tif", fill=float(nm)))
        for nm in (488, 561, 638)
    }
    spec = {"version": 1, "key": "excitation_nm", "psfs": psfs}
    if default is not None:
        spec["default"] = str(_tif_psf(tmp_path / "psf_default.tif", fill=9.0))
    map_file = tmp_path / "psf_map.json"
    map_file.write_text(json.dumps(spec))
    ref = _tif_psf(tmp_path / "psf_ref.tif", fill=7.0)
    monkeypatch.setenv("OPYM_DECON_PSF_MAP", str(map_file))
    monkeypatch.setenv("OPYM_DECON_PSF", str(ref))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    return {int(nm): Path(p).resolve() for nm, p in psfs.items()}, ref.resolve()


def _zarr_ds(tmp_path, names):
    stores = [
        _make_4d_store(tmp_path / n, np.ones((2, 7, 5, 11), np.uint16)) for n in names
    ]
    return SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        leaf_dir=tmp_path,
        raw_dir=tmp_path,
        dataset_key="k",
        master_file=tmp_path / "raw.ome.tif",
        channel_zarr_paths=tuple(stores),
    )


def _capture_submit(monkeypatch, tmp_path):
    from backfill import pipeline

    submitted = []

    def _fake(**kw):
        submitted.append(kw)
        ticket = tmp_path / "ticket.json"
        ticket.write_text("{}")
        return ticket

    monkeypatch.setattr(pipeline, "submit_remote_deskew_job", _fake)
    return submitted


def test_psf_map_unset_submits_the_single_psf_exactly_as_before(tmp_path, monkeypatch):
    from backfill import pipeline

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    submitted = _capture_submit(monkeypatch, tmp_path)
    ds = _zarr_ds(
        tmp_path, ["cell_001_mNG_488nm.ome.zarr", "cell_001_mScarlet_561nm.ome.zarr"]
    )

    pipeline.submit_zarr_deskew_ticket(ds, _FakeRegistry())

    (kw,) = submitted
    assert kw["psf_path"] == psf.resolve()
    assert not {"psf_paths", "psf_ref", "psf_map_sig", "psf_wavelengths_nm"} & set(kw)


def test_psf_map_gives_each_store_its_own_psf_in_store_order(tmp_path, monkeypatch):
    """`CF647_638nm` sorts before `mNG_488nm`, so store order is NOT wavelength
    order: the ticket's psf_paths must follow the stores, not ascending nm."""
    from backfill import pipeline

    psfs, ref = _psf_map(tmp_path, monkeypatch)
    submitted = _capture_submit(monkeypatch, tmp_path)
    names = ["Volume_001_CF647_638nm.ome.zarr", "Volume_001_mNG_488nm.ome.zarr"]
    assert names == sorted(names)
    ds = _zarr_ds(tmp_path, names)
    registry = _FakeRegistry()

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is not None

    (kw,) = submitted
    assert kw["psf_paths"] == [psfs[638], psfs[488]]
    assert "psf_path" not in kw
    assert kw["psf_ref"] == str(ref)
    assert kw["psf_wavelengths_nm"] == [638, 488]
    assert kw["psf_map_sig"] and registry.get_decon_params("k").endswith(
        f"_s{kw['psf_map_sig']}"
    )
    assert registry.get_decon_psf("k") == str(ref)


def test_psf_map_ticket_is_accepted_by_the_real_submitter(tmp_path, monkeypatch):
    """The kwargs line up with `submit_remote_deskew_job`: psf_paths and
    channel_patterns one-to-one, psf_path not passed alongside."""
    from backfill import pipeline

    psfs, ref = _psf_map(tmp_path, monkeypatch)
    queue = tmp_path / "queue"
    queue.mkdir()
    real = pipeline.submit_remote_deskew_job
    monkeypatch.setattr(
        pipeline,
        "submit_remote_deskew_job",
        lambda **kw: real(**{"queue_dir": queue, **kw}),
    )
    monkeypatch.setattr(pipeline, "_backfill_lane_closed", lambda ds: False)
    ds = _zarr_ds(
        tmp_path,
        ["Volume_001_mNG_488nm.ome.zarr", "Volume_001_mScarlet_561nm.ome.zarr"],
    )

    ticket = pipeline.submit_zarr_deskew_ticket(ds, _FakeRegistry())

    params = json.loads(ticket.read_text())["parameters"]
    assert params["psf_paths"] == [str(psfs[488]), str(psfs[561])]
    assert params["psf_path"] == str(psfs[488])
    assert params["psf_ref"] == str(ref)
    assert params["psf_wavelengths_nm"] == [488, 561]
    assert params["dz_psf"] == pytest.approx(0.1)
    assert len(params["channel_patterns"]) == 2


def test_an_unmapped_channel_fails_the_deskew_stage_and_stages_nothing(
    tmp_path, monkeypatch
):
    from backfill import pipeline

    _psf_map(tmp_path, monkeypatch)  # no default
    submitted = _capture_submit(monkeypatch, tmp_path)
    ds = _zarr_ds(tmp_path, ["cell_001_mNG_488nm.ome.zarr", "cell_001_ch1.ome.zarr"])
    stale = tmp_path / "decon_stage" / "Decon"
    stale.mkdir(parents=True)
    (stale / "old.tif").write_bytes(b"previous result")
    registry = _FakeRegistry()

    assert pipeline.submit_zarr_deskew_ticket(ds, registry) is None

    row = registry.get_stage("k", "deskew")
    assert row["status"] == "failed"
    assert "no PSF for the channels" in row["error_message"]
    assert "cell_001_ch1" in row["error_message"]
    assert submitted == []
    assert (stale / "old.tif").exists(), (
        "cleaned or staged before the channels were resolved"
    )
    assert not list((tmp_path / "decon_stage").glob("*.tif"))
    assert registry.started == []


def test_a_map_default_covers_a_store_without_a_wavelength(tmp_path, monkeypatch):
    from backfill import pipeline

    psfs, _ref = _psf_map(tmp_path, monkeypatch, default=True)
    submitted = _capture_submit(monkeypatch, tmp_path)
    ds = _zarr_ds(tmp_path, ["cell_001_mNG_488nm.ome.zarr", "cell_001_ch1.ome.zarr"])

    assert pipeline.submit_zarr_deskew_ticket(ds, _FakeRegistry()) is not None

    (kw,) = submitted
    assert kw["psf_paths"] == [psfs[488], (tmp_path / "psf_default.tif").resolve()]
    assert kw["psf_wavelengths_nm"] == [488, None]


def test_tiff_path_with_a_map_needs_the_default_for_wavelength_less_channels(
    tmp_path, monkeypatch
):
    """Legacy OME-TIFF channel patterns (`_C0`) carry no laser line."""
    from backfill import pipeline

    ds, work = _tiff_dataset(tmp_path)
    _psf_map(tmp_path, monkeypatch)  # no default
    submitted = _capture_submit(monkeypatch, tmp_path)
    registry = _FakeRegistry()

    assert pipeline.submit_deskew_ticket(ds, work, registry) is None
    assert registry.get_stage("k", "deskew")["status"] == "failed"
    assert submitted == []

    _psf_map(tmp_path, monkeypatch, default=True)
    registry = _FakeRegistry()
    assert pipeline.submit_deskew_ticket(ds, work, registry) is not None
    (kw,) = submitted
    assert kw["psf_paths"] == [(tmp_path / "psf_default.tif").resolve()]
    assert kw["channel_patterns"] == ["_C0"]


def test_tiff_path_without_a_map_keeps_the_single_psf(tmp_path, monkeypatch):
    from backfill import pipeline

    ds, work = _tiff_dataset(tmp_path)
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.delenv("OPYM_DECON_PSF_MAP", raising=False)
    submitted = _capture_submit(monkeypatch, tmp_path)

    pipeline.submit_deskew_ticket(ds, work, _FakeRegistry())

    (kw,) = submitted
    assert kw["psf_path"] == psf.resolve()
    assert "psf_paths" not in kw and "psf_map_sig" not in kw
