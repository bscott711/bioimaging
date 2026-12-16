"""A once product at a dataset's standard store is never redone or exported over (D10).

The once lane (opym's de-aliasing route) writes `viewer/<leaf>_dsr.ome.zarr` with
its marker inside (`opym.store.once_product`). 41 legacy rows point their deskew
output at `DSR_decon`, so before this any mip_encode retry, PSF or parameter change,
or `OPYM_FULL_DECON_FINGERPRINT=1` reached the viewer export, which `rmtree`s that
path and rebuilds it from the DSR TIFFs.

Each case runs real backfill passes (`run_backfill`, in-process pool), a real
`StatusRegistry`, the real ticket writer into the test's tmp queue and the real
viewer export; "MATLAB" is the test moving a ticket to `completed/` and writing DSR
frames. The negative controls drop the marker and show the store is replaced.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import zarr
from opym import lanes
from opym.decon_config import decon_params_fingerprint
from opym.discovery import KIND_ZARR_PRECROPPED
from opym.registry import StatusRegistry
from opym.store import ONCE_MARKER, once_product
from opym.stream.live import live_viewer_store
from opym.testing.store import (
    GOLDEN_N_C,
    GOLDEN_N_T,
    GOLDEN_ONCE_N_T_DECLARED,
    golden_once_marker,
    write_golden_once_store,
)

from backfill import cli, pipeline

# The golden once product is finished short: the first 3 of 4 declared timepoints
# (the run was aborted while writing the 4th, which only channel 0 has).
N_T, N_T_RAW, N_C = GOLDEN_N_T, GOLDEN_ONCE_N_T_DECLARED, GOLDEN_N_C
LEAF = "Cell_001"


def _raw_store(path: Path, data: np.ndarray, written_t: int) -> Path:
    """A pymmcore MDA channel store, as in test_decon_staging; timepoints from
    `written_t` on are declared but never written."""
    root = zarr.open(str(path), mode="w")
    arr = root.create_dataset(
        "p0",
        shape=data.shape,
        chunks=(1, 1) + data.shape[2:],
        dtype=data.dtype,
        dimension_separator="/",
    )
    arr[:written_t] = data[:written_t]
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


def _tree_hash(root: Path) -> str:
    """Every file's relative path and bytes; mtimes are not compared."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def _write_dsr_frames(dsr: Path, value: int) -> None:
    """Batch output of the raw run: every written (c, t), i.e. channel 0 also has
    the last timepoint the run was aborted in."""
    dsr.mkdir(parents=True, exist_ok=True)
    for c in range(N_C):
        for t in range(N_T_RAW if c == 0 else N_T):
            tifffile.imwrite(
                dsr / f"cell_001_C{c}_T{t:03d}.tif",
                np.full((4, 8, 8), value, dtype=np.uint16),
                photometric="minisblack",
            )


@pytest.fixture
def env(tmp_path, monkeypatch):
    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")
    for var in (
        "OPYM_DECON_REPROCESS_LEGACY",
        "OPYM_FULL_DECON_FINGERPRINT",
        "OPYM_BACKFILL_MAX_INFLIGHT",
        "OPYM_SKIP_VIEWER_EXPORT",
        "OPYM_OUTPUT_FORMAT",
    ):
        monkeypatch.delenv(var, raising=False)

    leaf = tmp_path / "data" / LEAF
    leaf.mkdir(parents=True)
    rng = np.random.default_rng(0)
    stores = tuple(
        _raw_store(
            leaf / f"cell_001_ch{c}.ome.zarr",
            rng.integers(0, 4000, size=(N_T_RAW, 7, 5, 11), dtype=np.uint16),
            N_T_RAW if c == 0 else N_T,
        )
        for c in range(N_C)
    )
    ds = SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        dataset_key="k",
        root=tmp_path / "data",
        leaf_dir=leaf,
        raw_dir=leaf,
        master_file=leaf / "raw.ome.tif",
        channel_zarr_paths=stores,
    )

    # The legacy row: batch deskew made `DSR_decon` with the current settings,
    # and its viewer export used to live at the standard store path.
    dsr = cli._dsr_dir_for(ds)
    _write_dsr_frames(dsr, 7)
    reg_path = tmp_path / "registry.sqlite3"
    registry = StatusRegistry(reg_path)
    registry.register_dataset(
        "k", root=str(ds.root), leaf_dir=str(leaf), master_file=str(ds.master_file)
    )
    registry.set_decon_psf("k", str(psf.resolve()))
    registry.set_decon_params("k", decon_params_fingerprint())
    registry.finish_stage("k", "deskew", status="done", output_path=str(dsr))
    registry.finish_stage(
        "k", "mip_encode", status="done", output_path=str(leaf / "mip_movies")
    )

    store = write_golden_once_store(live_viewer_store(leaf))
    marker = once_product(store)
    assert marker == golden_once_marker()

    monkeypatch.setattr(cli, "discover_leaf_datasets", lambda roots: [ds])
    monkeypatch.setattr(cli, "_new_pool", lambda n: ThreadPoolExecutor(max_workers=1))
    movies = []  # which source each MIP-movie build used
    monkeypatch.setattr(
        cli,
        "build_mip_movies_from_stacks",
        lambda stacks, *a, **k: movies.append("store"),
    )
    monkeypatch.setattr(
        cli, "build_poster_from_frames", lambda *a, **k: movies.append("store")
    )
    monkeypatch.setattr(
        cli, "build_mip_movies_for_dataset", lambda d, *a, **k: movies.append(Path(d))
    )
    monkeypatch.setattr(
        cli, "find_mip_files", lambda d: {f"C{c}": list(range(N_T)) for c in range(N_C)}
    )

    def backfill_pass():
        cli.run_backfill(
            [ds.root], registry_path=reg_path, workers=1, wait_for_pending=False
        )

    yield SimpleNamespace(
        tmp=tmp_path,
        psf=psf,
        ds=ds,
        dsr=dsr,
        registry=registry,
        store=store,
        marker=marker,
        movies=movies,
        backfill_pass=backfill_pass,
        before=_tree_hash(store),
    )
    registry.close()


def _queued_tickets() -> list[Path]:
    return sorted(lanes.backfill_queue_dir().glob("*.json"))


def _matlab_finishes(env) -> None:
    """What the PetaKit5D server does with each queued ticket: new DSR frames,
    then the ticket moves to `completed/`."""
    for ticket in _queued_tickets():
        _write_dsr_frames(env.dsr, 9)
        done = ticket.parent.parent / "completed" / ticket.name
        done.parent.mkdir(parents=True, exist_ok=True)
        ticket.replace(done)


def _ticket_in_flight_then_finished(env) -> None:
    """A ticket with the current settings, submitted before the swap, finishes
    after it (T43 path b)."""
    ticket = lanes.backfill_queue_dir() / "DESKEW_k.json"
    ticket.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "psf_path": str(env.psf.resolve()),
        "run_decon": True,
        "wiener_alpha": 0.2,
        "otf_cum_thresh": 0.9,
        "hann_win_bounds": [0.4, 1.0],
        "damp_factor": 2.0,
    }
    ticket.write_text(json.dumps({"jobType": "deskew", "parameters": params}))
    env.registry.start_stage("k", "deskew", ticket_path=str(ticket))
    _matlab_finishes(env)


def _assert_once_recorded(env) -> None:
    row = env.registry.get_stage("k", "deskew")
    assert row["status"] == "done"
    assert row["output_path"] == str(env.store)
    assert env.registry.get_decon_params("k") == f"once:{env.marker['route_version']}"


# --- each leaves the once product byte-identical ------------------------------------


def test_a_backfill_pass_leaves_the_once_product(env):
    env.backfill_pass()
    _matlab_finishes(env)
    env.backfill_pass()

    assert _tree_hash(env.store) == env.before
    assert _queued_tickets() == []
    _assert_once_recorded(env)


def test_a_mip_encode_retry_uses_the_once_product_and_leaves_it(env):
    env.registry.finish_stage(
        "k", "mip_encode", status="failed", error="earlier failure"
    )

    env.backfill_pass()

    assert _tree_hash(env.store) == env.before
    assert env.movies == ["store"], "MIPs come from the once product's series 1"
    assert env.registry.get_stage("k", "mip_encode")["status"] == "done"
    _assert_once_recorded(env)


def test_a_changed_psf_leaves_the_once_product(env, monkeypatch):
    new_psf = env.tmp / "psf_new.tif"
    new_psf.write_bytes(b"a new psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(new_psf))

    env.backfill_pass()
    _matlab_finishes(env)
    env.backfill_pass()

    assert _tree_hash(env.store) == env.before
    assert _queued_tickets() == []
    _assert_once_recorded(env)
    assert pipeline.decon_provenance_matches(
        env.registry, "k", pipeline.resolve_decon_psf()
    )


def test_the_full_fingerprint_leaves_the_once_product(env, monkeypatch):
    monkeypatch.setenv("OPYM_FULL_DECON_FINGERPRINT", "1")

    env.backfill_pass()
    _matlab_finishes(env)
    env.backfill_pass()

    assert _tree_hash(env.store) == env.before
    assert _queued_tickets() == []
    _assert_once_recorded(env)


def test_an_in_flight_ticket_resolving_leaves_the_once_product(env):
    _ticket_in_flight_then_finished(env)

    env.backfill_pass()

    assert _tree_hash(env.store) == env.before
    assert env.movies == ["store"]
    _assert_once_recorded(env)


def test_a_released_once_product_is_not_current_any_more(env):
    """The marker decides, not the `once:` tag: once the store stops being a once
    product, the row falls back to the normal provenance check."""
    env.backfill_pass()
    assert pipeline.decon_provenance_matches(
        env.registry, "k", pipeline.resolve_decon_psf()
    )

    _drop_marker(env.store)

    assert not pipeline.decon_provenance_matches(
        env.registry, "k", pipeline.resolve_decon_psf()
    )


# --- negative controls: without the marker, the same passes export over it ---------


def _drop_marker(store: Path) -> None:
    (store / ONCE_MARKER).unlink()
    assert once_product(store) is None


def _replaced(env) -> bool:
    """The viewer export rebuilt the store from the DSR frames: gone, or now
    holding the batch output's 4 timepoints instead of the product's 3."""
    from opym.store import read_progress

    if not env.store.exists():
        return True
    return (read_progress(env.store) or {}).get("n_t") == N_T_RAW and _tree_hash(
        env.store
    ) != env.before


@pytest.fixture
def unmarked(env):
    """The same store and row, minus the marker."""
    _drop_marker(env.store)
    env.before = _tree_hash(env.store)
    return env


def test_control_a_mip_encode_retry_exports_over_an_unmarked_store(unmarked):
    env = unmarked
    env.registry.finish_stage(
        "k", "mip_encode", status="failed", error="earlier failure"
    )

    env.backfill_pass()

    assert env.movies == [env.dsr]
    assert _replaced(env), "the viewer export rebuilt the store from DSR_decon"


@pytest.mark.parametrize("change", ["psf", "full_fingerprint"])
def test_control_a_resubmit_exports_over_an_unmarked_store(
    unmarked, monkeypatch, change
):
    env = unmarked
    if change == "psf":
        new_psf = env.tmp / "psf_new.tif"
        new_psf.write_bytes(b"a new psf")
        monkeypatch.setenv("OPYM_DECON_PSF", str(new_psf))
    else:
        monkeypatch.setenv("OPYM_FULL_DECON_FINGERPRINT", "1")

    env.backfill_pass()
    assert len(_queued_tickets()) == 1, "the pass re-submitted the dataset"
    _matlab_finishes(env)
    env.backfill_pass()

    assert _replaced(env), "the resolved ticket's viewer export rebuilt the store"


def test_control_an_in_flight_ticket_exports_over_an_unmarked_store(unmarked):
    env = unmarked
    _ticket_in_flight_then_finished(env)

    env.backfill_pass()

    assert _replaced(env)


# --- OME-TIFF raw: `submit_deskew_ticket` honours the marker too ----------------------


@pytest.fixture
def tiff_env(tmp_path, monkeypatch):
    """A legacy OME-TIFF row like the canary `DMSO_D5_S1_LatB` (T71): cropped into
    `processed_tiff_series_split/`, deskewed to its `Decon/DSR_decon` with the current
    settings, MIPs done, and a once product swapped in at the standard store."""
    from opym.discovery import KIND_OME_TIF
    from opym.utils import OutputFormat, derive_paths

    psf = tmp_path / "psf.tif"
    psf.write_bytes(b"psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(psf))
    for var in (
        "OPYM_DECON_REPROCESS_LEGACY",
        "OPYM_FULL_DECON_FINGERPRINT",
        "OPYM_BACKFILL_MAX_INFLIGHT",
        "OPYM_SKIP_VIEWER_EXPORT",
        "OPYM_OUTPUT_FORMAT",
    ):
        monkeypatch.delenv(var, raising=False)

    leaf = tmp_path / "data" / "DMSO_1"
    leaf.mkdir(parents=True)
    master = leaf / "DMSO_1_MMStack_Pos0.ome.tif"
    master.write_bytes(b"raw")
    work = derive_paths(master, OutputFormat.TIFF_SERIES).output_dir
    work.mkdir()
    (work / "DMSO_1_MMStack_Pos0_C0_T000.tif").write_bytes(b"cropped frame")
    ds = SimpleNamespace(
        kind=KIND_OME_TIF,
        dataset_key="k",
        root=tmp_path / "data",
        leaf_dir=leaf,
        raw_dir=leaf,
        master_file=master,
        channel_zarr_paths=(),
    )

    dsr = cli._dsr_dir_for(ds)
    assert dsr == work / "Decon" / "DSR_decon"
    _write_dsr_frames(dsr, 7)
    reg_path = tmp_path / "registry.sqlite3"
    registry = StatusRegistry(reg_path)
    registry.register_dataset(
        "k", root=str(ds.root), leaf_dir=str(leaf), master_file=str(master)
    )
    for stage, out in (("roi_detect", None), ("crop_zarr", None), ("crop_tiff", work)):
        registry.finish_stage(
            "k", stage, status="done", output_path=str(out) if out else None
        )
    registry.set_decon_psf("k", str(psf.resolve()))
    registry.set_decon_params("k", decon_params_fingerprint())
    registry.finish_stage("k", "deskew", status="done", output_path=str(dsr))
    registry.finish_stage(
        "k", "mip_encode", status="done", output_path=str(leaf / "mip_movies")
    )

    store = write_golden_once_store(live_viewer_store(leaf))
    marker = once_product(store)
    assert marker == golden_once_marker()

    monkeypatch.setattr(cli, "discover_leaf_datasets", lambda roots: [ds])
    monkeypatch.setattr(cli, "_new_pool", lambda n: ThreadPoolExecutor(max_workers=1))
    movies = []
    monkeypatch.setattr(
        cli,
        "build_mip_movies_from_stacks",
        lambda stacks, *a, **k: movies.append("store"),
    )
    monkeypatch.setattr(
        cli, "build_poster_from_frames", lambda *a, **k: movies.append("store")
    )
    monkeypatch.setattr(
        cli, "build_mip_movies_for_dataset", lambda d, *a, **k: movies.append(Path(d))
    )

    def backfill_pass():
        cli.run_backfill(
            [ds.root], registry_path=reg_path, workers=1, wait_for_pending=False
        )

    yield SimpleNamespace(
        tmp=tmp_path,
        psf=psf,
        ds=ds,
        dsr=dsr,
        registry=registry,
        store=store,
        marker=marker,
        movies=movies,
        backfill_pass=backfill_pass,
        before=_tree_hash(store),
        dsr_before=_tree_hash(work),
        work=work,
    )
    registry.close()


def _completed_tickets() -> list[Path]:
    return sorted((lanes.backfill_queue_dir().parent / "completed").glob("*.json"))


def _tiff_pass_twice(env) -> None:
    """A pass, "MATLAB" finishing whatever it queued, and the next pass. Nothing
    may be queued by the first one."""
    env.backfill_pass()
    assert _queued_tickets() == [], "the pass submitted a deskew for a once product"
    _matlab_finishes(env)
    env.backfill_pass()


def _assert_tiff_untouched(env) -> None:
    assert _tree_hash(env.store) == env.before
    assert _tree_hash(env.work) == env.dsr_before, (
        "the legacy crop/Decon dir was cleaned"
    )
    assert _queued_tickets() == [] and _completed_tickets() == []
    _assert_once_recorded(env)


def test_tiff_a_backfill_pass_records_the_once_product(tiff_env):
    _tiff_pass_twice(tiff_env)

    _assert_tiff_untouched(tiff_env)
    assert pipeline.once_row_is_current(tiff_env.registry, "k")


def test_tiff_a_changed_psf_leaves_the_once_product(tiff_env, monkeypatch):
    new_psf = tiff_env.tmp / "psf_new.tif"
    new_psf.write_bytes(b"a new psf")
    monkeypatch.setenv("OPYM_DECON_PSF", str(new_psf))

    _tiff_pass_twice(tiff_env)

    _assert_tiff_untouched(tiff_env)
    assert pipeline.decon_provenance_matches(
        tiff_env.registry, "k", pipeline.resolve_decon_psf()
    )


def test_tiff_the_full_fingerprint_leaves_the_once_product(tiff_env, monkeypatch):
    monkeypatch.setenv("OPYM_FULL_DECON_FINGERPRINT", "1")

    _tiff_pass_twice(tiff_env)

    _assert_tiff_untouched(tiff_env)


def test_tiff_a_mip_encode_retry_uses_the_once_product(tiff_env):
    tiff_env.registry.finish_stage(
        "k", "mip_encode", status="failed", error="earlier failure"
    )

    tiff_env.backfill_pass()

    assert tiff_env.movies == ["store"], "MIPs come from the once product's series 1"
    assert tiff_env.registry.get_stage("k", "mip_encode")["status"] == "done"
    _assert_tiff_untouched(tiff_env)


@pytest.mark.parametrize("change", ["psf", "full_fingerprint"])
def test_tiff_control_an_unmarked_store_is_resubmitted(tiff_env, monkeypatch, change):
    env = tiff_env
    _drop_marker(env.store)
    if change == "psf":
        new_psf = env.tmp / "psf_new.tif"
        new_psf.write_bytes(b"a new psf")
        monkeypatch.setenv("OPYM_DECON_PSF", str(new_psf))
    else:
        monkeypatch.setenv("OPYM_FULL_DECON_FINGERPRINT", "1")

    env.backfill_pass()

    assert len(_queued_tickets()) == 1, "the pass re-submitted the dataset"
    assert not env.dsr.exists(), "the re-submit cleaned the legacy Decon/ output"
    assert not (env.registry.get_decon_params("k") or "").startswith(
        pipeline.ONCE_PARAMS_PREFIX
    )
