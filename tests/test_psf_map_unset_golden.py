"""With `OPYM_DECON_PSF_MAP` unset the backfill submits byte-identical decon
tickets and records the same provenance as main did before the map, so
merging the map re-queues nothing.

The golden values were computed on bioimaging main 90b5416 with opym main
2cccfc4 (both before the map) by running `_build_all` below; they are pinned in
`tests/psf_map_unset_main_90b5416.json` (do not regenerate it on a branch:
it is the before-the-map reference). Paths are rendered relative to the
test's tmp dir (`<TMP>`), the PSF has a fixed size and mtime, and only
`submitterRev` (the git revision) is dropped. The negative controls set the
map and require the ticket and the re-queue decision to change.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from opym.discovery import KIND_ZARR_PRECROPPED
from opym.registry import StatusRegistry

PSF_MTIME = 1_700_000_000
MAP_ENV = "OPYM_DECON_PSF_MAP"
STORES = ["cell_001_mNG_488nm.ome.zarr", "cell_001_mScarlet_561nm.ome.zarr"]
GOLDEN_PATH = Path(__file__).parent / "psf_map_unset_main_90b5416.json"


def _psf(tmp_path: Path) -> Path:
    """A non-TIFF PSF (no 'spacing' tag) with a fixed size and mtime."""
    p = tmp_path / "psf.tif"
    p.write_bytes(b"psf-bytes-0123456789")
    os.utime(p, (PSF_MTIME, PSF_MTIME))
    return p


def _norm(obj, tmp_path: Path):
    text = json.dumps(obj, sort_keys=True)
    for root in {str(tmp_path), str(tmp_path.resolve())}:
        text = text.replace(root, "<TMP>")
    return json.loads(text)


def _store(path: Path) -> Path:
    """A two-timepoint pymmcore-style store (pixels under `p0/`)."""
    root = zarr.open(str(path), mode="w")
    data = np.arange(2 * 7 * 5 * 11, dtype=np.uint16).reshape(2, 7, 5, 11)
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


def _zarr_ds(tmp_path: Path) -> SimpleNamespace:
    leaf = tmp_path / "zarr_leaf"
    leaf.mkdir()
    return SimpleNamespace(
        kind=KIND_ZARR_PRECROPPED,
        root=tmp_path,
        leaf_dir=leaf,
        raw_dir=leaf,
        dataset_key="zarr_key",
        master_file=leaf / STORES[0],
        channel_zarr_paths=tuple(_store(leaf / n) for n in STORES),
    )


def _tiff_ds(tmp_path: Path) -> tuple[SimpleNamespace, Path]:
    leaf = tmp_path / "tiff_leaf"
    leaf.mkdir()
    master = leaf / "cell_MMStack_Pos0.ome.tif"
    master.write_bytes(b"raw")
    work = leaf / "cell_MMStack_Pos0"
    work.mkdir()
    for c in range(2):
        (work / f"cell_MMStack_Pos0_C{c}_T000.tif").write_bytes(b"cropped frame")
    ds = SimpleNamespace(
        kind="tiff",
        root=tmp_path,
        leaf_dir=leaf,
        raw_dir=leaf,
        dataset_key="tiff_key",
        master_file=master,
        channel_zarr_paths=(),
    )
    return ds, work


def _registry(tmp_path: Path, *datasets) -> StatusRegistry:
    registry = StatusRegistry(tmp_path / "registry.sqlite3")
    for ds in datasets:
        registry.register_dataset(
            ds.dataset_key,
            root=str(ds.root),
            leaf_dir=str(ds.leaf_dir),
            master_file=str(ds.master_file),
        )
    return registry


def _ticket(path: Path | None, tmp_path: Path) -> dict | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text())
    payload.pop("submitterRev", None)
    return _norm(payload, tmp_path)


def _queued(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "petakit_jobs" / "queue").glob("*.json"))


def _build_all(tmp_path: Path) -> dict:
    """Both backfill submit paths on fresh datasets: the tickets and the
    provenance they record."""
    from backfill import pipeline

    zds = _zarr_ds(tmp_path)
    tds, work = _tiff_ds(tmp_path)
    registry = _registry(tmp_path, zds, tds)
    zarr_ticket = pipeline.submit_zarr_deskew_ticket(zds, registry)
    tiff_ticket = pipeline.submit_deskew_ticket(tds, work, registry)
    out = {
        "zarr_ticket": _ticket(zarr_ticket, tmp_path),
        "tiff_ticket": _ticket(tiff_ticket, tmp_path),
    }
    for ds in (zds, tds):
        out[ds.dataset_key] = {
            "decon_psf": registry.get_decon_psf(ds.dataset_key),
            "decon_params": registry.get_decon_params(ds.dataset_key),
            "deskew_status": registry.get_stage(ds.dataset_key, "deskew")["status"],
        }
    registry.close()
    return _norm(out, tmp_path)


@pytest.fixture
def unset_env(tmp_path, monkeypatch):
    monkeypatch.delenv(MAP_ENV, raising=False)
    monkeypatch.delenv("OPYM_FULL_DECON_FINGERPRINT", raising=False)
    monkeypatch.delenv("OPYM_DECON_REPROCESS_LEGACY", raising=False)
    monkeypatch.delenv("OPYM_BACKFILL_MAX_INFLIGHT", raising=False)
    monkeypatch.setenv("OPYM_DECON_PSF", str(_psf(tmp_path)))
    monkeypatch.setenv("OPYM_ZARR_DEFAULT_Z_STEP", "0.5")


GOLDEN = json.loads(GOLDEN_PATH.read_text())


def test_unset_map_backfill_tickets_and_provenance_equal_main_golden(
    tmp_path, unset_env
):
    assert _build_all(tmp_path) == GOLDEN


def _done_rows_with_mains_provenance(
    tmp_path: Path, registry: StatusRegistry, *datasets
) -> None:
    """Rows as main left them after a finished decon: deskew done, the PSF and
    the fingerprint main recorded (from the golden file)."""
    for ds in datasets:
        row = GOLDEN[ds.dataset_key]
        registry.set_decon_psf(
            ds.dataset_key, row["decon_psf"].replace("<TMP>", str(tmp_path))
        )
        registry.set_decon_params(ds.dataset_key, row["decon_params"])
        registry.start_stage(
            ds.dataset_key, "deskew", ticket_path=str(tmp_path / "old.json")
        )
        registry.finish_stage(ds.dataset_key, "deskew", status="done")


def test_unset_map_pass_over_mains_rows_requeues_nothing(tmp_path, unset_env):
    from backfill import pipeline

    zds = _zarr_ds(tmp_path)
    tds, work = _tiff_ds(tmp_path)
    registry = _registry(tmp_path, zds, tds)
    _done_rows_with_mains_provenance(tmp_path, registry, zds, tds)

    assert pipeline.submit_zarr_deskew_ticket(zds, registry) is None
    assert pipeline.submit_deskew_ticket(tds, work, registry) is None
    assert _queued(tmp_path) == []
    assert registry.get_stage(zds.dataset_key, "deskew")["status"] == "done"
    assert registry.get_stage(tds.dataset_key, "deskew")["status"] == "done"


def test_unset_map_mains_finished_ticket_reads_as_current(tmp_path, unset_env):
    """`_finished_ticket_fingerprint` (the collector's supersede check) reads a
    ticket main wrote as the current PSF and fingerprint, so it is accepted."""
    from opym.decon_config import decon_params_fingerprint

    from backfill import cli
    from backfill.pipeline import resolve_decon_psf

    queue = tmp_path / "jobs" / "queue"
    (tmp_path / "jobs" / "completed").mkdir(parents=True)
    queue.mkdir(parents=True)
    for key in ("zarr_ticket", "tiff_ticket"):
        name = f"DESKEW_{key}.json"
        text = json.dumps(GOLDEN[key]).replace("<TMP>", str(tmp_path))
        (tmp_path / "jobs" / "completed" / name).write_text(text)
        psf, fingerprint = cli._finished_ticket_fingerprint(queue / name)
        assert psf == str(resolve_decon_psf())
        assert fingerprint == decon_params_fingerprint()


def _set_map(tmp_path: Path, monkeypatch) -> None:
    d = tmp_path / "mapped"
    d.mkdir()
    psfs = {}
    for nm in (488, 561):
        p = d / f"psf_{nm}.tif"
        p.write_bytes(f"psf {nm}".encode())
        psfs[str(nm)] = str(p)
    (d / "psf_default.tif").write_bytes(
        b"psf default"
    )  # the TIFF path's channels have no nm
    spec = {
        "version": 1,
        "key": "excitation_nm",
        "psfs": psfs,
        "default": str(d / "psf_default.tif"),
    }
    (tmp_path / "psf_map.json").write_text(json.dumps(spec))
    monkeypatch.setenv(MAP_ENV, str(tmp_path / "psf_map.json"))


def test_negative_control_the_map_changes_the_tickets(tmp_path, unset_env, monkeypatch):
    _set_map(tmp_path, monkeypatch)
    built = _build_all(tmp_path)
    assert built["zarr_ticket"] != GOLDEN["zarr_ticket"]
    assert built["tiff_ticket"] != GOLDEN["tiff_ticket"]
    assert built["zarr_key"]["decon_params"] != GOLDEN["zarr_key"]["decon_params"]
    assert "psf_map_sig" in built["zarr_ticket"]["parameters"]


def test_negative_control_the_map_requeues_mains_rows(tmp_path, unset_env, monkeypatch):
    from backfill import pipeline

    zds = _zarr_ds(tmp_path)
    registry = _registry(tmp_path, zds)
    _done_rows_with_mains_provenance(tmp_path, registry, zds)
    _set_map(tmp_path, monkeypatch)

    assert pipeline.submit_zarr_deskew_ticket(zds, registry) is not None
    assert len(_queued(tmp_path)) == 1
