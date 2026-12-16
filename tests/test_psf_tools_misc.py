"""Review rows PSF-05/07/08/09/10/11/12/13/15 for psf_tools: deprecation, z-step from
the bead stack, sweep admission, far-corner axes, synthetic-PSF writer, cohort stage
reuse, and that the one-off scripts do nothing on import."""

import ast
import fnmatch
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---- PSF-05 --------------------------------------------------------------------------


def test_retrieve_pupil_phase_warns_deprecated():
    from psf_tools.phase_retrieve_psf import PSFModelParams, retrieve_pupil_phase

    params = PSFModelParams(
        na=1.35,
        wavelength_um=0.52,
        refractive_index=1.518,
        xy_pixel_size_um=0.136,
        dz_um=0.1,
    )
    psf = np.random.default_rng(0).random((5, 16, 16)) + 0.1
    with pytest.warns(DeprecationWarning, match="deprecated"):
        retrieve_pupil_phase(psf, params, n_iterations=1)


def test_importing_phase_retrieve_does_not_warn():
    # synthetic_opm_psf imports zernike_noll from it; that import must stay quiet.
    # A fresh interpreter: in-process the module is usually already imported and the
    # check would pass without importing anything.
    repo_root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            "import psf_tools.synthetic_opm_psf",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


# ---- PSF-07 --------------------------------------------------------------------------


def _acq_with_step(folder: Path, step) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "AcqSettings.txt").write_text(json.dumps({"stepSizeUm": step}))
    return folder / "stack.ome.tif"


def test_dz_psf_comes_from_the_bead_stack_and_a_mismatch_warns(tmp_path):
    from psf_tools.extract_bead_psf import resolve_dz_psf

    src = _acq_with_step(tmp_path, 0.2)
    with pytest.warns(UserWarning, match="does not match"):
        assert resolve_dz_psf(0.1, src) == 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_dz_psf(0.2, src) == 0.2  # agreement: quiet


def test_dz_psf_mismatch_is_also_printed(tmp_path, capsys):
    from psf_tools.extract_bead_psf import resolve_dz_psf

    src = _acq_with_step(tmp_path, 0.2)
    with pytest.warns(UserWarning):
        resolve_dz_psf(0.1, src)
    assert "does not match" in capsys.readouterr().out


def test_dz_psf_falls_back_to_the_typed_value_when_unreadable(tmp_path):
    from psf_tools.extract_bead_psf import resolve_dz_psf

    assert resolve_dz_psf(0.1, None) == 0.1
    assert resolve_dz_psf(0.1, tmp_path / "no_settings_here" / "stack.ome.tif") == 0.1
    assert resolve_dz_psf(0.1, _acq_with_step(tmp_path / "nostep", None)) == 0.1


# ---- PSF-08: sweep admission ---------------------------------------------------------


def test_submit_admitted_waits_for_a_live_lease_then_submits(tmp_path, monkeypatch):
    from opym import lanes

    from psf_tools import _sweep_common as sc

    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path))
    lanes.write_lease(["live"], tmp_path)
    calls = []
    done = threading.Event()

    def submit(**kw):
        calls.append(kw)
        return "ticket"

    def run():
        calls.append(("result", sc.submit_admitted(submit, a=1, poll_s=0.01)))
        done.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    time.sleep(0.15)
    assert not done.is_set() and calls == []  # blocked by the lease: nothing submitted
    lanes.release_lease(tmp_path)
    assert done.wait(5)
    assert calls == [{"a": 1}, ("result", "ticket")]


def test_submit_admitted_respects_the_inflight_cap(tmp_path, monkeypatch):
    from opym import lanes

    from psf_tools import _sweep_common as sc

    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path))
    monkeypatch.setenv("OPYM_BACKFILL_MAX_INFLIGHT", "2")
    q = lanes.backfill_queue_dir(tmp_path)
    q.mkdir(parents=True)
    (q / "a.json").write_text("{}")
    (q / "b.json").write_text("{}")
    done = threading.Event()
    out = []
    threading.Thread(
        target=lambda: (
            out.append(sc.submit_admitted(lambda: "ok", poll_s=0.01)),
            done.set(),
        ),
        daemon=True,
    ).start()
    time.sleep(0.15)
    assert not done.is_set()
    (q / "a.json").unlink()
    assert done.wait(5) and out == ["ok"]


def test_default_sweep_cap_when_env_unset(monkeypatch):
    from psf_tools import _sweep_common as sc

    monkeypatch.delenv("OPYM_BACKFILL_MAX_INFLIGHT", raising=False)
    assert sc.sweep_max_inflight() == sc.DEFAULT_SWEEP_MAX_INFLIGHT


@pytest.mark.parametrize(
    "module,flags",
    [
        ("psf_tools.sweep_deskew_angles", ["--psf", "--psf-dz-um"]),
        ("psf_tools.omw_rl_comparison", ["--psf", "--psf-dz-um"]),
        ("psf_tools.decon_psf_comparison", ["--dz-psf"]),
    ],
)
def test_sweeps_have_no_default_psf(module, flags):
    """OR-04: the PSF (and its z step) must be given; the old 20260622 default is
    gone."""
    mod = importlib.import_module(module)
    src = Path(mod.__file__).read_text()
    assert "20260622_averaged_psf" not in src
    if hasattr(mod, "_build_arg_parser"):
        parser = mod._build_arg_parser()
        for action in parser._actions:
            if any(f in action.option_strings for f in flags):
                assert action.required, action.option_strings


def test_decon_iteration_sweep_has_no_stale_psf_or_jobs_dir():
    src = Path(
        importlib.import_module("psf_tools.decon_iteration_sweep").__file__
    ).read_text()
    assert (
        "20260622_averaged_psf" not in src and 'Path.home() / "petakit_jobs"' not in src
    )


def test_decon_psf_comparison_watches_the_real_jobs_dir(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from psf_tools import decon_psf_comparison as D

    monkeypatch.setenv("PETAKIT_JOBS_DIR", str(tmp_path))
    (tmp_path / "completed").mkdir()
    ticket = SimpleNamespace(name="t1.json")
    (tmp_path / "completed" / "t1.json").touch()
    assert (
        D._wait_for_tickets([(ticket, "x")], "Decon") is True
    )  # found in <jobs>/completed, not ~/petakit_jobs


SWEEP_MODULES = (
    "sweep_deskew_angles",
    "omw_rl_comparison",
    "decon_iteration_sweep",
    "decon_psf_comparison",
)


def _submit_admitted_violations(src: str) -> list[str]:
    """Problems in one sweep module's source: a `submit_*_job` name used anywhere but as
    an argument of `submit_admitted(...)`, no `submit_admitted` call, or a ticket submit
    without `queue_dir`."""
    tree = ast.parse(src)
    problems = []
    allowed = set()  # id() of the Name nodes that are first argument of submit_admitted
    n_admitted = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "submit_admitted"
        ):
            n_admitted += 1
            if not node.args:
                problems.append(f"line {node.lineno}: submit_admitted without a submit")
                continue
            first = node.args[0]
            if isinstance(first, ast.Name) and fnmatch.fnmatch(
                first.id, "submit_*_job"
            ):
                allowed.add(id(first))
            if not any(k.arg == "queue_dir" for k in node.keywords):
                problems.append(
                    f"line {node.lineno}: submit_admitted without queue_dir"
                )
    if n_admitted == 0:
        problems.append("no submit_admitted call")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Name):
            names = [(node.id, node.lineno, id(node))]
        elif isinstance(node, ast.Attribute):
            names = [(node.attr, node.lineno, id(node))]
        for name, lineno, nid in names:
            if fnmatch.fnmatch(name, "submit_*_job") and nid not in allowed:
                problems.append(f"line {lineno}: {name} used outside submit_admitted")
    return problems


def _sweep_source(name: str) -> str:
    return (
        Path(__file__).resolve().parents[1] / "psf_tools" / f"{name}.py"
    ).read_text()


@pytest.mark.parametrize("name", SWEEP_MODULES)
def test_every_sweep_submits_through_admission_with_the_admission_queue(name):
    """PSF-08: tickets go through `submit_admitted` and into
    `lanes.backfill_queue_dir()`, never straight to `submit_*_job` and never to the
    module-constant queue."""
    assert _submit_admitted_violations(_sweep_source(name)) == []


def test_the_sweep_admission_check_catches_a_direct_submit_and_a_missing_queue_dir():
    src = _sweep_source("decon_psf_comparison")
    direct = src.replace(
        "submit_admitted(\n            submit_remote_decon_job,",
        "submit_remote_decon_job(",
        1,
    )
    assert direct != src
    assert any(
        "outside submit_admitted" in p for p in _submit_admitted_violations(direct)
    )
    no_queue = src.replace("queue_dir=lanes.backfill_queue_dir(),", "", 1)
    assert no_queue != src
    assert any("without queue_dir" in p for p in _submit_admitted_violations(no_queue))


# ---- PSF-09 --------------------------------------------------------------------------


def test_far_corner_median_uses_the_yx_corner_of_a_yxz_tiff():
    from psf_tools.decon_v2_trial import far_corner_median

    ny, nx, nz = 100, 70, 50
    dsr = np.full((ny, nx, nz), 1000.0)
    dsr[:40, :40, :] = 7.0  # the y-x corner, all z
    assert far_corner_median(dsr) == 7.0
    # The old slice `dsr[:, :40, :40]` (x < 40, z < 40, all y) would have seen mostly
    # 1000.
    assert float(np.median(dsr[:, :40, :40])) != 7.0


# ---- PSF-10/11 -----------------------------------------------------------------------


def test_channel_model_488_keeps_the_fit_wavelength_and_561_rescales():

    from psf_tools.make_synthetic_psfs import EM_561, channel_model
    from psf_tools.synthetic_opm_psf import OPMPSFModel

    base = OPMPSFModel(wavelength_um=0.5205, zern={4: 0.3, 11: 0.2})
    m488 = channel_model(base, 0.5205, "488")
    assert (
        m488.wavelength_um == 0.5205 and m488.zern == base.zern
    )  # PSF-11: no reset to 0.517, no rescale needed
    m561 = channel_model(base, 0.5205, "561")
    assert m561.wavelength_um == EM_561
    assert m561.zern[4] == pytest.approx(0.3 * 0.5205 / EM_561)


def test_make_synthetic_psfs_writes_the_index_where_told(tmp_path, monkeypatch):
    from psf_tools import make_synthetic_psfs as M

    # Stub the heavy parts; only the index location matters here.
    monkeypatch.setattr(M, "to_model", lambda x, m: m)
    monkeypatch.setattr(M, "raw_psf", lambda m, shape: np.ones(shape))
    monkeypatch.setattr(
        M, "save_psf", lambda path, psf, m, meta: Path(path).write_bytes(b"")
    )
    fit = tmp_path / "fit.json"
    fit.write_text(
        json.dumps(
            {
                "wavelength_um": 0.52,
                "dz": 0.1,
                "results": [
                    {"x": [0.0], "flip_u": False, "flip_k": False, "log_rms": 0.1}
                ],
            }
        )
    )
    out_dir = tmp_path / "ws" / "a" / "psfs"
    explicit = tmp_path / "elsewhere" / "idx.json"
    assert (
        M.main(
            ["--fit", str(fit), "--out-dir", str(out_dir), "--psfs-json", str(explicit)]
        )
        == 0
    )
    assert set(json.loads(explicit.read_text())) == {
        f"{k}_{c}" for k in ("syn", "synL", "synL_sa0") for c in ("488", "561")
    }
    assert not (tmp_path / "ws" / "psfs.json").exists()
    assert (
        M.main(["--fit", str(fit), "--out-dir", str(out_dir)]) == 0
    )  # default: unchanged workspace layout
    assert (tmp_path / "ws" / "psfs.json").is_file()


# ---- PSF-12 --------------------------------------------------------------------------


def test_has_all_staged_needs_every_channel_and_timepoint(tmp_path):
    from psf_tools.decon_v2_cohort import has_all_staged

    for t in (3, 4, 5):
        (tmp_path / f"cellA_C0_T{t:03d}.tif").touch()
    assert has_all_staged(tmp_path, "cellA", (0,), [3, 4, 5])
    assert any(
        tmp_path.glob("*.tif")
    )  # the old `any(*.tif)` test said "staged" for the next line's case too
    assert not has_all_staged(
        tmp_path, "cellA", (0,), [2, 3, 4, 5]
    )  # a larger --ts-around no longer skips staging
    assert not has_all_staged(tmp_path, "cellA", (0, 1), [3])
    assert not has_all_staged(tmp_path / "missing", "cellA", (0,), [3])


def test_cohort_cli_fails_early_without_a_cohort(monkeypatch, capsys):
    from psf_tools import decon_v2_cohort as C

    monkeypatch.delenv("OPYM_SEG_ROOT", raising=False)
    with pytest.raises(SystemExit) as e:
        C.main(["run", "--cells", "x"])
    assert e.value.code == 2
    assert "OPYM_SEG_ROOT" in capsys.readouterr().err


# ---- PSF-13/15 -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "module", ["psf_tools.measure_psf", "psf_tools.measure_data_psf"]
)
def test_measure_scripts_do_nothing_on_import_and_take_arguments(module):
    mod = importlib.import_module(
        module
    )  # used to read /mmfs files and print at import
    assert callable(mod.main)
    with pytest.raises(SystemExit):
        mod.main([])  # required arguments


def test_plot_master_psf_does_nothing_on_import_and_takes_arguments(capsys):
    mod = importlib.import_module("psf_tools.plot_master_psf")
    assert callable(mod.main)
    with pytest.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        mod.main([])  # --psf is required
    assert e.value.code == 2


def test_plot_master_psf_writes_the_png_next_to_the_psf(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from psf_tools.plot_master_psf import main

    p = tmp_path / "psf.tif"
    tifffile.imwrite(p, np.random.default_rng(0).random((6, 8, 8)).astype(np.float32))
    main(["--psf", str(p)])
    assert (tmp_path / "psf.png").is_file()
    main(["--psf", str(p), "--out", str(tmp_path / "o.png")])
    assert (tmp_path / "o.png").is_file()


def test_measure_psf_runs_on_a_synthetic_psf(tmp_path, capsys):
    from psf_tools.measure_psf import main

    z, y, x = np.indices((21, 21, 21))
    psf = np.exp(
        -(
            (z - 10) ** 2 / (2 * 2.0**2)
            + (y - 10) ** 2 / (2 * 1.5**2)
            + (x - 10) ** 2 / (2 * 1.5**2)
        )
    )
    p = tmp_path / "psf.tif"
    tifffile.imwrite(p, psf.astype(np.float32))
    main(["--psf", str(p), "--dz-um", "0.1"])
    out = capsys.readouterr().out
    assert "not skew-corrected" in out and "Z=0.20" in out


def test_opym_dir_is_the_imported_opym():
    import opym

    from psf_tools import decon_v2_trial as T

    assert T.OPYM_DIR == Path(opym.__file__).resolve().parent
