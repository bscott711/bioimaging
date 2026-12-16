"""synthetic_psf_bands: per-laser-band synthetic PSFs are in the measured PSF's frame, widen with the emission
wavelength, round-trip through the writer, and survive PetaKit's psf_gen_new edge-row clean-up.

Negative controls: a mirrored / mis-rotated PSF fails the frame checks, a 488 PSF fails the 561 band check, and the
81 x 31 x 31 measured-sized support fails the edge-row loss bound of the full-support (--keep-full) files. D05: the
decon files are the model support cropped to 81 x 31 x 31 around the peak, renormalised.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tifffile

from psf_tools import psf_lab_metrics as lm
from psf_tools import synthetic_opm_psf as S
from psf_tools import synthetic_psf_bands as B
from psf_tools.fit_synthetic_psf import PARAMS, load_measured, to_model

MEASURED = Path(B.MEASURED_PSF)
# a physically plausible model (not the fit: the tests must not depend on a fit file); flip_u as the measured frame needs
BASE = S.OPMPSFModel(
    na=0.77,
    na_ratio=1.3,
    wavelength_um=0.517,
    zern={4: 0.3, 7: 0.2, 11: 0.4},
    sheet_sigma_um=0.33,
    tail_frac=0.1,
    tail_len_um=2.8,
    lobe_amp=0.2,
    lobe_off_um=0.5,
    lobe_sigma_um=0.4,
    dz_um=0.1,
    flip_u=True,
    blur_u_px=0.3,
    blur_v_px=0.3,
)


# The 20261204 D02 fit (blur-free fallback, `fit_20261204_blurfree.json`, flip_u True, lambda_fit 0.517), values rounded to
# 4 decimals: lets the frame test run against the measured file with the real model, no fit file needed.
FIT_20261204 = {
    "na": 0.7204,
    "na_ratio": 1.2116,
    "z4": 1.301,
    "z5": 0.1843,
    "z6": -0.8546,
    "z7": 1.0326,
    "z8": 0.123,
    "z9": 0.1919,
    "z10": 0.16,
    "z11": 0.994,
    "z12": 0.0783,
    "z13": -0.0106,
    "z22": -0.0833,
    "sheet_sigma_um": 0.374,
    "tail_frac": 0.0236,
    "tail_len_um": 11.6914,
    "lobe_amp": 0.2282,
    "lobe_off_um": 0.5088,
    "lobe_sigma_um": 0.3041,
    "blur_u_px": 1.2584,
    "blur_v_px": 1.0403,
    "center_k": 1.4317,
    "center_u": -1.9384,
    "center_v": 0.392,
}


def _fit_model():
    x = np.array([FIT_20261204[p[0]] for p in PARAMS])
    return to_model(x, S.OPMPSFModel(wavelength_um=0.517, dz_um=0.1, flip_u=True))


@pytest.fixture(scope="module")
def band_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn_set")
    summary = B.write_set(
        out,
        BASE,
        0.517,
        B.DEFAULT_SUPPORT,
        fit_ref="in-test model",
        gate={"status": "passed"},
    )
    return out, summary


def test_band_table_covers_the_four_laser_lines():
    assert sorted(B.BANDS) == [405, 488, 561, 638]
    assert [B.BANDS[k]["em_nm"] for k in sorted(B.BANDS)] == [450, 517, 594, 665]


def test_band_model_scaling():
    assert B.DEFAULT_ZERN_SCALING == "radians"  # D04
    m = B.band_model(BASE, 0.517, 561, 594)
    assert m.wavelength_um == pytest.approx(0.594)
    assert m.zern == BASE.zern  # default: fitted radians unscaled
    assert m.sheet_sigma_um == pytest.approx(0.33 * 561 / 488)
    assert m.tail_frac == BASE.tail_frac and m.blur_u_px == BASE.blur_u_px  # not scaled
    m488 = B.band_model(BASE, 0.517, 488, 517)
    assert m488.zern == BASE.zern and m488.sheet_sigma_um == pytest.approx(
        BASE.sheet_sigma_um
    )


def test_opd_scaling_is_still_selectable():
    m = B.band_model(BASE, 0.517, 561, 594, "opd")
    assert m.zern[11] == pytest.approx(
        0.4 * 0.517 / 0.594
    )  # constant optical path error
    assert m.zern != B.band_model(BASE, 0.517, 561, 594).zern
    assert m.sheet_sigma_um == pytest.approx(0.33 * 561 / 488)
    with pytest.raises(ValueError):
        B.band_model(BASE, 0.517, 561, 594, "bogus")


def test_cli_defaults_to_radians_and_accepts_opd(tmp_path):
    base = _fit_model()
    fit = tmp_path / "fit.json"
    fit.write_text(
        json.dumps(
            {
                "wavelength_um": 0.517,
                "dz": 0.1,
                "results": [
                    {
                        "x": [FIT_20261204[p[0]] for p in PARAMS],
                        "flip_u": True,
                        "flip_k": base.flip_k,
                    }
                ],
            }
        )
    )
    nomeas = (
        tmp_path / "absent.tif"
    )  # no measured PSF: gate not checked, frame check skipped
    common = [
        "--fit",
        str(fit),
        "--measured",
        str(nomeas),
        "--support",
        "41",
        "101",
        "101",
        "--decon-crop",
        "41",
        "31",
        "31",
    ]
    B.main([*common, "--out-dir", str(tmp_path / "default")])
    B.main([*common, "--zern-scaling", "opd", "--out-dir", str(tmp_path / "opd")])
    d = json.loads((tmp_path / "default" / "set_summary.json").read_text())
    o = json.loads((tmp_path / "opd" / "set_summary.json").read_text())
    assert d["zern_scaling"] == "radians" and o["zern_scaling"] == "opd"

    def z405(out):
        return json.loads(next((tmp_path / out).glob("syn_ex405_*.json")).read_text())[
            "model"
        ]["zern"]["4"]

    assert z405("default") == pytest.approx(FIT_20261204["z4"], abs=1e-3)
    assert z405("opd") == pytest.approx(FIT_20261204["z4"] * 0.517 / 0.450, abs=1e-3)


@pytest.fixture(scope="module")
def full_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn_set_full")
    summary = B.write_set(
        out,
        BASE,
        0.517,
        B.DEFAULT_SUPPORT,
        fit_ref="in-test model",
        gate={"status": "passed"},
        keep_full=True,
    )
    return out, summary


def test_widths_grow_with_emission_wavelength_in_x_y_and_z(band_set):
    _, summary = band_set
    w = {v["emission_nm"]: v["lab_fwhm_um"] for v in summary["bands"].values()}
    assert summary["zern_scaling"] == "radians"  # the default set
    for ax in "zyx":
        assert B.check_widths_grow_with_wavelength(w, ax), (ax, w)
    assert B.check_widths_grow_with_wavelength(w), w
    assert summary["widths_grow_with_emission"]
    # negative control: the same widths in the wrong order are rejected
    assert not B.check_widths_grow_with_wavelength(
        {450: w[665], 517: w[594], 594: w[517], 665: w[450]}
    )


def test_a_488_psf_fails_the_561_band_check_and_its_own_passes(band_set):
    out, _ = band_set
    p488 = tifffile.imread(next(out.glob("syn_ex488_*.tif")))
    p561 = tifffile.imread(next(out.glob("syn_ex561_*.tif")))
    side488 = json.loads(next(out.glob("syn_ex488_*.json")).read_text())
    side561 = json.loads(next(out.glob("syn_ex561_*.json")).read_text())
    assert B.check_band(p488, side488)["ok"] and B.check_band(p561, side561)["ok"]
    wrong = B.check_band(p488, side561)  # negative control
    assert not wrong["ok"], wrong
    assert (
        wrong["rel_err"]["y"] < -0.04 and wrong["rel_err"]["z"] < -0.04
    )  # the 488 PSF is too narrow for 561
    # a sidecar whose wavelength disagrees with its own model is rejected too
    liar = {**side561, "emission_nm": 517}
    assert (
        not B.check_band(p561, liar)["wavelength_consistent"]
        and not B.check_band(p561, liar)["ok"]
    )


def test_writer_round_trip_spacing_sum_sidecar_and_map(band_set):
    from opym.petakit import resolve_psf_dz

    out, _ = band_set
    files = sorted(out.glob("syn_ex*.tif"))
    assert [f.name for f in files] == [
        "syn_ex405_em450_dz0.1.tif",
        "syn_ex488_em517_dz0.1.tif",
        "syn_ex561_em594_dz0.1.tif",
        "syn_ex638_em665_dz0.1.tif",
    ]
    assert resolve_psf_dz([str(f) for f in files]) == pytest.approx(0.1)
    for f in files:
        a = tifffile.imread(f)
        assert (
            a.dtype == np.float32 and a.shape == B.DEFAULT_DECON_CROP
        )  # D05: the crop, not the model support
        assert abs(float(a.astype(np.float64).sum()) - 1.0) < 1e-5 and (a >= 0).all()
        assert np.unravel_index(a.argmax(), a.shape) == tuple(n // 2 for n in a.shape)
        side = json.loads(f.with_suffix(".json").read_text())
        for key in (
            "laser_nm",
            "emission_nm",
            "fluorophores",
            "dz_psf",
            "xy_um",
            "theta_deg",
            "frame",
            "model",
            "fit_file",
            "gate",
            "gate_status",
            "lab_fwhm_um",
            "edge_row_loss",
            "assumptions",
        ):
            assert key in side, key
        assert (
            side["dz_psf"] == 0.1
            and side["xy_um"] == 0.136
            and side["theta_deg"] == 60.0
        )
    pmap = json.loads((out / "psf_map.json").read_text())
    assert set(pmap) == {"version", "key", "tolerance_nm", "psfs", "default"}
    assert (
        pmap["version"] == 1
        and pmap["key"] == "excitation_nm"
        and pmap["tolerance_nm"] == 5
        and pmap["default"] is None
    )
    assert sorted(pmap["psfs"]) == ["405", "488", "561", "638"]
    assert all(
        Path(p).is_absolute() and Path(p).exists() for p in pmap["psfs"].values()
    )


def test_decon_files_are_the_crop_around_the_peak_sum_one_and_the_map_points_at_them(
    full_set,
):
    """D05: the files in psf_map.json are the model support cropped to 81 x 31 x 31 centred on the peak voxel."""
    out, summary = full_set
    pmap = json.loads((out / "psf_map.json").read_text())
    assert summary["decon_crop_kuv"] == [81, 31, 31] and summary["support_kuv"] == list(
        B.DEFAULT_SUPPORT
    )
    for p in pmap["psfs"].values():
        assert not p.endswith("_full.tif")
        a = tifffile.imread(p)
        full = tifffile.imread(p.replace(".tif", "_full.tif"))
        assert a.shape == (81, 31, 31) and full.shape == B.DEFAULT_SUPPORT
        assert np.unravel_index(a.argmax(), a.shape) == (
            40,
            15,
            15,
        )  # the peak sits at the centre voxel
        assert abs(float(a.astype(np.float64).sum()) - 1.0) < 1e-6
        # it is exactly the slice of the full file around its peak (50, 50, 50), renormalised
        sl = full[10:91, 35:66, 35:66].astype(np.float64)
        np.testing.assert_allclose(a, sl / sl.sum(), rtol=0, atol=1e-7)
        side = json.loads(Path(p).with_suffix(".json").read_text())
        assert side["shape"] == [81, 31, 31] and side["model_support_kuv"] == list(
            B.DEFAULT_SUPPORT
        )
        assert side["crop_kuv"] == [81, 31, 31] and side["crop_origin_kuv"] == [
            10,
            35,
            35,
        ]
        assert side["crop_removed_mass"] == pytest.approx(
            1.0 - sl.sum() / full.astype(np.float64).sum(), abs=1e-6
        )
        assert 0.1 < side["crop_removed_mass"] < 0.6
        assert side["edge_row_loss"] == lm.psf_gen_new_edge_row_loss(
            a
        )  # of the cropped (written) file
        assert (
            side["edge_row_loss"]["subtracted"] > 0.1
        )  # like the measured PSF (27 %): reported, not gated


def test_keep_full_writes_unmapped_full_support_files_and_gates_their_edge_loss(
    full_set, tmp_path
):
    out, summary = full_set
    pmap = json.loads((out / "psf_map.json").read_text())
    fulls = sorted(out.glob("*_full.tif"))
    assert len(fulls) == 4 and not any(
        str(f.resolve()) in pmap["psfs"].values() for f in fulls
    )
    for f in fulls:
        loss = lm.psf_gen_new_edge_row_loss(tifffile.imread(f))
        assert loss["subtracted"] < 0.02 and loss["lost"] < 0.02, (f.name, loss)
        side = json.loads(f.with_suffix(".json").read_text())
        assert side["full_support_not_for_decon"] and side["shape"] == list(
            B.DEFAULT_SUPPORT
        )
    assert summary["edge_loss_ok"] and summary["max_edge_loss_full"] < 0.02
    # without --keep-full there are no full files
    assert not list(Path(tmp_path).glob("*_full.tif"))
    # negative control: a measured-sized full support loses much more than 2 %, so a --keep-full set would fail the gate
    small = B.write_set(
        tmp_path / "small",
        BASE,
        0.517,
        (81, 31, 31),
        decon_crop=(41, 31, 31),
        keep_full=True,
        bands={488: B.BANDS[488]},
    )
    assert not small["edge_loss_ok"] and small["max_edge_loss_full"] > 0.1


def test_crop_to_peak_centres_renormalises_and_refuses_an_oversized_crop():
    full = B.make_band_psf(BASE, B.DEFAULT_SUPPORT)
    # an off-centre peak is still centred by the crop
    shifted = np.roll(full, (5, -3, 4), axis=(0, 1, 2))
    crop, info = B.crop_to_peak(shifted, (41, 21, 21))
    assert crop.shape == (41, 21, 21) and np.unravel_index(
        crop.argmax(), crop.shape
    ) == (20, 10, 10)
    assert info["peak_kuv"] == [55, 47, 54] and info["crop_origin_kuv"] == [35, 37, 44]
    assert (
        float(crop.astype(np.float64).sum()) == pytest.approx(1.0, abs=1e-6)
        and 0 < info["crop_removed_mass"] < 1
    )
    with pytest.raises(ValueError):
        B.crop_to_peak(full, (121, 31, 31))
    with pytest.raises(ValueError):
        B.crop_to_peak(shifted, (101, 31, 31))  # does not fit around the shifted peak


def test_cropped_files_pass_band_and_frame_checks_with_negative_controls(band_set):
    out, summary = band_set
    for f in out.glob("syn_ex*.tif"):
        side = json.loads(f.with_suffix(".json").read_text())
        assert B.check_band(tifffile.imread(f), side)["ok"], f.name
    assert all(v["band_check_ok"] for v in summary["bands"].values())
    # negative control: a 488 crop still fails under the 561 sidecar
    side561 = json.loads(next(out.glob("syn_ex561_*.json")).read_text())
    assert not B.check_band(
        tifffile.imread(next(out.glob("syn_ex488_*.tif"))), side561
    )["ok"]


def test_edge_row_loss_formula_on_a_known_volume():
    a = np.zeros((6, 24, 5))
    a[:, 12, 2] = 1.0  # a line far from the edge rows: no background
    assert lm.psf_gen_new_edge_row_loss(a / a.sum()) == {"subtracted": 0.0, "lost": 0.0}
    b = (
        a / a.sum() + 0.001
    )  # constant offset: the formula subtracts exactly it (per column) and loses nothing else
    b /= b.sum()
    loss = lm.psf_gen_new_edge_row_loss(b)
    assert loss["subtracted"] == pytest.approx(
        0.001 * b.size / (a.sum() / a.sum() + 0.001 * b.size), rel=1e-6
    )


# ---------------------------------------------------------------- frame


def _thick(**kw):
    return replace(BASE, sheet_sigma_um=40.0, tail_frac=0.0, lobe_amp=0.0, **kw)


def test_generator_tilt_matches_orient_zyx_for_decon_tiff_staging():
    """Self-contained frame check, no data file. The staged frame is `orient_zyx_for_decon_tiff` (rot90 on the camera
    rows/cols): camera ROWS land on staged axis 2 un-flipped. A camera volume whose streak drifts +1.47 px/plane along
    its rows must therefore drift + along axis 2 after staging, and the generator's file (tilted axis = axis 2,
    flip_u True) must drift the same way. flip_u False (a wrongly handed model) drifts the other way."""
    from opym.utils import orient_zyx_for_decon_tiff

    cam = np.zeros((41, 61, 21))
    for k in range(41):
        cam[k, round(30 + 1.47 * (k - 20)), 10] = 1.0  # (k, camera row, camera col)
    staged = orient_zyx_for_decon_tiff(cam)
    assert staged.shape == (41, 21, 61)  # rows <- camera cols, cols <- camera rows
    s_staged = B.drift_u_per_k(staged)
    assert s_staged > 1.0
    shape = (41, 61, 21)  # raw (k, u, v)
    good = B.make_band_psf(_thick(), shape, taper_frac=0.0)
    assert B.drift_u_per_k(good) * s_staged > 0 and abs(
        B.drift_u_per_k(good)
    ) == pytest.approx(1.47, abs=0.25)
    bad = B.make_band_psf(
        _thick(flip_u=False), shape, taper_frac=0.0
    )  # negative control
    assert B.drift_u_per_k(bad) * s_staged < 0
    # the tilted axis is axis 2 of the file: swapping axes 1 and 2 (a plain "(k, u, v)" write) puts it on axis 1
    assert abs(B.drift_u_per_k(good.transpose(0, 2, 1))) < 0.3


def test_generated_psf_stands_upright_after_deskew_and_wrong_orientations_do_not():
    m = replace(BASE, na=0.8)
    f = B.make_band_psf(m, (81, 31, 31), taper_frac=0.15)
    assert B.frame_upright(f, m)["ok"], B.frame_upright(f, m)
    for name, bad in {
        "u mirrored": f[:, :, ::-1],
        "rot90 the wrong way": np.rot90(f, -1, axes=(1, 2)),
        "rot90 the other way": np.rot90(f, 1, axes=(1, 2)),
        "k mirrored": f[::-1],
    }.items():
        res = B.frame_upright(np.ascontiguousarray(bad), m)
        assert not res["ok"], (name, res)


@pytest.mark.skipif(
    not MEASURED.exists(),
    reason=f"measured PSF {MEASURED} not available (needs the /mmfs2 data share)",
)
def test_488_synthetic_correlates_best_with_the_measured_psf_in_the_identity_frame():
    meas_file = load_measured(MEASURED).transpose(0, 2, 1)  # back to the file frame
    m = B.band_model(_fit_model(), 0.517, 488, 517)
    f, _ = B.crop_to_peak(
        B.make_band_psf(m, B.DEFAULT_SUPPORT), B.DEFAULT_DECON_CROP
    )  # the shipped decon file (D05)
    res = B.frame_vs_measured(f, meas_file)
    assert (
        res["ok"]
        and res["r_identity"] > 0.95
        and res["r_identity"] > res["r_best_other"] + 0.005
    ), res
    # negative controls: each wrong orientation correlates worse than the identity and fails the check
    for name, bad in {
        "u mirrored": f[:, :, ::-1],
        "v mirrored": f[:, ::-1],
        "k mirrored": f[::-1],
        "rot90 wrong way": np.rot90(f, -1, axes=(1, 2)),
        "transposed": f.transpose(0, 2, 1),
    }.items():
        r = B.frame_vs_measured(np.ascontiguousarray(bad), meas_file)
        assert not r["ok"] and r["r_identity"] < r["r_best_other"], (
            name,
            r["r_identity"],
            r["r_best_other"],
        )
    # the measured file itself stands upright with flip_u True and not with False (the model's handedness)
    assert lm.upright_angle_deg(load_measured(MEASURED), 0.1, True) > 75
    assert lm.upright_angle_deg(load_measured(MEASURED), 0.1, False) < 60


def test_gate_metrics_pass_on_identity_and_fail_on_a_wide_psf():
    m = replace(BASE, na=0.8)
    p = S.raw_psf(m, (41, 31, 31))
    g = lm.gate_metrics(p, p, 0.1, True)
    assert (
        g["passed"]
        and g["peak_ratio"] == pytest.approx(1.0)
        and g["pearson_r_ge_0.05peak"] == pytest.approx(1.0)
    )
    wide = S.raw_psf(
        replace(m, blur_v_px=2.0), (41, 31, 31)
    )  # the 20261015 failure mode: x pinned wide by blur
    gw = lm.gate_metrics(wide, p, 0.1, True)
    assert (
        not gw["passed"]
        and gw["peak_ratio"] < lm.GATE_PEAK_RATIO_MIN
        and gw["fwhm_rel_err"]["x"] > lm.GATE_FWHM_REL
    )


def test_default_set_of_the_shipped_fit_grows_with_wavelength_in_x_y_and_z_and_opd_does_not_in_x():
    """D04: the DEFAULT band scaling (no argument) applied to the fitted 488 model gives lab widths that grow with
    the emission wavelength in x, y AND z; the opd option still shows the x non-monotony at 405 nm (negative control)."""
    base = _fit_model()
    default = {
        b["em_nm"]: B.expected_fwhm(B.band_model(base, 0.517, laser, b["em_nm"]))
        for laser, b in B.BANDS.items()
    }
    for ax in "zyx":
        assert B.check_widths_grow_with_wavelength(default, ax), (ax, default)
    opd = {
        b["em_nm"]: B.expected_fwhm(B.band_model(base, 0.517, laser, b["em_nm"], "opd"))
        for laser, b in B.BANDS.items()
    }
    assert not B.check_widths_grow_with_wavelength(opd, "x"), opd


def test_shipped_fit_band_widths_grow_with_wavelength_in_z_and_y_and_with_unscaled_zernike_radians_in_x():
    """Finding of run decon-crispness T05: with the D02 constant-OPD Zernike scaling, the fitted 488 aberrations
    (defocus 1.3, coma 1.0, spherical 1.0 rad) grow by 517/450 at 405 nm and widen x there (x 0.70 um against 0.61 at
    488); with the radians left alone every lab width grows with the emission wavelength."""
    base = _fit_model()
    opd, rad = {}, {}
    for laser, b in B.BANDS.items():
        opd[b["em_nm"]] = B.expected_fwhm(
            B.band_model(base, 0.517, laser, b["em_nm"], "opd")
        )
        rad[b["em_nm"]] = B.expected_fwhm(
            B.band_model(base, 0.517, laser, b["em_nm"], "radians")
        )
    assert B.check_widths_grow_with_wavelength(rad, "zy")
    assert B.check_widths_grow_with_wavelength(rad), rad
    assert B.check_widths_grow_with_wavelength(opd, "zy")
    # (the OPD rule's x at 405 nm is NOT checked here: it is the known defect above, left to the architect's call)
