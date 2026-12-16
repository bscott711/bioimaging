"""PSF-03 (token-anchored fluorophore patterns) and PSF-04 (AcqSettings lookup that follows the
filesystem) for psf_tools.analyze_channels / psf_tools.extraction_plan."""

import json
import os
from pathlib import Path

import pytest

from psf_tools.analyze_channels import (
    ACQ_SETTINGS_MAX_DEPTH,
    find_acq_settings,
    parse_name_for_fluorophores,
)
from psf_tools.extraction_plan import get_extraction_plan

GFP = "GFP/mNG (488)"
MSCARLET = "mScarlet/CF568/TdTomato (561)"
CF647 = "CF647/SiR (640)"
YG = "YG Beads (488 nm excitation)"
CAV = "Calcein Violet (cav) [Excited by 405nm]"


# ---- PSF-03 -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "20200218_Imaging_run",
        "Long_exposure_test",
        "Strong_signal",
        "3DRenderingCell1",
        "processed_ngff",
        "petakit_testing",
        "20250101_Spring_Cell",
    ],
)
def test_words_ending_in_ng_do_not_add_a_gfp_channel(name):
    assert GFP not in parse_name_for_fluorophores(name)


@pytest.mark.parametrize(
    "name,absent",
    [
        ("20250101_Desire_run", CF647),  # "sir" inside a word
        ("20250101_Cavity_scan", CAV),  # "cav" inside a word
        ("20250101_Zygote_run", YG),  # "yg" inside a word
        ("run_20250647_a", CF647),  # 647 inside a longer digit run
        ("run_15680_a", MSCARLET),  # 568 inside a longer digit run
    ],
)
def test_substrings_inside_words_or_numbers_do_not_match(name, absent):
    assert absent not in parse_name_for_fluorophores(name)


@pytest.mark.parametrize(
    "name,present",
    [
        ("20250804-PY-FLM_memNG+2xFYVEmSC", GFP),
        ("20251016_JD_WT_Rab5cNG-memScar", GFP),
        ("20250910_py_FLM_PLCd_NG", GFP),
        ("20250919_py_FLM_PLCd_mNG", GFP),
        ("20251019_AR_Phagocytosis_FLM_NG_SYK-mSc_HL60-CF647", GFP),
        ("20250729_ND_Motility_CaV-dHL60_D1", CAV),
        ("20250910_AR_CaV-FLM_568-HL60", CAV),
        ("20250724-80micronPDMS_50ulmlYGBeads", YG),
        ("20251114_ND_YG-Beads", YG),
        ("20260115-YGbeads_in_PDMS", YG),
        ("20250906_AR_FLM-mem-mNG_CF568-HL60", MSCARLET),
        ("20251007_AR_HL60-568", MSCARLET),
        ("20251019_AR_Phagocytosis_FLM_NG_SYK-mSc_HL60-CF647", CF647),
        ("HL60_SiR_actin", CF647),
        ("HL60-647", CF647),
    ],
)
def test_real_style_names_still_match(name, present):
    assert present in parse_name_for_fluorophores(name)


# ---- find_acq_settings ------------------------------------------------------------------


def _acq(path: Path, configs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"channels": [{"config_": c} for c in configs]}))
    return path


def test_find_acq_settings_prefers_shallowest_and_is_sorted(tmp_path):
    deep = _acq(tmp_path / "b" / "c" / "AcqSettings.txt", ["x"])
    near_b = _acq(tmp_path / "b" / "AcqSettings.txt", ["x"])
    assert find_acq_settings(tmp_path) == [near_b]
    near_b.unlink()
    assert find_acq_settings(tmp_path) == [deep]
    sib1 = _acq(tmp_path / "a" / "AcqSettings.txt", ["x"])
    sib2 = _acq(tmp_path / "z" / "AcqSettings.txt", ["x"])
    deep.unlink()
    assert find_acq_settings(tmp_path) == [sib1, sib2]


def test_find_acq_settings_is_depth_bounded(tmp_path):
    too_deep = tmp_path
    for i in range(ACQ_SETTINGS_MAX_DEPTH + 1):
        too_deep = too_deep / f"d{i}"
    _acq(too_deep / "AcqSettings.txt", ["x"])
    assert find_acq_settings(tmp_path) == []
    ok = tmp_path
    for i in range(ACQ_SETTINGS_MAX_DEPTH):
        ok = ok / f"e{i}"
    p = _acq(ok / "AcqSettings.txt", ["x"])
    assert find_acq_settings(tmp_path) == [p]


# ---- PSF-04 -----------------------------------------------------------------------------


def _master(tmp_path: Path, exp="20250101_exp", sample="cell1") -> Path:
    d = tmp_path / exp / sample
    d.mkdir(parents=True)
    m = d / "cell1_MMStack_Pos0.ome.tif"
    m.touch()
    return m


def test_plan_picks_up_an_acqsettings_that_arrives_later(tmp_path):
    master = _master(tmp_path)
    # No AcqSettings yet, no fluorophore in the names: no channels.
    assert get_extraction_plan(master) == []
    # The settings file arrives (two configs, one per laser pair): the same process must see it.
    _acq(master.parent / "AcqSettings.txt", ["488 nm", "561 nm"])
    plan = get_extraction_plan(master)
    assert [(p[2]) for p in plan] == ["488nm", "561nm"]


def test_plan_follows_a_rewritten_acqsettings(tmp_path):
    master = _master(tmp_path)
    acq = _acq(master.parent / "AcqSettings.txt", ["488 nm", "561 nm"])
    assert [p[2] for p in get_extraction_plan(master)] == ["488nm", "561nm"]
    _acq(acq, ["405 nm", "640 nm"])
    st = acq.stat()
    os.utime(
        acq, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000)
    )  # distinct mtime on coarse clocks
    assert [p[2] for p in get_extraction_plan(master)] == ["405nm", "640nm"]


def test_plan_does_not_touch_sibling_samples(tmp_path):
    master = _master(tmp_path, sample="cell1")
    sibling = tmp_path / "20250101_exp" / "cell2"
    _acq(sibling / "AcqSettings.txt", ["488 nm", "561 nm"])
    assert get_extraction_plan(master) == []


def test_plan_from_names_still_works(tmp_path):
    master = _master(tmp_path, exp="20250906_AR_FLM-mem-mNG_CF568-HL60", sample="1-150")
    assert [p[2] for p in get_extraction_plan(master)] == ["488nm", "561nm"]
