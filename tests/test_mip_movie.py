"""Contract for `load_channel_stack`'s stale-frame tolerance.

Pure Python -- writes tiny fake MIP TIFFs to tmp_path, no MATLAB, no GPU,
no real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from backfill.mip_movie import (
    _channel_color,
    load_channel_stack,
    normalize_for_video,
    subtract_time_floor,
    time_floor_map,
    time_floor_ratio,
    write_composite,
)


def test_stale_mismatched_frame_is_dropped_and_deleted(tmp_path):
    """Regression for a real failure (`.../20260304_YGbeads_30PDMS_AH/dhDF_2`):
    one MIP left over from a run with different crop/deskew geometry sat
    alongside a full run of correctly-sized frames, and `np.stack` raised
    "all input arrays must have the same shape". The stale frame must be
    dropped from the stack (not just from the count) and removed from disk
    so it isn't rediscovered on a later pass.
    """
    files: list[tuple[int, Path]] = []
    for t in range(3):
        p = tmp_path / f"x_C0_T{t:04d}_MIP_z.tif"
        tifffile.imwrite(p, np.full((10, 12), t, dtype=np.uint16))
        files.append((t, p))
    stale = tmp_path / "x_C0_T0003_MIP_z.tif"
    tifffile.imwrite(stale, np.zeros((7, 8), dtype=np.uint16))  # wrong shape
    files.append((3, stale))

    stack = load_channel_stack(files)

    assert stack.shape == (3, 10, 12)
    assert not stale.exists(), "the stale mismatched frame should be removed from disk"


def test_all_matching_frames_are_kept(tmp_path):
    files: list[tuple[int, Path]] = []
    for t in range(4):
        p = tmp_path / f"x_C0_T{t:04d}_MIP_z.tif"
        tifffile.imwrite(p, np.full((10, 12), t, dtype=np.uint16))
        files.append((t, p))

    stack = load_channel_stack(files)

    assert stack.shape == (4, 10, 12)
    for t in range(4):
        assert files[t][1].exists()


def test_composite_channel_two_is_magenta_never_red():
    """Channel 1 (the second) is magenta in every composite; the palette is opym's."""
    assert tuple(_channel_color(0)) == (0.0, 1.0, 0.0)
    assert tuple(_channel_color(1)) == (1.0, 0.0, 1.0)
    assert tuple(_channel_color(4)) == tuple(_channel_color(0)), "wraps past the fourth"


def test_composite_poster_of_two_channels_is_green_and_magenta(tmp_path):
    """Channel 0 alone lights green only, channel 1 alone lights red+blue (magenta)."""
    import imageio.v3 as iio

    bright = np.full((1, 8, 8), 255, np.uint8)
    dark = np.zeros((1, 8, 8), np.uint8)
    for stacks, expect in (
        ({0: bright, 1: dark}, (0, 255, 0)),
        ({0: dark, 1: bright}, (255, 0, 255)),
    ):
        out = tmp_path / f"c{expect[0]}.webm"
        poster = write_composite(stacks, out)[1]
        px = iio.imread(poster)[4, 4]
        assert all(abs(int(a) - b) <= 12 for a, b in zip(px, expect)), (px, expect)


def _floor_stack(t_len, seed=0):
    """Static x-ramp background + noise + an 8x8 object that moves every frame.
    Returns (stack uint16, object mask (T, Y, X) bool)."""
    rng = np.random.default_rng(seed)
    ny, nx = 48, 64
    ramp = np.linspace(100, 400, nx, dtype=np.float32)[None, :].repeat(ny, axis=0)
    stack = np.empty((t_len, ny, nx), dtype=np.uint16)
    mask = np.zeros((t_len, ny, nx), dtype=bool)
    for t in range(t_len):
        frame = ramp + rng.integers(0, 4, size=(ny, nx))
        y0 = (t % 5) * 9
        x0 = (t // 5) * 12 + (t % 5)
        frame[y0 : y0 + 8, x0 : x0 + 8] += 1000
        mask[t, y0 : y0 + 8, x0 : x0 + 8] = True
        stack[t] = frame.astype(np.uint16)
    return stack, mask


def _reference_normalize(stack):
    lo, hi = np.percentile(stack, [1.0, 99.8])
    scaled = (stack.astype(np.float32) - lo) / (hi - lo)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def test_time_floor_removes_static_background_keeps_moving_object(monkeypatch):
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    stack, mask = _floor_stack(24)
    out = normalize_for_video(stack).astype(np.float32)
    anymask = mask.any(axis=0)
    bg = out[:, ~anymask]
    assert bg.mean() < 10
    quarter = stack.shape[2] // 4
    bright = out[:, :, -quarter:][:, ~anymask[:, -quarter:]].mean()
    dim = out[:, :, :quarter][:, ~anymask[:, :quarter]].mean()
    assert abs(bright - dim) < 5
    for t in range(stack.shape[0]):
        assert out[t][mask[t]].mean() > 200


def test_time_floor_short_stack_is_production_rule(monkeypatch):
    from backfill.mip_movie import TIME_FLOOR_MIN_T

    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    short, _ = _floor_stack(TIME_FLOOR_MIN_T - 1)
    assert np.array_equal(normalize_for_video(short), _reference_normalize(short))
    full, _ = _floor_stack(TIME_FLOOR_MIN_T)
    assert not np.array_equal(normalize_for_video(full), _reference_normalize(full))


_OFF_VALUES = ["0", "false", "OFF", "no", "", "  ", "2", "maybe"]
_ON_VALUES = ["1", "true", "on", "yes", "TRUE", " On ", "yes\n"]


@pytest.mark.parametrize("value", _OFF_VALUES)
def test_time_floor_off_switch_is_production_rule(monkeypatch, value):
    stack, _ = _floor_stack(24)
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", value)
    assert np.array_equal(normalize_for_video(stack), _reference_normalize(stack))


@pytest.mark.parametrize("value", _ON_VALUES)
def test_time_floor_on_values_differ_from_production_rule(monkeypatch, value):
    stack, _ = _floor_stack(24)
    ref = _reference_normalize(stack)
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", value)
    assert not np.array_equal(normalize_for_video(stack), ref)


def test_time_floor_default_off_is_production_rule(monkeypatch, capsys):
    import backfill.mip_movie as mm

    def _boom(*a, **k):
        raise AssertionError("time_floor_map called with the floor off")

    monkeypatch.delenv("OPYM_MIP_TIME_FLOOR", raising=False)
    monkeypatch.setattr(mm, "time_floor_map", _boom)
    for stack in (_floor_stack(24)[0], _channel_stack(60)):
        assert np.array_equal(normalize_for_video(stack), _reference_normalize(stack))
    assert capsys.readouterr().out == ""


def test_time_floor_enabled_rows(monkeypatch):
    from backfill.mip_movie import time_floor_enabled

    monkeypatch.delenv("OPYM_MIP_TIME_FLOOR", raising=False)
    assert time_floor_enabled() is False
    for value in _OFF_VALUES:
        monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", value)
        assert time_floor_enabled() is False, value
    for value in _ON_VALUES:
        monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", value)
        assert time_floor_enabled() is True, value


def test_time_floor_leaves_single_frames_alone(monkeypatch):
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    stack, _ = _floor_stack(24)
    frame = stack[3]
    assert np.array_equal(normalize_for_video(frame), _reference_normalize(frame))


def test_subtract_time_floor_blocks_match_one_call():
    from backfill.mip_movie import subtract_time_floor

    stack, _ = _floor_stack(24)
    before = stack.copy()
    out = subtract_time_floor(stack, block_rows=7)
    expected = np.clip(
        stack.astype(np.float32) - np.percentile(stack, 10, axis=0), 0, None
    )
    assert out.dtype == np.float32
    assert np.allclose(out, expected, atol=1e-3)
    assert np.array_equal(stack, before)


def _channel_stack(peak, seed=0, t_len=24):
    """Same static background (about 15 counts + noise, zero border) for every
    channel; a 16x16 object (more than 0.2 % of the pixels) moves every frame
    and sets the white at about `peak`."""
    rng = np.random.default_rng(seed)
    ny, nx = 48, 64
    stack = np.zeros((t_len, ny, nx), dtype=np.uint16)
    for t in range(t_len):
        frame = np.zeros((ny, nx), dtype=np.float32)
        frame[2:-2, 2:-2] = 15 + rng.integers(0, 3, size=(ny - 4, nx - 4))
        y0 = 4 + (t % 5) * 7
        x0 = 4 + (t // 5) * 10
        frame[y0 : y0 + 16, x0 : x0 + 16] = peak
        stack[t] = frame.astype(np.uint16)
    return stack


def test_time_floor_per_channel_dim_gets_floor_bright_keeps_production(monkeypatch):
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    dim = _channel_stack(60)
    bright = _channel_stack(240)
    assert np.array_equal(normalize_for_video(bright), _reference_normalize(bright))
    out = normalize_for_video(dim)
    ref = _reference_normalize(dim)
    assert not np.array_equal(out, ref)
    off_object = ~(dim == 60).any(axis=0) & (dim.max(axis=0) > 0)
    assert out[:, off_object].mean() < ref[:, off_object].mean()


def test_time_floor_ratio_rows():
    assert time_floor_ratio(np.full((4, 4), 10, dtype=np.float32), 0.0) == 0.0
    assert time_floor_ratio(np.full((4, 4), 10, dtype=np.float32), -1.0) == 0.0
    assert time_floor_ratio(np.zeros((4, 4), dtype=np.float32), 100.0) == 0.0
    half = np.zeros((4, 4), dtype=np.float32)
    half[:2] = 10
    assert time_floor_ratio(half, 100.0) == pytest.approx(0.1)


def test_time_floor_decision_is_logged(monkeypatch, capsys):
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    dim = _channel_stack(60)
    bright = _channel_stack(240)
    normalize_for_video(dim)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert "time floor applied" in lines[0]
    ratio = time_floor_ratio(time_floor_map(dim), float(np.percentile(dim, 99.8)))
    assert f"{ratio:.3f}" in lines[0]
    normalize_for_video(bright)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "time floor skipped" in out
    normalize_for_video(dim[3])
    normalize_for_video(dim[:5])
    assert capsys.readouterr().out == ""
    normalize_for_video(dim, label="demo C1")
    assert "[mip_movie] demo C1: time floor applied" in capsys.readouterr().out


def test_subtract_time_floor_accepts_precomputed_floor():
    stack, _ = _floor_stack(24)
    floor = time_floor_map(stack)
    assert np.array_equal(
        subtract_time_floor(stack, floor=floor), subtract_time_floor(stack)
    )


def _step_stack(t_len=30, n_low=4, factor_bg=0.7, factor_obj=0.8, seed=3):
    """Gaussian-oval background (20 to 40 counts) + Poisson noise + a 6x6 object
    that moves every frame. The last `n_low` frames have the background times
    `factor_bg` and the object times `factor_obj`. Returns (stack, object masks,
    object core masks)."""
    rng = np.random.default_rng(seed)
    ny = nx = 96
    yy, xx = np.mgrid[:ny, :nx]
    oval = np.exp(-(((yy - 48) / 40.0) ** 2 + ((xx - 48) / 30.0) ** 2))
    bg = 20 + 20 * oval
    stack = np.empty((t_len, ny, nx), dtype=np.uint16)
    mask = np.zeros((t_len, ny, nx), dtype=bool)
    core = np.zeros((t_len, ny, nx), dtype=bool)
    for t in range(t_len):
        low = t >= t_len - n_low
        frame = rng.poisson(bg * (factor_bg if low else 1.0)).astype(np.float64)
        y0 = 8 + (t % 6) * 12
        x0 = 8 + (t // 6) * 14
        frame[y0 : y0 + 6, x0 : x0 + 6] += 100 * (factor_obj if low else 1.0)
        mask[t, y0 : y0 + 6, x0 : x0 + 6] = True
        core[t, y0 + 1 : y0 + 5, x0 + 1 : x0 + 5] = True
        stack[t] = frame.astype(np.uint16)
    return stack, mask, core


def test_time_floor_level_step_does_not_over_subtract(monkeypatch, capsys):
    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    stack, mask, core = _step_stack()
    out = normalize_for_video(stack)
    assert "time floor applied" in capsys.readouterr().out
    anymask = mask.any(axis=0)
    zero_frac = [float((out[t][~anymask] == 0).mean()) for t in range(30)]
    # tolerance 0.05: the dropped frames may clip a few more background pixels
    # than the normal frames, but not the large share the full floor would clip
    base = float(np.mean(zero_frac[:26]))
    for t in range(26, 30):
        assert zero_frac[t] <= base + 0.05
    obj_first = np.mean([out[t][mask[t]].mean() for t in range(26)])
    for t in range(26, 30):
        assert out[t][mask[t]].mean() > 0.5 * obj_first
        assert not (out[t][core[t]] == 0).any()


def test_time_floor_stable_stack_is_unscaled(monkeypatch, capsys):
    from backfill.mip_movie import time_floor_scales

    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    stack, _ = _floor_stack(24)
    scales = time_floor_scales(stack, time_floor_map(stack))
    assert np.array_equal(scales, np.ones(24, dtype=np.float32))
    assert np.array_equal(
        subtract_time_floor(stack, scales=np.ones(24, dtype=np.float32)),
        subtract_time_floor(stack),
    )
    capsys.readouterr()
    normalize_for_video(stack)
    assert "scaled down" not in capsys.readouterr().out


def test_time_floor_scales_rows(monkeypatch, capsys):
    from backfill.mip_movie import time_floor_scales

    monkeypatch.setenv("OPYM_MIP_TIME_FLOOR", "1")
    stack, _, _ = _step_stack()
    scales = time_floor_scales(stack, time_floor_map(stack))
    assert scales.dtype == np.float32
    assert (scales[-4:] < 1).all() and (scales[-4:] > 0).all()
    assert np.array_equal(scales[:-4], np.ones(26, dtype=np.float32))
    up, _, _ = _step_stack(factor_bg=1.4, factor_obj=1.2)
    assert np.array_equal(
        time_floor_scales(up, time_floor_map(up)), np.ones(30, dtype=np.float32)
    )
    zero = np.zeros((30, 8, 8), dtype=np.float32)
    assert np.array_equal(
        time_floor_scales(zero, np.zeros((8, 8), dtype=np.float32)),
        np.ones(30, dtype=np.float32),
    )
    capsys.readouterr()
    normalize_for_video(stack)
    assert "scaled down in 4 of 30 frames" in capsys.readouterr().out
