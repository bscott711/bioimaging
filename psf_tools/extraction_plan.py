"""Builds the per-dataset channel extraction plan: which raw (dual-camera)
channel index maps to which output channel, for which fluorophore.

Previously duplicated (with a slightly different, unused 3-tuple variant)
between run_pipeline_cli.py and scripts/probes/extraction_plan_smoke.py; this is now
the single canonical implementation both import from.
"""

from __future__ import annotations

from pathlib import Path

from psf_tools.analyze_channels import analyze_folder, parse_name_for_fluorophores


def get_extraction_plan(target_path: Path) -> list[tuple[int, bool, str, int]]:
    """Returns a list of (raw_channel_index, is_top_camera, laser_name,
    output_channel_index) tuples describing how to remap this dataset's raw
    dual-camera channels into per-excitation output channels.

    `target_path` is the dataset's master `.ome.tif` file; the plan comes
    from `analyze_folder(target_path.parent)` (the sample folder), falling back
    to the name of `target_path.parent.parent` (the experiment folder) when the
    sample folder names no fluorophore. Only that one folder is scanned (its
    AcqSettings.txt, a few levels down at most); sibling sample folders are not
    touched. Nothing here is cached across calls except the parsed content of
    an AcqSettings.txt keyed by (file, mtime), so a settings file that arrives
    after a first lookup is seen on the next one.
    """
    base_dir = target_path.parent.parent
    match = analyze_folder(target_path.parent)
    if not match:
        return []

    detected = match["Detected_Channels"]
    if not detected:
        detected = parse_name_for_fluorophores(base_dir.name)

    raw_configs = match["Raw_Configs"]

    has_488 = any("488" in c for c in detected)
    has_405 = any("405" in c for c in detected)
    has_561 = any("561" in c for c in detected)
    has_640 = any("640" in c for c in detected)

    plan: list[tuple[int, bool, str, int]] = []
    out_c = 0

    if len(raw_configs) <= 1:
        if has_488:
            plan.append((0, True, "488nm", out_c))
            out_c += 1
        if has_405:
            plan.append((0, False, "405nm", out_c))
            out_c += 1
        if has_561:
            plan.append((1, True, "561nm", out_c))
            out_c += 1
        if has_640:
            plan.append((1, False, "640nm", out_c))
            out_c += 1
    else:
        for i, config in enumerate(raw_configs):
            config_lower = config.lower()
            if "488" in config_lower:
                plan.append((i * 2 + 0, True, "488nm", out_c))
                out_c += 1
            if "405" in config_lower:
                plan.append((i * 2 + 0, False, "405nm", out_c))
                out_c += 1
            if "561" in config_lower:
                plan.append((i * 2 + 1, True, "561nm", out_c))
                out_c += 1
            if "640" in config_lower:
                plan.append((i * 2 + 1, False, "640nm", out_c))
                out_c += 1

    return plan
