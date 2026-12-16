import json
import re
from functools import lru_cache
from pathlib import Path

# Deepest directory level below a sample folder that is searched for
# AcqSettings.txt (0 = the folder itself). Real datasets keep it at most three
# levels down (`<sample>/<cell>/<MMStack_Pos0>/AcqSettings.txt` from an
# experiment folder). Bounded and sorted, unlike the former `**` glob, which
# walked every tif-laden subtree on GPFS and picked an arbitrary file.
ACQ_SETTINGS_MAX_DEPTH = 3


def _token(word):
    """Pattern matching `word` as its own name token, not inside a longer word.

    Folder names mix `_`/`-` separated tokens (`..._NG_...`, `CaV-dHL60`) with
    camel-cased ones glued to a prefix (`memNG`, `Rab5cNG`, `50ulmlYGBeads`).
    A hit therefore needs either a non-letter (or the start) before it, or a
    lowercase letter/digit before a capitalised first letter. It must not run
    on into lowercase letters, so `Imaging`, `Long`, `Strong`, `Cavity`,
    `Zygote` and `desire` no longer match `ng`, `cav`, `yg` or `sir`.
    """
    return (
        r"(?:(?<![A-Za-z])(?i:%s)|(?<=[a-z0-9])%s(?i:%s))(?![a-z])"
        % (word, word[0].upper(), word[1:])
    )


def _number(digits):
    """A wavelength number that is not part of a longer digit run (dates, ids)."""
    return r"(?<!\d)%s(?!\d)" % digits


# Known fluorophore patterns and their standardized names. Patterns are
# case-sensitive on the ORIGINAL folder name (see `_token`); the case-folded
# alternatives are wrapped in `(?i:...)`.
FLUOROPHORES = {
    r"(?i:mng|gfp|calcein)|" + _token("ng"): 'GFP/mNG (488)',
    # `msca`/`msc`/`scarlet` alone miss bare "Sca"/"Sc" tokens (e.g.
    # "..._Sca_memNG", no leading "m") that real dataset folders use --
    # the `(?:^|[_-])sca?(?:[_-]|$)` alternative catches those as their own
    # underscore/hyphen-delimited token without turning into an unbounded
    # substring match that would false-positive on words like "tetraspeck"
    # or "escape" that merely contain "sc"/"sca".
    r"(?i:msca|msc|scarlet|tdtomato|tdtom|(?:^|[_-])sca?(?:[_-]|$))|"
    + _number("568"): 'mScarlet/CF568/TdTomato (561)',
    r"(?i:cf647)|" + _number("647") + "|" + _token("sir"): 'CF647/SiR (640)',
    r"(?i:hoechst|dapi|violet)": 'Hoechst/Violet (405)',
    r"(?i:beads)|" + _token("yg"): 'YG Beads (488 nm excitation)',
    _token("cav"): 'Calcein Violet (cav) [Excited by 405nm]',
    r"(?i:flm)": 'Fetal Liver Macrophage (flm)',
    # FYVE is a PI3P-binding probe domain fused to an existing FP (e.g.
    # "mSc2xFYVE"), not its own excitation line -- deliberately has no
    # wavelength number so it contributes to Detected_Channels for
    # reporting without affecting extraction_plan's has_488/has_561/etc
    # wavelength checks (same reasoning as excluding `flm` from channel
    # count, see scripts/probes/logic.py).
    r"(?i:2xfyve|fyve)": 'FYVE domain (PI3P probe, fused to GFP/mScarlet -- not a separate channel)',
}

def parse_name_for_fluorophores(name):
    # Match on the original-case name: `_token` uses capitalisation to tell
    # `memNG` from `Strong`.
    found = []
    for pattern, std_name in FLUOROPHORES.items():
        if re.search(pattern, name):
            found.append(std_name)
    return found

def find_acq_settings(folder, max_depth=ACQ_SETTINGS_MAX_DEPTH):
    """AcqSettings.txt files at the shallowest level under `folder` that has any
    (sorted by path; empty if none).

    Looks at `folder` itself and at most `max_depth` directory levels below it
    (a bounded breadth-first walk), so one call never descends into a whole
    acquisition tree and the "first" file is the same on every run.
    """
    found = []
    level = [Path(folder)]
    for _depth in range(max_depth + 1):
        next_level = []
        for d in level:
            candidate = d / "AcqSettings.txt"
            if candidate.is_file():
                found.append(candidate)
            if _depth < max_depth:
                try:
                    next_level.extend(
                        sorted(e for e in d.iterdir() if e.is_dir())
                    )
                except OSError:
                    continue
        if found:
            return found
        level = next_level
    return found


@lru_cache(maxsize=256)
def _load_acq_channels(path: str, mtime_ns: int) -> list:
    """The `channels` list of one AcqSettings.txt, cached per (file, mtime).

    Keying on the mtime means a rewritten settings file is re-read, and a file
    that does not exist yet is never cached (the caller only gets here once the
    file was found). Raises on unreadable or non-JSON content; failures are not
    cached either (lru_cache stores returns only).
    """
    with open(path, 'r') as f:
        return json.load(f).get("channels", [])


def analyze_folder(item):
    """Fluorophore analysis of ONE sample folder (what `analyze_directory`
    does per sub-folder). Returns the result dict, or None if `item` is not a
    directory."""
    item = Path(item)
    if not item.is_dir():
        return None

    dir_name = item.name

    # We look for AcqSettings.txt in the folder or a few levels below it
    # (e.g. cell_1/AcqSettings.txt)
    acq_files = find_acq_settings(item)

    config_types = []
    parsed_channels = []
    source = "None"

    if acq_files:
        # Parse the first AcqSettings.txt found
        try:
            channels = _load_acq_channels(
                str(acq_files[0]), acq_files[0].stat().st_mtime_ns
            )
            if channels:
                config_types = [c.get("config_", "") for c in channels]
                if len(config_types) == 1 and config_types[0] == "All Lasers":
                    source = "Folder Name (All Lasers in AcqSettings)"
                    parsed_channels = parse_name_for_fluorophores(dir_name)
                else:
                    source = "AcqSettings Config"
                    parsed_channels = config_types
        except Exception as e:
            source = f"Error Parsing JSON: {e}"
            parsed_channels = parse_name_for_fluorophores(dir_name)
    else:
        source = "Folder Name (No AcqSettings)"
        parsed_channels = parse_name_for_fluorophores(dir_name)

    return {
        "Folder": dir_name,
        "Source": source,
        "Raw_Configs": config_types,
        "Detected_Channels": parsed_channels
    }


def analyze_directory(base_dir):
    base_path = Path(base_dir)
    results = []

    for item in base_path.iterdir():
        result = analyze_folder(item)
        if result is not None:
            results.append(result)

    return results


if __name__ == "__main__":
    base_dir = "/mmfs2/scratch/SDSMT.LOCAL/bscott/DataUpload/"
    results = analyze_directory(base_dir)
    
    print(f"{'Folder Name':<50} | {'Source':<35} | {'Detected Channels'}")
    print("-" * 120)
    for r in sorted(results, key=lambda x: x['Folder']):
        chans = ", ".join(r['Detected_Channels']) if r['Detected_Channels'] else "Unknown"
        print(f"{r['Folder']:<50} | {r['Source']:<35} | {chans}")
