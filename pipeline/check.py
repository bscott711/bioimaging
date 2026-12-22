"""Report how far the pipeline's repos have drifted from each other.

Reads ``pipeline/manifest.toml``, finds each repo's checkout in a workspace folder
(by default the folder that holds this repo and its siblings), and prints, per repo,
the commit it is on, the commit recorded as deployed, and the opym commit it pins with
how many commits that pin is behind opym's head.

It only reads: files of the checkouts and ``git`` queries. It writes nothing, fetches
nothing and imports nothing outside the standard library, so it runs with any
Python 3.11+ and never needs (or touches) a project's virtual environment:

    python3 pipeline/check.py                    # working trees, as checked out
    python3 pipeline/check.py --ref origin/main  # what each repo's main says
    python3 pipeline/check.py --strict           # exit 1 when the pins have drifted

``--ref`` reads the last fetched state of that ref; fetch the repos first if it
matters. A repo with no checkout in the workspace is reported, not an error.
``--workspace`` may be given several times when the checkouts sit in more than one folder.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

STAGES = (
    "acquire",
    "process",
    "analyse",
    "browse",
    "view",
    "store",
    "tooling",
    "retired",
)
_REQUIRED = (
    "name",
    "github",
    "visibility",
    "stage",
    "runs_on",
    "role",
    "dirs",
    "deploy",
    "pins",
    "deployed",
)
_SHA40 = re.compile(r"[0-9a-f]{40}")
# A pin is a full commit hash on a line that names opym: `opym = { git = ..., rev = "<sha>" }`,
# `"opym @ git+https://...@<sha>"`, `OPYM_REV=<sha>`. Comment lines are skipped, so a hash
# quoted in a comment is not mistaken for a second pin.
_PIN_LINE = re.compile(r"(?i)opym.*?\b([0-9a-f]{40})\b")


class ManifestError(ValueError):
    """The manifest is missing something the check needs."""


@dataclass
class PinReport:
    file: str
    shas: list[str]  # distinct pins found in the file; one is the normal case
    behind: int | None = None  # commits between the pin and the hub's head
    problem: str = ""  # why the pin could not be read or measured


@dataclass
class RepoReport:
    name: str
    stage: str
    checkout: str = ""  # path of the checkout that was found, "" when none
    head: str = ""  # commit the checkout (or --ref) is on
    deployed: str = ""  # from the manifest
    pins: list[PinReport] = field(default_factory=list)
    problem: str = ""


def load_manifest(path: Path) -> dict:
    """Read and validate the manifest; raise ManifestError naming what is wrong."""
    with open(path, "rb") as fh:
        manifest = tomllib.load(fh)
    repos = manifest.get("repo")
    if not isinstance(repos, list) or not repos:
        raise ManifestError(f"{path}: no [[repo]] entries")
    seen: set[str] = set()
    for i, repo in enumerate(repos):
        label = repo.get("name", f"entry {i + 1}")
        missing = [key for key in _REQUIRED if key not in repo]
        if missing:
            raise ManifestError(f"{path}: {label}: missing {', '.join(missing)}")
        if repo["name"] in seen:
            raise ManifestError(f"{path}: {label}: listed twice")
        seen.add(repo["name"])
        if repo["stage"] not in STAGES:
            raise ManifestError(f"{path}: {label}: unknown stage {repo['stage']!r}")
        if repo["visibility"] not in ("public", "private"):
            raise ManifestError(
                f"{path}: {label}: visibility must be public or private"
            )
        if not repo["dirs"]:
            raise ManifestError(f"{path}: {label}: dirs is empty")
        deployed = repo["deployed"]
        if deployed and not _SHA40.fullmatch(deployed):
            raise ManifestError(
                f"{path}: {label}: deployed must be a full commit hash or empty"
            )
        read = repo.get("deployed_read", "")
        if read and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", read):
            raise ManifestError(f"{path}: {label}: deployed_read must be YYYY-MM-DD")
    hub = manifest.get("hub", {}).get("name")
    if hub not in seen:
        raise ManifestError(f"{path}: [hub] name {hub!r} is not a listed repo")
    return manifest


def find_pins(text: str) -> list[str]:
    """Distinct opym commit pins in a file's text, in order of appearance."""
    found: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _PIN_LINE.search(line)
        if match and match.group(1) not in found:
            found.append(match.group(1))
    return found


def _git(checkout: Path, *args: str) -> str | None:
    """Output of a read-only git query in a checkout, None when it fails."""
    try:
        done = subprocess.run(
            ["git", "-C", str(checkout), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _find_checkout(workspaces: list[Path], dirs: list[str]) -> Path | None:
    for workspace in workspaces:
        for name in dirs:
            candidate = workspace / name
            if (candidate / ".git").exists():
                return candidate
    return None


def _read_file(checkout: Path, rel: str, ref: str | None) -> str | None:
    if ref:
        return _git(checkout, "show", f"{ref}:{rel}")
    try:
        return (checkout / rel).read_text(encoding="utf-8")
    except OSError:
        return None


def check(
    manifest: dict, workspace: Path | list[Path], ref: str | None = None
) -> list[RepoReport]:
    """One report per repo of the manifest, in manifest order.

    ``workspace`` is the folder that holds the checkouts, or several, searched in order.
    """
    workspaces = [workspace] if isinstance(workspace, Path) else list(workspace)
    hub_name = manifest["hub"]["name"]
    hub_entry = next(r for r in manifest["repo"] if r["name"] == hub_name)
    hub_checkout = _find_checkout(workspaces, hub_entry["dirs"])
    hub_ref = ref or "HEAD"
    hub_head = _git(hub_checkout, "rev-parse", hub_ref) if hub_checkout else None

    reports = []
    for repo in manifest["repo"]:
        report = RepoReport(
            name=repo["name"], stage=repo["stage"], deployed=repo["deployed"]
        )
        reports.append(report)
        checkout = _find_checkout(workspaces, repo["dirs"])
        if checkout is None:
            report.problem = "no checkout"
            continue
        report.checkout = str(checkout)
        report.head = _git(checkout, "rev-parse", ref or "HEAD") or ""
        if not report.head:
            report.problem = f"cannot read {ref or 'HEAD'}"
            continue
        for rel in repo["pins"]:
            text = _read_file(checkout, rel, ref)
            if text is None:
                report.pins.append(PinReport(rel, [], problem="file not found"))
                continue
            shas = find_pins(text)
            pin = PinReport(rel, shas)
            report.pins.append(pin)
            if not shas:
                pin.problem = "no opym pin in the file"
            elif len(shas) > 1:
                pin.problem = "more than one pin in the file"
            elif hub_head is None:
                pin.problem = f"no {hub_name} checkout to measure against"
            else:
                count = _git(
                    hub_checkout, "rev-list", "--count", f"{shas[0]}..{hub_head}"
                )
                if count is None:
                    pin.problem = f"pin is not in the {hub_name} checkout's history"
                else:
                    pin.behind = int(count)
    return reports


def drift(reports: list[RepoReport]) -> list[str]:
    """What --strict fails on, one line each; empty when the pins agree and are current."""
    lines = []
    pins = {sha for r in reports for p in r.pins for sha in p.shas}
    if len(pins) > 1:
        lines.append(f"{len(pins)} different opym pins are in use")
    for report in reports:
        for pin in report.pins:
            where = f"{report.name} ({pin.file})"
            if pin.problem:
                lines.append(f"{where}: {pin.problem}")
            elif pin.behind:
                lines.append(f"{where}: {pin.behind} commits behind")
    return lines


def _short(sha: str) -> str:
    return sha[:7] if sha else "-"


def render(reports: list[RepoReport], hub_name: str) -> str:
    rows = [("repo", "stage", "head", "deployed", f"{hub_name} pin", "behind", "note")]
    for report in reports:
        note = report.problem
        if report.deployed and report.head and report.deployed != report.head:
            note = "; ".join(filter(None, [note, "head differs from deployed"]))
        first = (report.name, report.stage, _short(report.head))
        if not report.pins:
            rows.append((*first, _short(report.deployed), "-", "-", note))
        for i, pin in enumerate(report.pins):
            behind = "-" if pin.behind is None else str(pin.behind)
            pin_note = "; ".join(filter(None, [note if i == 0 else "", pin.problem]))
            if len(report.pins) > 1:
                pin_note = "; ".join(filter(None, [pin.file, pin_note]))
            lead = first if i == 0 else ("", "", "")
            deployed = _short(report.deployed) if i == 0 else ""
            shown = ", ".join(_short(s) for s in pin.shas) or "-"
            rows.append((*lead, deployed, shown, behind, pin_note))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    out = []
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
        out.append("  ".join([*cells, row[-1]]).rstrip())
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Report the opym pins and commits of the pipeline's repos."
    )
    parser.add_argument(
        "--manifest", type=Path, default=here / "manifest.toml", help="manifest to read"
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        action="append",
        help="folder that holds the checkouts; repeat it for several, searched in order "
        "(default: the folder holding this repo)",
    )
    parser.add_argument(
        "--ref",
        help="read each repo at this ref (for example origin/main) instead of its working tree",
    )
    parser.add_argument(
        "--strict", action="store_true", help="exit 1 when the pins have drifted"
    )
    parser.add_argument("--json", action="store_true", help="print JSON, not a table")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
    except (OSError, tomllib.TOMLDecodeError, ManifestError) as exc:
        print(f"check: {exc}", file=sys.stderr)
        return 2
    workspaces = args.workspace or [here.parent.parent]
    reports = check(manifest, workspaces, args.ref)
    problems = drift(reports)
    if args.json:
        payload = {"repos": [asdict(r) for r in reports], "drift": problems}
        print(json.dumps(payload, indent=2))
    else:
        print(render(reports, manifest["hub"]["name"]))
        print()
        if problems:
            print("Drift:")
            print("\n".join(f"  {line}" for line in problems))
        else:
            print("No drift: every pin is the same commit and none is behind.")
        missing = [r.name for r in reports if r.problem == "no checkout"]
        if missing:
            where = ", ".join(str(w) for w in workspaces)
            print(f"Not checked (no checkout in {where}): {', '.join(missing)}")
    return 1 if args.strict and problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
