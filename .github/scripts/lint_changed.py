#!/usr/bin/env python3
"""Ruff without new debt: a change may not raise the number of findings in a file.

Usage:
  lint_changed.py --base REV [--ruff "uvx ruff"]

CI copies this file to .github/scripts/lint_changed.py; claude-brain's tools/fmt.py loads the
same file for the local format pass, so the two cannot drift. Standard library only.

It diffs merge-base(REV, HEAD)..HEAD (REV itself when there is no merge base, so an
empty-tree REV works) and looks at the Python files (.py, .pyi) the change added, copied,
modified or renamed. For each changed file it counts `ruff check` findings per rule code at
REV (the base blob, from the old path for a renamed file, fed to ruff on stdin; a new file
has none) and at HEAD. A (file, code) pair fails when the HEAD count is higher than the base
count, so reformatting or re-wrapping a line that carries an old finding cannot fail it.
`ruff format --check` applies only to files that are new or were format-clean at REV; a file
that was already unformatted at REV is not checked. With no ruff configuration in the
repository every ruff call gets --isolated, so a user-level config cannot make this and
fmt.py disagree. It never modifies a file.
Prints one summary line, then at most 20 lines: for each failing pair `file: code base->head`
followed by that file's HEAD findings of the code as `file:line code` (those on added lines
first), and `file: not formatted`.
Exit status: 0 clean or nothing to do, 1 new findings or unformatted files, 2 ruff or git error.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter, namedtuple
from pathlib import Path

MAX_FINDINGS = 20
MAX_MSG = 300
TIMEOUT = 120
MARKER = ".github/scripts/lint_changed.py"
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
PY_SUFFIXES = (".py", ".pyi")

# old is the path at the base revision, or None for a file that is new in the change.
Change = namedtuple("Change", "path old")


class ToolError(Exception):
    """A git or ruff failure; the message is printed, the exit status is 2."""


def git(args, cwd, stdin=None):
    """stdout of a git command, or None when it fails or cannot run."""
    try:
        p = subprocess.run(
            ["git", "--literal-pathspecs", *args],
            cwd=cwd,
            input=stdin,
            capture_output=True,
            timeout=TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def bounded(text):
    text = " ".join(text.split())
    return text[:MAX_MSG] + ("..." if len(text) > MAX_MSG else "")


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def has_config(top):
    """True for ruff.toml, .ruff.toml or a [tool.ruff] table in pyproject.toml."""
    if (top / "ruff.toml").is_file() or (top / ".ruff.toml").is_file():
        return True
    try:
        text = (top / "pyproject.toml").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(line.startswith("[tool.ruff") for line in text.splitlines())


def resolve_base(top, rev):
    """The merge base of rev and HEAD, or rev itself when there is none."""
    out = git(["merge-base", rev, "HEAD"], top)
    return out.decode("utf-8", "replace").strip() if out and out.strip() else rev


def changed_files(top, base, head=None, untracked=False):
    """Sorted Change list of .py/.pyi files that exist now, or None if git cannot diff.

    head None diffs base against the working tree; untracked adds files git does not track
    (and does not ignore), which are new. The copy of this script (MARKER) is never listed: it
    is exempt from its own check, here and so in fmt.py, which calls this function too.
    """
    rev = [base] if head is None else [base, head]
    out = git(["diff", "--name-status", "-z", "-M", "--diff-filter=ACMR", *rev], top)
    if out is None:
        return None
    found = {}
    tok = out.decode("utf-8", "replace").split("\0")
    i = 0
    while i < len(tok) and tok[i]:
        status = tok[i][0]
        if status in "RC" and i + 2 < len(tok):
            old, new = tok[i + 1], tok[i + 2]
            i += 3
        else:
            old = new = tok[i + 1]
            i += 2
        found[new] = None if status == "A" else old
    if untracked:
        raw = git(["ls-files", "-o", "--exclude-standard", "-z"], top) or b""
        for name in raw.decode("utf-8", "replace").split("\0"):
            if name:
                found[name] = None
    return sorted(
        (
            Change(p, o)
            for p, o in found.items()
            if p.endswith(PY_SUFFIXES) and p != MARKER and (top / p).is_file()
        ),
        key=lambda c: c.path,
    )


def added_lines(top, base, head, change):
    """The set of line numbers the change added or modified; None means every line."""
    if change.old is None:
        return None
    rev = [base] if head is None else [base, head]
    paths = [change.old] if change.old == change.path else [change.old, change.path]
    out = git(
        ["diff", "-U0", "--no-color", "--no-ext-diff", "-M", *rev, "--", *paths], top
    )
    if out is None:
        raise ToolError(f"cannot diff {change.path} against {base}")
    lines = set()
    for line in out.decode("utf-8", "replace").splitlines():
        m = HUNK.match(line)
        if m:
            start = int(m.group(1))
            count = 1 if m.group(2) is None else int(m.group(2))
            lines.update(range(start, start + count))
    return lines


def added_map(top, base, head, changes):
    return {c.path: added_lines(top, base, head, c) for c in changes}


def ruff_call(ruff, top, sub, flags, files, isolated, stdin=None, ok=(0, 1)):
    """Run `ruff <sub> <flags> [--isolated] <files>`; ToolError on a failure or exit not in ok."""
    args = [sub, *flags, *(["--isolated"] if isolated else []), *files]
    try:
        p = subprocess.run(
            [*ruff, *args], cwd=top, input=stdin, capture_output=True, timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"ruff timed out after {TIMEOUT}s")
    except OSError as e:
        raise ToolError(f"cannot run ruff: {bounded(str(e))}")
    if p.returncode not in ok:
        msg = bounded(
            p.stderr.decode("utf-8", "replace") or p.stdout.decode("utf-8", "replace")
        )
        raise ToolError(f"ruff {sub} failed (exit {p.returncode}): {msg}")
    return p


def parse_findings(p, top):
    """ruff's JSON (from a finished `check` call) as (repo-relative path, start row, code) tuples.

    Exit 1 means findings, so exit 1 with none parsed (empty output, a failed uvx) is an error.
    """
    real_top = os.path.realpath(top)
    out = []
    try:
        for item in json.loads(p.stdout.decode("utf-8", "replace") or "[]"):
            name = item["filename"]
            if os.path.isabs(name):
                name = os.path.relpath(os.path.realpath(name), real_top)
            out.append(
                (
                    os.path.normpath(name).replace(os.sep, "/"),
                    int(item["location"]["row"]),
                    item.get("code") or "syntax-error",
                )
            )
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ToolError("ruff check printed JSON that could not be parsed")
    if p.returncode == 1 and not out:
        msg = bounded(p.stderr.decode("utf-8", "replace") or "no output")
        raise ToolError(f"ruff check failed (exit 1) without reporting findings: {msg}")
    return out


def findings(ruff, top, files, isolated):
    """Every ruff finding in files as (repo-relative path, start row, code)."""
    if not files:
        return []
    p = ruff_call(
        ruff,
        top,
        "check",
        ["--output-format", "json", "--no-fix", "--force-exclude"],
        files,
        isolated,
    )
    return parse_findings(p, top)


def base_counts(ruff, top, base, changes, isolated):
    """{path: Counter of rule codes} for the changed files as they were at base.

    A new file has no findings; any other is read from the base blob (old path for a rename)
    and checked on stdin under its current path, so the same config applies.
    """
    counts = {}
    for c in changes:
        if c.old is None:
            counts[c.path] = Counter()
            continue
        blob = git(["show", f"{base}:{c.old}"], top)
        if blob is None:
            raise ToolError(f"cannot read {c.old} at {base}")
        p = ruff_call(
            ruff,
            top,
            "check",
            [
                "--output-format",
                "json",
                "--no-fix",
                "--force-exclude",
                "--stdin-filename",
                c.path,
            ],
            ["-"],
            isolated,
            stdin=blob,
        )
        counts[c.path] = Counter(code for _, _, code in parse_findings(p, top))
    return counts


def on_added(added, path, row):
    lines = added.get(path, set())
    return lines is None or row in lines


def regressions(found, base):
    """Sorted (path, code, base count, head count) for every pair whose count went up."""
    head = Counter((p, code) for p, _, code in found)
    return sorted(
        (p, code, base.get(p, Counter())[code], n)
        for (p, code), n in head.items()
        if n > base.get(p, Counter())[code]
    )


def report(found, base, added):
    """(lines, number of new findings): the head findings of each failing pair, with a header.

    The number of new findings is the sum of the increases; findings on added lines are listed
    first within a pair, which is only an ordering.
    """
    lines, new = [], 0
    for path, code, before, after in regressions(found, base):
        new += after - before
        rows = sorted(row for p, row, c in found if (p, c) == (path, code))
        rows = [r for r in rows if on_added(added, path, r)] + [
            r for r in rows if not on_added(added, path, r)
        ]
        lines.append(f"{path}: {code} {before}->{after}")
        lines.extend(f"{path}:{row} {code}" for row in rows)
    return lines, new


def format_clean(ruff, top, path, content, isolated):
    """True when ruff format would leave this content (for this path's config) unchanged."""
    p = ruff_call(
        ruff,
        top,
        "format",
        ["--check", "--force-exclude", "--stdin-filename", path],
        ["-"],
        isolated,
        stdin=content,
        ok=(0, 1, 2),
    )
    return p.returncode == 0


def format_eligible(ruff, top, base, changes, isolated):
    """(paths to format or format-check, count skipped): new files and files clean at base."""
    eligible, skipped = [], 0
    for c in changes:
        if c.old is None:
            eligible.append(c.path)
            continue
        blob = git(["show", f"{base}:{c.old}"], top)
        if blob is not None and format_clean(ruff, top, c.path, blob, isolated):
            eligible.append(c.path)
        else:
            skipped += 1
    return eligible, skipped


def print_bounded(items):
    for item in items[:MAX_FINDINGS]:
        print(item)
    if len(items) > MAX_FINDINGS:
        print(f"... and {len(items) - MAX_FINDINGS} more")


def check(top, rev, ruff):
    base = resolve_base(top, rev)
    changes = changed_files(top, base, "HEAD")
    if changes is None:
        raise ToolError(f"cannot diff against {rev}")
    if not changes:
        print("lint_changed: no changed Python files")
        return 0
    isolated = not has_config(top)
    files = [c.path for c in changes]
    found = findings(ruff, top, files, isolated)
    before = base_counts(ruff, top, base, changes, isolated)
    lines, new = report(found, before, added_map(top, base, "HEAD", changes))
    eligible, skipped = format_eligible(ruff, top, base, changes, isolated)
    bad = [
        p
        for p in eligible
        if not format_clean(ruff, top, p, (top / p).read_bytes(), isolated)
    ]
    print(
        f"lint_changed: checked {plural(len(files), 'file')}, {plural(new, 'new finding')}, "
        f"{len(bad)} not formatted; ignored {plural(len(found) - new, 'old finding')}, "
        f"skipped {plural(skipped, 'file')} unformatted at base"
    )
    print_bounded(lines + [f"{p}: not formatted" for p in bad])
    return 1 if new or bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="revision to diff against")
    ap.add_argument("--ruff", default="ruff", help='ruff command (default "ruff")')
    args = ap.parse_args(argv)
    top_raw = git(["rev-parse", "--show-toplevel"], ".")
    if top_raw is None:
        print("lint_changed: not a git repository")
        return 2
    try:
        return check(
            Path(top_raw.decode("utf-8", "replace").strip()),
            args.base,
            shlex.split(args.ruff),
        )
    except ToolError as e:
        print(f"lint_changed: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
