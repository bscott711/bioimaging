"""Tests of pipeline/check.py. Standard library and git only: no bioimaging or opym
import, so they run anywhere (`pytest pipeline/tests`), CI included."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

PIPELINE = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("pipeline_check", PIPELINE / "check.py")
check = importlib.util.module_from_spec(_spec)
sys.modules["pipeline_check"] = check  # dataclasses resolve annotations through it
_spec.loader.exec_module(check)

A = "a" * 40
B = "b" * 40


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        },
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    """Write the files, commit them, return the new commit."""
    if not (repo / ".git").exists():
        repo.mkdir(parents=True)
        _git(repo, "init", "-q", "-b", "main")
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c")
    return _git(repo, "rev-parse", "HEAD")


def _entry(name: str, pins: list[str], dirs: list[str] | None = None, **over) -> dict:
    entry = {
        "name": name,
        "github": f"x/{name}",
        "visibility": "private",
        "stage": "view",
        "runs_on": "somewhere",
        "role": "r",
        "dirs": dirs or [name],
        "deploy": "d",
        "pins": pins,
        "deployed": "",
    }
    entry.update(over)
    return entry


def _manifest(*entries: dict) -> dict:
    return {
        "schema": 1,
        "hub": {"name": "hub", "branch": "main"},
        "repo": list(entries),
    }


@pytest.fixture
def workspace(tmp_path):
    """A hub with three commits, and the hub's commits oldest first."""
    hub = tmp_path / "hub_local"
    shas = [_commit(hub, {"f": str(i)}) for i in range(3)]
    return tmp_path, shas


# --- reading a pin out of a file ---------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f'opym = {{ git = "https://github.com/bscott711/opym", rev = "{A}" }}',
        f'    "opym @ git+https://github.com/bscott711/opym@{A}",',
        f"OPYM_REV={A}",
        f"opym @ git+https://github.com/bscott711/opym@{A}",
    ],
)
def test_find_pins_reads_every_format_the_repos_use(text):
    assert check.find_pins(f"first line\n{text}\nlast line\n") == [A]


def test_find_pins_ignores_comments_other_hashes_and_short_hashes():
    text = (
        f"# the pin used to be opym {B}\n"
        f'other = {{ git = "https://example.invalid/other", rev = "{B}" }}\n'
        "opym rev abc1234 is too short to be a pin\n"
        f"OPYM_REV={A}\n"
    )
    assert check.find_pins(text) == [A]


def test_find_pins_reports_two_different_pins_in_one_file():
    assert check.find_pins(f"OPYM_REV={A}\nopym_other = {B}\nOPYM_REV={A}\n") == [A, B]


# --- the check ---------------------------------------------------------------------------


def test_a_pin_behind_the_hub_is_counted_and_fails_strict(workspace, capsys):
    root, (first, _, last) = workspace
    _commit(root / "old", {"pyproject.toml": f'opym = {{ rev = "{first}" }}\n'})
    _commit(root / "new", {"runtime/build": f"OPYM_REV={last}\n"})
    manifest = _manifest(
        _entry("hub", [], dirs=["hub", "hub_local"]),
        _entry("old", ["pyproject.toml"]),
        _entry("new", ["runtime/build"]),
        _entry("absent", ["pyproject.toml"]),
    )

    reports = {r.name: r for r in check.check(manifest, root)}

    assert reports["hub"].checkout.endswith("hub_local")  # second name in dirs
    assert reports["old"].pins[0].behind == 2
    assert reports["new"].pins[0].behind == 0
    assert reports["absent"].problem == "no checkout"
    problems = check.drift(list(reports.values()))
    assert "2 different opym pins are in use" in problems
    assert "old (pyproject.toml): 2 commits behind" in problems
    assert not any(line.startswith(("new", "absent")) for line in problems)


def test_no_drift_when_every_pin_is_the_hub_head(workspace):
    root, (*_, last) = workspace
    _commit(root / "one", {"pyproject.toml": f'opym = {{ rev = "{last}" }}\n'})
    _commit(root / "two", {"pyproject.toml": f'"opym @ git+https://x/opym@{last}"\n'})
    manifest = _manifest(
        _entry("hub", [], dirs=["hub_local"]),
        _entry("one", ["pyproject.toml"]),
        _entry("two", ["pyproject.toml"]),
    )

    assert check.drift(check.check(manifest, root)) == []


def test_checkouts_are_found_across_several_workspaces(workspace, tmp_path):
    root, (*_, last) = workspace
    other = tmp_path / "elsewhere"
    _commit(other / "far", {"pyproject.toml": f'opym = {{ rev = "{last}" }}\n'})
    manifest = _manifest(
        _entry("hub", [], dirs=["hub_local"]), _entry("far", ["pyproject.toml"])
    )

    assert check.check(manifest, root)[1].problem == "no checkout"
    found = check.check(manifest, [root, other])[1]
    assert found.checkout == str(other / "far")
    assert found.pins[0].behind == 0


def test_ref_reads_the_committed_file_not_the_working_tree(workspace):
    root, (first, _, last) = workspace
    repo = root / "one"
    _commit(repo, {"pyproject.toml": f'opym = {{ rev = "{last}" }}\n'})
    (repo / "pyproject.toml").write_text(
        f'opym = {{ rev = "{first}" }}\n'
    )  # uncommitted
    manifest = _manifest(
        _entry("hub", [], dirs=["hub_local"]), _entry("one", ["pyproject.toml"])
    )

    tree = check.check(manifest, root)[1].pins[0]
    committed = check.check(manifest, root, ref="main")[1].pins[0]

    assert (tree.shas, tree.behind) == ([first], 2)
    assert (committed.shas, committed.behind) == ([last], 0)


def test_unreadable_pins_are_reported_as_drift(workspace):
    root, (first, *_) = workspace
    _commit(
        root / "bad",
        {
            "none.toml": "numpy = 1\n",
            "two.toml": f"OPYM_REV={first}\nOPYM_REV={B}\n",
            "foreign.toml": f"OPYM_REV={A}\n",
        },
    )
    pins = ["none.toml", "two.toml", "foreign.toml", "missing.toml"]
    manifest = _manifest(_entry("hub", [], dirs=["hub_local"]), _entry("bad", pins))

    found = {p.file: p.problem for p in check.check(manifest, root)[1].pins}

    assert found == {
        "none.toml": "no opym pin in the file",
        "two.toml": "more than one pin in the file",
        "foreign.toml": "pin is not in the hub checkout's history",
        "missing.toml": "file not found",
    }
    assert (
        len(check.drift(check.check(manifest, root))) == 5
    )  # 4 files + "3 different pins"


# --- the command -------------------------------------------------------------------------


def _write_manifest(path: Path, pin_file: str) -> None:
    def block(name, dirs, pins):
        return (
            f'[[repo]]\nname = "{name}"\ngithub = "x/{name}"\nvisibility = "private"\n'
            f'stage = "view"\nruns_on = "s"\nrole = "r"\ndirs = {json.dumps(dirs)}\n'
            f'deploy = "d"\npins = {json.dumps(pins)}\ndeployed = ""\n\n'
        )

    path.write_text(
        'schema = 1\n[hub]\nname = "hub"\nbranch = "main"\n\n'
        + block("hub", ["hub_local"], [])
        + block("one", ["one"], [pin_file])
    )


def test_main_exit_codes_and_json(workspace, tmp_path, capsys):
    root, (first, _, last) = workspace
    _commit(root / "one", {"pyproject.toml": f'opym = {{ rev = "{first}" }}\n'})
    manifest = tmp_path / "m.toml"
    _write_manifest(manifest, "pyproject.toml")
    args = ["--manifest", str(manifest), "--workspace", str(root)]

    assert check.main(args) == 0  # a report, not a gate
    assert "2 commits behind" in capsys.readouterr().out
    assert check.main([*args, "--strict"]) == 1
    capsys.readouterr()
    assert check.main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["repos"][1]["pins"][0]["behind"] == 2
    assert payload["drift"] == ["one (pyproject.toml): 2 commits behind"]

    _commit(root / "one", {"pyproject.toml": f'opym = {{ rev = "{last}" }}\n'})
    assert check.main([*args, "--strict"]) == 0
    assert "No drift" in capsys.readouterr().out


def test_main_refuses_a_broken_manifest(tmp_path, capsys):
    bad = tmp_path / "m.toml"
    bad.write_text('[hub]\nname = "hub"\n[[repo]]\nname = "hub"\n')
    assert check.main(["--manifest", str(bad), "--workspace", str(tmp_path)]) == 2
    assert "missing github" in capsys.readouterr().err


# --- the real manifest -------------------------------------------------------------------


def test_the_repo_manifest_is_valid_and_public_safe():
    manifest = check.load_manifest(PIPELINE / "manifest.toml")
    names = [repo["name"] for repo in manifest["repo"]]
    assert {"opym", "bioimaging", "pymmcore-gui"} <= set(names)
    hub = next(r for r in manifest["repo"] if r["name"] == manifest["hub"]["name"])
    assert hub["pins"] == []  # the hub does not pin itself
    # The repo is public: the manifest must not grow addresses, ports or home paths.
    text = (PIPELINE / "manifest.toml").read_text()
    for forbidden in ("://", "@", "~/", "/home/", "/mmfs", "ssh "):
        assert forbidden not in text, forbidden


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stage": "elsewhere"}, "unknown stage"),
        ({"visibility": "secret"}, "visibility"),
        ({"dirs": []}, "dirs is empty"),
        ({"deployed": "abc1234"}, "full commit hash"),
        ({"deployed_read": "last week"}, "YYYY-MM-DD"),
    ],
)
def test_manifest_validation_names_the_fault(tmp_path, change, message):
    entry = _entry("hub", []) | change
    lines = ['[hub]\nname = "hub"\n[[repo]]']
    lines += [f"{key} = {json.dumps(value)}" for key, value in entry.items()]
    path = tmp_path / "m.toml"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(check.ManifestError, match=message):
        check.load_manifest(path)
