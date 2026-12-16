"""Where a backfill deskew ticket is: queued, claimed, finished or gone.

Moved here from `backfill/cli.py` so `backfill/pipeline.py` (the submit side)
and the collection side share one definition. opym owns the ticket format and
the directory layout; these helpers only read it. A ticket `<jobs>/queue/X.json`
is `<jobs>/queue/.active_X.json` while a server works on it, `.requeue_X.json`
while the supervisor puts it back, and `<jobs>/completed|failed/X.json` after.
"""

from __future__ import annotations

import json
from pathlib import Path

from opym.decon_config import ticket_decon_fingerprint

_SPELLINGS = ("{name}", ".active_{name}", ".requeue_{name}")


def ticket_resolved(ticket_path: Path) -> tuple[bool, bool]:
    """(is_done, is_failed) -- mirrors `opym.petakit.wait_for_job`'s
    completed/failed marker convention (same filename, moved from
    `queue/` to `completed/` or `failed/`), checked once rather than
    blocking in a sleep loop.
    """
    base_dir = ticket_path.parent.parent
    done = (base_dir / "completed" / ticket_path.name).exists()
    failed = (base_dir / "failed" / ticket_path.name).exists()
    return done, failed


def ticket_lost(ticket_path: Path) -> bool:
    """True when a ticket is in none of the queue's directories, so it can
    never resolve (e.g. `/dev/shm/petakit_jobs` was cleared by a reboot).
    A server works on a ticket as `.active_<name>` in the lane it claimed it
    from, and the supervisor requeues through `.requeue_<name>` (see
    `opym.local_gpu_worker.requeue_claim`), so all three spellings count as
    in flight. Re-checks the finished directories last, since a server moves
    a ticket to `completed/` between our two looks."""
    base_dir = ticket_path.parent.parent
    name = ticket_path.name
    in_flight = any(
        (base_dir / lane / spelling.format(name=name)).exists()
        for lane in ("queue", "queue_live")
        for spelling in _SPELLINGS
    )
    return not in_flight and not any(ticket_resolved(ticket_path))


def ticket_in_flight(ticket_path: Path) -> bool:
    """Queued, claimed or being requeued: not finished and not lost."""
    return not any(ticket_resolved(ticket_path)) and not ticket_lost(ticket_path)


def finished_ticket_fingerprint(ticket_path: Path) -> tuple[str | None, str | None]:
    """(PSF, decon fingerprint) a finished ticket actually ran with,
    read from its JSON in `completed/`. ("?", "?") if it can't be read, which
    never matches the current settings, so the dataset is re-submitted
    rather than accepted on trust.

    The PSF is `psf_ref` (the `OPYM_DECON_PSF` file) when the ticket has one:
    a per-channel PSF-map ticket's `psf_path` is channel 0's mapped PSF, which
    never equals the default PSF, so comparing it would declare every finished
    map ticket superseded, every pass. The mapped files are covered by the
    `_s<sig>` suffix of the fingerprint."""
    finished = ticket_path.parent.parent / "completed" / ticket_path.name
    try:
        params = json.loads(finished.read_text())["parameters"]
    except (OSError, ValueError, KeyError, TypeError):
        return "?", "?"
    return params.get("psf_ref") or params.get(
        "psf_path"
    ) or None, ticket_decon_fingerprint(params)


def read_ticket_parameters(ticket_path: Path) -> dict | None:
    """The `parameters` of a ticket as submitted, wherever it is now (queued,
    claimed, requeued, completed or failed). None if it is nowhere or unreadable."""
    base_dir = ticket_path.parent.parent
    name = ticket_path.name
    places = [
        base_dir / lane / spelling.format(name=name)
        for lane in ("queue", "queue_live")
        for spelling in _SPELLINGS
    ] + [base_dir / "completed" / name, base_dir / "failed" / name]
    for place in places:
        try:
            params = json.loads(place.read_text())["parameters"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(params, dict):
            return params
    return None


def find_inflight_ticket(queue_dir: Path, data_dir: Path) -> Path | None:
    """The in-flight ticket in `queue_dir` whose payload `dataDir` is `data_dir`,
    named as it was submitted (`<queue_dir>/<name>.json`, whether it is queued or
    claimed as `.active_<name>` / `.requeue_<name>`), or None. A file that cannot
    be read or parsed (a ticket being claimed or moved between our two looks, a
    `.tmp`) is skipped: a miss only means the caller submits as it would have
    anyway."""
    try:
        want = Path(data_dir).resolve()
    except OSError:
        return None
    candidates: list[Path] = []
    for pattern in ("*.json", ".active_*", ".requeue_*"):
        candidates.extend(
            p for p in Path(queue_dir).glob(pattern) if p.suffix == ".json"
        )
    for path in sorted(candidates):
        try:
            found = Path(json.loads(path.read_text())["dataDir"]).resolve()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if found == want:
            name = path.name
            for prefix in (".active_", ".requeue_"):
                name = name.removeprefix(prefix)
            return path.with_name(name)
    return None
