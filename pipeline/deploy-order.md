# Deploy order across repos

Each repo's own README and instructions hold its deploy steps and its undo. This page holds only what no
single repo can state: the order when a change touches more than one of them. Nothing here is permission to
deploy: every step on a machine waits for the user's word.

## Two fixed rules

These come from the repos' own instructions and hold for every deploy.

- **opym and bioimaging go together.** bioimaging installs opym from the sibling folder with no pin, so a pull
  of one alone is a partial deploy that can remove scripts or break imports. Pull both in one step, then restart
  the receive, receive-backfill and backfill units, and the serve unit last.
- **Argus before the rig.** The receiver must understand what the rig sends before the rig sends it. After an
  opym pin bump in pymmcore-gui, the rig's environment is synced before its next scheduled backfill.

For everything else, judge the change: whatever must read a new form is deployed before anything writes it. A
writer may go first only when what it writes is still readable by the readers already deployed (an added
field, not a changed one).

## A change to a shared format

1. Change it in opym, with its golden vectors (`opym.testing`). Merge.
2. In each consumer that reads the format, bump the opym pin, run that repo's tests, merge.
   `python3 pipeline/check.py --ref origin/main` shows which pins have moved.
3. Deploy in the order below. Set `deployed` in [manifest.toml](manifest.toml) for each repo as it goes out.

## The usual order

The order of the 2026-11-07 deploy, which took a new opym to every consumer. It suits a change that stays
readable by older readers; a change that does not needs its readers moved ahead of step 1.

| Step | What | Note |
| --- | --- | --- |
| 1 | opym and bioimaging, together | The first fixed rule. |
| 2 | The other Argus services: CORE, opym-dashboard, opym-viewer | They read what step 1 writes (registry, stores, health files). |
| 3 | The viewers: argus-desktop, cell-cinema with chimerax-ngff, naparym-live | cell-cinema and chimerax-ngff share one opym install inside ChimeraX, so their pins move together and one deploy carries both. |
| 4 | The rig: pymmcore-gui | The second fixed rule. |

A change that only one repo reads or writes skips the rest of the table.

## Couplings to remember

These cross a repo boundary without going through a pin, so no check catches them.

- The receiver's idle-close message is matched as text by the rig. Do not reword it in opym.
- The 8-bit view buffers hold opym's square-root encoding; the encoder (MATLAB), the decoder (naparym-live's
  shader) and `opym.display` must agree.
- The `opym:` link format is an agreement between opym-dashboard, which writes links, and argus-desktop, which
  opens them (argus-desktop `CONTRACT.md`).
- The alignment sidecar is read by argus-desktop, chimerax-ngff and opym-dashboard; its reader is in opym.
- The live quality check unit lives in bioimaging's `deploy/` but runs CORE's code from CORE's own environment.
- On the rig, a pin bump must move no other package in the lock file; numpy and zarr stay where they are.

## What a deploy looks like, per repo

| Repo | How a merged change reaches production |
| --- | --- |
| opym, bioimaging | The services run from the checkouts: pull both, restart the units. |
| CORE | Runs from its checkout and its own environment. |
| opym-dashboard, opym-viewer | A user unit each; restart after the pull. |
| argus-desktop, cell-cinema | `./deploy` from a clean main, which verifies the installed copy and prints the undo. |
| chimerax-ngff | A wheel installed into the shared ChimeraX, with the pinned opym as a wheel beside it. |
| naparym-live | Its `deploy/` scripts: a host unit and a per-user client. |
| pymmcore-gui | The rig's launcher pulls the deploy branch at every launch, so a push to that branch is the deploy. |
| endor-s3 | `plan`, then `apply`, by hand. |
