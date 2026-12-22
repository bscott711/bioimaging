# What runs where

The pipeline lives on two machines, with a storage server beside them. This page is what a read-only inventory
of both found on 2026-12-21: which repos are checked out where, on which commit, what is running, and where the
machines differ from what the repos say. Nothing was pulled, fetched or restarted to produce it.

It is a dated reading, not a live view. The commits are also in [manifest.toml](manifest.toml) (`deployed`),
which is what to update when something is deployed; refresh this page when its layout facts change.

## The three places

| Place | What it is | What it does in the pipeline |
| --- | --- | --- |
| The microscope PC (`EEP230-OPM`, Windows) | The PC at the rig | Runs pymmcore-gui, which acquires, saves locally, and sends to Argus through SSH port forwards. |
| Argus (`micro001`, Linux, two GPUs) | The processing and viewing server | Receives, processes, serves the dashboard and the viewers. Users work on it in remote desktop sessions. |
| Endor | S3-compatible storage | Holds stores that ChimeraX opens over S3. |

The two machines reach each other only through SSH: the rig forwards local ports to Argus's loopback receivers,
and Argus reaches the rig through a reverse tunnel when that is up.

## Argus

### Checkouts

Every pipeline repo is checked out under `~/projects/science/`, each on `main` with nothing uncommitted;
endor-s3 is under `~/projects/infra/`. opym's folder is named `opym_local`. `~/claude-brain` is a link to the
checkout in `science/`. Work on a repo happens in worktrees under `~/projects/.worktrees/<repo>/`, never in a
checkout that a service runs from.

### What is running

All are systemd user units. The unit files for the first six are in `deploy/` of this repo.

| Unit | Runs | From |
| --- | --- | --- |
| `opym-receive` | opym's stream receiver and live lane | bioimaging's checkout and `.venv` |
| `opym-receive-backfill` | opym's receiver for finished stores | bioimaging's checkout and `.venv` |
| `opym-serve` | opym's GPU supervisor | bioimaging's checkout and `.venv` |
| `opym-backfill` | bioimaging's watch loop (`--watch 120`) | bioimaging's checkout and `.venv` |
| `opym-once-roll` | bioimaging's once roll | bioimaging's checkout and `.venv-once` |
| `opym-live-qc` | CORE's `celldet-live-qc` | CORE's checkout and `.venv` |
| `opym-dashboard` | the dashboard, started with `uv run` | opym-dashboard's checkout |
| `opym-viewer` | the 3D viewer under ParaView's `pvpython` | opym-viewer's checkout |
| `naparym-live-host` | the shared live napari view | an installed release under `~/opt/naparym-live` |
| `opym-logrotate` (timer) | log rotation, hourly | the config in this repo's `deploy/` |

So three services of opym's code and two of bioimaging's run from one checkout and two environments, and the
commit they load is whatever `opym_local` and `bioimaging` are on when a unit restarts.

### Installed copies

| What | Where | How its commit is known |
| --- | --- | --- |
| naparym-live | `~/opt/naparym-live`, a `current` link to a dated release | The release folder's name carries the commit. |
| cell-cinema | `~/opt/cell-cinema`, and a wheel inside the shared ChimeraX | A `DEPLOYED` file records commit, time and wheel version. |
| argus-desktop | `~/opt/argus-desktop`, with a dated runtime environment | No marker. The installed files match the repo's main. |
| chimerax-ngff | A wheel inside the shared ChimeraX | Only the version number (0.6.1); no commit is recorded. |
| opym inside ChimeraX | A wheel beside the two bundles | The marker `opym.pinned-commit`. |
| channelaligner | `~/opt/chanalign`, four old releases | Retired; nothing should use it once argus-desktop no longer does. |

### Which opym each part loads

Every one of these reports version 0.5.0, so only the commit tells them apart.

| opym commit | Date | Loaded by |
| --- | --- | --- |
| `4f26b1a` | 2026-12-16 (main) | The five units that run from bioimaging's environments, through the `opym_local` checkout |
| `11a7adb` | 2026-12-07 | opym-dashboard, argus-desktop's napari runtime, the shared ChimeraX (chimerax-ngff and cell-cinema) |
| `b9189d2` | 2026-11-07 | opym-viewer, CORE (the live check), naparym-live; and the microscope PC |

## The microscope PC

### The folder the GUI runs from

Everything the GUI uses sits in one folder, `pymmcore-gui\` in the rig user's home, as sibling checkouts. The GUI was
closed when this was read.

| Repo | Branch | Commit | Note |
| --- | --- | --- | --- |
| pymmcore-gui | `rig-deploy` | `67c127e` | 11 commits ahead of main. Its environment holds opym `b9189d2`, matching its pin. |
| CRISPy | `feat/piezo-led-joystick-on-ui-polish` | `a105325` | Matches `siblings.txt`. One uncommitted edit, to `pyproject.toml`, exists only on this PC. |
| pymmcore-widgets | `feat/stage-set-origin` | `6c95e6c` | Matches `siblings.txt`. |
| ndv | `main` | `599aff7` | `siblings.txt` names `23e24e5`: the rig is newer than what CI tests against. |
| peach-pit-plugin | `fix/link-logging-and-dns-hint` | `07c8e8c` | One commit ahead of its main. |
| PEACH-PIT, superqt | `main` | | superqt is the fork pymmcore-gui installs from its main branch. |

Four of the rig's repos run a branch that is not main, so a checkout of main elsewhere is not what the rig runs.

### Launch and schedule

- The desktop icon's launcher pulls `rig-deploy`, then starts the GUI. Its log shows the last successful pull
  on 2026-12-11 and a failed one on 2026-12-15 ("Cannot fast-forward to multiple branches"), after which it
  launched as it was. The checkout was level with `rig-deploy` when read, so nothing was missed; the cause of
  the failure is not established. The same message appeared on 2026-11-05.
- The scheduled task `opym-backfill-send` is ready but has no next run. It last ran on 2026-11-08, with
  success. Whether it is meant to be started by hand is the user's to say.

### Other checkouts on the PC

Not used by the GUI: an older separate opym checkout on a feature branch, microscope-control (pymmcore-gui's
predecessor), an early pymmcore-gui clone, Micro-Manager sources, and third-party microscope projects. Two
folders there (`gputesting`, `opm_processing\opmprocessing`) are git folders with no commit and no remote, so
their contents exist only on that PC.

## Where the machines differ from what the repos say

| Finding | Why it matters |
| --- | --- |
| Three opym commits are loaded on Argus, and the oldest is also the rig's. | A format change in opym reaches the services at their next restart but reaches each consumer only when its pin moves. [check.py](check.py) shows the gap. |
| The services' opym is not pinned at all. | Pulling `opym_local` changes what five units load. This is the "never pull one alone" rule in [deploy-order.md](deploy-order.md). |
| The rig's ndv is not the commit in pymmcore-gui's `siblings.txt`. | CI tests pymmcore-gui against a different ndv than the rig runs. |
| CRISPy on the rig has an edit that is in no commit. | It cannot be reproduced from GitHub, and a pull there could conflict with it. |
| The live check runs CORE as of 2026-12-16; CORE's checkout has moved 26 commits since, none of them in `celldet`. | A restart of the unit would load the newer code. |
| chimerax-ngff and argus-desktop record no commit where they are installed. | Their `deployed` values rest on a version number and a file comparison, not on a marker. |
| The rig's backfill task has not run since 2026-11-08. | Finished runs that the live stream did not carry are not arriving by that route. |

## What each `deployed` value rests on

| Repo | Evidence |
| --- | --- |
| pymmcore-gui, CRISPy, ndv, pymmcore-widgets, peach-pit-plugin | The commit each checkout on the rig was on. |
| opym, bioimaging | The commit of the checkout the units run from; every unit was restarted after that commit was made. |
| CORE | The commit the live check was started on, not the checkout's newer one. |
| opym-dashboard, opym-viewer | The commit of the checkout the unit runs from. |
| naparym-live, cell-cinema | The installed copy's own record. |
| argus-desktop | Its installed files match main; there is no marker. |
| chimerax-ngff, omw-torch, endor-s3, claude-brain | Not recorded: nothing on the machine names a commit. |
