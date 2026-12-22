# The OPM pipeline: map and umbrella

This folder is the one place for facts that belong to the pipeline as a whole and to no single repo. It holds
no pipeline code and the services do not import it.

| Page | What it answers |
| --- | --- |
| This page | What the pipeline is, and which repo to open for a change |
| [repos.md](repos.md) | What each repo is, runs, reads, writes and depends on |
| [interfaces.md](interfaces.md) | Every hand-off between repos, and which module owns its format |
| [machines.md](machines.md) | What is checked out and running on the microscope PC and on Argus |
| [deploy-order.md](deploy-order.md) | The order of a deploy that crosses repos |
| [manifest.toml](manifest.toml) | The same facts as data: one entry per repo, with its pins and deployed commit |
| [check.py](check.py) | Whether the repos still agree: the pins, measured against opym |

bioimaging was chosen as the umbrella on 2026-12-21. The code was already unified one level down: opym is
the single source of the shared formats, and every other repo imports them instead of keeping a copy.

## The flow

```mermaid
flowchart TD
    subgraph rig["Rig PC (Windows): acquire"]
        gui["pymmcore-gui<br/>microscope control, stream sender"]
        libs["CRISPy, ndv, pymmcore-widgets, peach-pit-plugin<br/>libraries it installs from sibling folders"]
    end
    subgraph process["Argus: process"]
        opym["opym<br/>processing and the shared formats"]
        bio["bioimaging<br/>backfill service, PSF tools, units, this umbrella"]
        omw["omw-torch<br/>GPL deconvolution, injected into opym"]
    end
    subgraph browse["Argus: analyse and browse"]
        core["CORE<br/>cell detection, quality checks, editors"]
        dash["opym-dashboard<br/>status grid, MIP movies"]
        viewer["opym-viewer<br/>3D in the browser"]
    end
    subgraph view["Argus desktops and the shared ChimeraX: view"]
        desk["argus-desktop<br/>link handler, napari runtime"]
        live["naparym-live<br/>live napari view"]
        ngff["chimerax-ngff<br/>OME-Zarr reader, disk or S3"]
        cinema["cell-cinema<br/>movies and filmstrips"]
    end
    subgraph store["Endor: store"]
        endor["endor-s3<br/>S3 storage policy and reader"]
    end
    rig -- "live frames, then the backfill of finished runs" --> process
    process -- "processed OME-Zarr stores and the registry" --> browse
    browse -- "links that open a dataset in a viewer" --> view
    store -- "stores read over S3" --> ngff
```

Every repo except omw-torch, endor-s3 and the rig's libraries imports opym and pins it by commit.
bioimaging is the exception to the pin: it installs opym from the sibling folder, so the two are one deploy unit.
claude-brain (the Claude Code setup of every project) and channelaligner (replaced by `opym.align`) are listed
in the manifest but are not stages.

## Which repo to open

| The change is about | Repo |
| --- | --- |
| A shared format: the stream and backfill wire messages, the store layout, the display rule, the timeline, the registry, the alignment sidecar | opym, with its golden vectors; then bump each consumer's pin |
| Deskew, deconvolution, the receiver, the live lane, the GPU supervisor | opym |
| Which datasets are processed and when, staging, PSF handling, MIP movies, storage triage | bioimaging (`backfill/`, `psf_tools/`) |
| The Argus service units | bioimaging (`deploy/`) |
| What the rig does during an acquisition | pymmcore-gui |
| Cell detection, live quality checks, segmentation, the SAM and truth-plane editors | CORE |
| Dashboard pages, and the links it builds | opym-dashboard |
| What a link opens on a user's desktop, the napari view | argus-desktop (its `CONTRACT.md` is the agreement with the dashboard) |
| The live view during an acquisition | naparym-live |
| Opening a store in ChimeraX, from disk or S3 | chimerax-ngff |
| Crops, movies and filmstrips in ChimeraX | cell-cinema |
| The S3 storage's policies and readers | endor-s3 |
| A fact about the pipeline as a whole | here |

## The manifest

[manifest.toml](manifest.toml) has one entry per repo: its stage, where it runs, how a merged change reaches
production, the files in which it pins opym, and the commit in production.

`deployed` was first filled from a read-only inventory of both machines on 2026-12-21
([machines.md](machines.md) says what each value rests on). From then on, whoever deploys a repo sets its
`deployed` in the same change that records the deploy. An empty value means "not recorded", never "not deployed". The file is public: it holds no network addresses, ports, user names or
credential paths, and a test keeps it that way.

## The check

```sh
python3 pipeline/check.py                    # each checkout as it stands
python3 pipeline/check.py --ref origin/main  # what each repo's main says (fetch first)
python3 pipeline/check.py --strict           # exit 1 when the pins have drifted
python3 pipeline/check.py --json
python3 pipeline/check.py --workspace ~/projects/science --workspace ~/projects/infra
```

It finds each repo's checkout beside this one (`--workspace` names another folder, and may repeat), reads the pin files named in
the manifest, and counts how many commits each pin is behind opym's head. It only reads, uses the standard
library alone and needs no virtual environment, so it is safe from any checkout: use the system `python3`,
never `uv run` (in the production checkout `uv run` re-syncs the production `.venv`).

Without `--ref`, "behind" is measured against the commit the opym checkout is on, which on Argus is the
deployed opym. With `--ref origin/main` it is measured against opym's main.

Tests: `python3 -m pytest pipeline/tests` (git and the standard library only; CI runs them).

First report, 2026-12-21, each repo's main: two pins were in use. pymmcore-gui, CORE, naparym-live and
opym-viewer pinned opym `b9189d2` (2026-11-07, 42 commits behind main); opym-dashboard, argus-desktop,
chimerax-ngff and cell-cinema pinned `11a7adb` (2026-12-07, 22 behind). A pin behind main is not a fault by
itself: a consumer moves when it needs something newer. The report makes the gap visible before it matters.

## Workspace layout

The repos are checked out side by side in one folder, because two of them install siblings by relative path:

- bioimaging installs opym from `../opym_local` (the checkout of `bscott711/opym` has that folder name on Argus).
- pymmcore-gui installs `../CRISPy`, `../ndv`, `../pymmcore-widgets` and, for the plugins extra,
  `../peach-pit-plugin`. The commits its CI uses are in its `.github/siblings.txt`.

## Rules that hold in every repo

Each repo's own instructions state these; they are listed once here so a new repo starts with them.

- opym is the source of truth for the shared formats. Import them; never copy them.
- Channel 2 is magenta in every viewer, movie and metadata record; never red-green.
- Acquired datasets are never deleted or rewritten by code or by us. Storage triage only suggests.
- A merged change is not a deploy. Nothing is pulled, restarted or installed on a machine until the user says so.
- No time or effort estimates in plans or docs.
