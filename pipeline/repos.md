# The repos, one by one

What each repo of the pipeline is, what it runs, what it reads and writes, and what it depends on. The order
follows the data. How the repos hand work to each other is in [interfaces.md](interfaces.md); where each one is
checked out and running is in [machines.md](machines.md). Each repo's own README stays the reference for its
inside; this page is the view from outside.

Written 2026-12-21 from each repo's main branch.

## Acquire: the microscope PC

### pymmcore-gui

- **What it is.** The Qt application that runs the oblique plane light-sheet rig: stage, galvo, lasers and
  cameras through Micro-Manager (`pymmcore-plus`), a custom acquisition engine, and the writers that save each
  run. A fork of `pymmcore-plus/pymmcore-gui` that no longer merges upstream.
- **Runs.** `mmgui`, started from one desktop icon whose launcher pulls the deploy branch first.
  A scheduled task runs `python -m pymmcore_gui._argus_stream.backfill_send`.
- **Writes.** Each run to the PC's local disk, one OME-Zarr store per channel, with sidecars such as
  `.galvo_scan.json`. Independently of that, a copy of every finished volume to Argus (the live stream), and
  later the finished stores themselves (the backfill).
- **Reads from the pipeline.** The live quality verdict that Argus sends back during a run.
- **Depends on.** opym, base install only, for the wire formats and the backfill sender
  (`opym.stream.protocol`, `.bfill`, `.backfill_client`). CRISPy, ndv, pymmcore-widgets and peach-pit-plugin from
  sibling folders. A fork of superqt from its main branch.
- **Deploy.** A push to the branch `rig-deploy` is the deploy: the launcher pulls it at the next launch. Nothing
  reaches the rig without the user's word.

### CRISPy, ndv, pymmcore-widgets, peach-pit-plugin

- **What they are.** Libraries pymmcore-gui installs from sibling folders by relative path: CRISPy (ASI CRISP
  autofocus), ndv (image viewer, fork), pymmcore-widgets (Micro-Manager widgets, fork), and peach-pit-plugin,
  an optional plugin for the PEACH-PIT device, installed with the `plugins` extra.
- **Pinned by.** pymmcore-gui's `.github/siblings.txt` lists the commit of each that its CI uses, which is what
  the rig runs. CRISPy is on a feature branch there, not on its main.
- **They do not import opym.**

## Process: Argus

### opym

- **What it is.** The library. It holds the processing (crop, deskew, deconvolution through PetaKit5D on
  MATLAB), the receivers, the live lane, the GPU supervisor, and the **contract modules**: the single home of
  every format another repo reads. Its base install needs only numpy, so any runtime can import the contracts.
- **Runs.** `opym-receive` (the live stream's receiver and the live lane), `opym-receive-backfill` (receiver for
  finished stores), `opym-serve` (one PetaKit5D MATLAB server per GPU, over the job queues). Tools:
  `opym-register`, `opym-align`, `opym-add-times`, `opym-live-trace`, `opym-stream-watch`, `opym`.
- **Reads.** Frames from the rig; tickets from the job directory.
- **Writes.** Raw stores, one per channel, in the dataset's folder. With the live lane on, the processed store
  `viewer/<leaf>_dsr.ome.zarr`, the view buffers the live viewer maps, and the hand-off files
  (`.live_status.json`, `live_latest.json`). The registry's schema and writer are opym's.
- **Depends on.** Nothing in the pipeline. opym must never import bioimaging or any consumer.
- **Deploy.** It has no install of its own on Argus: bioimaging's environments import the checkout directly, so
  the commit that checkout is on is what the services load at their next restart.

### bioimaging

- **What it is.** The services layer around opym, and since 2026-12-21 the umbrella of the pipeline (this folder).
- **Runs.** `opym-backfill --watch` (finds every acquisition under the data roots and takes it through triage,
  crop, a deskew and decon ticket, MIP movies and viewer export), the once roll (`backfill/once_roll.py`, which
  gives each in-scope dataset the `once_prod` product), `opym-storage-triage` (read-only suggestions).
  `deploy/` holds the systemd units of every Argus pipeline service, including opym's and CORE's live check.
- **Reads.** Raw datasets; the registry; the live lane's hand-off; the dashboard's triage labels (read-only, to
  order the once roll).
- **Writes.** The registry's stage rows; tickets for the GPU servers; `Decon/DSR_decon` and staging folders;
  `mip_movies/`; the viewer store when the live lane did not write it; `storage_verdicts.sqlite3`.
- **Depends on.** opym with its `server` extra, as an editable install from the sibling folder, with no pin.
  MATLAB with PetaKit5D, CUDA torch. The once roll has its own environment, which also holds omw-torch.
- **Deploy.** The units run from the checkout: pull it together with opym, then restart the units.

### omw-torch

- **What it is.** PetaKit5D's OMW deconvolution, as production runs it, ported to torch so it runs on a device
  tensor inside one GPU process.
- **Why it is separate.** It translates GPL code, so it is GPL. opym is MIT and neither imports it nor lists it
  as a dependency: opym takes the deconvolution as an injected object.
- **Used by.** The once roll, through `opym.dealias_lane.run_once_prod`, from bioimaging's `.venv-once`.
- **It does not import opym.**

## Analyse and browse: Argus

### CORE

- **What it is.** Cell detection and tracking (`celldet`), SAM 2 segmentation (`cellsam`), surface meshing
  (`cellmesh`), shared data types (`cellcore`), and `seglab/`, the working tools: the SAM and truth-plane
  editors, iso-surface and segmentation scripts.
- **Runs.** `celldet-live-qc` as the unit `opym-live-qc`, which judges each streamed timepoint about a second
  after it lands. On demand: `celldet-autotriage`, the editors, the iso-mesh command the dashboard calls.
- **Reads.** The live lane's pointer and raw-projection sidecars; the registry; processed stores.
- **Writes.** `<dataset>/qc/live_qc.jsonl` and `qc_latest.json`; `auto_triage.sqlite3`; masks and meshes in its
  own folders.
- **Depends on.** opym, pinned in two files (`pyproject.toml` and `seglab/pyproject.toml`).

### opym-dashboard

- **What it is.** A FastAPI service: the status grid of every dataset and the MIP movie browser, with triage
  labels and the buttons that open a dataset elsewhere.
- **Reads.** The registry (read-only), `mip_movies/`, the live pointer, `auto_triage.sqlite3` (CORE),
  `storage_verdicts.sqlite3` (bioimaging), alignment sidecars.
- **Writes.** Its own `triage.sqlite3` (the manual labels) and the alignment undo records. It also runs two
  commands on request: opym's channel registration, and CORE's iso-mesh.
- **Hands off to.** argus-desktop, through `opym:` links; opym-viewer, embedded for "View in 3D".
- **Depends on.** opym, base install, pinned.

### opym-viewer

- **What it is.** Processed datasets in 3D in the browser, rendered by NVIDIA IndeX under ParaView's `pvpython`
  and streamed to the page by trame. One dataset at a time, shared by everyone connected.
- **Reads.** The registry (read-only), then the dataset's `Decon/DSR_decon` TIFFs or its viewer store.
- **Depends on.** opym, pinned in two files (`pyproject.toml` and `deploy/requirements-venv.txt`).

## View: each user's desktop and the shared ChimeraX

### argus-desktop

- **What it is.** Desktop integration for every Argus user: the handler of `opym:` links (`argus-open`), the
  ChimeraX launcher, and a napari runtime with `napari_open.py`, which shows a store much as ChimeraX does.
- **Reads.** A link from the dashboard; then the store, its alignment sidecar, and opym's display rule.
- **Starts.** napari, ChimeraX, opym's "Align channels" widget, or CORE's truth-plane and SAM editors, as the
  clicking user, in that user's session.
- **Depends on.** opym, at the commit named `OPYM_REV` in `runtime/build`. Its `CONTRACT.md` is the agreement
  with the dashboard.

### naparym-live

- **What it is.** One napari view of the running acquisition, shown in every user's desktop: a host service
  renders it off screen, and a small client in each session shows the frames and can take control.
- **Reads.** The live lane's pointer and the view buffers the GPU servers write. The viewer code itself is
  opym's (`opym.live_view`).
- **Depends on.** opym, pinned.

### chimerax-ngff

- **What it is.** The ChimeraX bundle that opens OME-Zarr stores, from a folder or from S3, as volume series
  with opym's channel colours.
- **Reads.** Processed stores; alignment sidecars; over S3, stores on Endor with the shared read-only
  credentials that endor-s3 manages.
- **Depends on.** opym, base install, pinned, installed into ChimeraX as a wheel with `--no-deps` so ChimeraX
  keeps its own numpy.

### cell-cinema

- **What it is.** A ChimeraX tool: crop around one cell, set cameras, render a movie and a time filmstrip, and
  replay all of it from a saved recipe.
- **Reads.** A store opened through chimerax-ngff; real acquisition times through `opym.timeline`; the cell
  boxes in `<dataset>/qc/live_qc.jsonl`, which CORE's live check wrote, when a dataset has them.
- **Writes.** Pictures, movies, the recipe and a `.cxc` script, to the user's own folder, never into a dataset.
- **Depends on.** chimerax-ngff, and opym at the same pin as chimerax-ngff: the two share one opym inside
  ChimeraX.

## Store: Endor

### endor-s3

- **What it is.** The desired state of the S3-compatible storage on Endor, applied with `plan` then `apply`:
  its policies and the read-only reader that every Argus user's viewer uses.
- **It does not import opym** and no service depends on it at run time; chimerax-ngff uses the reader it creates.

## Not stages

- **claude-brain.** The Claude Code setup shared by every project: agents, skills, hooks and the delivery rules.
  It shapes how work on these repos is done. bioimaging's CI carries a copy of one of its scripts.
- **channelaligner.** Replaced by `opym.align` on 2026-12-07. Its sidecar files are unchanged and are read by
  opym. An installed copy stays on disk until nothing uses it.
