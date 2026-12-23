# bioimaging

The services layer of the OPM light-sheet pipeline on Argus: the backfill service that takes every acquisition
it finds through deskew, deconvolution (PetaKit5D on MATLAB), MIP movies and viewer export; the once roll; PSF
measurement tools; storage triage; and the systemd units the pipeline runs as. The processing library itself,
the receivers and the live lane are [opym](https://github.com/bscott711/opym).

This repo is one stage of the pipeline, not the whole of it. The map of every repo from the microscope to the
viewers, how they hand work to each other and the order of a deploy that crosses repos are kept in the
pipeline's umbrella repo, `bscott711/opm-pipeline` (private).

See [`CHANGELOG.md`](CHANGELOG.md) for what changed in each release.

## Requirements

- Python 3.12+, [`uv`](https://docs.astral.sh/uv/)
- A sibling clone of `opym_local` at `../opym_local` — `bioimaging`'s
  `pyproject.toml` installs `opym` as an editable path dependency
  (`../opym_local`), so both repos must be checked out next to each other.
  On Argus both live under `~/projects/science/`:
  ```
  projects/science/
    bioimaging/
    opym_local/
  ```
- CUDA 12.6 GPU + PyTorch (pulled from the `pytorch-cuda` index automatically)
- A licensed MATLAB R2024b install with the MATLAB Engine for Python
  (`matlabengine==24.2.*`) and PetaKit5D, for the decon/DSR stage
- **ChimeraX is not managed by this repo.** If you want to view processed
  volumes in ChimeraX, install it separately as its own application; this
  repo only provides a helper script to make its Zarr output openable there
  (see below).

## Setup

```bash
git clone <opym_local-repo-url> opym_local
git clone <bioimaging-repo-url> bioimaging   # must be a sibling of opym_local (on Argus: ~/projects/science/)
cd bioimaging
uv sync
```

## Commands

Installed as console scripts via `uv sync` (see `pyproject.toml`
`[project.scripts]`):

| Command           | What it does                                                                        |
|-------------------|--------------------------------------------------------------------------------------|
| `opym`            | opym's own crop/split CLI (declared by opym, not by this repo; `run_pipeline_cli.py` was retired) |
| `opym-serve`      | GPU supervisor: keeps one PetaKit5D MATLAB server per GPU running over the job queue |
| `opym-receive`    | Streaming ingress for frames pushed live from acquisition; hosts the live lane        |
| `opym-stream-watch` | Acquisition-side client: streams a local `*.ome.zarr` store's new timepoints to `opym-receive` |
| `opym-receive-backfill` | Receiver for the SSH backfill of finished acquisitions from the rig PC (loopback `127.0.0.1:5556`) |
| `opym-backfill-send` | Rig-side sender for that backfill (the rig runs pymmcore-gui's own copy) |
| `opym-backfill`   | Process every acquisition under the data roots (`backfill/`); `--watch SECONDS` keeps running |
| `opym-storage-triage` | Read-only storage suggestions (`scan`, `hash`, `report`, `verify`); see `docs/STORAGE_TRIAGE_RULES.md`. The PI deletes |
| `opym-live-trace` | Per-hop latency report for a live session, last plane acquired to napari screen       |

`opym-serve`, `opym-receive`, `opym-receive-backfill`, `opym-backfill-send`,
`opym-live-trace` and `opym-stream-watch` are implemented in
the `opym` package (`opym.local_gpu_worker`, `opym.stream.receiver`,
`opym.stream.backfill_receiver`, `opym.stream.backfill_client`,
`opym.stream.trace_report`, `opym.stream.client`); opym declares
these scripts itself (also `opym` and `opym-add-times`); this repo only registers `opym-backfill` and
`opym-storage-triage`, and depends on `opym[server]` so the names resolve. This repo imports opym's contracts
(display palette, completion marker, z-step rule, registry path) instead of copying them.

Tests: see [`CLAUDE.md`](CLAUDE.md) ("Run and test"). Bare `pytest` from a
worktree is safe: it collects only `tests/`, and `tests/conftest.py` redirects the
registry and the PetaKit jobs dir to a tmp dir, and its guard refuses
`open`/`mkdir`/`replace` under `/dev/shm/petakit_jobs`. Do not run tests in the production checkout and do not
use `uv run` there (it re-syncs the production `.venv`). The old scratch scripts
that ran at import now live in `scripts/probes/` and are run by hand only.

```bash
just dcv                # start a DCV remote-desktop session (see JustFile)
```

`opym-backfill` options: `--roots`, `--registry-path`, `--workers`,
`--dry-run` (discovery only, no writes), `--discover-only` (register datasets
as pending, do no work), `--poll-interval`, `--mip-fps`, `--decon-psf`,
`--reprocess-legacy-decon`, `--retry-failed`, `--watch`. See
`opym-backfill --help`. Without `--roots` it walks three default roots
(`/mmfs1/.../jacks.local/microscopy`, `/mmfs1/.../bscott/DataUpload`,
`/mmfs2/.../bscott/DataUpload`, listed in `run_backfill_cli.py`) and uses the
default registry `/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill/registry.sqlite3`.

## Backfill

`opym-backfill` walks the data roots and takes each raw acquisition through
triage (signal check, frame-count check, so likely-good data goes first),
crop and channel remap, a deskew/rotate ticket for the GPU servers, MIP movies
and posters, and viewer export. Per-stage status lives in a SQLite registry
(`--registry-path`, or `OPYM_BACKFILL_REGISTRY_PATH`), so every stage is
resumable and a finished dataset costs one lookup per pass.

- **Decon is opt-in.** With `--decon-psf` (or `OPYM_DECON_PSF`) output goes to
  `DSR_decon/`; without it, to `DSR_nodecon/`. Each dataset records the PSF and
  parameter set it was made with, so changing either re-queues it. Once DSR and
  MIPs exist, the staged decon TIFFs and PetaKit5D's per-frame `Decon/` TIFFs
  are removed; the PSF-generation QC files are copied to `decon_qc/` first.
  `OPYM_KEEP_DECON_INTERMEDIATES=1` keeps everything.
- **Per-channel PSFs (optional).** `OPYM_DECON_PSF_MAP` names a JSON map from
  laser line to PSF (format and rules: opym `opym.psf_map`). The backfill then
  resolves each channel's PSF from its store name (`..._mNG_488nm.ome.zarr`) in
  the ticket's channel order and submits `psf_paths`; `OPYM_DECON_PSF` stays the
  on-switch and the PSF the registry names. A channel with no PSF (and no map
  `default`) fails the dataset's `deskew` stage with the reason and is retried
  every pass; a legacy OME-TIFF dataset has no wavelength in its channel names, so
  it needs the map's `default`. Unset means exactly today's single-PSF behaviour.
  The map's signature is part of the decon fingerprint, so enabling it, or
  editing the map or a mapped PSF, re-queues every deconvolved dataset in the archive.
- **Watch mode** (`--watch SECONDS`) re-scans forever. A pass does not wait
  for its tickets; the next pass collects every submitted ticket from the
  registry, marks a ticket that vanished from the queue as failed, and counts
  a finished one only if it ran with the current PSF and decon settings.
- **It yields to live acquisitions.** No pass starts while a live lease is
  held, and the deskew submitters defer while the lane is closed.
  `OPYM_BACKFILL_MAX_INFLIGHT` caps how many backfill tickets are queued or
  running at once (unset means no cap).
- **Zarr acquisitions** from the newer acquisition writer are deskewed per
  timepoint. The z step is read from the store, then the acquisition sidecar;
  if neither has it the dataset is deferred rather than deskewed at a guessed
  scale (`OPYM_ZARR_DEFAULT_Z_STEP` names a step for stores that ship without
  one, `OPYM_ZARR_ALLOW_DEFAULT_Z_STEP=1` accepts a 0.3 um guess).
- **One-format results.** If the live lane already wrote the dataset's
  processed OME-Zarr store (see below), the backfill takes it as the finished
  result and builds MIP movies from its Z-MIP series instead of re-deriving
  them from TIFFs.
- **Readiness.** A zarr store is staged only when it has a pixel array and has
  been idle for 15 minutes (`OPYM_ZARR_SETTLE_SECONDS`, default 900), or carries
  `.opym_complete.json` (written by the SSH backfill). OME-TIFF datasets have no
  such gate yet (see the 2026-11 review, CL-03).
- **Live index.** A thread inside the watch loop (`backfill/live_index.py`)
  registers streamed sessions in the registry within seconds, while they are
  still being acquired.
- **Pools** use a `forkserver` context; a stage that fails 3 times in a row is
  skipped until `--retry-failed`.
- **Storage triage** (`opym-storage-triage`, `backfill/storage_triage/`) only
  suggests what could be deleted; the PI deletes. Rules and handoff:
  `docs/STORAGE_TRIAGE_RULES.md`, `docs/STORAGE_TRIAGE_HANDOFF.md` (a
  2026-10-15 snapshot).

## Live lane

With `OPYM_LIVE_LANE=1` and `OPYM_DECON_PSF` set, `opym-receive` hands each
streamed timepoint to the live lane as soon as all of its channels have
landed: decon, then deskew/rotate, on the GPU servers' live queue and ahead of
any backfill work. While it has live work the receiver holds a lease
(`LIVE_LEASE.json` in the job directory); if a live ticket waits, `opym-serve`
can kill a server working on a backfill ticket and requeue that ticket
(`OPYM_LIVE_PREEMPT`, `OPYM_LIVE_PREEMPT_AFTER_S`).

With `OPYM_LIVE_FORMAT=zarr` the lane runs in memory and writes a processed
OME-Zarr store (bioformats2raw layout) instead of decon/DSR/MIP TIFFs.
`naparym-live` follows that store as it grows. Afterwards the backfill takes
over from the lane's `.live_status.json`: a complete run with the same PSF and
parameters is recorded as deskewed, leaving only MIP movies and viewer export;
a running one is left alone; anything else is reprocessed in batch.

With `OPYM_LIVE_QC=1` the receiver also writes raw-projection sidecars for the
`opym-live-qc` service (CORE's `celldet-live-qc`), which judges each timepoint;
the receiver forwards its verdicts to clients that ask for them.

Wire protocol and the timepoint-by-timepoint latency budget are in the `opym`
repo: `docs/STREAMING_PROTOCOL.md` and `docs/live-view-pipeline.md`.

## Services

`deploy/` tracks the systemd user units the pipeline runs as, so the installed
copies can be diffed against the repo (an installed unit once lost
`--decon-psf` that way). `diff deploy/<unit> ~/.config/systemd/user/<unit>` before
copying. To install, `cp deploy/<unit> ~/.config/systemd/user/` then
`systemctl --user daemon-reload`; restart `opym-receive` between acquisitions, not
during one. Each unit's `WorkingDirectory=` and `ExecStart=` show where it expects
this repo to be checked out (on Argus, `~/projects/science/bioimaging`).

`opym-backfill.service` and `opym-receive.service` both take `OPYM_DECON_PSF` from
one `EnvironmentFile=`, `deploy/opym-decon.env`, which is installed next to the
units (`cp deploy/opym-decon.env ~/.config/systemd/user/`). Install it BEFORE the
two units, and pre-flight with `test -f ~/.config/systemd/user/opym-decon.env`:
a missing file stops the unit (and `opym-receive` stops all streaming ingest), it
does not fall back to deskew-only. Change the PSF there and restart both; they
cannot disagree. `opym-backfill` no longer passes `--decon-psf` (the flag
only set this same variable in-process and still works for a manual run).

`opym-logrotate.conf` is not copied: `opym-logrotate.service` renders it from the
checkout at every run, so pulling the checkout changes log rotation at once.

Pulling the production checkout is a partial deploy; pull and restart together.

**Version coupling.** This bioimaging needs `opym_local` >= `b9189d2419c47f0736b188307f4a76f08002cd65` (`b9189d2`; the output-tree names and `leaf_for_store` come from `opym.store`):
production was at `ae1846e`, which lacks `opym[server]`, `opym.display`, `zarr_fallback_z_step`, `registry_path` and the
`opym.stream.bfill` / `opym.stream.outcome` additions. Pull `opym_local` and `bioimaging` in one step, then restart
`opym-receive`, `opym-receive-backfill`, `opym-backfill`, and last `opym-serve` (it has no re-sync of its own). Pulling
either one alone breaks the units.
All four pipeline units (`opym-backfill`, `opym-receive`, `opym-receive-backfill`,
`opym-serve`) run their script from `.venv/bin/` directly. They no longer use
`uv run`, which re-synced the production `.venv` on every (re)start. The
consequence: after a `git pull` that changes `pyproject.toml` or `uv.lock`, the
environment is NOT updated by a restart; run an attended `uv sync` in the
checkout first (with the units stopped), then restart.

| Unit                     | Runs                                            | Role |
|--------------------------|-------------------------------------------------|------|
| `opym-serve.service`     | `opym-serve`                                    | GPU supervisor. Live tickets go first; a hung ticket's server is killed and the ticket requeued (at most twice). |
| `opym-receive.service`   | `opym-receive`                                  | Streaming ingress with RAM-disk staging and the live lane (loopback `127.0.0.1:5555`). |
| `opym-receive-backfill.service` | `opym-receive-backfill`                  | Receiver for the SSH backfill from the rig (loopback `127.0.0.1:5556`, reached through an SSH tunnel); `Nice=15`, idle IO. Enabled and running on Argus. |
| `opym-backfill.service`  | `opym-backfill --watch 120` (PSF from `opym-decon.env`) | Continuous backfill with decon on. Holds a single-instance lock (below). |
| `opym-live-qc.service`   | CORE's `celldet-live-qc` (from CORE's own venv)  | Live per-timepoint QC, CPU only. |
| `opym-logrotate.timer`   | `logrotate` on `opym-logrotate.conf`, hourly    | Rotates the service logs at 50 MB (4 kept, gzipped, `copytruncate`). Enable with `systemctl --user enable --now opym-logrotate.timer`. |
| `opym-once-roll.service` | `.venv-once/bin/python -m backfill.once_roll run` | The once roll (below): `once_prod` products for every in-scope dataset, one worker per GPU. Its own venv. |

Other services this pipeline feeds, with their own repos and units: opym-dashboard
(port 8420), opym-viewer (8421), naparym-live-host.

Each unit appends its output to `logs/<unit>.log` in the checkout (git-ignored),
because `journalctl --user` is not readable on the host. Every unit sets
`NUMPY_MADVISE_HUGEPAGE=0`: numpy's huge-page madvise on arrays over 4 MB made
first-touch allocations stall in kernel compaction.

`opym-backfill` stops retrying a dataset once one of its stages has failed
3 times in a row (it stays `failed` on the dashboard); after fixing the cause,
run it once with `--retry-failed`.

`opym-receive` and `opym-backfill` must agree on `OPYM_DECON_PSF` and
`OPYM_BACKFILL_REGISTRY_PATH`; both units read the PSF from `opym-decon.env` and
set the registry path to the same value.

Only one `opym-backfill` can run per registry on this host: it takes a non-blocking
`flock` on `.opym-backfill.lock` beside the registry file (`flock` is node-local on
GPFS, which is enough because only micro001 runs the backfill). If the lock itself
cannot be taken (an errno other than "already held"), it prints a WARNING and runs
without the guard rather than exiting. A manual one-shot or
`--retry-failed` while the service runs exits with status 1 and a message; stop the
service first (`systemctl --user stop opym-backfill`). `--dry-run` writes nothing
and is allowed alongside the service.

Environment variables the units and backfill use:

| Variable | Read by | Meaning |
|----------|---------|---------|
| `OPYM_DECON_PSF` | backfill, receiver | PSF for decon. Unset or empty means deskew-only. The units set it from `deploy/opym-decon.env`; `--decon-psf` sets it in-process for a manual `opym-backfill` run. |
| `OPYM_DECON_PSF_MAP` | backfill, receiver | JSON laser line to PSF map for per-channel PSFs (see the backfill notes above). Unset means one PSF for every channel. Not yet set by any unit. |
| `OPYM_BACKFILL_REGISTRY_PATH` | backfill, receiver | Status registry. The receiver uses it to forget an earlier run whose name a new run reuses. |
| `OPYM_BACKFILL_MAX_INFLIGHT` | backfill | Cap on backfill tickets queued or running. Unset means no cap. |
| `OPYM_DECON_REPROCESS_LEGACY` | backfill | Same as `--reprocess-legacy-decon`. |
| `OPYM_KEEP_DECON_INTERMEDIATES` | backfill | Keep the decon staging and `Decon/` TIFFs. |
| `OPYM_OUTPUT_FORMAT` | backfill | `tiff`, `ome-zarr` or `both` (default) when the raw store does not say. |
| `OPYM_SKIP_VIEWER_EXPORT` | backfill | Skip the OME-TIFF stamping and OME-Zarr export. |
| `OPYM_MIP_TIME_FLOOR` | backfill | Off by default (opt-in): `1`, `true`, `on` or `yes` turns it on; unset or any other value leaves the old rule. When on, MIP movies and their posters subtract, per channel and pixel, the 10th percentile over time before the 8-bit mapping (removes the static background floor; needs at least 20 timepoints, single-frame posters keep the old rule). It is applied per channel only where the static floor is a large part of the display range (median floor over white at least 0.11, decided once per movie and printed in the log); other channels keep the old rule. Frames whose level falls more than 5 % below the series' main level get a proportionally smaller floor, so a drop in level is not over-subtracted. Tried on session 20261221 and rejected: a grainy veil in the dim channel, and over-subtraction when a channel's level changes within a series. Display only: stored values do not change. |
| `OPYM_ZARR_DEFAULT_Z_STEP`, `OPYM_ZARR_ALLOW_DEFAULT_Z_STEP`, `OPYM_ZARR_MAX_TIMEPOINTS` | backfill | z-step fallback for stores missing one (the backfill unit sets 0.5, which turns the refuse-to-guess guard off); cap on timepoints per dataset for test runs. |
| `OPYM_ZARR_SETTLE_SECONDS` | backfill | Idle time a zarr store needs before it is staged. Default 900. |
| `PETAKIT_JOBS_DIR` | backfill, opym | Queue, lease and claim directory. Default `/dev/shm/petakit_jobs`. |
| `OPYM_BACKFILL_LOG_SEEN_DIR` | backfill | Where log-once markers live. Default `<jobs dir>/log_seen`. |
| `OPYM_BACKFILL_DIR` | storage triage | Work dir for `opym-storage-triage`. Default `/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill`. |
| `OPYM_STREAM_CLIENT_LOG_DIR` | receiver | Where rig client logs land (`logs/rig`). |
| `OPYM_SERVE_SERVERS` | opym-serve | GPU server layout for the supervisor (read in opym; see its docs). |
| `OPYM_BACKFILL_RAW_ROOTS`, `OPYM_BACKFILL_BIND`, `OPYM_BACKFILL_SETTLE_SECONDS` | opym-receive-backfill | Allowed raw roots, bind address, and settle time of the SSH backfill receiver. |
| `OPYM_STREAM_STAGE_ROOT` | receiver | RAM-disk staging root; unset writes straight to each session's raw root. |
| `OPYM_LIVE_LANE`, `OPYM_LIVE_FORMAT`, `OPYM_LIVE_QC` | receiver | Enable the live lane, select the one-format (`zarr`) lane, write QC sidecars. |
| `OPYM_SERVE_HANG_MIN`, `OPYM_SERVE_KILL_HUNG` | opym-serve | Minutes without output before a claim is flagged; kill the hung server. |
| `OPYM_LIVE_PREEMPT`, `OPYM_LIVE_PREEMPT_AFTER_S` | opym-serve | Let a waiting live ticket take a server from backfill work, and after how long. |

## Once roll

`backfill/once_roll.py` (unit `opym-once-roll.service`) gives every in-scope dataset the
`once_prod` product (`opym.dealias_lane.run_once_prod`: recover the 0.5 um scan onto the 0.136 um
grid once, production decon via omw_torch, GPU only, zarr to zarr) and makes it the dataset's
standard product `viewer/<leaf>_dsr.ome.zarr`, replacing the old one.

**Scope.** Zarr raw, scan step >= 0.4 um, triage label not `delete`, and the raw complete to its
declared T, or finished short (settled 900 s, not busy, every timepoint of a complete prefix
present; processed over that prefix, the marker records `n_t_used` and `n_t_declared`).
Everything else is skipped with a reason: finer step, raw missing, unknown step, OME-TIFF raw
(unless enabled for it, below), delete, a gap inside the prefix, or `waiting: ...` (busy or still
arriving; re-checked every scan).
**Order:** labels are re-read from the dashboard's `triage.sqlite3` (read only) at each pick: keep,
then interrogate, then no label, newest acquisition first within each; an interrupted dataset goes
first. A dataset newly marked `delete` is dropped from the queue; a done one is left as it is. The
label is read again just before the swap, the `mip_movies/` rebuild and the release: a dataset marked
`delete` after its pick is `held` (reason `label changed to delete`) and nothing more is renamed or
removed; `retry <key>` (after the label is changed back) takes it on from where it was held.

**Per dataset**, with the state the ledger records:
1. `running`: the product is written to `viewer/.once/<leaf>_dsr.ome.zarr`, resumable per timepoint;
2. `written`: verified (the marker reads back through `opym.store.once_product` with this
   route_version, every (t, c) recorded and non-empty, and every channel and timepoint the old
   product holds is in the new one);
3. busy re-check (session, live lane, MATLAB ticket, registry stage, raw writes for it), the old
   product checked again, the label re-read;
4. `swapping` then `swapped`, only while swaps are allowed (below): intent recorded, then two renames, old `<leaf>_dsr.ome.zarr` to
   `<leaf>_dsr_prod.ome.zarr` and `.once/<leaf>_dsr.ome.zarr` to `<leaf>_dsr.ome.zarr`; the standard
   path must read back as the verified product; `mip_movies/` is rebuilt with the backfill's own call;
5. `releasing` then `done`: the old product is removed.

**Safety rules.**
- Only `viewer/<leaf>_dsr_prod.ome.zarr` is ever removed, by the exact path recorded in the ledger
  before acting, and only when: it is directly inside the dataset's `viewer/` (realpath too), not a
  symlink, named `<leaf>_dsr_prod.ome.zarr`; the standard path is the verified once product; the
  ledger says swapped and verified; the dataset is not busy. No globs. A refusal is logged and the
  dataset is `failed` (or deferred, if only busy).
- Never touched: raw data, mirrors, `decon_stage/Decon/DSR_decon` TIFFs, `.cxc`, `viewer_export.json`,
  `.align.json`, `qc/`. All but `qc/` are listed per dataset (`left_paths` in the ledger, and by `plan`).
- A product that lacks a channel or a timepoint the old one holds is never swapped, nor is one whose
  old product's T or C cannot be read (a zarr v3 or unknown layout): `skipped` with a `coverage: `
  reason, both products kept, not re-queued by a scan (`retry` re-queues it).
- An existing `<leaf>_dsr_prod.ome.zarr` is never overwritten; the dataset fails instead.
- It yields to acquisition: before each timepoint the lane's `gate` checks for a live or warm lease, a
  stream session or a queued live ticket. On one, the lane stops cleanly after the timepoint in flight
  (the store stays resumable), the worker frees its GPU memory (route plans, loaded decon, the CUDA
  cache), waits until acquisition is idle and resumes the same dataset (the plans are prepared again);
  the ledger records `paused` and `resumed` events. Before each dataset a worker waits (it does not
  crash) for `OPYM_ONCE_MIN_FREE_GB` of free VRAM and for free disk (`OPYM_ONCE_MIN_FREE_DISK_GB`,
  default 2000, plus the projected product size).
- Swaps follow D10's deploy order, enforced in code: the MATLAB backfill must honour a once product at
  the standard name (`backfill.pipeline.honour_once_product`, opym's `once_product`) before anything is
  swapped. Before each swap the runner checks that (a) `honour_once_product` imports from this same
  checkout and the pipeline uses opym's real `once_product`, and (b) `systemctl --user show
  opym-backfill` says `ActiveState=active` with an `ActiveEnterTimestamp` later than the last change of
  this checkout's `backfill/pipeline.py` and of opym's `store.py`. Otherwise datasets are written and
  verified but wait at `written` (reason `swap held: ...`, a `swap-held` event, and a log line saying
  why); they are swapped once opym-backfill has been restarted. So: pull, restart opym-backfill, then
  (re)start the roll. `plan` prints whether swaps are allowed now.

**OME-TIFF raw** (old Micro-Manager MMStack acquisitions; read only, through
`opym.dealias_tiff.open_tiff_raw`: the crop and channel map from the directory PetaKit read, the z
step from `AcqSettings.txt`, nothing written as TIFF). Opt-in per dataset, and held by default:
- `OPYM_ONCE_TIFF_KEYS` lists the dataset keys the roll may take, or `*` for every one in scope.
  Default empty: no OME-TIFF dataset is claimed. The zarr roll is not affected by it.
- Scope: label `keep` or `interrogate` (an unlabelled OME-TIFF dataset is never taken, whatever the
  keys say), then the zarr rules (step >= 0.4 um, every plane of a timepoint present, the prefix,
  settled and not busy), an old product to check against, and the once grid equal to the old
  product's level 0 (shape and 0.136 um voxels), else `skipped` (`grid differs from old product`).
  A MATLAB hand crop is taken only when its grid matches. In the queue they sort like zarr ones
  (keep, then interrogate, newest first), so they run before unlabelled zarr datasets.
- **Orientation check**, after the write and again before the swap (`orientation_check`): the once
  product against the old product at the first, middle and last timepoint, every channel, on pyramid
  level 2 (4x downsampled by means), comparing the detail finer than 1.6 um (each volume minus its
  3-voxel box mean) by Pearson r over the voxels both hold. The same r is taken for three negative
  controls, the once product y-mirrored, z-mirrored and transposed (y, x). Pass only if, in every
  volume, r >= `ORIENT_R_MIN` (0.5) and r minus the best control's r >= `ORIENT_MARGIN` (0.25). A
  failure leaves the dataset `held` (reason `orientation check failed: <numbers>`): nothing renamed,
  the temporary product kept; `retry` checks again. The numbers go into the ledger (`orient_check`,
  the `provenance` column's `orientation_check`, an `orientation-check` event).
  Calibration (T62, `decon_sweeps/20261204_dealias/analysis/T62/calibrate.{py,out,json}`): 24 real
  volumes, 15 zarr (8 datasets, `compare/<id>/once_prod` against `prod`) and 9 OME-TIFF (the T61 trials
  of three 1.0 um `keep` datasets against their existing products). Correct products scored r 0.580 to
  0.969, the controls at most 0.382 (a z-mirror of a cell centred in z), margins 0.418 or more; no
  control would pass 0.5 as a product. The plain-intensity r (no detail filter) let a z-mirror reach
  0.94, so it is not used.
- `OPYM_ONCE_TIFF_HOLD` (default `1`): an OME-TIFF swap keeps the old product (`hold_old`) until
  `release-old <key>`. `0` releases it as for zarr.
- `plan` lists the keep/interrogate OME-TIFF datasets it does not take, each with its reason, and the
  unlabelled ones apart (count, volumes, projected bytes from their old products, "needs the user's
  word").
- To enable one after the user's word: add its key to `OPYM_ONCE_TIFF_KEYS` in the drop-in
  (`systemctl --user edit opym-once-roll`), check with `plan` (same environment), restart this unit
  only. After the canary is judged: `release-old <key>`, then widen the keys (or `*`) and restart.

**Commands** (from the checkout, with the unit's environment; `plan` writes nothing, `status` changes
no data):

```
systemctl --user enable --now opym-once-roll     # start, and again after every reboot
systemctl --user stop opym-once-roll             # stop at will: stays stopped until the next boot
systemctl --user disable --now opym-once-roll    # stop for good (no start at boot)
systemctl --user start opym-once-roll            # resume
.venv-once/bin/python -m backfill.once_roll status   # counts per label x state, GPUs, rate, what is left
.venv-once/bin/python -m backfill.once_roll status --json
.venv-once/bin/python -m backfill.once_roll plan     # dry run over the whole queue; writes nothing
.venv-once/bin/python -m backfill.once_roll release-old <key> [<key> ...]   # remove a held old product
.venv-once/bin/python -m backfill.once_roll retry <key>   # a failed or held dataset back to its step; a sticky skip to queued
tail -f logs/opym-once-roll.log
```

Install as the other units (`cp deploy/opym-once-roll.service ~/.config/systemd/user/`, then
`systemctl --user daemon-reload`). The commands default to the production ledger and registry, as
the unit sets them (`OPYM_ONCE_LEDGER`, `OPYM_BACKFILL_REGISTRY_PATH`); only `run` needs
`OPYM_DECON_PSF`, and exits 2 without it (the unit does not restart on 2). A stop (or a kill, crash
or reboot) is safe at any moment: on SIGTERM each worker finishes the timepoint in flight, a swap's
renames complete, a release stops between directories, and the processes exit
0. On start every unfinished ledger row is reconciled with the disk first: a half-written product is
resumed, a half swap is completed or rolled back by which names exist, a release is redone with the
same checks. Disk alone never removes anything; the ledger alone never skips a dataset (a `done` row
whose standard path is no longer a once product is queued again).

**Ledger and status.** The ledger is SQLite (WAL) at
`/mmfs2/scratch/SDSMT.LOCAL/bscott/opym_backfill/once_roll/ledger.sqlite3` (`OPYM_ONCE_LEDGER`): per
dataset its label at pick, state, GPU, times, `n_t_used` / `n_t_declared`, per-timepoint progress,
provenance (opym commit and dirty flag, omw_torch commit, PSF path and sha1, preset, route settings,
route_version), error or skip reason; the `events` table is the manifest of every rename and removal
(path, bytes, time), so a swap can be undone by renaming back, plus claims, pauses, holds and label
changes. The `provenance` column holds the latest provenance: a half-written product resumed after a
deploy that changed only commits (opym, omw_torch, bioimaging) is resumed, not refused; the change is a
`provenance-resume` event (`key: old -> new`) and the store's marker keeps its original provenance plus
a `provenance_resumes` entry. A resume with other pixel inputs (route version, settings, PSF, decon
parameters, T) is refused: the dataset fails with `lane refused` and the temporary store is left for
the operator. `status.json` beside it is rewritten atomically every 30 s with the numbers `status`
prints and the datasets per label and state, and the line `mirrored-handedness datasets: none
(resolved 2026-11-07, see opym docs/handedness-rerun.md)`: FU12's list of products in the old
mirrored handedness is empty (`MIRRORED_HANDEDNESS` in `once_roll.py`). Datasets made with an older
route_version stay `done` and are counted per version (no automatic re-processing).
The `.once-roll.lock` beside the ledger lets one `run` hold it at a time.

**GPUs.** `OPYM_ONCE_GPUS` (default `0,1`) lists the GPUs, one worker process each. To add or remove one,
edit it in a drop-in (`systemctl --user edit opym-once-roll`) and restart this unit only.

**Canary flags** (in the same drop-in; restart to apply):

| Variable | Effect |
|----------|--------|
| `OPYM_ONCE_ONLY=<key>,<key>` | Process only these dataset keys (registry `dataset_key`). |
| `OPYM_ONCE_HOLD=<key>,<key>` | Swap these, but keep their old product (state `hold_old`); `release-old` removes it later. |
| `OPYM_ONCE_KEEP_OLD=1` | Keep every old product (`hold_old`). |
| `OPYM_ONCE_TIFF_KEYS=<key>,<key>` or `*` | OME-TIFF raw datasets (keep / interrogate only) the roll may take; default none. |
| `OPYM_ONCE_TIFF_HOLD=0` | Release the old product of an OME-TIFF dataset after its swap (default `1`: `hold_old`). |
| `OPYM_ONCE_SWAP=0` | Write and verify only; datasets stop at `written`, nothing is renamed (swaps are also held until opym-backfill runs the guard, above). |
| `OPYM_ONCE_MIN_FREE_GB`, `OPYM_ONCE_MIN_FREE_DISK_GB`, `OPYM_ONCE_SETTLE_S` | VRAM a worker waits for (default 40), disk reserve in GB (2000), settle time for finished-short datasets (900 s). |

**The venv.** `.venv-once` (git-ignored) is built by `scripts/build_once_venv.sh <omw_torch commit>`,
offline from the uv cache: the pins in `scripts/once_venv_pins.txt` (bioimaging's runtime dependencies
as the production `.venv` has them, torch 2.11.0+cu128), opym editable from `../opym_local`, omw_torch
from `~/projects/science/omw-torch` at that commit (recorded in `.venv-once/once-venv.json` and in every
product's provenance), bioimaging editable. To rebuild: stop the unit, `rm -r .venv-once`, run the
script with the commit, start the unit. It does not touch `.venv` or the CORE venv.

## Viewing output

Datasets finished by `opym-backfill` get a `viewer/` directory (see
`backfill/viewer_export.py`) holding a pyramidal OME-Zarr,
`<name>_dsr.ome.zarr`, with named channels for napari, and, unless the
dataset's `output_format` is `ome-zarr`, the DSR frames stamped as OME-TIFF
with the real voxel size plus a `<name>_dsr.cxc` script that opens them in
ChimeraX. `naparym-live` opens that OME-Zarr too.

## Viewing older output in ChimeraX (manual step)

There is no `chimerax` command from this repo. The `chimerax-ngff` bundle (its own
repo) opens our OME-Zarr in ChimeraX; use it first. The wrapper below is the older
fallback. To open a bare
`*_processed.zarr` (the crop and channel-remap store, e.g.
`processed_ngff/<name>_processed.zarr`) in ChimeraX:

```bash
python scripts/make_ngff_wrapper.py <name>_processed.zarr
# prints: open in ChimeraX:  open "<name>_ome.zarr"
```

Then run that `open "..."` command inside ChimeraX yourself, after fixing
voxel size if needed (`volume #N voxelSize <x>,<y>,<z>`) — the wrapper's
pixel calibration for X/Y is a placeholder.

## Decon parameter tuning

Production's OMW deconvolution parameters (`DECON_WIENER_ALPHA`,
`DECON_OTF_CUM_THRESH`, `DECON_HANN_WIN_BOUNDS`, `DECON_DAMP_FACTOR`, and
`DECON_EDGE_EROSION` in the `opym` package's `opym.decon_config`, shared by the
backfill and the live lane) were
picked by eye on a genuinely low-SNR cell
(Cell_005, `20260917-SVO-memNG-mScar2xFYVE-FLM-Macropinocytosis`), not left at
PetaKit5D's defaults. The two interactive comparison artifacts below are the
record of that decision — every variant's images, per-plane Z-scrub, and
noise/spike metrics, side by side against the raw (no-decon) data:

- **[Decon Sweep Bench](https://claude.ai/artifact/GxW3QbewXrxxZxgtHLPdiP)** —
  the original 22-variant sweep (α ladder, OTF threshold, Hann window,
  iterations, damp factor, plain-RL reference) that first identified which
  knobs mattered.
- **[Decon Sweep Refinement](https://claude.ai/artifact/4yjCDqqvSugN7t7aGitPdn)** —
  the follow-up sweep combining the first round's picks into single
  "super" variants. **`super4`** (wienerAlpha 0.20, OTFCumThresh 0.90,
  hannWinBounds [0.4, 1.0], dampFactor 2) is the current production default:
  it cut spurious >12σ spike counts to roughly a third of what any single
  changed knob achieved alone, at comparable brightness.

The same module fixes the deskew/rotate interpolation at linear (cubic took
13.6 s per frame on CPU against 0.07 s, too slow for the live lane); it is not
part of the parameter fingerprint, so switching it does not re-queue datasets.

Changing any of these values changes what every future decon run looks like
across the whole backfill, so treat a change to them the same way this one
was made: compare on real (ideally low-SNR) data in an artifact like these
before merging, not just by reading numbers.

## Per-band synthetic PSFs (`psf_tools`)

Offline tooling, not on the production path: one synthetic OPM PSF per laser line, for trial arms and for a future
`OPYM_DECON_PSF_MAP` (opym `psf_map`, keyed by excitation nm). The physical model is `psf_tools/synthetic_opm_psf.py`
(sheet profile x scalar pupil with Zernikes, in the raw skewed frame).

```bash
# 1. fit the model to the measured 488/517 bead PSF in LINEAR intensity (pupil + Zernikes + residual blur free; D04's
#    default fit is this blur-free fit, `fit_20261204_blurfree.json`); prints the gate
python -m psf_tools.fit_synthetic_psf --psf <20260910_averaged_psf.tif> --out fit.json --loss linear \
    --wavelength-um 0.517 --flip-u true --starts 8 --workers 8
# 2. write the band set + sidecars + psf_map.json (re-checks the gate, frame, band widths and psf_gen_new edge-row loss);
#    with no --fit it uses the D04 default fit, with no --zern-scaling the fitted radians stay unscaled
python -m psf_tools.synthetic_psf_bands --fit fit.json --out-dir <dir>
python -m psf_tools.synthetic_psf_bands --fit fit.json --zern-scaling opd --out-dir <dir_opd>   # D02 constant-OPD rule
```

- Default (D04): the blur-free linear-loss fit (gate: FWHM -0.2/-0.5/+1.4 %, peak 0.915, r 0.983) with the fitted Zernike
  radians left unscaled across bands. Under the constant-OPD rule (`--zern-scaling opd`, still selectable) the x width is not
  monotone in wavelength (405 nm 0.709 um, 488 0.607, 561 0.611, 638 0.640), while the unscaled radians give monotone
  x, y and z (x 0.585/0.607/0.635/0.671 um). Risk: no bead PSF exists beyond 488 nm, so neither rule is verified at
  405 / 561 / 638; a 561 (and 638) bead PSF at adequate SNR would settle it.

- Gate (D02), 488 model vs measured: lab FWHM z, y, x each within 7 %, peak ratio >= 0.85, Pearson r over voxels >= 0.05
  peak >= 0.97. A failed gate is written into every sidecar (`gate_status: failed`) and printed; do not ship it as a pass.
- Per band: emission wavelength in the pupil (Zernike radians unscaled; with `--zern-scaling opd` x lambda_fit / lambda_em),
  sheet sigma / tail / lobe x laser / 488. Emission = the fluorophore's emission peak (405: 450, 488: 517, 561: 594, 638: 665 nm); the filters are
  not recorded, so these are assumptions, repeated in every sidecar.
- Files: `syn_ex<laser>_em<em>_dz0.1.tif`, float32 ImageJ tif (k, rows, cols) in the measured PSF's frame (staged rot90),
  sum 1, `spacing` = 0.1 um (read by opym `resolve_psf_dz`; one common value for the whole map).
- Decon support (D05): the model is computed on a wide support (`--support`, default 101^3) but the files in `psf_map.json`
  are cropped to `--decon-crop` (default 81 31 31, the measured PSF's support) around the peak and renormalised, so
  `psf_gen_new` treats them like the measured PSF (its edge-row background removes about 27-45 % of the mass of a
  file; reported in each sidecar, not gated). The 101^3 wing is extrapolation and halves the DC-normalised OTF at mid k
  (the full-support PSF was no sharper than raw); `--keep-full` also writes `<stem>_full.tif` for archival or haze work,
  not referenced by the map (`--max-edge-loss` gates those files only).
- Tests: `tests/test_synthetic_psf_bands.py` (frame against the measured file and against `orient_zyx_for_decon_tiff`,
  band widths, writer round trip, edge-row loss, each with a negative control).

## Repo layout

- `run_backfill_cli.py` — entry point
- `psf_tools/` — PSF measurement, channel/fluorophore detection, decon trial tooling, per-band synthetic PSFs (see above)
- `backfill/` — the backfill pipeline: triage, crop, deskew tickets, MIP movies, viewer export
- `backfill/storage_triage/` — read-only storage suggestions
- `scripts/` — profiling, MIP export, Zarr/ChimeraX conversion helpers (non-production), `storage_triage_notebook/`
- `data/` — bead coordinates, PSF json and png (small files; PSF TIFFs are not tracked)
- `docs/` — storage triage rules and handoff; `docs/review/` and `ROADMAP.md` hold the 2026-11 review and plan
- `matlab_legacy/` — legacy standalone MATLAB demo scripts
- `deploy/` — systemd user units: `opym-serve`, `opym-backfill`, `opym-receive`, `opym-receive-backfill`, `opym-live-qc` (live per-timepoint QC, runs from `~/projects/science/CORE`), and the `opym-logrotate` timer
- `CHANGELOG.md` — release notes; `uv.lock` — pinned environment
- `scratch/` — throwaway scripts, never promoted into the library
- `tests/` — pytest suite (see `CLAUDE.md` for the command); `scripts/probes/` holds the manual probes that used to sit here

See `CLAUDE.md` for the services layout, production notes and the safe test command,
and [`docs/review/2026-11-review.md`](docs/review/2026-11-review.md) /
[`docs/ROADMAP.md`](docs/ROADMAP.md) for the current review and plan.
