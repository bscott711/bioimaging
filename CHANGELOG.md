# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Opt-in MIP movie time floor: movies and posters can subtract the per-pixel 10th percentile over time before the 8-bit
  mapping (stacks of at least 20 timepoints; display only). Off by default; enable with `OPYM_MIP_TIME_FLOOR=1` (or
  `true`, `on`, `yes`). Tried on session 20261221 and rejected as a default: a grainy veil in the dim channel, and
  over-subtraction when a channel's level changes within a series.
  Frames whose level falls more than 5 % below the series' main level get a proportionally smaller floor,
  so a drop in level is not over-subtracted.
  The floor is applied per channel only where its median over the production white is at least 0.11 (decided once per
  movie, printed in the log); other channels keep the old rule.

### Changed
- README, `CLAUDE.md` and the package description say what this repo is now: the services layer of the OPM
  pipeline on Argus, no longer "a napari-based GUI front end" (retired 2026-11-06). Cross-repo facts live in the
  pipeline's umbrella repo, `bscott711/opm-pipeline`. No code changed.

### Docs
- 2026-11 review: `docs/review/2026-11-review.md`, `docs/ROADMAP.md`; `CLAUDE.md` rewritten; README test command and paths corrected.

### Removed
- `naparym` (the old napari GUI, `run_napari_opym.py`; known broken, PSF-01/PSF-02), its `naparym` console script and hatch include,
  the `scripts/run_xvfb.sh` launcher, and the 11 probes that only drove it (`scripts/probes/` dock, dock2, dock_pos, dock_pos2,
  main, move, help, start, split, widget, pipeline_headless). The `naparym-live = "opym.live_view:main"` console script entry is
  also dropped: it duplicated the deployed `~/opt/naparym-live`, which is a separate repo.

### Fixed
- Test safety (review TI-01 to TI-09): bare `pytest` no longer runs scratch scripts at collection. The 15 zero-test files moved
  from `tests/` to `scripts/probes/` (plus `scripts/decon_probe.py`, `scratch/mp_probe.py`); `pyproject.toml` sets
  `testpaths`, the `gpu` marker and `norecursedirs`; `tests/conftest.py` redirects the registry and `PETAKIT_JOBS_DIR` to a tmp
  dir before import, redirects `opym.petakit.QUEUE_DIR`, and raises on any access to `/dev/shm/petakit_jobs`;
  `test_watch_backfill` uses a tmp registry and stubs the live-index thread; `tests/test_test_safety_guards.py` fails if a
  guard is removed. `opym.petakit.QUEUE_DIR` itself still ignores `PETAKIT_JOBS_DIR` (opym follow-up).
- Deskew-only (no PSF) zarr datasets now have the same handedness as decon and the live lane. They used to read the symlink
  mirror (`zarr_mirror/`) with `inputAxisOrder='zxy'`, a lateral (y) mirror of the rot90 convention the measured PSF, the TIFF
  cropper and the live lane use. Every zarr dataset now stages rot90 `(ny, nx, nz)` TIFFs in `decon_stage/` and submits with
  `zarr_input=False`; deskew-only output is `decon_stage/DSR_nodecon`, and the staged TIFFs are reaped after `mip_encode`. Existing
  `zarr_mirror/DSR_nodecon` outputs (~44 datasets, 2026-09-24..28) are still the old mirrored handedness and have not been re-run.

### Added
- The viewer export copies the raw stores' real per-volume acquisition times into the OME-Zarr it builds or reuses
  (`viewer_export._record_times`, via `opym.timeline`): `.zattrs["opym_time"]` and the real median interval on the time axis, in
  place of the 1.0 s placeholder. The export summary (`viewer_export.json`) says what happened under `times`. With an opym that
  predates `opym.timeline` it records "not recorded" and the export is unchanged.
- `psf_tools.decon_v2_cohort`: runs the decon-v2 `prod` controls and the combined arm (N2V + the corrected `*_bgv2` haze floor + OMW with the large synthetic PSF) on a
  table of cells (`seglab dv2-cells`), membrane channel only, with a gate against the STORED volume. `prod` and `prod_cubic` decide how the combined arm
  is resampled (datasets processed before 2026-09-24 match cubic exactly). `decon_v2_trial` takes a per-cell `CellSpec` (`--cohort FILE`), and
  `n2v_denoise` predicts several targets from one trained model (`--targets/--outs`). Out-of-band: nothing under `DSR_decon`, the queue or the services.
- `opym-receive-backfill` / `opym-backfill-send` entry points and `deploy/opym-receive-backfill.service`: the SSH
  backfill of finished acquisitions from the acquisition PC (see opym_local `docs/SSH_BACKFILL.md`). A store the
  backfill finished carries `.opym_complete.json`; `_zarr_store_is_ready` treats it as complete without waiting out
  the idle window. On Argus the service is installed, enabled and running.

### Fixed
- A zarr acquisition staged while Globus was still copying it produced all-zero decon output, recorded as `done`.
  Unlanded chunks read back as `fill_value: 0`, so every staged frame was zeros, the eroded mask built from the
  first frame was empty, and decon multiplied every frame to zero (all 11 root-level `Cell_001`..`Cell_011` on
  2026-10-14). `_zarr_store_is_ready` now also requires the store to have been idle for 15 minutes
  (`OPYM_ZARR_SETTLE_SECONDS`), and a staged frame older than the source's newest chunk is rebuilt instead of kept.
  Datasets already poisoned need their `decon_stage`, `Masks` and `Decon` outputs cleared and a re-run.

### Added
- `opym-storage-triage` (`backfill/storage_triage/`): evidence-backed **suggestions** for which data on /mmfs1 and
  /mmfs2 can be deleted. Read-only; never deletes. Inventories every registered dataset (raw / final / provenance /
  intermediate / viewer export / unknown), finds duplicate copies by SHA-256 of the raw files, verifies a dataset's
  final output is complete before suggesting its intermediates, and applies the rules in
  `docs/STORAGE_TRIAGE_RULES.md`. Subcommands: `scan`, `hash`, `report`, `verify`.

### Removed
- `scripts/duplicate_dataset_report.py`: grouped copies by relative path (not content) and called 8 *partial* copies
  identical. Replaced by the content-based duplicate detection above.

### Fixed
- `opym-backfill` leaked a hung pool worker a few times a day (40 idle
  children, 26 GB, by 2026-10-10): forked from the multi-threaded backfill,
  a worker could inherit a held lock and hang at exit. Pools now use a
  `forkserver` context.
- Failures that can never succeed were retried every 2-minute `--watch`
  pass. A dataset whose stage failed 3 times in a row is now skipped (it
  stays `failed`); `--retry-failed` clears that. Needs opym's
  `StatusRegistry.gave_up_datasets`.

### Added
- `deploy/opym-logrotate.{conf,service,timer}`: hourly user-level log
  rotation of the service logs at 50 MB.

## [0.3.0] - 2026-09-30

The first release with a changelog. It rolls up everything since 0.2.0
(2026-07-01): the bulk backfill and its always-on watch mode, deconvolution
re-enabled with tuned parameters, the real-time streaming receiver, and the
live lane that processes each timepoint during acquisition. Pull request
numbers are given where a change came in through one. Work from August
onward reached `main` through #4, which brought `main` up to what production
was already running; the early July changes were committed directly.

### Added

- **Bulk backfill** (`opym-backfill`, `backfill/`; #4). Discovers every raw
  acquisition under the configured data roots, triages it (signal check,
  frame-count check, priority ordering so likely-good data goes first), crops
  and converts it, submits a deskew/rotate ticket to the GPU servers, and
  encodes MIP movies and posters (WebM/VP9, green/magenta composites for two
  channels). Progress is recorded per stage in a SQLite status registry, so
  every stage is resumable and skipped when already done.
  - `--watch SECONDS` keeps discovery running as a service; one failed pass is
    logged and retried rather than ending the loop.
  - Also `--dry-run`, `--discover-only`, `--decon-psf` and
    `--reprocess-legacy-decon`.
  - Time-lapse `zarr-precropped` acquisitions from the newer acquisition
    writer are deskewed per timepoint.
- **Deconvolution in the backfill** (#4). Opt-in through `--decon-psf` or
  `OPYM_DECON_PSF`, writing to `DSR_decon/` and leaving existing `DSR_nodecon/`
  output alone. Parameters are the "super4" set picked on low-SNR data
  (wienerAlpha 0.20, OTF cumulative threshold 0.90, Hann window bounds
  [0.4, 1.0], damp factor 2, plus a 3-voxel edge erosion). Each dataset
  records which PSF and parameter set produced it, so changing either
  re-queues the affected datasets instead of silently keeping stale output.
  Once DSR and MIPs exist, the staged decon TIFFs and PetaKit5D's per-frame
  `Decon/` TIFFs are removed, after copying the PSF-generation QC files to
  `decon_qc/`; set `OPYM_KEEP_DECON_INTERMEDIATES=1` to keep everything while
  tuning.
- **Viewer-ready output** (#4). Each finished dataset gets, under `viewer/`,
  stamped OME-TIFF frames and a ChimeraX opener script, and a pyramidal
  OME-Zarr with named channels for napari. `output_format`
  (`tiff` | `ome-zarr` | `both`) is read from the raw store, else from
  `OPYM_OUTPUT_FORMAT`; `ome-zarr` removes each TIFF frame only after its
  zarr copy reads back identical. `OPYM_SKIP_VIEWER_EXPORT` turns it off.
- **Streaming ingress** (`opym-receive`, `opym-stream-watch`; #3, #4). The
  receiver takes frames pushed live from the acquisition workstation, stages
  them on a RAM disk (`OPYM_STREAM_STAGE_ROOT`), and drains them to the
  durable raw store with a byte-for-byte check (#3).
- **Live lane.** Deconvolves and deskews each streamed timepoint as soon as all
  of its channels have landed, ahead of backfill work. The backfill side:
  - Backfill yields to live acquisitions: no pass starts while a live lease is
    held, and both deskew submitters defer while the backfill lane is closed
    (#5).
  - `OPYM_BACKFILL_MAX_INFLIGHT` caps backfill tickets queued or running at
    once (the service uses 4, two per GPU server), so tickets are built
    shortly before they run, with current parameters (#5).
  - Hand-off: the backfill reads the live lane's `.live_status.json`. A
    running lane is left alone; a complete one with matching PSF and
    parameters and every frame on disk is recorded as deskew done, leaving
    only MIP encoding and viewer export; anything else is reprocessed in
    batch (#6). Enabled with `OPYM_LIVE_LANE=1` on the receiver (#6).
  - One-format lane: with `OPYM_LIVE_FORMAT=zarr` the live lane lands a
    processed OME-Zarr store instead of decon/DSR/MIP TIFFs. The backfill
    recognises that store as the finished result and builds MIP movies from
    its Z-MIP series (#11). The repo's `opym-receive.service` now carries this
    setting (#13).
- **`naparym-live`** (#8). Console script for following a live acquisition in
  napari. Viewer export now builds its OME-Zarr through the same writer the
  live lane uses, so the two produce the same layout, and a store that already
  holds exactly a dataset's frames is reused instead of rebuilt.
- **Live QC** (#9). `opym-live-qc.service` runs CORE's `celldet-live-qc` on the
  live session; with `OPYM_LIVE_QC=1` the receiver writes the raw-projection
  sidecars it reads and forwards its verdicts to clients that ask for them.
- **`opym-live-trace`** (#10). Per-hop latency report for the live path, from
  the last plane acquired to the napari screen.
- **Tracked service units** in `deploy/`: `opym-serve` (#4), `opym-backfill`,
  `opym-receive`, `opym-live-qc` (#9). Only installed copies existed for some
  of these before, and they had already drifted once.
- **PSF and decon tooling** (`psf_tools/`, `scripts/`). Automatic bead PSF
  curation and quality scoring, phase-retrieval PSF fitting, an interactive
  bead hand-curation tool, an RL-versus-OMW comparison harness, decon
  parameter-sweep report and render scripts, a duplicate-dataset report, and
  `scripts/make_ngff_wrapper.py` to open Zarr v2 output in ChimeraX.
- **Tests** for ticket collection (#7), viewer export, watch-mode pausing and
  in-flight caps, decon staging and MIP movies. `ome-types` and `xmlschema` are
  now test dependencies for OME-XML schema checks (#11).

### Changed

- **Decon and DSR settings now come from `opym.decon_config`**, the same source
  the live lane uses, so live and batch output cannot drift apart. The
  constants are still re-exported from `backfill/pipeline.py`. DSR
  interpolation is now **linear** instead of cubic, which took 13.6 s per frame
  on CPU against 0.07 s, so the live lane can keep pace with acquisition. The
  decon parameters and their fingerprint are unchanged, so no dataset is
  reprocessed because of it (#6).
- **Pipeline dispatch is batched** by PSF and timepoint, with a larger batch
  limit (30) and single-chunk staging writes for GPU input crops.
- **Watch-mode passes no longer wait on their slowest ticket.** Leftover
  tickets are re-adopted from the registry on the next pass, so one hung
  ticket cannot stop discovery of new data (#4).
- **Services log to files** under `logs/` (ignored by git), since
  `journalctl --user` is not readable on the host (#4, #5, #9, #12).
- **Services opt out of numpy's huge-page madvise**
  (`NUMPY_MADVISE_HUGEPAGE=0`). With transparent-huge-page defrag set to
  `madvise`, first touch of large arrays could stall in direct compaction; on a
  paced replay it cut the p95 from last plane to processed from 0.94 s to
  0.69 s (#13).
- **Hang handling and lane priority** are explicit in `opym-serve.service`:
  `OPYM_SERVE_HANG_MIN`, `OPYM_SERVE_KILL_HUNG`, `OPYM_LIVE_PREEMPT` and
  `OPYM_LIVE_PREEMPT_AFTER_S` (#4, #5).
- Two-channel composite MIPs use green/magenta instead of cyan/magenta (#4).

### Fixed

- **Honest done status** (#7). A dataset was shown as done while its reprocess
  was still in flight. Each pass now first collects every `running` deskew
  ticket from the registry. A ticket in no queue directory is marked failed
  as lost. A finished ticket counts only if it ran with the current PSF and
  decon settings; output made with older settings is re-queued instead of
  grandfathered. Every resubmit resets MIP encoding, so output about to be
  replaced is never encoded. Zarr datasets record declared versus written
  timepoints, so an aborted run reads `2/100`.
- **Streamed run names being reused** (#14). `opym-receive.service` now has the
  backfill's `OPYM_BACKFILL_REGISTRY_PATH`. When a new run reuses a name, the
  receiver moves the earlier run aside and forgets it in the registry;
  without the path the backfill treated the new run as already processed.
- **Stale decon output** is cleaned on any resubmission, not only after a
  failure; a leftover mask crashed MATLAB and, worse, would have reused old
  pixels under the new parameter fingerprint (#4).
- **Decon iteration count** restored to 25; a leftover test value of 10 was
  silently under-deconvolving every production frame.
- **Zarr backfill geometry and completeness** (#4): the z step is read from the
  store, then the acquisition sidecar, and is otherwise refused rather than
  guessed (`OPYM_ZARR_ALLOW_DEFAULT_Z_STEP`, `OPYM_ZARR_DEFAULT_Z_STEP`);
  aborted acquisitions only mirror timepoints every channel finished;
  single-timepoint stores no longer fail with blosc decompression errors;
  per-timepoint mirrors handle stale leftovers; and the DSR path and MIP
  filename lookups for zarr datasets now find their files.
- **Stalled backfill** (#4). One slow or hung dataset in the triage phase no
  longer blocks the whole pass.
- **Unreadable inputs** (#4). Unwritable raw directories are mirrored under
  `OPYM_OUTPUT_MIRROR_ROOT`; a corrupt MMStack sibling is repaired from its
  valid leading prefix; permanently dead files are skipped until they change.
- **Single-timepoint zarr datasets** were silently skipped by viewer export
  (#4).
- **mScarlet fluorophore names** written as bare `Sca`/`Sc` are recognised
  (#4).

## Before 0.3.0

`0.2.0` (2026-07-01, #1) was the end-to-end GPU pipeline: the `opym` CLI and
`naparym` GUI, a unified in-memory GPU decon and deskew/rotate stage fed by
PetaKit5D through JSON tickets and a RAM-disk queue, GPFS-friendly parallel
reads, the `opym-serve` GPU watchdog, and angle-sweep and comparison tooling.
It also carried the fix for a decon/DSR regression: deconvolution ignored the
PSF's z step, and the Python-side crop staging skipped the axis-order
correction the older MATLAB cropper applied. `0.1.0` was the initial project
version, from June 2026. Neither version was tagged or had a changelog.

[Unreleased]: https://github.com/bscott711/bioimaging/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/bscott711/bioimaging/releases/tag/v0.3.0
