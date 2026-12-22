# How the repos work together

Every hand-off between two repos of the pipeline: what crosses, how, and which module owns its format. A repo
never reaches into another's code; it meets it at one of these points. If you change what crosses one of them,
the owner named here is where the change starts.

Written 2026-12-21 from each repo's main branch. The repos themselves are described in [repos.md](repos.md).

## The path of one acquisition

1. **The rig acquires.** pymmcore-gui drives the hardware and saves each run to the PC's local disk, one
   OME-Zarr store per channel. Saving never waits for the network.
2. **The rig streams.** In parallel, pymmcore-gui sends a copy of each finished volume to Argus: ZeroMQ messages
   through SSH port forwards, several links at once, compressed with blosc. `opym-receive` acknowledges a volume
   only once it is written, so a dropped connection resumes.
3. **The receiver writes raw stores.** One store per channel, `<base>_<Channel>_<Wavelength>.ome.zarr`, in the
   dataset's folder under the data root the rig names.
4. **The live lane processes each timepoint.** The receiver queues a live ticket per timepoint and channel; the
   GPU servers of `opym-serve` take live tickets before any backfill work, deconvolve and deskew in memory, and
   append to the processed store `viewer/<leaf>_dsr.ome.zarr`. While a run is open the receiver holds a lease
   that keeps the backfill off the GPUs.
5. **People watch it live.** naparym-live follows the newest session and shows each channel from view buffers
   the GPU servers write. CORE's live check judges each timepoint and its verdict travels back to the rig's GUI.
6. **The backfill takes over.** After the run, bioimaging's watch loop finds the dataset, records its stages in
   the registry, accepts what the live lane finished or reprocesses it in batch, then builds MIP movies and the
   viewer export.
7. **Finished stores arrive too.** A scheduled task on the rig sends complete stores that the stream missed or
   that were never streamed; `opym-receive-backfill` verifies every volume and marks the store complete.
8. **The once roll upgrades the product.** For datasets in scope it writes the `once_prod` product and swaps it
   in as the standard `viewer/<leaf>_dsr.ome.zarr`.
9. **People browse.** opym-dashboard shows status and MIP movies and takes triage labels. Its buttons open a
   dataset in opym-viewer, napari, ChimeraX, the alignment widget, or CORE's editors.
10. **People view and render.** chimerax-ngff opens the store in ChimeraX, from disk or from Endor over S3;
    cell-cinema crops, films and replays it.

## The hand-offs

| # | From | To | What crosses | How | Format owned by |
| --- | --- | --- | --- | --- | --- |
| 1 | pymmcore-gui | opym (`opym-receive`) | Volumes of the running acquisition | ZeroMQ over SSH port forwards to a loopback port | `opym.stream.protocol`; opym `docs/STREAMING_PROTOCOL.md` |
| 2 | pymmcore-gui (scheduled task) | opym (`opym-receive-backfill`) | Finished stores | The same kind of tunnel, a second loopback port; SHA-256 read back per volume; `.opym_complete.json` when a store is whole | `opym.stream.bfill`, `.bfill_run`, `.backfill_client`; opym `docs/SSH_BACKFILL.md` |
| 3 | CORE (`celldet-live-qc`) | pymmcore-gui, through `opym-receive` | The newest quality verdict | CORE writes `qc/qc_latest.json`; the receiver forwards it to clients that ask | `opym.stream.live_status` (file names), `opym.stream.protocol` (message) |
| 4 | opym (`opym-receive`) | CORE | Raw projections of each streamed timepoint | Sidecar files beside the session | `opym.stream.qcproj` |
| 5 | opym (`opym-receive`), bioimaging (`opym-backfill`) | opym (`opym-serve`) | Work for the GPUs | Ticket files in the job directory: a live queue and a backfill queue, a live lease, claims | `opym.lanes`, `opym.petakit` |
| 6 | opym (live lane) | bioimaging (`opym-backfill`) | "This dataset is already processed, with these settings" | `.live_status.json` in the dataset; the decon fingerprint | `opym.stream.live_status`, `opym.decon_config` |
| 7 | opym, bioimaging | opym-dashboard, opym-viewer, CORE, bioimaging | Per-dataset stage and status | One SQLite registry; the pipeline writes, the others open it read-only | `opym.registry` |
| 8 | opym (live lane), bioimaging (viewer export, once roll) | every viewer | The processed store | `viewer/<leaf>_dsr.ome.zarr` on the shared filesystem | `opym.store`, `opym.ome_zarr_writer` |
| 9 | opym (`opym-serve`) | naparym-live | The live picture | Memory-mapped 8-bit view buffers and the pointer `live_latest.json` | `opym.stream.live_status`, `opym.display` (the square-root encoding) |
| 10 | bioimaging | opym-dashboard | MIP movies and posters | `mip_movies/` in the dataset, or under the output mirror when the dataset is not writable | `opym.store` (names), `opym.utils.resolve_output_base` |
| 11 | CORE (`celldet-autotriage`) | opym-dashboard | Suggested triage labels | `auto_triage.sqlite3` beside the registry | CORE |
| 12 | bioimaging (`opym-storage-triage`) | opym-dashboard | Storage verdicts | `storage_verdicts.sqlite3` beside the registry | bioimaging |
| 13 | opym-dashboard | bioimaging (once roll) | Manual triage labels, to order and exclude datasets | `triage.sqlite3`, read-only | opym-dashboard |
| 14 | opym-dashboard | argus-desktop | "Open this dataset in this viewer" | A link `opym://open?viewer=...&path=...`, handled in the clicking user's own session | argus-desktop `CONTRACT.md` |
| 15 | opym-dashboard | opym-viewer | "View in 3D" | An embedded page with the dataset's key and timepoint | `opym.registry` (the key encoding) |
| 16 | opym-dashboard | opym, CORE | Channel registration; iso mesh | A subprocess per request, named by `OPYM_ALIGN_COMMAND` and `OPYM_ISO_COMMAND` | opym (`opym.register`), CORE (`seglab`) |
| 17 | opym (`opym-register`, the alignment widget) | argus-desktop, chimerax-ngff, opym-dashboard | Per-channel shifts | `<name>.align.json` beside the store, or a private per-user copy | `opym.align.sidecar` |
| 18 | argus-desktop | CORE | "Open the truth-plane or SAM editor here" | It runs CORE's launcher scripts | argus-desktop `CONTRACT.md` |
| 19 | chimerax-ngff | cell-cinema | An opened store, as ChimeraX volumes | Inside ChimeraX; cell-cinema adopts data that is already open | chimerax-ngff |
| 20 | CORE (`celldet-live-qc`) | cell-cinema, naparym-live | Cell boxes per timepoint | `qc/live_qc.jsonl` in the dataset | CORE; the file name is in `opym.stream.live_status` |
| 21 | endor-s3 | chimerax-ngff | Read access to stores on Endor | A shared read-only credentials file; S3 requests | endor-s3 (the reader), chimerax-ngff (the client) |
| 22 | opym | every consumer | Acquisition times | `t_epoch_s` in raw stores, `opym_time` in the processed store | `opym.timeline`, `opym.stream.protocol.frame_epoch_s` |
| 23 | omw-torch | opym (once lane), in bioimaging's once roll | The deconvolution | A Python object passed in at run time; no import either way | omw-torch (the call), `opym.dealias_lane` (the slot) |

Hand-offs 11 to 13, 18, 20 and 21 do not go through an opym module. A change on either side of one of them is
not caught by a pin or by opym's golden vectors, so check the other side by hand.

## What a dataset's folder holds

Names come from `opym.store`, `opym.stream.bfill` and `opym.stream.live_status`; import them, never retype them.

```text
<data root>/.../<dataset>/
    <base>_<Channel>_<Wavelength>.ome.zarr   raw, one per channel        receiver or backfill receiver
        .opym_complete.json                  the store arrived whole      backfill receiver
        .galvo_scan.json                     scan settings of the run     pymmcore-gui
    .live_status.json                        what the live lane finished  receiver
    qc/live_qc.jsonl, qc/qc_latest.json      verdicts and cell boxes      CORE
    viewer/<leaf>_dsr.ome.zarr               the processed store          live lane, viewer export, once roll
        .opym_live.json                      which (t, c) are written
        .opym_dealias_lane.json              present on a once product
    viewer/<leaf>_dsr.align.json             channel alignment            opym-register or the widget
    viewer/<leaf>_dsr_aligned.ome.zarr       aligned copy, on request     opym-align
    mip_movies/                              movies and posters           bioimaging
    decon_stage/, Decon/DSR_decon/           batch staging and output     bioimaging through PetaKit5D
```

The processed store is bioformats2raw layout 3: series `0` the deconvolved, deskewed image (t, c, z, y, x),
series `1` its Z projection, and OME-XML. Channel 2 is magenta.

## Shared state outside the datasets

| What | Written by | Read by |
| --- | --- | --- |
| The job directory (queues, leases, claims, `live_latest.json`) on a RAM disk | `opym-receive`, `opym-backfill`, `opym-serve` | the same, plus CORE's live check, opym-dashboard, naparym-live |
| The registry (`registry.sqlite3`) | `opym-receive`, `opym-backfill` | opym-dashboard, opym-viewer, CORE |
| `triage.sqlite3` | opym-dashboard | bioimaging's once roll |
| `auto_triage.sqlite3` | CORE | opym-dashboard |
| `storage_verdicts.sqlite3` | bioimaging | opym-dashboard |
| The once roll's ledger | bioimaging | bioimaging |
| The decon PSF setting (`opym-decon.env`) | by hand, from `deploy/` | `opym-receive`, `opym-backfill`, the once roll; they must agree |
