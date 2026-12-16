# psf_tools

Almost all of this package is research tooling, not pipeline code. Only
`extraction_plan.py` (with `analyze_channels.py`) is on the production path:
`backfill/pipeline.py` calls `get_extraction_plan` for every dataset it queues.

## Production path

| module | role |
|---|---|
| `extraction_plan.py` | which raw dual-camera channel maps to which laser / output channel |
| `analyze_channels.py` | fluorophore parsing of folder names (token-anchored regexes, `FLUOROPHORES`), AcqSettings.txt lookup (`find_acq_settings`: the folder and up to `ACQ_SETTINGS_MAX_DEPTH` levels below, shallowest first) |

`get_extraction_plan` scans only the dataset's own folder and caches nothing but the parsed
content of an AcqSettings.txt keyed by (file, mtime), so a settings file that arrives later
is seen on the next call.

## Library-ish PSF tools (used by hand, tested)

`extract_bead_psf.py` (napari bead averaging; tags the PSF with the stack's z step),
`curate_bead_psf.py`, `synthetic_opm_psf.py`, `fit_synthetic_psf.py`, `make_synthetic_psfs.py`,
`decon_haze_bg.py`.

## Deprecated

`phase_retrieve_psf.py` (PSF-05): models the raw scan axis as detection defocus, the opposite
of `synthetic_opm_psf`. Use `fit_synthetic_psf`. Kept only because `synthetic_opm_psf`
imports `zernike_noll` from it.

## One-off experiments and diagnostics: NOT library code

Not imported by production or tests. Each is tied to one dataset or one trial; expect to edit
paths. They write their outputs where their docstring says (several INSIDE a raw dataset
folder) and never belong on a production path.

- Sweeps that submit GPU tickets: `sweep_deskew_angles.py`, `omw_rl_comparison.py`,
  `decon_iteration_sweep.py`, `decon_psf_comparison.py`. **Rule:** a script that queues tickets
  must go through `_sweep_common.submit_admitted` (it wraps `opym.lanes.backfill_admission`:
  no ticket while a live acquisition holds the lease, and no more than
  `OPYM_BACKFILL_MAX_INFLIGHT` in flight, default 4 when unset). The PSF and its z step are
  always arguments: no default PSF path (OR-04).
- Decon-v2 trial (runs outside the production queue): `decon_v2_trial.py`, `decon_v2_cohort.py`,
  `n2v_denoise.py`, `decon_sweep_*.py`.
- Diagnostics and plots: `measure_psf.py`, `measure_data_psf.py` (sigma along the raw scan axis
  is not skew-corrected, PSF-13), `analyze_channels.py`'s `__main__`, `compare_angles_napari.py`,
  `plot_*.py`.
