# exps/khang/nl03_multirate_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl03_multirate_01/ad2_aupro.py`

```text
NL03-MULTIRATE-01 PART 1.3 (owner task 2026-11-25): local AU-PRO and SegF1 on MVTec AD 2 test_public, arms U and E,
from the locked grids (computed once).

AU-PRO follows the official MVTec AD evaluation code ($MVTEC_EVAL_CODE, pro_curve_util.compute_pro +
generic_util.trapezoid, imported unchanged). compute_pro materialises ~24 B per pixel (>14 GB per AD 2 scenario at
native resolution > 11 GB RAM), so the curve is built EXACTLY by histogramming over the 65,536 float16 bit patterns:
the maps scored are the float16 native maps that are submitted to the server (non-negative, so the uint16 bit pattern
is monotone in value); every unique score is a bin, which reproduces compute_pro's tie-merging. Equivalence to the
official function is tested on a downsampled subset (validate()).

    python -B -m exps.khang.nl03_multirate_01.ad2_aupro validate | run
```

### `exps/khang/nl03_multirate_01/ad2_dthr.py`

```text
NL03-MULTIRATE-01 deviation D-THR (owner task 2026-11-25, protocols/task_ad2_dthr_g3e_paper_01.md, PART 1.1).

Arms U and E only. Binary-map threshold replaced by the MVTec AD 2 paper protocol, declared before any SegF1 or
server result:
    theta_s = mean + 3 * std of the per-pixel scores over validation/ images of scenario s,
    with the arm's state at that scenario's acquisition stage (same stage as the locked rule),
    per-pixel scores = the native-resolution float32 A1 map (R2.maps_of -> final._native), population std (fp64);
    binary map = final-stage float32 native map > theta_s.
Continuous maps are unchanged. Old thresholded maps are MOVED (not deleted) to AD2_SUBMISSION_OLDTHR/<arm>/.
The U/E states are rebuilt with the locked final.Learner; the stored locked theta (max validation image score) must
be reproduced bitwise, otherwise STOP.

    python -B -m exps.khang.nl03_multirate_01.ad2_dthr theta | rethreshold
```

### `exps/khang/nl03_multirate_01/ad2_pack16.py`

```text
NL03-MULTIRATE-01 engineering deviation D-PKG16 (post-FINAL_LOCK, format only, no method/threshold change).

final.ad2_package wrote uncompressed float32 TIFFs (~20 MB/map, 164 GB for 2.7 arms) and stopped on the E: free-space
guard. This rewrites AD2_SUBMISSION/<arm>/ from the SAME locked grids with the SAME readout (R2.maps_of -> final._native)
and the SAME thresholded PNG rule (float32 native map > theta[arm][scenario]); only the anomaly TIFF encoding changes to
float16 + zlib (lossless deflate; float16 is the dtype the MVTec AD 2 tooling is documented to expect, to be checked by
the owner with the official utilities). Files are overwritten one by one, so disk use only shrinks.
tifffile is imported from an existing local conda env (no download).

    python -B -m exps.khang.nl03_multirate_01.ad2_pack16
```

### `exps/khang/nl03_multirate_01/ad2_upload.py`

```text
NL03-MULTIRATE-01 PART 1.2 (owner task 2026-11-25): official upload archives for arms U and E only.

Per arm: real copies (no symlinks) of anomaly_images/ + anomaly_images_thresholded/ into a clean staging dir, the
official check (check_submission), the official compression (compress_submission, cwd = UPLOAD/ so the archive is
UPLOAD/<arm>.tar.gz), then an archive verification (full gzip read; member names and sizes == staging). The staging
copy is deleted only after the check and the verification pass.
Stdlib + the official utils only; run with an env that has tifffile/Pillow/tqdm:

    python -I exps/khang/nl03_multirate_01/ad2_upload.py <repo_root>
```

### `exps/khang/nl03_multirate_01/audit.py`

```text
NL03-MULTIRATE-01 Phase A: source and data provenance audit (§0, §2, §4). CPU only; reads no test token.

Writes results/hope_cad/nl03_multirate_01/AUDIT.json:
  - canonical G3 / BENCH-G3 source hashes re-verified against NL03-PRESSURE-00's PREREG_LOCK, and all of that study's
    locks verified (its artifacts are immutable inputs here);
  - per task: train/good identities, the canonical role partition (FIT / CREDIT / EVAL, salted SHA, n = N // 5),
    the NL-02 SELECTED-pool exclusion (paths only), and the development splits FIT_dev / CALIB / EVAL;
  - train-feature cache provenance (sha256 of the tensor file == its JSON record; encoder sha; row identity);
  - the §4 data-availability gate.

    python -B -m exps.khang.nl03_multirate_01.audit
```

### `exps/khang/nl03_multirate_01/core.py`

```text
NL03-MULTIRATE-01 core: bounded multi-rate residual memory (BMRM) and matched controls.

Canonical primitives imported unchanged:
  per-write coreset + residual statistic : nanm.g3.fit_task (A.greedy_coreset + B.residual_stats)
  eviction k-centre                      : exps.khang.nl03_pressure_00.core.kc_select (A.greedy_coreset, insertion order)
  whitening                              : exps.khang.nanm_r2b.run.whiten (shrink 0.5, inv-sqrt, fp64 -> fp32)
  energy                                 : nanm.g3.score (whitened) / exps.khang.bench_g3.run.euclid (W = I)

Fast level (frequency 1 = once per minibatch of MB_IMAGES FIT images):
  C_b = canonical 1 % coreset of the minibatch tokens (fit_task), counts n_c = tokens assigned to each centre;
  K'  = kc_select(K u C_b, N_fast); new candidates not admitted -> their mass is reassigned to the nearest key of K';
  old keys not kept are EVICTED: freed (no-pending arms) or moved to the pending buffer P (charged until the slow write).
Slow level: pooled (S += S_b every step), EMA (every C fast steps, S <- beta S + (1-beta) H_hat), or none.
```

### `exps/khang/nl03_multirate_01/synth.py`

```text
NL03-MULTIRATE-01 §10(a): SYNTHETIC_DEV anomalies on held-out EVAL normal images (CutPaste / NSA-style patch
blending from another normal image of the same category). Spec fixed in spec.SYNTH; never tuned.

Pipeline per EVAL image i (392x392, canonical front end):
  target = PIL RGB bilinear resize to 392 of EVAL[i] (float [0,1]); source = same of EVAL[(i+1) % n]
  for each of 1-2 patches: ellipse (area 0.4-2 % of the image, aspect 0.5-2, random rotation), target centre and an
  independent source centre in [0.15, 0.85]^2; alpha = Gaussian-feathered (sigma 2 px) ellipse;
  target <- (1 - alpha) target + alpha * shift(source)
  mask = (combined alpha >= 0.5); tokens = canonical encoder (b14.tokens) of the ImageNet-normalised image, unit fp16.
RNG: numpy default_rng(int(sha256(version|relative_path)[:16], 16)) - independent of arms, stages and outcomes.
```
