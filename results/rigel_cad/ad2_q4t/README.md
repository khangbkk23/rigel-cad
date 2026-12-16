# MVTec AD 2: RIGEL-CAD Q4T submission (prepared 2026-12-12; the owner uploads)

**Inputs and provenance**
- Pre-registration: `exps/khang/rigel_ad2_q4t/PREREG.md`, sha256 34df106b…, written before any map was generated.
- Run: `run_ad2_q4t.sh`, with `rigel_cad` 1.1.1 at 686ccd2, `storage=int4_triangular`, 8 MiB, seed 2711. Log:
  `run_ad2_q4t.log`.
- Results JSON: `RESULTS_ad2_int4tri.json`.
- Final state: `states/`.

**Submission folder**
- Folder: `RIGEL-CAD_Q4T/`, containing `anomaly_images/` (float16 TIFF) and `anomaly_images_thresholded/`. It has
  8,180 files covering test_private and test_private_mixed.
- Official check: the MVTec checker `check_and_prepare_data_for_upload.py` reports "All checks successful". Its log is
  `check_and_compress.log`.
- **Upload this file:** `RIGEL-CAD_Q4T.tar.gz` (9,246,761,006 B), sha256
  0031b3dfb2570155cd3d8a794c2668cb57ef63f80a4644ae4c0bb9430eb68866.

**test_public, local scores**
These numbers are informational and changed nothing in the configuration.

| | FP16 (already submitted) | Q4T |
|---|---|---|
| AU-PRO 0.05 | 0.3594 | 0.3606 |
| AU-PRO 0.30 | 0.5921 | 0.5973 |
| SegF1 | 0.1680 | 0.2012 |
| FM of AU-PRO 0.05 | 0.0116 | −0.0005 |

## Upload
- 2026-12-12: the owner uploaded `RIGEL-CAD_Q4T.tar.gz` to the official server. Submission ID
  `5f8ce4ac-5b88-427c-ba77-2009ae305559`.
- Server result: **DONE**, reported by the owner from the leaderboard API. Values in %, private / mixed:

  | Metric | FP16, 2026-11-25 | Q4T, 2026-12-12 |
  |---|---|---|
  | AU-PRO 0.05 | 38.20 / 33.95 | 40.30 / 35.56 |
  | SegF1 | 20.48 / 15.26 | 26.73 / 18.54 |
  | ClassF1 | 75.39 / 76.57 | 67.78 / 72.82 |

- The ClassF1 drop is mostly Can. It is explained in `protocols/reports/rigel_ad2_q4t_server_result.md` and
  `classf1_test_public_check.json`.
- The receipt screenshot is still missing.
