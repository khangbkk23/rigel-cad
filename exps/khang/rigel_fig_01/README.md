# exps/khang/rigel_fig_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_fig_01/figures.py`

```text
RIGEL-FIG-01: qualitative figures for thesis chapters 5 and 6 (no new method, no new run of any stream).

    python -B -m exps.khang.rigel_fig_01.figures all        # or: qual ad2 pipe white stage spectrum fail q4t

Every map comes from the locked per-stage energy grids (canonical K: caches, read-only) or, for MVTec AD 2, from the
saved final state scored on the cached test_public tokens. Read-out and metrics are rigel_cad.readout / rigel_cad.metrics.
Before any figure, each category's final pixel AP recomputed from the grid is checked against the locked metrics, and
the AD 2 SegF1 / AU-PRO against RESULTS_ad2.json.

Image selection is a fixed rule, written before looking at the figures:
  * per-image AP = the binned pixel AP of the metric restricted to one defective image (same bins as the category AP);
  * representative image of a category = the defective image at the median per-image AP (P50); the appendix figures add
    P10, P90 and the normal image with the median image score;
  * category choices for the comparison figures are ranked by the locked category-level differences (named in each
    figure's JSON), never by eye.
Display only: each map is shown on a colour scale shared by all images of the same category and method,
[median of the normal test images' maps, 99.5th percentile of the defective images' maps].
```
