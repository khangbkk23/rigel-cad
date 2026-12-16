# exps/khang/nl_cad_pilot_00_p0r/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_cad_pilot_00_p0r/route_bench.py`

```text
NL-CAD-PILOT-00 P0-R — routed task-agnostic SCRC scoring: latency and agreement with the exact union oracle.

    python -m exps.khang.nl_cad_pilot_00_p0r.route_bench

Addendum to the completed P0 (protocols/reports/nl_cad_pilot_00_p0.md, verdict P0_VALID_BUT_COST_BLOCKED), which was
blocked on inference latency (exact union search over 93,680 rows). This measures, without changing any scorer:
  * a nearest-training-centroid router (15 x 768 FP32, from NL-DRIFT-00 STATS.pt; R15 training normals only),
  * exact certified metric NN restricted to the routed category's rows, and
  * its agreement with the exact certified union NN (the oracle), on normal training probes only.
Custody: importing exps.khang.nl_cad_pilot_00.p0_real installs the P0 audit hook (no test features, test directories,
masks, ground truth, evaluation cells or dataset manifests can be opened). Reuses P0 code unmodified. Writes only to
results/hope_cad/nl_cad_pilot_00_p0r/.
```
