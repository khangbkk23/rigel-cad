# exps/khang/nl_ret_01a/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_ret_01a/common.py`

```text
NL-RET-01A shared definitions: stream, eligibility, Replay-24 membership, cohorts, checkpoint lineage.

Custody pools
  ONLINE_LEGAL      at the end of stage s: current-task (task s) train normals; the Replay-24 members chosen for stage s+1
                    (buffer_index(done = tasks 1..s), a deterministic function of the seed and completed tasks only);
                    Q2 synthetic items whose host is such a member; the stage-s decoder and its archived logs.
  EVAL_ONLY_NORMAL  train/good identities of an old category that are NEVER Replay-24 members at any stage (fixed cohort),
                    and Q2 items whose host is such a nonmember. Targets / oracle diagnostics only.
  EXPOSED_DEFECT_EVAL  MVTec test anomalies + masks: only the sealed NL-RET-00B stage AP trajectories (Y4), post hoc.
```
