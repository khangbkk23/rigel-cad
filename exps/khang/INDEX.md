# exps/khang/ index

Research experiments, one folder per task code. Each folder is self-contained research code; run it from the
repository root with `python -m exps.khang.<folder>.<module> ...` (the module docstring gives the command).

RIGEL-CAD (`rigel_cad/`) is the clean re-implementation of the final method; these folders are the evidence trail.
Paths to datasets and caches come from environment variables (`utils/paths.py`, `scripts/env.example.sh`).

| Folder | Description (from its main module) | Results |
|---|---|---|
| `ad01/` | Minimal per-GPU smoke worker: touch one small memory, then exit. | - |
| `ad02/` | AD-02 mechanism analysis. | - |
| `anomaly/` | Immutable checkpoint verification and controlled associative score readouts. | - |
| `bench_aud_00/` | BENCH-AUD-00: UCAD-protocol evaluation (task-agnostic, final model, 224x224) and Image AUROC audit. CPU only. | `results/hope_cad/bench_aud_00` |
| `bench_g3/` | BENCH-G3: one-shot confirmation benchmark of the frozen G3 (protocols/task_bench_g3.md). No training. | `results/hope_cad/bench_g3` |
| `cadfinal/` | CAD-RESET-FINAL-01 benchmark driver. Irreversible steps last; every output is create-exclusive. | - |
| `calm/` | CALM-00A runner: lock -> label-free cell scoring -> single label/mask pass -> analysis. | `results/hope_cad/calm` |
| `calm01/` | CALM-01 arm registry and persistent-byte ledger (equal bytes, not equal rows). | - |
| `calm02/` | CALM-02 staged runner. Irreversibility is pushed last. | `results/hope_cad/calm02` |
| `cms_nm01/` | Normal-only CMS-NM-01 runner and pre-label gate evaluator. | - |
| `cmsb/` | CMS-B S3: task-boundary fast-to-slow consolidation (protocols/reports/cmsb_s3_plan_2026_11_19.md §2). | - |
| `csg00/` | CSG-00 G2 execution: bounded normal-only geometry feasibility. | `results/hope_cad/csg00` |
| `csg01/` | CSG-01 G2 execution: distance-preserving quantized normal-support memory. | `results/hope_cad/csg01` |
| `dinomaly/` | DRF-01 stages: lock, cache, train, evaluate (gate 0 / gate 1), latency. | `results/hope_cad/dinomaly` |
| `ecad/` | One bounded CCNM-01 stream. Only normal writers/witnesses and synthetic probes. | `results/hope_cad/ecad` |
| `g3_roadmap/` | G3-FINAL-ROADMAP Task B: does an ordinary per-prefix (batch, refit-from-scratch) estimator reproduce G3 exactly? | `results/hope_cad/g3_roadmap` |
| `g3e_paper_01/` | G3E-PAPER-01 driver (owner task 2026-11-25, protocols/task_ad2_dthr_g3e_paper_01.md, PART 2). | `results/hope_cad/g3e_paper_01` |
| `hope_s_01/` | HOPE-S-01: surprise-gated two-level nested memory on top of the current best NAR model. | `results/hope_cad/hope_s_01` |
| `hope_s_02/` | HOPE-S-02: fixed surprise-weighting attribution control (gamma = 2.1, lambda = 0, no slow-level updates). | `results/hope_cad/hope_s_02` |
| `nanm/` | Checkpoint writer and reader for NANM state. | - |
| `nanm_dyn_00/` | NANM-DYN-00: normal-only bounded-memory stress test (registration protocols/task_nanm_dyn_00.md). | - |
| `nanm_dyn_01/` | NANM-DYN-01: Gate A (stronger conventional controls) and conditional Gate B (delayed prototype consolidation). | - |
| `nanm_eval_01/` | NANM-EVAL-01 driver (registration: protocols/task_nanm_eval_01_registration.md; hash-locked by `lock`). | `results/hope_cad/nanm_eval_01` |
| `nanm_geom_01/` | NANM-GEOM-01 driver. Registration: protocols/task_nanm_geom_01.md (hash-locked by `prereg`). | `results/hope_cad/nanm_geom_01` |
| `nanm_nl_01_d/` | NANM-NL-01D driver. Phases: audit -> lock -> run. Protocol: protocols/task_nanm_nl_01_d.md (frozen). | `results/hope_cad/nanm_nl_01_d` |
| `nanm_nl_02/` | NANM-NL-02 Stage 0 driver. Registration: protocols/task_nanm_nl_02_stage0.md (frozen; hash-locked). | `results/hope_cad/nanm_nl_02` |
| `nanm_nl_02_forensics/` | NANM-NL-02 DESIGN-only objective forensics. | `results/hope_cad/nanm_nl_02_forensics` |
| `nanm_nl_02_v2/` | NANM-NL-02 Stage 0 v2 driver (optimizer correction). Registration: protocols/task_nanm_nl_02_stage0_v2.md. | `results/hope_cad/nanm_nl_02_v2` |
| `nanm_r0/` | NANM-R0 §6: same-feature complementarity audit (F decoder vs non-parametric normal patch memory) on MVTec. | `results/hope_cad/nanm_r0` |
| `nanm_r1/` | NANM-R1: bytes-quality frontier of task-free normal memory on the same B/14 tokens (no training). | `results/hope_cad/nanm_r1` |
| `nanm_r2/` | NANM-R2: normality-geometry feasibility on the R1 1 % task-free memory (no training). | `results/hope_cad/nanm_r2` |
| `nanm_r2b/` | NANM-R2b: robustness of the two-level residual-geometry memory (G3). No training. | `results/hope_cad/nanm_r2b` |
| `nanm_rd_01/` | NANM-RD-01B: controlled readout ablation on DTD-Synthetic (registration protocols/task_nanm_rd_01.md §4). | - |
| `nanm_repro_01/` | NANM-REPRO-01: reproduce BENCH-G3 / NANM-G3 with the UNCHANGED oracle (protocols/task_nanm_repro_01.md). | `results/hope_cad/nanm_repro_01` |
| `nanm_sys/` | NANM-SYS-FINAL harness: P5 continuation on real data, P6 score/metric parity, P7 profiling (no optimisation). | - |
| `nanm_write_01/` | NANM-WRITE-01: slow-to-fast transfer on memory writing — normal-only gate. No training, no defect labels. | `results/hope_cad/nanm_write_01` |
| `nar_acq_01/` | NAR-ACQ-01: normal-only diagnostic of acquisition vs expert aggregation in frozen NAR checkpoints. | `results/hope_cad/nar_acq_01` |
| `nar_b14_01/` | NAR-B14-01: | `results/hope_cad/nar_b14_01` |
| `nar_lite_01/` | NAR-LITE-01: half-precision, truncated-encoder deployment of the sealed NAR-B14-01 model plus one preregistered | `results/hope_cad/nar_lite_01` |
| `nar_patch_01/` | NAR-PATCH-01: warm-start + mean patchwise cosine loss; the only change from the sealed NAR-WARM-01 arm. | `results/hope_cad/nar_patch_01` |
| `nar_pilot_00/` | NAR-PILOT-00 train-normal pilot; explicit owner flag required for GPU work. | `results/hope_cad/nar_pilot_00` |
| `nar_systems_01/` | Recheck the historical audit with its output redirected; never mutate its folder. | `results/hope_cad/nar_systems_01` |
| `nar_warm_01/` | One registered warm-start arm. Historical source and outputs stay read-only. | `results/hope_cad/nar_warm_01` |
| `ncsl/` | Math and deterministic mechanics for NCSL-01. | `results/hope_cad/ncsl` |
| `nl03_multirate_01/` | NL03-MULTIRATE-01 development driver (Phases G-K). One GPU job at a time; resumable at task boundaries. | `results/hope_cad/nl03_multirate_01` |
| `nl03_pressure_00/` | NL03-MEMORY-PRESSURE-00 driver (registration: protocols/task_nl03_pressure_00_registration.md). | `results/hope_cad/nl03_pressure_00` |
| `nl_align_01/` | Build the stage-1..9 Dinomaly synthetic bank for NL-ALIGN-01. | `results/hope_cad/nl_align_01` |
| `nl_align_02/` | NL-ALIGN-02-MVTec: fixed-Q2 (G1 FS_B) real-anomaly transfer on existing stage 7-9 checkpoints. | - |
| `nl_cad_pilot_00/` | NL-CAD-PILOT-00 P0 — cost projection and decision from the measured P0 artifacts. | `results/hope_cad/nl_cad_pilot_00` |
| `nl_cad_pilot_00_p0r/` | NL-CAD-PILOT-00 P0-R — routed task-agnostic SCRC scoring: latency and agreement with the exact union oracle. | `results/hope_cad/nl_cad_pilot_00_p0r` |
| `nl_core_00/` | Tiny synthetic continual associative-memory benchmark for NL-CORE-00. | `results/hope_cad/nl_core_00` |
| `nl_core_00r/` | Focused mathematical and matched-control forensics for NL-CORE-00. | `results/hope_cad/nl_core_00r` |
| `nl_core_01/` | Independent controls for the NL-CORE-01 synthetic study. | `results/hope_cad/nl_core_01` |
| `nl_core_01r/` | Read-only generator dynamics and retention-credit forensics. | `results/hope_cad/nl_core_01r` |
| `nl_drift_00/` | NL-DRIFT-00 CPU analysis: provenance checks, arms, tracking errors, bootstrap, decision (prereg sections 1-7). | `results/hope_cad/nl_drift_00` |
| `nl_ret_00/` | NL-RET-00 read-only forensic summary over sealed R15/G1/M4 maps. | `results/hope_cad/nl_ret_00` |
| `nl_ret_00b/` | NL-RET-00B core: exact, memory-bounded native AP primitives (pure NumPy; no I/O). | `results/hope_cad/nl_ret_00b` |
| `nl_ret_01a/` | NL-RET-01A shared definitions: stream, eligibility, Replay-24 membership, cohorts, checkpoint lineage. | `results/hope_cad/nl_ret_01a` |
| `nl_ret_02/` | NL-RET-02 shared definitions: boundary rows, causal probe identities (exact R15/FS_B sampler replay), lineage. | `results/hope_cad/nl_ret_02` |
| `nl_sgm_00/` | NL-SGM-00 mechanical source-lineage audit (read-only; CPU; no model, no mask, no score file). | `results/hope_cad/nl_sgm_00` |
| `nl_sgm_01a/` | NL-SGM-01A-AM02 — minimal historical-support retention experiment: arm definitions (no outcome code here). | `results/hope_cad/nl_sgm_01a` |
| `nl_sgm_01a_c2dom/` | NL-SGM-01A-C2-DOM sweep — locked analysis: metrics, matched comparisons, Pareto, recommendation, verdict. | - |
| `nl_sgm_01a_f1/` | NL-SGM-01A-F2-DOM: in-domain, support-disjoint, per-category PQ codebook control (same-ID as C1/C4). | `results/hope_cad/nl_sgm_01a_f1` |
| `nlcad/` | NL-CAD stream runner (Stage B/C; | `results/hope_cad/nlcad` |
| `norm_00/` | NORM-00: single-factor normalisation control on the exact 1-NN ceiling (prepared; execution needs owner authorisation: GPU feature... | `results/hope_cad/norm_00` |
| `npim_cad/` | CLI for EXP-NPIM-02 forensic diagnostics. | - |
| `nsgp_f0/` | NSGP-F0 execution (normal-only; no MVTec test feature, label or mask is ever opened). | `results/hope_cad/nsgp_f0` |
| `ntm/` | NTM-00R review: normal-only intervention diagnostics (Stage 0A) and synthetic masking fixtures. | `results/hope_cad/ntm` |
| `ol01/` | - | - |
| `ol03/` | CPU functional image-synchronous memory, with explicit episode ownership. | - |
| `ol04/` | Device-neutral functional memory and bottle-only calibration contracts. | - |
| `ol04d/` | Bounded, zero-training OL-04D teacher and horizon diagnostics. | - |
| `ol04e/` | Contextual-signal screen for a bounded outer-learning study. | - |
| `opp01/` | OPP-01 diagnostics on the frozen DRF-01 artifacts: normal features only, forward passes only, no labels. | `results/hope_cad/opp01` |
| `ptag/` | PTAG-01 stages: manifest -> pilot -> lock -> generate -> score -> proxies -> analyze -> audit. | `results/hope_cad/ptag` |
| `r1/` | Read-only measurement analysis; never fits, reads features, or evaluates a model. | - |
| `rh01/` | RH-01 stages (task file protocols/task_rh_01_replay_headroom_15task.md). | `results/hope_cad/rh01` |
| `rh01b/` | RH-01b stages (protocols/task_rh_01b_replay_headroom_fp32core.md): RH-01 rerun with the FP32 linear-attention | `results/hope_cad/rh01b` |
| `rigel_ad2_q4t/` | RIGEL-AD2-Q4T: MVTec AD 2 submission of RIGEL-CAD with int4_triangular storage (pre-registration) | `results/rigel_cad/ad2_q4t` |
| `rigel_budget_00/` | RIGEL-BUDGET-00: budget ablation of the frozen RIGEL-CAD 1.1 storage formats, 2 to 24 MiB (descriptive). | - |
| `rigel_cc01/` | RIGEL-CC-01 driver (SPEC.md). Stages: | `results/hope_cad/rigel_cc01` |
| `rigel_eng_01/` | RIGEL-ENG-01: bitwise check of the rigel_cad 1.1.1 engineering changes on the real streams (no new method). | `results/rigel_cad/eng_01` |
| `rigel_fig_01/` | RIGEL-FIG-01: qualitative figures for thesis chapters 5 and 6 (no new method, no new run of any stream). | - |
| `rigel_gg01/` | GG-01 DEV stage (registered in exps/khang/rigel_gg01/PREREG.md): MVTec AD 2 continual stream, test_public as the | `results/hope_cad/rigel_gg01` |
| `rigel_headroom_00/` | - | - |
| `rigel_nl01/` | RIGEL-NL-01 Phase 2 (focused) and Phase 3 (conditional full) downstream evaluation (SPEC.md §5.2-5.4). | `results/rigel_cad/nl01` |
| `rigel_q4t_int/` | RIGEL-Q4T-INT: | - |
| `rigel_q8/` | Shared paths and helpers of RIGEL-Q8-01. | `results/hope_cad/rigel_q8` |
| `rigel_rep01/` | RIGEL-REP-01 driver (SPEC.md). Stages: | `results/rigel_cad/rep01` |
| `sand/` | SAND-FINAL locked analysis (protocol sections 4-6). Rules are fixed in protocols/plans/sand_final_protocol.md. | - |
| `sand_e2a_00/` | SAND-E2A-00 runner (CPU only; CUDA is never initialised). | `results/hope_cad/sand_e2a_00` |
| `sand_orc_00/` | SAND-ORC-00: oracle headroom of the SAND fusion (retention, complementarity, calibration). CPU only. | `results/hope_cad/sand_orc_00` |
| `scrc_p1_lite_00/` | SCRC-P1-LITE-00 data custody (prereg §13): phase-gated ``open`` audit hook, access log, guarded feature files. | `results/hope_cad/scrc_p1_lite_00` |
| `task3r/` | Experiment-only long-horizon normal-stream diagnostics. | - |
| `task_p/` | Independent read-only P0 analysis from saved losses. No feature reads or model fitting. | `results/hope_cad/task_p` |
| `tcs_00/` | TCS-00 E0: per-task surprise headroom gate on VisA (protocols/task_tcs_00.md). | `results/hope_cad/tcs_00` |
| `vbench_00/` | VBENCH-00: one-shot full-VisA benchmark of the fixed hard-patch detector F, paper protocol (protocols/task_vbench_00.md). | `results/hope_cad/vbench_00` |
| `vitb8_nl00/` | VITB8-NL-00 Phase 2: the matched Q2-OFF control (task protocols/task_vitb8_nl_00.md). | `results/hope_cad/vitb8_nl00` |
| `vitb8_q2/` | VITB8-Q2: ViT-B/8 single-stream Dinomaly + Replay-24 + Fixed Q2 (task protocols/task_vitb8_q2_single_stream.md). | `results/hope_cad/vitb8_q2` |
