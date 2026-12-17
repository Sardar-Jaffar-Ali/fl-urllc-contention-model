# The Unpriced Cost of Collaborative Intelligence in 5G-Advanced

Simulation code, raw results and figure scripts for the manuscript
**"The Unpriced Cost of Collaborative Intelligence in 5G-Advanced: A 3GPP Release 18
and 19 Perspective"** (IEEE Communications Standards Magazine, COMSTD-26-00366).

Every number reported in the paper is reproducible from this repository. The table
in [Claim-to-file map](#claim-to-file-map) gives the file and column behind each one.

---

## What is simulated

An abstract discrete-time resource-contention model of one 5G-Advanced cell in which
URLLC traffic and a synchronous federated-learning (FL) training round compete for
uplink capacity.

* 1 ms slots, 200 kbit per slot (a 200 Mbit/s cell uplink).
* URLLC packets carry 32 bytes, are served ahead of training traffic, and are dropped
  if still queued 10 ms after arrival (consistent with the delay budgets of 5QIs 82
  and 83). Arrivals are Poisson (stationary) or a two-state MMPP (bursty).
* Ten FL UEs, each uploading a 10.61 MByte compressed update (84.88 Mbit), for
  848.8 Mbit per round. Round period and deadline are both 10 s.
* Per-UE spectral efficiency is lognormal, `g = exp(sigma*Z - sigma^2/2)` with
  `sigma = 0.5`, clipped to `[0.15, 3.0]` and redrawn each round. This is a
  **mean-one** normalisation, so `E[1/g] = exp(sigma^2) = 1.284` and the
  channel-adjusted demand is `848.8 x 1.284 = 1090` Mbit-equivalent, or 54.5% of the
  2000 Mbit the cell carries over a 10 s round.
* A round succeeds only if **every UE admitted at the round-start decision** finishes
  by the deadline. Shedding an admitted participant is not success.

**This is not a system-level 5G simulator.** There is no HARQ, no retransmission, no
inter-cell interference, no link adaptation; it is single-cell, omits PC5, serves
URLLC by strict priority rather than implementing the ARP procedure, and trains no
model. Participation is a proxy for contribution, not for accuracy.

## The six schemes

| Scheme | Admission | Within-round revision | Allocation rule | Compression |
|---|---|---|---|---|
| P3  | once at round start | no  | no  | no |
| P6  | every 250 ms vs a configured rate target | yes | no | no |
| P5  | every 250 ms vs remaining work / remaining time | yes | no | no |
| X1  | round start, then every 250 ms | yes, shed + re-admit | equalises projected completion | no |
| P7  | once at round start | no | no | one payload scale per round |
| X1C | round start, then every 250 ms | yes, shed + re-admit | equalises projected completion | one payload scale per round |

All six share one predictor over a 1000 ms window and serve URLLC first.

## The matching protocol

A scheme that revises its cohort can only be compared fairly against one that does not
if both commit to the same number of UEs. So:

1. The baseline's admission margin is swept on **calibration seeds 100–129**.
2. The margin that best matches the comparison scheme's committed cohort is **frozen**.
3. Both are then evaluated on **held-out seeds 0–29**.

Ties are broken toward the neutral margin 0.0. Without that tie-break an earlier run
froze P7 at the grid edge (−0.20) and produced a strawman; the tie-break is in
`src/comp_split.py`.

Residual committed-cohort differences after matching: **at most 0.0767 UEs**
(X1 vs P3) and **0.093 UEs** (X1C vs P7).

## Layout

```
src/        simulator and experiment drivers
results/    raw and summarised CSV output
figures/    the four figures in the paper, plus the TikZ source for Fig. 2
tools/      word-count and LaTeX lint helpers used while preparing the manuscript
original_submission/  the two scripts submitted with the original version, superseded by src/
```

### `src/`

| File | Purpose |
|---|---|
| `core.c` | the simulator: slot loop, URLLC queue, FL cohort, admission and allocation policies |
| `run.py` | ctypes bindings, scheme definitions, multiprocessing driver |
| `audit_split.py` | main six-scheme evaluation with calibrate/freeze/held-out split |
| `shock_split.py` | deterministic one-second burst experiment |
| `comp_split.py` | compression-aware experiment (P7, X1C) with its own matching |
| `sens_split.py` | sensitivity sweep over deadline, cohort size, channel spread |
| `plot_v5.py` | Fig. 3 and Fig. 4 |

### Building and running

```bash
cd src
gcc -O3 -march=native -shared -fPIC -o libcore.so core.c -lm
python3 audit_split.py        # main evaluation
python3 shock_split.py        # sudden-burst experiment
python3 comp_split.py         # compression experiment
python3 sens_split.py         # sensitivity sweep
python3 plot_v5.py            # Fig. 3 and Fig. 4

# Fig. 2 (the signalling diagram) is drawn in TikZ, not Python:
cd ../figures && pdflatex Fig_signalling.tex
```

Requires a C compiler, Python 3.10+, numpy, pandas and matplotlib. Seeding is via
CRC32 of the run parameters, so results are deterministic and independent of process
count.

Total: 9,600 runs for the compression experiment, 26,880 for the sensitivity sweep,
1,200 for the unconditional-metric check. Zero invariant violations in all of them.

## Claim-to-file map

| Paper claim | Value | Source |
|---|---|---|
| Stationary gain at 80 Mbit/s | +2.67 ± 1.61 pts | `results/audit_split_matched.csv`, `start_set_complete_pct` |
| Stationary gain at 120 Mbit/s | +9.33 ± 0.91 pts | same |
| MMPP bursty change, overall | −1.70 ± 0.51 pts | same, mean over bursty rows |
| Sudden-burst change, overall | −7.98 ± 1.12 pts | `results/shock_split_matched.csv` |
| Frozen margin differs from same-seed choice | 8 of 20 cells | `results/audit_split_matched.csv`, `margin changed` |
| Residual committed-cohort difference, X1 vs P3 | ≤ 0.0767 UEs | same, `X1 admit@start` − `P3 admit@start` |
| Residual committed-cohort difference, X1C vs P7 | ≤ 0.093 UEs | `results/comp_split_matched.csv`, `match_err` |
| Allocation rule contribution (P5 vs X1) | 3.87 ± 0.76 stationary, 5.10 ± 0.84 bursty | `results/audit_split_eval_raw.csv` |
| Re-admission contribution | 20.40 ± 2.12 bursty, 0.13 ± 0.13 stationary | same |
| Unconditional round success | +1.47 ± 0.46 stationary, +4.03 ± 0.88 bursty | `results/full_cohort_eval.csv` |
| Participation, X1 → X1C at 120 Mbit/s steady | 80.4% → 98.1% | `results/comp_eval_summary.csv`, `part` |
| X1C bursty original-cohort loss | up to 8.67 ± 4.07 pts | `results/comp_split_diffs.csv` |
| P7 over X1C at bursty 110 Mbit/s | 22.0 ± 4.4 pts | same, `X1C - P7` rows |
| Mean payload scale X1C selects | 0.883 / 0.719 / 0.649 at 100/120/130 | `results/comp_eval_summary.csv`, `comp` |
| Deadline 20 s: effect disappears | +0.33 ± 0.46 pts, n.s. | `results/sens_split_summary.csv` |
| Deadline 5 s | +4.21 ± 0.33 stationary, −7.17 ± 1.10 bursty | same |
| URLLC paired difference | exactly 0.000000 everywhere | all `*_matched.csv`, `urllc_violation_pct` |

## Statistics

Differences are **paired per seed** between a scheme and its matched baseline on the
same seed, then averaged. Reported intervals are 95% confidence intervals computed as
`1.96 * sd / sqrt(n)` over n = 30 held-out seeds. A difference is called significant
only where the interval excludes zero.

URLLC is served by strict priority in every scheme, so the URLLC violation rate is
identical across all six by construction. The paired difference being zero is a
property of the model, **not** evidence that the policies protect URLLC, and it is not
the same as a zero absolute violation rate.

## Scope and honest limits

* The signalling path in Fig. 2 is **not** simulated. The evaluation abstracts the
  per-UE progress feedback as instantaneous and exact; it does not implement NWDAF
  analytics, PCF–SMF–AMF–N2 signalling delay, or report granularity. The 250 ms
  control interval is therefore an optimistic lower bound.
* BSAC-CoEx is included as a **mechanism-level reference, not an experimental
  baseline**. It is not reproduced here, because its learned policy optimises a
  URLLC-degradation / FL-participation trade-off that this model removes by serving
  URLLC first. No performance comparison against it is claimed.
* The 10 s round deadline sits where the round is neither trivially feasible nor
  infeasible. Outside that range the effect is small, so the reported gains should be
  read as specific to deadlines of this order.
* Results are from an abstract contention model under one configuration and workload.
  They do not establish a universal failure condition.

## Citation

```
S. J. Ali et al., "The Unpriced Cost of Collaborative Intelligence in 5G-Advanced:
A 3GPP Release 18 and 19 Perspective," IEEE Communications Standards Magazine,
under review (COMSTD-26-00366).
```
