"""Seed-split admission-matching audit.

Addresses the objection that the matched P3 baseline was calibrated on the same
seeds used for the paired comparison.

Procedure:
  (1) CALIBRATION, seeds 100-129.  For each (traffic, load) cell independently,
      compute X1's mean admitted-at-start and choose the P3 margin from the grid
      whose mean admitted-at-start is closest to it.
  (2) FREEZE that margin.
  (3) EVALUATION, seeds 0-29 (disjoint from calibration).  Run P3 at the frozen
      margin and X1, compare paired seed by seed, and report the residual
      admission-count difference AS OBSERVED ON THE EVALUATION SEEDS.

Also reports, for transparency, which margin the old same-seed procedure would
have selected, so the two can be compared cell by cell.
"""
import ctypes, os, math, zlib
from multiprocessing import Pool
import pandas as pd, numpy as np
import run as R

LOADS   = R.LOADS_MBPS
TRAFFIC = ["steady", "bursty"]
CAL_SEEDS  = list(range(100, 130))   # calibration only
EVAL_SEEDS = list(range(0, 30))      # evaluation only, disjoint

P3_GRID = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
POL = {f"P3 m={m:+.3f}": dict(policy=2, est_window=1000, margin=m) for m in P3_GRID}
POL.update({
    "X1": dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1, p_check_ms=250, margin=0.0),
    "A0 equal, no control":      dict(policy=3, p_alloc=0),
    "A1 equalise, no control":   dict(policy=3, p_alloc=1),
    "A2 equal, shed":            dict(policy=3, p_alloc=0, p_shed=1, p_check_ms=250, margin=0.0),
    "A3 equal, shed+readmit":    dict(policy=3, p_alloc=0, p_shed=1, p_readmit=1, p_check_ms=250, margin=0.0),
    "A4 equalise, shed":         dict(policy=3, p_alloc=1, p_shed=1, p_check_ms=250, margin=0.0),
    "A5 X1 + start admission":   dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1, p_check_ms=250,
                                      margin=0.0, p_admission=1),
})

METRICS = ["start_set_complete_pct", "completed_ues", "participation_pct",
           "urllc_violation_pct", "shed_per_round", "readmit_per_round",
           "admitted_at_start", "full_cohort_pct", "fl_wasted_pct"]


def one(job):
    load, traffic, seed, pname = job
    cfg = R.make_cfg(load, traffic, POL[pname])
    r = R.Res()
    sd = zlib.crc32(f"{traffic}|{load}|{seed}".encode()) ^ 0xA5A5A5A5
    R.lib().simulate(ctypes.byref(cfg), ctypes.c_uint64(sd), ctypes.byref(r))
    rel = max(r.rounds_released, 1)
    return dict(policy=pname, traffic=traffic, load_mbps=load, seed=seed,
                start_set_complete_pct=100.0 * r.rounds_start_set_ok / rel,
                completed_ues=r.finished_sum / rel,
                participation_pct=100.0 * r.finished_sum / (rel * R.N_UE),
                urllc_violation_pct=(100.0 * r.urllc_expired / r.urllc_arrived
                                     if r.urllc_arrived else 0.0),
                shed_per_round=r.shed_events / rel,
                readmit_per_round=r.readmit_events / rel,
                admitted_at_start=r.start_admitted_sum / rel,
                full_cohort_pct=100.0 * r.rounds_full / rel,
                fl_wasted_pct=(100.0 * r.fl_wasted_bits / (r.fl_bits + r.fl_wasted_bits)
                               if (r.fl_bits + r.fl_wasted_bits) > 0 else 0.0),
                inv=r.inv_over_cap + r.inv_neg_rem)


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), (1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0)


def pick_margin(frame, t, l):
    """Closest P3 margin to X1's mean admitted-at-start within one cell."""
    x = frame[(frame.policy == "X1") & (frame.traffic == t) & (frame.load_mbps == l)]
    target = x.admitted_at_start.mean()
    best, bestd = None, 1e9
    for m in P3_GRID:
        nm = f"P3 m={m:+.3f}"
        p = frame[(frame.policy == nm) & (frame.traffic == t) & (frame.load_mbps == l)]
        d = abs(p.admitted_at_start.mean() - target)
        if d < bestd:
            bestd, best = d, nm
    return best, target, bestd


if __name__ == "__main__":
    # ---------- stage 1: calibration runs ----------
    cal_jobs = [(l, t, s, p) for t in TRAFFIC for l in LOADS for s in CAL_SEEDS
                for p in list(POL) if p.startswith("P3") or p == "X1"]
    # ---------- stage 2: evaluation runs (all policies) ----------
    ev_jobs = [(l, t, s, p) for t in TRAFFIC for l in LOADS for s in EVAL_SEEDS for p in POL]

    with Pool(os.cpu_count()) as pool:
        cal = pd.DataFrame(pool.map(one, cal_jobs, chunksize=8))
        ev  = pd.DataFrame(pool.map(one, ev_jobs,  chunksize=8))

    cal.to_csv("audit_split_cal_raw.csv", index=False)
    ev.to_csv("audit_split_eval_raw.csv", index=False)
    print(f"calibration runs {len(cal)} | evaluation runs {len(ev)} | "
          f"invariant violations {int(cal.inv.sum()) + int(ev.inv.sum())}")

    # ---------- matching ----------
    rows = []
    for t in TRAFFIC:
        for l in LOADS:
            frozen, cal_target, cal_resid = pick_margin(cal, t, l)     # chosen on CAL
            same_seed, _, _ = pick_margin(ev, t, l)                    # what old method picked

            x = ev[(ev.policy == "X1")    & (ev.traffic == t) & (ev.load_mbps == l)].sort_values("seed")
            p = ev[(ev.policy == frozen)  & (ev.traffic == t) & (ev.load_mbps == l)].sort_values("seed")

            rec = {"traffic": t, "load": l,
                   "frozen P3 (cal)": frozen,
                   "same-seed P3 (old)": same_seed,
                   "margin changed": frozen != same_seed,
                   "cal residual": cal_resid,
                   "X1 admit@start (eval)": x.admitted_at_start.mean(),
                   "P3 admit@start (eval)": p.admitted_at_start.mean(),
                   "eval residual": p.admitted_at_start.mean() - x.admitted_at_start.mean()}
            for m in METRICS:
                mu, c = ci(x[m].to_numpy(float) - p[m].to_numpy(float))
                rec[m], rec[m + "_ci"] = mu, c
            rows.append(rec)
    M = pd.DataFrame(rows)
    M.to_csv("audit_split_matched.csv", index=False)

    pd.set_option("display.width", 260)
    print("\n=== X1 minus FROZEN matched P3, evaluated on held-out seeds 0-29, paired, 95% CI ===")
    print(M[["traffic", "load", "frozen P3 (cal)", "same-seed P3 (old)", "margin changed",
             "eval residual",
             "start_set_complete_pct", "start_set_complete_pct_ci",
             "completed_ues", "completed_ues_ci",
             "participation_pct", "participation_pct_ci",
             "urllc_violation_pct"]].round(3).to_string(index=False))

    print(f"\nmargin differed from the same-seed choice in "
          f"{int(M['margin changed'].sum())} of {len(M)} cells")
    print(f"max |eval residual| = {M['eval residual'].abs().max():.4f} UEs")

    # ---------- ablations on evaluation seeds, vs frozen matched P3 ----------
    print("\n=== ABLATIONS vs frozen matched P3 (congested loads, held-out seeds, paired) ===")
    CONG = [100, 110, 120, 130]
    for name in ["A0 equal, no control", "A1 equalise, no control", "A2 equal, shed",
                 "A3 equal, shed+readmit", "A4 equalise, shed", "X1", "A5 X1 + start admission"]:
        ds, dc, dp = [], [], []
        for t in TRAFFIC:
            for l in CONG:
                a = ev[(ev.policy == name) & (ev.traffic == t) & (ev.load_mbps == l)].sort_values("seed")
                fz = M[(M.traffic == t) & (M.load == l)].iloc[0]["frozen P3 (cal)"]
                b = ev[(ev.policy == fz) & (ev.traffic == t) & (ev.load_mbps == l)].sort_values("seed")
                ds += list(a.start_set_complete_pct.to_numpy() - b.start_set_complete_pct.to_numpy())
                dc += list(a.completed_ues.to_numpy()          - b.completed_ues.to_numpy())
                dp += list(a.participation_pct.to_numpy()      - b.participation_pct.to_numpy())
        s_mu, s_ci = ci(ds); c_mu, c_ci = ci(dc); p_mu, p_ci = ci(dp)
        print(f"  {name:26s} start-set {s_mu:+6.2f}+/-{s_ci:4.2f} | completed {c_mu:+5.3f}+/-{c_ci:5.3f}"
              f" | participation {p_mu:+5.2f}+/-{p_ci:4.2f}")
