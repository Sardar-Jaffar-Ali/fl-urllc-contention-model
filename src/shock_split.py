"""Shock experiment with admission matching on held-out seeds.

The original shock test compared X1 against P3 at a hand-picked margin (0.10),
so the two schemes were not committed to the same cohort size.  This version:

  (1) CALIBRATION, seeds 100-129: per (offset, mult) cell, pick the P3 margin
      whose mean admitted-at-start is closest to X1's.
  (2) FREEZE it.
  (3) EVALUATION, seeds 0-29: paired comparison, residual reported.

Also reports the unmatched m=0.10 comparison so the two can be contrasted.
"""
import ctypes, os, math, zlib
from multiprocessing import Pool
import pandas as pd, numpy as np
import run as R

BASE_LOAD = 80
OFFSETS = [0, 250, 1000, 2500, 5000, 8000]
MULTS   = [2.0, 3.0, 4.0]
DUR     = 1000
CAL_SEEDS  = list(range(100, 130))
EVAL_SEEDS = list(range(0, 30))

P3_GRID = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
POL = {f"P3 m={m:+.3f}": dict(policy=2, est_window=1000, margin=m) for m in P3_GRID}
POL.update({
    "X1 proposed":       dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                              p_check_ms=250, margin=0.0, p_min_part=1),
    "E1 X1+freeze 0.25": dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                              p_check_ms=250, margin=0.0, p_min_part=1, p_freeze_ratio=0.25),
    "E2 X1+freeze 0.50": dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                              p_check_ms=250, margin=0.0, p_min_part=1, p_freeze_ratio=0.50),
    "E3 X1+freeze 1.00": dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                              p_check_ms=250, margin=0.0, p_min_part=1, p_freeze_ratio=1.00),
})

MET = ["start_set_complete_pct", "participation_pct", "urllc_violation_pct",
       "admitted_at_start", "shed_per_round"]


def one(job):
    off, mult, seed, pname = job
    cfg = R.make_cfg(BASE_LOAD, "steady",
                     {**POL[pname], "shock_offset": off, "shock_dur": DUR, "shock_mult": mult})
    r = R.Res()
    sd = zlib.crc32(f"shock|{off}|{mult}|{seed}".encode()) ^ 0xA5A5A5A5
    R.lib().simulate(ctypes.byref(cfg), ctypes.c_uint64(sd), ctypes.byref(r))
    rel = max(r.rounds_released, 1)
    return dict(offset=off, mult=mult, seed=seed, policy=pname,
                start_set_complete_pct=100.0 * r.rounds_start_set_ok / rel,
                participation_pct=100.0 * r.finished_sum / (rel * cfg.n_ue),
                admitted_at_start=r.start_admitted_sum / rel,
                shed_per_round=r.shed_events / rel,
                urllc_violation_pct=(100.0 * r.urllc_expired / r.urllc_arrived
                                     if r.urllc_arrived else 0.0),
                inv=r.inv_over_cap + r.inv_neg_rem)


def ci(d):
    d = np.asarray(d, float)
    return d.mean(), (1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0)


if __name__ == "__main__":
    cal_jobs = [(o, m, s, p) for o in OFFSETS for m in MULTS for s in CAL_SEEDS
                for p in POL if p.startswith("P3") or p == "X1 proposed"]
    ev_jobs  = [(o, m, s, p) for o in OFFSETS for m in MULTS for s in EVAL_SEEDS for p in POL]

    with Pool(os.cpu_count()) as pool:
        cal = pd.DataFrame(pool.map(one, cal_jobs, chunksize=8))
        ev  = pd.DataFrame(pool.map(one, ev_jobs,  chunksize=8))
    cal.to_csv("shock_split_cal_raw.csv", index=False)
    ev.to_csv("shock_split_eval_raw.csv", index=False)
    print(f"cal runs {len(cal)} | eval runs {len(ev)} | invariants {int(cal.inv.sum())+int(ev.inv.sum())}")

    frozen = {}
    for o in OFFSETS:
        for m in MULTS:
            x = cal[(cal.policy == "X1 proposed") & (cal.offset == o) & (cal.mult == m)]
            tgt = x.admitted_at_start.mean()
            best, bd = None, 1e9
            for g in P3_GRID:
                nm = f"P3 m={g:+.3f}"
                p = cal[(cal.policy == nm) & (cal.offset == o) & (cal.mult == m)]
                d = abs(p.admitted_at_start.mean() - tgt)
                if d < bd:
                    bd, best = d, nm
            frozen[(o, m)] = best

    pd.set_option("display.width", 240)

    # per-cell matched comparison on held-out seeds
    rows = []
    for o in OFFSETS:
        for m in MULTS:
            fz = frozen[(o, m)]
            x = ev[(ev.policy == "X1 proposed") & (ev.offset == o) & (ev.mult == m)].sort_values("seed")
            p = ev[(ev.policy == fz) & (ev.offset == o) & (ev.mult == m)].sort_values("seed")
            rec = {"offset_ms": o, "mult": m, "frozen P3": fz,
                   "residual": p.admitted_at_start.mean() - x.admitted_at_start.mean()}
            for k in ["start_set_complete_pct", "participation_pct", "urllc_violation_pct"]:
                mu, c = ci(x[k].to_numpy(float) - p[k].to_numpy(float))
                rec[k], rec[k + "_ci"] = mu, c
            rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv("shock_split_matched.csv", index=False)
    print("\n=== X1 minus FROZEN matched P3 under shock, held-out seeds, paired, 95% CI ===")
    print(S.round(3).to_string(index=False))
    print(f"\nmax |residual| = {S.residual.abs().max():.4f} UEs")

    # pooled: matched vs the old unmatched m=0.10
    print("\n=== POOLED over all shock cells ===")
    for label, ref in [("frozen matched P3", None), ("unmatched P3 m=+0.100", "P3 m=+0.100")]:
        for pol in ["X1 proposed", "E1 X1+freeze 0.25", "E2 X1+freeze 0.50", "E3 X1+freeze 1.00"]:
            ds, dp = [], []
            for o in OFFSETS:
                for m in MULTS:
                    rr = ref or frozen[(o, m)]
                    a = ev[(ev.policy == pol) & (ev.offset == o) & (ev.mult == m)].sort_values("seed")
                    b = ev[(ev.policy == rr) & (ev.offset == o) & (ev.mult == m)].sort_values("seed")
                    ds += list(a.start_set_complete_pct.to_numpy() - b.start_set_complete_pct.to_numpy())
                    dp += list(a.participation_pct.to_numpy() - b.participation_pct.to_numpy())
            s_mu, s_ci = ci(ds); p_mu, p_ci = ci(dp)
            print(f"  vs {label:24s} {pol:20s} start-set {s_mu:+7.2f}+/-{s_ci:4.2f}"
                  f" | participation {p_mu:+6.2f}+/-{p_ci:4.2f}")
