"""Compression-as-an-admission-input experiment.

Answers two reviewer requests at once:

  R3 C3  "omitting ... already-cited state-of-the-art FL-URLLC schemes"
         P7 implements the mechanism class of joint compression--deadline
         optimisation: one decision per round that picks the least-compressed
         payload the predictor expects to fit the round deadline.

  R3 C4  "None of the four proposed design directions from Section V are
         tested"  ->  X1C tests design direction 5, compression supplied as an
         input to admission control, on top of the evaluated controller X1.

Protocol is the same as every other comparison in the paper: P7's admission
margin is chosen per (traffic, load) cell on calibration seeds 100-129 so that
its committed cohort matches X1C's, frozen, and both are then evaluated on
held-out seeds 0-29.  Compression is reported as a cost, not folded into the
completion metric: the model trains no model, so a smaller payload scale is a
fidelity price this simulation cannot convert into accuracy loss.
"""
import ctypes, os, math, zlib
from multiprocessing import Pool
import pandas as pd
import run as R

LOADS      = R.LOADS_MBPS
TRAFFIC    = ["steady", "bursty"]
CAL_SEEDS  = list(range(100, 130))
EVAL_SEEDS = list(range(0, 30))
MARGIN_GRID = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]

COMP = dict(p_comp=1, comp_min=0.5, comp_levels=6)

# P3's frozen margin, carried over unchanged from audit_split.py
FROZEN_P3 = {}
for _, _r in pd.read_csv("audit_split_matched.csv").iterrows():
    FROZEN_P3[(_r["traffic"], int(_r["load"]))] = float(_r["frozen P3 (cal)"].split("=")[1])


def cfg_for(name, traffic, load, margin=None):
    if name == "P3 round-start selection":
        return dict(policy=2, est_window=1000, margin=FROZEN_P3[(traffic, load)])
    if name == "X1 evaluated controller":
        return dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                    p_check_ms=250, margin=0.0, p_min_part=1)
    if name == "P7 JCDO-class compression":
        return dict(policy=2, est_window=1000, margin=margin, **COMP)
    if name == "X1C controller + compression":
        return dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
                    p_check_ms=250, margin=0.0, p_min_part=1, **COMP)
    raise KeyError(name)


def sim(job):
    name, traffic, load, seed, margin = job
    cfg = R.make_cfg(load, traffic, cfg_for(name, traffic, load, margin))
    r = R.Res()
    sd = zlib.crc32(f"{traffic}|{load}|{seed}".encode()) ^ 0xA5A5A5A5
    R.lib().simulate(ctypes.byref(cfg), ctypes.c_uint64(sd), ctypes.byref(r))
    rel = max(r.rounds_released, 1)
    return dict(policy=name, traffic=traffic, load_mbps=load, seed=seed, margin=margin,
                start_set_complete_pct=100.0 * r.rounds_start_set_ok / rel,
                participation_pct=100.0 * r.finished_sum / (rel * R.N_UE),
                completed_ues=r.finished_sum / rel,
                admitted_at_start=r.start_admitted_sum / rel,
                mean_comp_scale=r.comp_scale_sum / rel,
                urllc_violation_pct=(100.0 * r.urllc_expired / r.urllc_arrived
                                     if r.urllc_arrived else 0.0),
                inv=r.inv_over_cap + r.inv_neg_rem + r.inv_comp_range)


def ci(x):
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0


if __name__ == "__main__":
    pool = Pool(os.cpu_count())

    # ---- 1. calibration: match P7's committed cohort to X1C's, on CAL seeds
    cal_jobs = [("X1C controller + compression", t, l, s, None)
                for t in TRAFFIC for l in LOADS for s in CAL_SEEDS]
    cal_jobs += [("P7 JCDO-class compression", t, l, s, m)
                 for t in TRAFFIC for l in LOADS for s in CAL_SEEDS for m in MARGIN_GRID]
    cal = pd.DataFrame(pool.map(sim, cal_jobs, chunksize=16))
    cal.to_csv("comp_cal_raw.csv", index=False)

    frozen, rows = {}, []
    for t in TRAFFIC:
        for l in LOADS:
            tgt = cal[(cal.policy.str.startswith("X1C")) & (cal.traffic == t)
                      & (cal.load_mbps == l)].admitted_at_start.mean()
            sub = cal[(cal.policy.str.startswith("P7")) & (cal.traffic == t)
                      & (cal.load_mbps == l)]
            # Match on committed cohort, but break ties toward the neutral
            # margin 0.0 used by X1, P5 and P6. Without this the match is
            # degenerate whenever several margins all admit the full cohort,
            # and an arbitrary pick can hand the baseline an optimistic
            # predictor it was never entitled to.
            err = {m: abs(sub[sub.margin == m].admitted_at_start.mean() - tgt)
                   for m in MARGIN_GRID}
            lo = min(err.values())
            best = min([m for m in MARGIN_GRID if err[m] <= lo + 1e-6], key=abs)
            frozen[(t, l)] = best
            rows.append(dict(traffic=t, load=l, x1c_admitted=round(tgt, 4),
                             frozen_margin=best, match_err=round(err[best], 4),
                             p7_admitted=round(sub[sub.margin == best].admitted_at_start.mean(), 4)))
    pd.DataFrame(rows).to_csv("comp_split_matched.csv", index=False)
    print("calibration runs:", len(cal), "| invariant violations:", int(cal.inv.sum()))
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- 2. held-out evaluation
    schemes = ["P3 round-start selection", "X1 evaluated controller",
               "P7 JCDO-class compression", "X1C controller + compression"]
    ev_jobs = [(p, t, l, s, frozen.get((t, l)) if p.startswith("P7") else None)
               for t in TRAFFIC for l in LOADS for s in EVAL_SEEDS for p in schemes]
    ev = pd.DataFrame(pool.map(sim, ev_jobs, chunksize=16))
    ev.to_csv("comp_eval_raw.csv", index=False)
    pool.close()
    print("\nevaluation runs:", len(ev), "| invariant violations:", int(ev.inv.sum()))

    g = (ev.groupby(["policy", "traffic", "load_mbps"])
           .agg(startset=("start_set_complete_pct", "mean"),
                startset_ci=("start_set_complete_pct", ci),
                part=("participation_pct", "mean"),
                comp=("mean_comp_scale", "mean"),
                adm=("admitted_at_start", "mean"),
                urllc=("urllc_violation_pct", "mean"))
           .reset_index())
    g.to_csv("comp_eval_summary.csv", index=False)

    # ---- 3. paired per-seed differences
    piv = ev.pivot_table(index=["traffic", "load_mbps", "seed"], columns="policy",
                         values=["start_set_complete_pct", "participation_pct",
                                 "mean_comp_scale", "urllc_violation_pct"])
    out = []
    for a, b in (("X1C controller + compression", "X1 evaluated controller"),
                 ("X1C controller + compression", "P7 JCDO-class compression")):
        for t in TRAFFIC:
            for l in LOADS:
                s = piv.loc[(t, l)]
                d = s[("start_set_complete_pct", a)] - s[("start_set_complete_pct", b)]
                dp = s[("participation_pct", a)] - s[("participation_pct", b)]
                dc = s[("mean_comp_scale", a)] - s[("mean_comp_scale", b)]
                du = s[("urllc_violation_pct", a)] - s[("urllc_violation_pct", b)]
                out.append(dict(comparison=f"{a.split()[0]} - {b.split()[0]}", traffic=t, load=l,
                                d_startset=round(d.mean(), 3), ci_startset=round(ci(d), 3),
                                sig="yes" if abs(d.mean()) > ci(d) else "no",
                                d_part=round(dp.mean(), 3), ci_part=round(ci(dp), 3),
                                d_comp=round(dc.mean(), 4),
                                d_urllc=round(du.mean(), 6)))
    diffs = pd.DataFrame(out)
    diffs.to_csv("comp_split_diffs.csv", index=False)
    print()
    print(diffs.to_string(index=False))
