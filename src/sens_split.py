"""Sensitivity on the current protocol: deadline, cohort size, channel spread.

Answers Reviewer 1's request for "a sensitivity run on deadline, cohort size
and sigma, or at least one lower-deadline point", using the methodology the
revision defends rather than the earlier P5/P6 pairing:

  * X1 is compared against an admission-matched P3 baseline;
  * P3's margin is chosen per cell on calibration seeds 100-129, frozen, and
    both schemes are then evaluated on held-out seeds 0-29.

Deadline is varied at FIXED per-UE payload. The earlier harness scaled the
payload with the window, which holds the FL load fraction at ~54.5% and so
controls the factor away; R1's concern is whether the 10 s window is loose
for the real 10.61 MByte payload, which only a fixed-payload sweep can answer.
Cohort size holds total cohort payload constant, so N isolates straggler
structure rather than offered load.
"""
import ctypes, os, math, zlib
from multiprocessing import Pool
import pandas as pd
import run as R

LOADS      = [60, 90, 110, 130]
TRAFFIC    = ["steady", "bursty"]
CAL_SEEDS  = list(range(100, 130))
EVAL_SEEDS = list(range(0, 30))
MARGIN_GRID = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]

TOTAL_BITS = 10 * R.UE_UPDATE_BITS

CONFIGS = [("baseline (N=10, sigma=0.5, 10 s)", dict())]
for n in (5, 20):
    CONFIGS.append((f"cohort N={n}", dict(n_ue=n, ue_update_bits=TOTAL_BITS / n)))
for s in (0.3, 0.7):
    CONFIGS.append((f"channel sigma={s}", dict(chan_sigma=s)))
for r in (5_000, 7_000, 20_000):
    # fixed payload: a shorter window is genuinely harder, which is the point
    CONFIGS.append((f"deadline={r//1000}s (payload fixed)",
                    dict(round_period=r, round_deadline=r,
                         drain_ms=r + R.URLLC_PDB_MS)))

X1 = dict(policy=3, p_alloc=1, p_shed=1, p_readmit=1,
          p_check_ms=250, margin=0.0, p_min_part=1)


def sim(job):
    cname, cover, load, traffic, seed, scheme, margin = job
    pol = X1 if scheme == "X1" else dict(policy=2, est_window=1000, margin=margin)
    cfg = R.make_cfg(load, traffic, {**cover, **pol})
    r = R.Res()
    sd = zlib.crc32(f"{cname}|{traffic}|{load}|{seed}".encode()) ^ 0xA5A5A5A5
    R.lib().simulate(ctypes.byref(cfg), ctypes.c_uint64(sd), ctypes.byref(r))
    rel = max(r.rounds_released, 1)
    n_ue = cover.get("n_ue", R.N_UE)
    return dict(config=cname, scheme=scheme, traffic=traffic, load=load,
                seed=seed, margin=margin,
                startset=100.0 * r.rounds_start_set_ok / rel,
                part=100.0 * r.finished_sum / (rel * n_ue),
                admitted=r.start_admitted_sum / rel,
                urllc=(100.0 * r.urllc_expired / r.urllc_arrived) if r.urllc_arrived else 0.0,
                inv=r.inv_over_cap + r.inv_neg_rem + r.inv_comp_range)


def ci(x):
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0


if __name__ == "__main__":
    pool = Pool(os.cpu_count())

    cal_jobs = []
    for cn, co in CONFIGS:
        for t in TRAFFIC:
            for l in LOADS:
                cal_jobs += [(cn, co, l, t, s, "X1", None) for s in CAL_SEEDS]
                cal_jobs += [(cn, co, l, t, s, "P3", m)
                             for s in CAL_SEEDS for m in MARGIN_GRID]
    cal = pd.DataFrame(pool.map(sim, cal_jobs, chunksize=32))
    print("calibration runs:", len(cal), "| invariant violations:", int(cal.inv.sum()))

    frozen, rows = {}, []
    for cn, _ in CONFIGS:
        for t in TRAFFIC:
            for l in LOADS:
                tgt = cal[(cal.scheme == "X1") & (cal.config == cn) &
                          (cal.traffic == t) & (cal.load == l)].admitted.mean()
                sub = cal[(cal.scheme == "P3") & (cal.config == cn) &
                          (cal.traffic == t) & (cal.load == l)]
                err = {m: abs(sub[sub.margin == m].admitted.mean() - tgt) for m in MARGIN_GRID}
                lo = min(err.values())
                best = min([m for m in MARGIN_GRID if err[m] <= lo + 1e-6], key=abs)
                frozen[(cn, t, l)] = best
                rows.append(dict(config=cn, traffic=t, load=l,
                                 frozen_margin=best, match_err=round(err[best], 4)))
    pd.DataFrame(rows).to_csv("sens_split_matched.csv", index=False)
    print("worst cohort-match residual:", round(max(r["match_err"] for r in rows), 4), "UEs")

    ev_jobs = []
    for cn, co in CONFIGS:
        for t in TRAFFIC:
            for l in LOADS:
                ev_jobs += [(cn, co, l, t, s, "X1", None) for s in EVAL_SEEDS]
                ev_jobs += [(cn, co, l, t, s, "P3", frozen[(cn, t, l)]) for s in EVAL_SEEDS]
    ev = pd.DataFrame(pool.map(sim, ev_jobs, chunksize=32))
    pool.close()
    ev.to_csv("sens_split_eval_raw.csv", index=False)
    print("evaluation runs:", len(ev), "| invariant violations:", int(ev.inv.sum()))

    piv = ev.pivot_table(index=["config", "traffic", "load", "seed"],
                         columns="scheme", values=["startset", "part", "urllc"])
    out = []
    for cn, _ in CONFIGS:
        for t in TRAFFIC:
            d_all = []
            for l in LOADS:
                s = piv.loc[(cn, t, l)]
                d_all.append(s[("startset", "X1")] - s[("startset", "P3")])
            d = pd.concat(d_all)
            u = piv.loc[(cn, t)][("urllc", "X1")] - piv.loc[(cn, t)][("urllc", "P3")]
            out.append(dict(config=cn, traffic=t,
                            d_startset=round(d.mean(), 2), ci=round(ci(d), 2),
                            sig="yes" if abs(d.mean()) > ci(d) else "no",
                            max_abs_d_urllc=round(u.abs().max(), 6)))
    res = pd.DataFrame(out)
    res.to_csv("sens_split_summary.csv", index=False)
    print()
    print(res.to_string(index=False))
