"""
FL cohort vs URLLC contention — radio-referenced, multi-UE, all-or-nothing.

Scenario (one 5G-Advanced cell, uplink):
  cell UL capacity      200 Mbit/s          (1 ms slots -> 200 kbit/slot)
  URLLC                 32-byte packets, 10 ms PDB   (5QI 82/83, TS 23.501)
  FL cohort             10 UEs, 10.61 MByte compressed update each
                        (TR 22.874 compressed figure, = 84.88 Mbit/UE)
                        -> 848.8 Mbit/round; with lognormal channels the
                           resource cost is ~1090 Mbit-eq = 54.5% of the
                           10 s cell budget
  round period/deadline 10 s
  per-UE channel        lognormal spectral efficiency, sigma 0.5
                        (a weak UE burns more cell resource per useful bit)
  per-UE cap            no UE may take more than 35% of cell UL

A round is FULL-COMPLETE only if all 10 UEs of the original cohort finish
inside the shared window.  Policies 1-3 share FL capacity equally across
UEs (per-flow fairness: what a per-UE 5QI gives you).  The proposed policy
may instead allocate to equalise predicted completion times, which is the
group-level behaviour the 5QI framework has no construct for.
"""
import ctypes, os, math, itertools, sys, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "core.so")


class Cfg(ctypes.Structure):
    _fields_ = [
        ("cell_units", ctypes.c_double),
        ("urllc_pkt_bits", ctypes.c_double),
        ("urllc_deadline", ctypes.c_int),
        ("n_ue", ctypes.c_int),
        ("ue_update_bits", ctypes.c_double),
        ("round_period", ctypes.c_int),
        ("round_deadline", ctypes.c_int),
        ("sim_ms", ctypes.c_int),
        ("drain_ms", ctypes.c_int),
        ("ue_max_share", ctypes.c_double),
        ("lam", ctypes.c_double),
        ("bursty", ctypes.c_int),
        ("chan_sigma", ctypes.c_double),
        ("policy", ctypes.c_int),
        ("fixed_share", ctypes.c_double),
        ("est_window", ctypes.c_int),
        ("margin", ctypes.c_double),
        ("p_alloc", ctypes.c_int),
        ("p_admission", ctypes.c_int),
        ("p_shed", ctypes.c_int),
        ("p_readmit", ctypes.c_int),
        ("p_check_ms", ctypes.c_int),
        ("p_boost", ctypes.c_double),
        ("p_min_part", ctypes.c_int),
        ("p_gbr_scale", ctypes.c_double),
        ("shock_offset", ctypes.c_int),
        ("shock_dur", ctypes.c_int),
        ("shock_mult", ctypes.c_double),
        ("p_freeze_ratio", ctypes.c_double),
        ("p_comp", ctypes.c_int),
        ("comp_min", ctypes.c_double),
        ("comp_levels", ctypes.c_int),
    ]


class Res(ctypes.Structure):
    _fields_ = [
        ("urllc_arrived", ctypes.c_double),
        ("urllc_delivered", ctypes.c_double),
        ("urllc_expired", ctypes.c_double),
        ("rounds_released", ctypes.c_int),
        ("rounds_full", ctypes.c_int),
        ("rounds_admitted_ok", ctypes.c_int),
        ("finished_sum", ctypes.c_double),
        ("admitted_sum", ctypes.c_double),
        ("fl_bits", ctypes.c_double),
        ("urllc_units", ctypes.c_double),
        ("fl_units", ctypes.c_double),
        ("fl_wasted_bits", ctypes.c_double),
        ("start_admitted_sum", ctypes.c_double),
        ("close_admitted_sum", ctypes.c_double),
        ("shed_events", ctypes.c_double),
        ("readmit_events", ctypes.c_double),
        ("rounds_start_set_ok", ctypes.c_int),
        ("max_slot_alloc", ctypes.c_double),
        ("inv_neg_rem", ctypes.c_int),
        ("inv_over_cap", ctypes.c_int),
        ("comp_scale_sum", ctypes.c_double),
        ("inv_comp_range", ctypes.c_int),
    ]


# ------------------------- scenario constants -------------------------
CELL_MBPS      = 200.0
CELL_UNITS     = CELL_MBPS * 1000.0          # bits per 1 ms slot
URLLC_PKT_BITS = 32 * 8
URLLC_PDB_MS   = 10
N_UE           = 10
UE_UPDATE_MBIT = 10.61 * 8                   # 10.61 MByte -> Mbit
UE_UPDATE_BITS = UE_UPDATE_MBIT * 1e6
ROUND_MS       = 10_000
SIM_MS         = 100_000                     # 10 rounds
DRAIN_MS       = ROUND_MS + URLLC_PDB_MS
UE_MAX_SHARE   = 0.35
CHAN_SIGMA     = 0.5

LOADS_MBPS = [20, 40, 60, 70, 80, 90, 100, 110, 120, 130]
SEEDS      = list(range(30))
TRAFFIC    = ["steady", "bursty"]

# ----------------------------- policies ------------------------------
# name -> dict of Cfg overrides
BASELINES = {
    "P1 strict priority":        dict(policy=0),
    "P2 fixed FL reservation 55%":   dict(policy=1, fixed_share=0.55),
    "P3 device selection":       dict(policy=2, est_window=1000, margin=0.10),
    "P3a round-start m0.00":     dict(policy=2, est_window=1000, margin=0.00),
    "P3b round-start m0.05":     dict(policy=2, est_window=1000, margin=0.05),
    "P3c round-start m-0.05":    dict(policy=2, est_window=1000, margin=-0.05),
    "P3d round-start m-0.10":    dict(policy=2, est_window=1000, margin=-0.10),
    "P4 periodic device sel 250ms": dict(policy=4, p_check_ms=250, margin=0.10, p_min_part=1),
    "P6 periodic, deadline-blind g1.0": dict(policy=5, p_check_ms=250, margin=0.0, p_min_part=1, p_gbr_scale=1.0),
    "P6b deadline-blind g0.8":  dict(policy=5, p_check_ms=250, margin=0.0, p_min_part=1, p_gbr_scale=0.8),
    "P6c deadline-blind g1.25": dict(policy=5, p_check_ms=250, margin=0.0, p_min_part=1, p_gbr_scale=1.25),
    "P6d deadline-blind g1.5":  dict(policy=5, p_check_ms=250, margin=0.0, p_min_part=1, p_gbr_scale=1.5),
    "P5 periodic device sel, m0.0": dict(policy=4, p_check_ms=250, margin=0.0, p_min_part=1),
    # P7: mechanism class of joint compression--deadline optimisation (Zhang
    # et al.). One decision per round: pick the least-compressed payload the
    # predictor expects to fit, then prune only if even the floor does not.
    "P7 JCDO-class compression":  dict(policy=2, est_window=1000, margin=0.10,
                                       p_comp=1, comp_min=0.5, comp_levels=6),
    "P6 periodic device sel 100ms": dict(policy=4, p_check_ms=100, margin=0.0, p_min_part=1),
}

# Live cohort controller = equal share across admitted UEs + periodic
# re-evaluation against live URLLC load (shed / re-admit).  Variants probe
# the controller's knobs; W9/W10 are allocation ablations.
def LC(**kw):
    base = dict(policy=3, p_alloc=0, p_shed=1, p_readmit=1,
                p_check_ms=250, margin=0.10, p_min_part=1)
    base.update(kw); return base

VARIANTS = {
    "W1 live ctrl (250ms, m.10)": LC(),
    "W2 live ctrl 100ms":         LC(p_check_ms=100),
    "W3 live ctrl 1000ms":        LC(p_check_ms=1000),
    "W4 live ctrl margin 0.0":    LC(margin=0.0),
    "W5 live ctrl margin 0.20":   LC(margin=0.20),
    "W6 live ctrl no re-admit":   LC(p_readmit=0),
    "W7 live ctrl min-part 8":    LC(p_min_part=8),
    "W8 live ctrl + start adm":   LC(p_admission=1),
    "W9 abl: SRPT alloc":         LC(p_alloc=2),
    "W10 abl: equalise alloc":    LC(p_alloc=1),
    "W11 W1 + 5% boost":          LC(p_boost=0.05),
    "X1 equalise + margin 0.0":   LC(p_alloc=1, margin=0.0),
    "X2 X1 + 100ms":              LC(p_alloc=1, margin=0.0, p_check_ms=100),
    "X3 equalise + optimistic":   LC(p_alloc=1, margin=-0.10),
    "X4 equal + optimistic":      LC(p_alloc=0, margin=-0.10),
    "X1b X1 without re-admit":    LC(p_alloc=1, margin=0.0, p_readmit=0),
    # X1C: X1 with compression supplied as an admission input (Table II,
    # design direction 5). Same controller, same predictor, same margin.
    "X1C X1 + compression input": LC(p_alloc=1, margin=0.0,
                                     p_comp=1, comp_min=0.5, comp_levels=6),
}
ALL_POLICIES = {**BASELINES, **VARIANTS}


def make_cfg(load_mbps, traffic, overrides):
    lam = (load_mbps * 1e6 / 1000.0) / URLLC_PKT_BITS      # packets per ms
    c = Cfg(
        cell_units=CELL_UNITS, urllc_pkt_bits=URLLC_PKT_BITS,
        urllc_deadline=URLLC_PDB_MS, n_ue=N_UE,
        ue_update_bits=UE_UPDATE_BITS,
        round_period=ROUND_MS, round_deadline=ROUND_MS,
        sim_ms=SIM_MS, drain_ms=DRAIN_MS,
        ue_max_share=UE_MAX_SHARE, lam=lam,
        bursty=1 if traffic == "bursty" else 0,
        chan_sigma=CHAN_SIGMA,
        policy=0, fixed_share=0.0, est_window=1000, margin=0.0,
        p_alloc=0, p_admission=0, p_shed=0, p_readmit=0, p_check_ms=0,
        p_boost=0.0, p_min_part=1, p_gbr_scale=1.0,
        shock_offset=0, shock_dur=0, shock_mult=1.0, p_freeze_ratio=0.0,
        p_comp=0, comp_min=1.0, comp_levels=1,
    )
    for k, v in overrides.items():
        setattr(c, k, v)
    return c


_LIB = None
def lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(SO)
        _LIB.simulate.argtypes = [ctypes.POINTER(Cfg), ctypes.c_uint64, ctypes.POINTER(Res)]
        _LIB.simulate.restype = None
    return _LIB


def one(job):
    load, traffic, seed, pname = job
    cfg = make_cfg(load, traffic, ALL_POLICIES[pname])
    r = Res()
    # deterministic across runs/platforms: Python's str hash is salted
    sd = zlib.crc32(f"{traffic}|{load}|{seed}".encode()) ^ 0xA5A5A5A5
    lib().simulate(ctypes.byref(cfg), ctypes.c_uint64(sd), ctypes.byref(r))

    rel = max(r.rounds_released, 1)
    viol = 100.0 * r.urllc_expired / r.urllc_arrived if r.urllc_arrived else 0.0
    return dict(
        policy=pname, traffic=traffic, load_mbps=load, seed=seed,
        urllc_violation_pct=viol,
        full_cohort_pct=100.0 * r.rounds_full / rel,
        admitted_complete_pct=100.0 * r.rounds_admitted_ok / rel,
        participation_pct=100.0 * r.finished_sum / (rel * N_UE),
        mean_admitted=r.admitted_sum / rel,
        rounds_released=r.rounds_released,
        fl_mbit=r.fl_bits / 1e6,
        urllc_arrived=r.urllc_arrived,
        fl_deadline_violation_pct=100.0 * (r.rounds_released - r.rounds_admitted_ok) / rel,
        start_set_complete_pct=100.0 * r.rounds_start_set_ok / rel,
        admitted_at_start=r.start_admitted_sum / rel,
        admitted_at_close=r.close_admitted_sum / rel,
        completed_ues=r.finished_sum / rel,
        shed_per_round=r.shed_events / rel,
        readmit_per_round=r.readmit_events / rel,
        fl_wasted_pct=(100.0 * r.fl_wasted_bits / (r.fl_bits + r.fl_wasted_bits)
                       if (r.fl_bits + r.fl_wasted_bits) > 0 else 0.0),
        total_util_pct=100.0 * (r.urllc_units + r.fl_units) / (CELL_UNITS * (SIM_MS + DRAIN_MS)),
        urllc_util_pct=100.0 * r.urllc_units / (CELL_UNITS * (SIM_MS + DRAIN_MS)),
        fl_util_pct=100.0 * r.fl_units / (CELL_UNITS * (SIM_MS + DRAIN_MS)),
        max_slot_alloc_pct=100.0 * r.max_slot_alloc / CELL_UNITS,
        inv_neg_rem=r.inv_neg_rem, inv_over_cap=r.inv_over_cap,
        mean_comp_scale=r.comp_scale_sum / rel,
        inv_comp_range=r.inv_comp_range,
    )


def main():
    smoke = "--smoke" in sys.argv
    loads = [40, 80, 120] if smoke else LOADS_MBPS
    seeds = list(range(3)) if smoke else SEEDS
    traffic = ["bursty"] if smoke else TRAFFIC

    jobs = [(l, t, s, p) for t in traffic for l in loads
            for s in seeds for p in ALL_POLICIES]
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(HERE, "raw_results.csv"), index=False)

    METRICS = ["urllc_violation_pct", "full_cohort_pct", "admitted_complete_pct",
               "participation_pct", "mean_admitted", "fl_util_pct", "urllc_util_pct",
               "fl_deadline_violation_pct", "fl_wasted_pct", "total_util_pct",
               "start_set_complete_pct", "admitted_at_start", "admitted_at_close",
               "completed_ues", "shed_per_round", "readmit_per_round"]
    rows = []
    for (t, l, p), grp in raw.groupby(["traffic", "load_mbps", "policy"]):
        r = {"traffic": t, "load_mbps": l, "policy": p, "n_seeds": len(grp)}
        for m in METRICS:
            v = grp[m].to_numpy(float)
            mu = v.mean(); sd = v.std(ddof=1) if len(v) > 1 else 0.0
            half = 1.96 * sd / math.sqrt(len(v))
            r[m] = mu; r[m + "_ci"] = half
        rows.append(r)
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(HERE, "summary.csv"), index=False)

    pd.set_option("display.width", 220)
    for t in traffic:
        print(f"\n=== {t.upper()} ===")
        sub = g[g.traffic == t].pivot_table(
            index="load_mbps", columns="policy",
            values=["urllc_violation_pct", "participation_pct", "full_cohort_pct"])
        print(sub.round(2).to_string())
    return raw, g


if __name__ == "__main__":
    main()
