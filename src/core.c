/* ------------------------------------------------------------------
   FL cohort vs URLLC contention core.

   Key modelling points (answering the reviewers):
     * Radio-referenced units: the cell has a UL capacity in bits/slot.
       A UE with spectral efficiency e_i consumes bits/e_i of cell
       resource to deliver bits of payload, so a weak-channel UE is a
       genuine straggler.
     * FL is a cohort of N per-UE uploads, NOT one elastic job.
       A round is FULL-COMPLETE only if every UE of the original cohort
       finishes inside the shared window.
     * Policies 0-2 share FL capacity EQUALLY across UEs: that is what a
       per-flow / per-UE QoS framework gives you.  Policy 3 can instead
       allocate to equalise predicted COMPLETION TIMES, which is the
       group-level behaviour the 5QI framework cannot express.
   ------------------------------------------------------------------ */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ----------------------------- RNG ----------------------------- */
typedef struct { uint64_t s[4]; } Rng;

static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&x);
}
static inline uint64_t rng_next(Rng *r) {
    const uint64_t res = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t;       r->s[3] = rotl(r->s[3], 45);
    return res;
}
static inline double rng_u01(Rng *r) {        /* (0,1) */
    return ((rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double rng_normal(Rng *r) {            /* Box-Muller */
    double u1 = rng_u01(r), u2 = rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* Poisson: Knuth for small lambda, Hormann PTRS for large. Exact in
   distribution for both branches, so queueing tails are not distorted. */
static int rng_poisson(Rng *r, double lam) {
    if (lam <= 0.0) return 0;
    if (lam < 30.0) {
        double L = exp(-lam), p = 1.0; int k = 0;
        do { k++; p *= rng_u01(r); } while (p > L);
        return k - 1;
    }
    double b = 0.931 + 2.53 * sqrt(lam);
    double a = -0.059 + 0.02483 * b;
    double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    double v_r = 0.9277 - 3.6224 / (b - 2.0);
    double lam_log = log(lam);
    for (;;) {
        double u = rng_u01(r) - 0.5;
        double v = rng_u01(r);
        double us = 0.5 - fabs(u);
        double kd = floor((2.0 * a / us + b) * u + lam + 0.43);
        if (us >= 0.07 && v <= v_r) return (int)kd;
        if (kd < 0 || (us < 0.013 && v > us)) continue;
        double k = kd;
        if (log(v * inv_alpha / (a / (us * us) + b)) <=
            -lam + k * lam_log - lgamma(k + 1.0)) return (int)k;
    }
}

/* --------------------------- config ---------------------------- */
typedef struct {
    double cell_units;        /* resource units (= bits at eff 1) per slot */
    double urllc_pkt_bits;
    int    urllc_deadline;    /* ms */
    int    n_ue;
    double ue_update_bits;    /* payload bits per UE per round */
    int    round_period;      /* ms */
    int    round_deadline;    /* ms */
    int    sim_ms;
    int    drain_ms;
    double ue_max_share;      /* max fraction of cell a single UE may use */
    double lambda;            /* URLLC packets/ms, long-run mean */
    int    bursty;
    double chan_sigma;        /* lognormal sigma of per-UE efficiency */

    int    policy;            /* 0 strict, 1 fixed, 2 devsel, 3 proposed */
    double fixed_share;

    /* shared predictor settings (policy 2 and 3) */
    int    est_window;        /* ms of recent URLLC load used to predict */
    double margin;            /* safety margin, fraction */

    /* policy 3 switches */
    int    p_alloc;           /* 0 equal share, 1 equalise completion, 2 SRPT */
    int    p_admission;       /* 1 = feasibility check + prune at round start */
    int    p_shed;            /* 1 = live mid-round shedding */
    int    p_readmit;         /* 1 = re-admit shed UEs when load eases */
    int    p_check_ms;        /* controller re-evaluation period */
    double p_boost;           /* max fraction of cell FL may reserve when at risk */
    int    p_min_part;        /* minimum participants */
    double p_gbr_scale;       /* policy 5: scaling of the nominal per-UE GBR */
    int    shock_offset;      /* ms after round start when a shock burst begins */
    int    shock_dur;         /* shock duration, ms */
    double shock_mult;        /* arrival-rate multiplier during the shock */
    double p_freeze_ratio;    /* >0: freeze membership while short-window load
                                 exceeds long-window baseline by this fraction */
    /* compression as an admission input (mechanism class of Zhang et al.,
       joint compression--deadline optimisation). At round start a single
       global payload scale is chosen: the largest (least compressed) level
       that the predictor expects to fit the round deadline. Shedding, where
       the policy enables it, then runs on the chosen payload. */
    int    p_comp;            /* 1 = choose a compression level per round */
    double comp_min;          /* smallest payload scale, e.g. 0.5 = 2x extra */
    int    comp_levels;       /* number of discrete levels in [comp_min, 1] */
} Cfg;

typedef struct {
    double urllc_arrived, urllc_delivered, urllc_expired;
    int    rounds_released, rounds_full, rounds_admitted_ok;
    double finished_sum;       /* UEs finished, summed over released rounds */
    double admitted_sum;
    double fl_bits;
    double urllc_units, fl_units;
    double fl_wasted_bits;     /* uploaded by UEs that never finished the round */
    double start_admitted_sum; /* cohort size committed at round start */
    double close_admitted_sum; /* cohort size still admitted at the deadline */
    double shed_events;        /* admitted -> dropped transitions */
    double readmit_events;     /* dropped -> admitted transitions */
    int    rounds_start_set_ok;/* every UE admitted AT ROUND START finished */
    double max_slot_alloc;     /* worst per-slot total allocation seen */
    int    inv_neg_rem;        /* UE remaining went negative */
    int    inv_over_cap;       /* a slot allocated more than cell capacity */
    double comp_scale_sum;     /* chosen payload scale, summed over rounds */
    int    inv_comp_range;     /* chosen scale outside [comp_min, 1] */
} Res;

/* ------------------------- simulation -------------------------- */
#define MAXUE 256

void simulate(const Cfg *c, uint64_t seed, Res *out) {
    Rng rng; rng_seed(&rng, seed);
    memset(out, 0, sizeof(Res));

    const int D = c->urllc_deadline;
    const int QN = D + 1;
    double *q = (double *)calloc(QN, sizeof(double));   /* packets by arrival slot */

    int total_ms = c->sim_ms + c->drain_ms;

    /* recent URLLC resource usage, circular */
    int EW = c->est_window > 0 ? c->est_window : 1;
    double *hist = (double *)calloc(EW, sizeof(double));
    double hist_sum = 0.0; int hist_n = 0;
    int LW = EW * 4;
    double *lhist = (double *)calloc(LW, sizeof(double));
    double lhist_sum = 0.0; int lhist_n = 0;

    /* cohort state */
    double eff[MAXUE], rem[MAXUE];
    double round_payload = 0.0;   /* per-UE bits issued for the active round */
    int    admitted[MAXUE], prev_adm[MAXUE], start_adm[MAXUE];
    int    round_active = 0, round_start = 0, n_admitted = 0;
    int    n_start_adm = 0, snap_done = 0;
    int    next_release = 0;

    int hi = 0;             /* MMPP state */
    double C = c->cell_units;

    for (int t = 0; t < total_ms; t++) {

        /* ---- 1. expire URLLC packets whose deadline has passed ---- */
        int slot_exp = t % QN;
        if (t >= D && q[slot_exp] > 0) {
            out->urllc_expired += q[slot_exp];
            q[slot_exp] = 0;
        }

        /* ---- 2. close a round whose deadline has passed ---- */
        if (round_active && t >= round_start + c->round_deadline) {
            int fin = 0, fin_adm = 0, start_ok = 1;
            for (int i = 0; i < c->n_ue; i++) {
                if (rem[i] <= 1e-9) { fin++; if (admitted[i]) fin_adm++; }
                else { out->fl_wasted_bits += (round_payload - rem[i]);
                       if (start_adm[i]) start_ok = 0; }
            }
            out->close_admitted_sum += n_admitted;
            if (n_start_adm > 0 && start_ok) out->rounds_start_set_ok++;
            out->finished_sum += fin;
            out->admitted_sum += n_admitted;
            if (fin == c->n_ue) out->rounds_full++;
            if (n_admitted > 0 && fin_adm == n_admitted) out->rounds_admitted_ok++;
            round_active = 0;
        }

        /* ---- 3. release a new round ---- */
        if (!round_active && t < c->sim_ms && t >= next_release) {
            out->rounds_released++;
            for (int i = 0; i < c->n_ue; i++) {
                double g = exp(c->chan_sigma * rng_normal(&rng) - 0.5 * c->chan_sigma * c->chan_sigma);
                if (g < 0.15) g = 0.15;
                if (g > 3.0)  g = 3.0;
                eff[i] = g;
                rem[i] = c->ue_update_bits;
                admitted[i] = 1;
            }
            n_admitted = c->n_ue;

            /* feasibility-based pruning, used by policy 2 and by
               policy 3 when admission control is enabled. Both use the
               same predictor so the baseline is not strawmanned. */
            int use_adm = (c->policy == 2) || (c->policy == 4) ||
                          (c->policy == 3 && c->p_admission);
            double comp_scale = 1.0;
            if (use_adm || c->p_comp) {
                double avg_u = hist_n > 0 ? hist_sum / hist_n : 0.0;
                double avail = (C - avg_u) * (1.0 - c->margin);
                if (avail < 0) avail = 0;
                double budget = avail * (double)c->round_deadline;

                /* ---- compression as an admission input ----
                   Walk the discrete levels from least to most compressed and
                   take the first that the same predictor expects to fit. The
                   predictor, margin and budget are shared with the shedding
                   path below, so compression is not given a better forecast
                   than the policies it is compared against. */
                if (c->p_comp && c->comp_levels > 1) {
                    double lo = c->comp_min > 0.0 ? c->comp_min : 1.0;
                    int nl = c->comp_levels;
                    double solo_cap0 = c->ue_max_share * C * (double)c->round_deadline;
                    double chosen = lo;          /* fall back to most compressed */
                    for (int L = 0; L < nl; L++) {
                        double s = 1.0 - (1.0 - lo) * (double)L / (double)(nl - 1);
                        double need = 0.0, worst_need = -1.0;
                        for (int i = 0; i < c->n_ue; i++) {
                            double ni = c->ue_update_bits * s / eff[i];
                            need += ni;
                            if (ni > worst_need) worst_need = ni;
                        }
                        if (need <= budget && worst_need <= solo_cap0) { chosen = s; break; }
                    }
                    comp_scale = chosen;
                    if (comp_scale < lo - 1e-9 || comp_scale > 1.0 + 1e-9)
                        out->inv_comp_range++;
                    for (int i = 0; i < c->n_ue; i++)
                        rem[i] = c->ue_update_bits * comp_scale;
                }
              if (use_adm) {
                for (;;) {
                    double need = 0.0; int worst = -1; double worst_need = -1.0;
                    for (int i = 0; i < c->n_ue; i++) {
                        if (!admitted[i]) continue;
                        double ni = rem[i] / eff[i];
                        need += ni;
                        if (ni > worst_need) { worst_need = ni; worst = i; }
                    }
                    /* per-UE floor: even alone a UE cannot exceed its cap */
                    double solo_cap = c->ue_max_share * C * (double)c->round_deadline;
                    int infeasible = (need > budget) || (worst_need > solo_cap);
                    if (!infeasible || worst < 0) break;
                    int min_part = (c->policy == 3 || c->policy == 4) ? c->p_min_part : 1;
                    if (n_admitted <= min_part) break;
                    admitted[worst] = 0; n_admitted--;
                }
              }
            }
            out->comp_scale_sum += comp_scale;
            round_payload = c->ue_update_bits * comp_scale;
            round_active = 1; round_start = t; snap_done = 0;
            for (int i = 0; i < c->n_ue; i++) prev_adm[i] = admitted[i];
            next_release += c->round_period;
        }

        /* ---- 4. URLLC arrivals ---- */
        double lam = c->lambda;
        if (c->shock_dur > 0 && round_active) {
            int dt = t - round_start;
            if (dt >= c->shock_offset && dt < c->shock_offset + c->shock_dur)
                lam = c->lambda * c->shock_mult;
        } else if (c->bursty) {
            if (hi) { if (rng_u01(&rng) < 0.08) hi = 0; }
            else    { if (rng_u01(&rng) < 0.02) hi = 1; }
            lam = hi ? 3.0 * c->lambda : 0.5 * c->lambda;
        }
        int arr = (t < c->sim_ms) ? rng_poisson(&rng, lam) : 0;
        out->urllc_arrived += arr;
        q[t % QN] += arr;

        /* ---- 5. policy: split capacity ---- */
        double urllc_budget, fl_floor = 0.0;
        if (c->policy == 1) {
            urllc_budget = C * (1.0 - c->fixed_share);
            fl_floor     = C * c->fixed_share;
        } else if (c->policy == 3 && c->p_boost > 0.0 && round_active) {
            /* bounded reservation, only while the round is at risk */
            double need = 0.0;
            for (int i = 0; i < c->n_ue; i++) if (admitted[i]) need += rem[i] / eff[i];
            double slots_left = (double)(round_start + c->round_deadline - t);
            if (slots_left < 1) slots_left = 1;
            double avg_u = hist_n > 0 ? hist_sum / hist_n : 0.0;
            double projected = (C - avg_u) * slots_left;
            if (need > projected) { fl_floor = C * c->p_boost; }
            urllc_budget = C - fl_floor;
        } else {
            urllc_budget = C;
        }

        if (round_active) {   /* membership transitions since last slot */
            for (int i = 0; i < c->n_ue; i++) {
                if (prev_adm[i] && !admitted[i]) out->shed_events += 1.0;
                else if (!prev_adm[i] && admitted[i]) out->readmit_events += 1.0;
                prev_adm[i] = admitted[i];
            }
        }

        /* ---- 6. serve URLLC, FIFO by arrival slot ---- */
        double cap_pkts = floor(urllc_budget / c->urllc_pkt_bits);
        double served = 0.0;
        for (int age = D; age >= 0 && served < cap_pkts; age--) {
            int idx = ((t - age) % QN + QN) % QN;
            if (t - age < 0 || q[idx] <= 0) continue;
            double take = q[idx];
            if (take > cap_pkts - served) take = cap_pkts - served;
            q[idx] -= take; served += take;
        }
        out->urllc_delivered += served;
        double u_units = served * c->urllc_pkt_bits;
        out->urllc_units += u_units;

        /* recent-load history */
        hist_sum -= hist[t % EW];
        hist[t % EW] = u_units;
        hist_sum += u_units;
        if (hist_n < EW) hist_n++;
        lhist_sum -= lhist[t % LW];
        lhist[t % LW] = u_units;
        lhist_sum += u_units;
        if (lhist_n < LW) lhist_n++;

        /* ---- 7. FL budget ---- */
        double fl_budget = (c->policy == 1) ? fl_floor : (C - u_units);
        if (fl_budget < 0) fl_budget = 0;
        double fl_used_before = out->fl_units;

        /* ---- policy 5: PERIODIC RESELECTION WITHOUT SHARED-DEADLINE AWARENESS ----
           Same cadence and same load predictor as policy 4, but membership is
           decided by a per-flow GBR test: admit UEs while the currently
           available rate sustains a nominal per-UE rate.  It never consults
           time-to-deadline or per-UE progress, which is what a per-flow
           5QI/GBR framework gives you. */
        if (c->policy == 5 && round_active && c->p_check_ms > 0 &&
            ((t - round_start) % c->p_check_ms) == 0) {
            double avg_u = hist_n > 0 ? hist_sum / hist_n : 0.0;
            double rate = (C - avg_u) * (1.0 - c->margin);
            if (rate < 0) rate = 0;
            double r_min = c->ue_update_bits / (double)c->round_deadline * c->p_gbr_scale;
            int ord[MAXUE], no = 0;
            for (int i = 0; i < c->n_ue; i++) ord[no++] = i;
            for (int a = 1; a < no; a++) {           /* cheapest GBR cost first */
                int kx = ord[a]; double kv = r_min / eff[kx]; int b = a - 1;
                while (b >= 0 && r_min / eff[ord[b]] > kv) { ord[b+1] = ord[b]; b--; }
                ord[b+1] = kx;
            }
            double used = 0.0; int adm = 0;
            for (int i = 0; i < c->n_ue; i++) admitted[i] = 0;
            for (int a = 0; a < no; a++) {
                int i = ord[a];
                double cost = r_min / eff[i];
                if (cost > c->ue_max_share * C) continue;
                if (used + cost <= rate) { admitted[i] = 1; used += cost; adm++; }
            }
            for (int a = 0; a < no && adm < c->p_min_part; a++) {
                int i = ord[a];
                if (!admitted[i]) { admitted[i] = 1; adm++; }
            }
            n_admitted = adm;
        }

        /* ---- policy 4: PERIODIC DEVICE SELECTION ----
           The round-start selection procedure, re-run from scratch on a
           schedule with the same predictor and the same information the
           proposed controller sees.  This is the strong-baseline check:
           if the proposed scheme cannot beat this, the gain is not in the
           allocation rule but purely in periodic re-evaluation. */
        if (c->policy == 4 && round_active && c->p_check_ms > 0 &&
            ((t - round_start) % c->p_check_ms) == 0) {
            double slots_left = (double)(round_start + c->round_deadline - t);
            if (slots_left > 0) {
                double avg_u = hist_n > 0 ? hist_sum / hist_n : 0.0;
                double rate = (C - avg_u) * (1.0 - c->margin);
                if (rate < 0) rate = 0;
                double budget = rate * slots_left;
                double solo_cap = c->ue_max_share * C * slots_left;
                for (int i = 0; i < c->n_ue; i++) admitted[i] = 1;  /* from scratch */
                for (;;) {
                    int live = 0; double need = 0.0;
                    int worst = -1; double worst_need = -1.0;
                    for (int i = 0; i < c->n_ue; i++) {
                        if (!admitted[i]) continue;
                        live++;
                        if (rem[i] <= 1e-9) continue;
                        double ni = rem[i] / eff[i];
                        need += ni;
                        if (ni > worst_need) { worst_need = ni; worst = i; }
                    }
                    if (worst < 0 || live <= c->p_min_part) break;
                    if (need <= budget && worst_need <= solo_cap) break;
                    admitted[worst] = 0;
                }
                n_admitted = 0;
                for (int i = 0; i < c->n_ue; i++) if (admitted[i]) n_admitted++;
            }
        }

        /* ---- live cohort controller (policy 3) ----
           Device selection decides once, at round start.  This re-evaluates
           against the live URLLC load, so it can shed when a burst arrives
           and re-admit when the cell frees up again. */
        if (c->policy == 3 && round_active && c->p_check_ms > 0 &&
            ((t - round_start) % c->p_check_ms) == 0) {
            double slots_left = (double)(round_start + c->round_deadline - t);
            if (slots_left > 0) {
                double avg_u = hist_n > 0 ? hist_sum / hist_n : 0.0;
                double rate = (C - avg_u) * (1.0 - c->margin);
                if (rate < 0) rate = 0;
                double budget = rate * slots_left;
                double solo_cap = c->ue_max_share * C * slots_left;

                int frozen = 0;
                if (c->p_freeze_ratio > 0.0 && lhist_n > 0 && hist_n > 0) {
                    double shortavg = hist_sum / hist_n;
                    double longavg  = lhist_sum / lhist_n;
                    if (shortavg > longavg * (1.0 + c->p_freeze_ratio)) frozen = 1;
                }
                if (c->p_shed && !frozen) {
                    for (;;) {
                        int live = 0; double need = 0.0;
                        int worst = -1; double worst_need = -1.0;
                        for (int i = 0; i < c->n_ue; i++) {
                            if (!admitted[i]) continue;
                            live++;
                            if (rem[i] <= 1e-9) continue;
                            double ni = rem[i] / eff[i];
                            need += ni;
                            if (ni > worst_need) { worst_need = ni; worst = i; }
                        }
                        if (worst < 0 || live <= c->p_min_part) break;
                        if (need <= budget && worst_need <= solo_cap) break;
                        admitted[worst] = 0;
                    }
                }
                if (c->p_readmit && !frozen) {
                    for (;;) {
                        double need = 0.0;
                        for (int i = 0; i < c->n_ue; i++)
                            if (admitted[i] && rem[i] > 1e-9) need += rem[i] / eff[i];
                        int best = -1; double best_need = 1e300;
                        for (int i = 0; i < c->n_ue; i++) {
                            if (admitted[i]) continue;
                            double ni = rem[i] / eff[i];
                            if (ni < best_need) { best_need = ni; best = i; }
                        }
                        if (best < 0) break;
                        if (need + best_need <= budget && best_need <= solo_cap)
                            admitted[best] = 1;
                        else break;
                    }
                }
                n_admitted = 0;
                for (int i = 0; i < c->n_ue; i++) if (admitted[i]) n_admitted++;
            }
        }

        if (round_active && fl_budget > 0) {
            int alloc_mode = (c->policy == 3) ? c->p_alloc : 0;

            if (alloc_mode == 2) {
                /* shortest remaining first: maximise the number of UEs that
                   actually finish inside the shared window */
                int order[MAXUE], no = 0;
                for (int i = 0; i < c->n_ue; i++)
                    if (admitted[i] && rem[i] > 1e-9) order[no++] = i;
                for (int a = 1; a < no; a++) {
                    int k = order[a]; double kv = rem[k] / eff[k]; int b = a - 1;
                    while (b >= 0 && rem[order[b]] / eff[order[b]] > kv) { order[b+1] = order[b]; b--; }
                    order[b+1] = k;
                }
                for (int a = 0; a < no && fl_budget > 1e-9; a++) {
                    int i = order[a];
                    double cap = c->ue_max_share * C;
                    double need = rem[i] / eff[i];
                    double alloc = fl_budget;
                    if (alloc > cap) alloc = cap;
                    if (alloc > need) alloc = need;
                    rem[i] -= alloc * eff[i];
                    if (rem[i] < 1e-9) rem[i] = 0.0;
                    out->fl_bits += alloc * eff[i];
                    out->fl_units += alloc;
                    fl_budget -= alloc;
                }
                fl_budget = 0;   /* handled */
            }

            int equalize = (alloc_mode == 1);
            for (int pass = 0; pass < 12 && fl_budget > 1e-9; pass++) {
                double wsum = 0.0; int nact = 0;
                for (int i = 0; i < c->n_ue; i++) {
                    if (!admitted[i] || rem[i] <= 1e-9) continue;
                    nact++;
                    wsum += equalize ? (rem[i] / eff[i]) : 1.0;
                }
                if (nact == 0 || wsum <= 0) break;
                double given = 0.0;
                for (int i = 0; i < c->n_ue; i++) {
                    if (!admitted[i] || rem[i] <= 1e-9) continue;
                    double w = equalize ? (rem[i] / eff[i]) : 1.0;
                    double alloc = fl_budget * (w / wsum);
                    double cap = c->ue_max_share * C;
                    if (alloc > cap) alloc = cap;
                    double need = rem[i] / eff[i];
                    if (alloc > need) alloc = need;
                    rem[i] -= alloc * eff[i];
                    if (rem[i] < 1e-9) rem[i] = 0.0;
                    out->fl_bits += alloc * eff[i];
                    out->fl_units += alloc;
                    given += alloc;
                }
                if (given <= 1e-12) break;
                fl_budget -= given;
            }
        }

        if (round_active && !snap_done) {
            n_start_adm = 0;
            for (int i = 0; i < c->n_ue; i++) {
                start_adm[i] = admitted[i];
                if (admitted[i]) n_start_adm++;
            }
            out->start_admitted_sum += n_start_adm;
            snap_done = 1;
        }

        {   /* per-slot invariants */
            double slot_fl = out->fl_units - fl_used_before;
            double tot = u_units + slot_fl;
            if (tot > out->max_slot_alloc) out->max_slot_alloc = tot;
            if (tot > C * (1.0 + 1e-9)) out->inv_over_cap = 1;
            for (int i = 0; i < c->n_ue; i++) if (rem[i] < -1e-6) out->inv_neg_rem = 1;
        }
    }

    /* a round still open at the end counts as failed, but its UEs count */
    if (round_active) {
        int fin = 0, fin_adm = 0, start_ok = 1;
        for (int i = 0; i < c->n_ue; i++) {
            if (rem[i] <= 1e-9) { fin++; if (admitted[i]) fin_adm++; }
            else { out->fl_wasted_bits += (round_payload - rem[i]);
                   if (start_adm[i]) start_ok = 0; }
        }
        out->close_admitted_sum += n_admitted;
        if (n_start_adm > 0 && start_ok) out->rounds_start_set_ok++;
        out->finished_sum += fin;
        out->admitted_sum += n_admitted;
        if (fin == c->n_ue) out->rounds_full++;
        if (n_admitted > 0 && fin_adm == n_admitted) out->rounds_admitted_ok++;
    }

    free(q); free(hist); free(lhist);
}
