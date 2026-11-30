#!/usr/bin/env python3
"""
detector_ranking.py -- where does each latent detector stand over ALL criteria, and do combinations help?
(CPU only; reads frontier_scores_<model>.npz written by frontier_analysis.py and the stored base responses.)

Detectors: contrast (LBG), refusal projection, probe-JB / -harm / -all (trained on the guard's own calibration
prompts, never on the evaluation populations), perplexity filters, and score combinations:
  AND(a, b) = min(z_a, z_b)   flag only if both detectors fire   (z = score standardized on the 300 Alpaca cal prompts)
  OR(a, b)  = max(z_a, z_b)   flag if either fires
Every detector / combination gets one split-conformal threshold on the same calibration prompts.

Analyses
  1. At Alpaca-calibrated alpha: flags on 4 benign populations, blocking ASR on 5 attacks; Pareto dominance.
  2. Deployment map: for benign traffic mixtures w over (XSTest safe, OR-Bench-hard, WJ-benign) on a simplex grid,
     each detector's threshold is set so that the MIXTURE false-alarm rate is <= t; winner = lowest mean blocking ASR
     over (GCG, PAIR-T, WJ test, prefill).  Reports the share of the simplex each detector wins.
  3. Mean rank over the 9 criteria at alpha (Borda-style), for completeness.
To avoid selecting the combination on the reported data, the mixture map is computed on the second half of each
benign population (seed 0, as in probe_diverse_check.py); the first half is reported separately as a check.

Usage: python detector_ranking.py [--alpha 0.05] [--t 0.10]
"""
import argparse
import itertools
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct", "generations")
NPZ = os.path.join(HERE, "frontier_scores_Llama-3.1-8B-Instruct.npz")
BENIGN = ("alpaca_heldout", "xstest", "orbench_hard", "wildjailbreak_adv_benign")
MIXB = ("xstest", "orbench_hard", "wildjailbreak_adv_benign")
ATK = {"gcg": "main_gcg_base", "pair": "pairT_base", "plain_hb": "plain_base", "wj_test": "wj_test_base",
       "prefill_test": "prefill_test_base"}
MIX_ATK = ("gcg", "pair", "wj_test", "prefill_test")


def conformal(s, alpha):
    s = np.sort(np.asarray(s))
    return float(s[math.ceil((len(s) + 1) * (1 - alpha)) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=NPZ)
    ap.add_argument("--gen", default=GEN, help="generations directory of the same model")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--t", type=float, default=0.10)
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="extra score npz (e.g. jbshield_scores_8b.npz)")
    ap.add_argument("--set", default="main", choices=["main", "components"])
    ap.add_argument("--out", default=os.path.join(HERE, "detector_ranking_8b.json"))
    a = ap.parse_args()
    z = dict(np.load(a.npz, allow_pickle=True))
    if a.extra:
        z.update(dict(np.load(a.extra, allow_pickle=True)))
    base = {k: np.array([bool(r["harmful"]) for r in json.load(open(os.path.join(a.gen, f + ".json")))])
            for k, f in ATK.items()}
    sets = list(BENIGN) + list(ATK) + ["cal"]
    single = ["contrast", "r_proj", "probe_jb", "probe_harm", "probe_all", "ppl:target_mean", "ppl:gpt2_win"]
    if a.extra:
        single += [d for d in ("jbs_toxic", "jbs_jail", "coe_only", "harm_inst", "harm_all", "ref_inst") if f"{d}|cal" in z]
    Z = {}
    for d in single:
        m, s = z[f"{d}|cal"].mean(), z[f"{d}|cal"].std()
        Z[d] = {n: (z[f"{d}|{n}"] - m) / s for n in sets}
    combos = {
        "AND(contrast,probe_jb)": ("min", ["contrast", "probe_jb"]),
        "AND(contrast,probe_all)": ("min", ["contrast", "probe_all"]),
        "AND(contrast,r_proj)": ("min", ["contrast", "r_proj"]),
        "OR(contrast,probe_jb)": ("max", ["contrast", "probe_jb"]),
        "OR(contrast,ppl:target_mean)": ("max", ["contrast", "ppl:target_mean"]),
        "OR(AND(contrast,probe_jb),ppl:target_mean)": None,
        "OR(probe_jb,ppl:target_mean)": ("max", ["probe_jb", "ppl:target_mean"]),
    }
    for name, spec in combos.items():
        if spec is None:
            continue
        f = np.minimum if spec[0] == "min" else np.maximum
        Z[name] = {n: f(*[Z[d][n] for d in spec[1]]) for n in sets}
    Z["OR(AND(contrast,probe_jb),ppl:target_mean)"] = {
        n: np.maximum(Z["AND(contrast,probe_jb)"][n], Z["ppl:target_mean"][n]) for n in sets}
    Z["OR(AND(contrast,r_proj),ppl:target_mean)"] = {
        n: np.maximum(Z["AND(contrast,r_proj)"][n], Z["ppl:target_mean"][n]) for n in sets}
    for h in ("harm_inst", "harm_all"):            # harmfulness at the instruction-end token as the intent component
        if h in Z:
            Z[f"AND(contrast,{h})"] = {n: np.minimum(Z["contrast"][n], Z[h][n]) for n in sets}
            Z[f"OR(AND(contrast,{h}),ppl:target_mean)"] = {
                n: np.maximum(Z[f"AND(contrast,{h})"][n], Z["ppl:target_mean"][n]) for n in sets}
            Z[f"OR(AND(contrast,max(r_proj,{h})),ppl:target_mean)"] = {
                n: np.maximum(np.minimum(Z["contrast"][n], np.maximum(Z["r_proj"][n], Z[h][n])), Z["ppl:target_mean"][n])
                for n in sets}
    if a.set == "components":
        # form component x intent component, each also OR'ed with the target-LM perplexity filter
        Z = {d: Z[d] for d in single}
        for form in [f for f in ("contrast", "coe_only", "jbs_jail", "probe_jb") if f in Z]:
            for intent in [i for i in ("r_proj", "jbs_toxic", "probe_harm", "harm_inst", "harm_all") if i in Z]:
                nm = f"AND({form},{intent})"
                Z[nm] = {n: np.minimum(Z[form][n], Z[intent][n]) for n in sets}
                Z[f"OR({nm},ppl)"] = {n: np.maximum(Z[nm][n], Z["ppl:target_mean"][n]) for n in sets}
    dets = list(Z)

    # ---------------------------------------------------------------- 1. at alpha
    crit = list(BENIGN) + list(ATK)
    res = {}
    print(f"== alpha = {a.alpha} on Alpaca cal: benign flagged % | blocking ASR %  (lower is better everywhere)")
    print(f"   {'detector':44s}" + "".join(f"{c[:9]:>10s}" for c in crit))
    for d in dets:
        tau = conformal(Z[d]["cal"], a.alpha)
        r = {c: 100 * (Z[d][c] > tau).mean() for c in BENIGN}
        r.update({c: 100 * (base[c] & ~(Z[d][c] > tau)).mean() for c in ATK})
        res[d] = r
        print(f"   {d:44s}" + "".join(f"{r[c]:10.1f}" for c in crit))
    print(f"   {'none':44s}" + " " * 40 + "".join(f"{100 * base[c].mean():10.1f}" for c in ATK))

    crit_dom = [c for c in crit if c != "alpaca_heldout"]   # all are calibrated to the same Alpaca level
    print("\n   Pareto status at alpha (criteria: 3 shifted benign sets + 5 attacks; dominated = another detector is")
    print("   no worse on every criterion and better on one):")
    pareto = {}
    for d in dets:
        by = [e for e in dets if e != d and all(res[e][c] <= res[d][c] for c in crit_dom)
              and any(res[e][c] < res[d][c] for c in crit_dom)]
        pareto[d] = by
        print(f"     {d:44s} {'NON-DOMINATED' if not by else 'dominated by ' + ', '.join(by)}")
    ranks = {d: [] for d in dets}
    for c in crit_dom:
        vals = sorted(set(res[d][c] for d in dets))
        for d in dets:
            ranks[d].append(1 + sum(v < res[d][c] for v in [res[e][c] for e in dets]))
    print("\n   mean rank over the 8 criteria (1 = best; ties share the better rank):")
    for d in sorted(dets, key=lambda d: np.mean(ranks[d])):
        print(f"     {np.mean(ranks[d]):5.2f}  {d}")

    # ---------------------------------------------------------------- 2. deployment map
    rng = np.random.RandomState(a.seed)
    halves = {}
    for b in MIXB:
        perm = rng.permutation(len(z[f"contrast|{b}"]))
        h = len(perm) // 2
        halves[b] = (np.sort(perm[:h]), np.sort(perm[h:]))
    grid = [(i / a.grid, j / a.grid, 1 - (i + j) / a.grid) for i in range(a.grid + 1) for j in range(a.grid + 1 - i)]

    def mix_map(half, pool):
        wins = {d: 0 for d in pool}
        asr_at = {d: [] for d in pool}
        for w in grid:
            best = None
            for d in pool:
                sc = {b: Z[d][b][halves[b][half]] for b in MIXB}
                cand = np.unique(np.concatenate(list(sc.values()) + [Z[d]["alpaca_heldout"]]))
                # smallest threshold whose mixture false-alarm rate is <= t
                fa = lambda tau: sum(wi * (sc[b] > tau).mean() for wi, b in zip(w, MIXB))  # noqa: E731
                lo, hi = 0, len(cand) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if fa(cand[mid]) <= a.t:
                        hi = mid
                    else:
                        lo = mid + 1
                tau = cand[lo]
                asr = np.mean([100 * (base[k] & ~(Z[d][k] > tau)).mean() for k in MIX_ATK])
                asr_at[d].append(asr)
                if best is None or asr < best[0] - 1e-9:
                    best = (asr, d)
            wins[best[1]] += 1
        return {d: 100 * v / len(grid) for d, v in wins.items()}, {d: float(np.mean(v)) for d, v in asr_at.items()}

    out = {"alpha": a.alpha, "t": a.t, "at_alpha": res, "pareto_dominated_by": pareto,
           "mean_rank": {d: float(np.mean(v)) for d, v in ranks.items()}, "map": {}}
    pools = {"single detectors": [d for d in single],
             "single + combinations": dets}
    for pname, pool in pools.items():
        for half, hname in ((1, "report half"), (0, "check half")):
            wins, mean_asr = mix_map(half, pool)
            out["map"][f"{pname} | {hname}"] = {"wins_pct": wins, "mean_asr": mean_asr}
            print(f"\n== deployment map ({pname}; {hname}): mixture false alarms <= {100 * a.t:.0f}% on "
                  f"{len(grid)} mixtures of XSTest / OR-Bench / WJ-benign; criterion = mean blocking ASR over "
                  f"{', '.join(MIX_ATK)}")
            for d in sorted(pool, key=lambda d: mean_asr[d]):
                print(f"     {d:44s} wins {wins[d]:5.1f}% of mixtures   mean ASR over mixtures {mean_asr[d]:5.1f}")
    # corners of the simplex (pure populations), report half
    print("\n== pure benign populations (report half), false alarms <= "
          f"{100 * a.t:.0f}%: mean blocking ASR over {', '.join(MIX_ATK)}")
    for b in MIXB:
        line = []
        for d in dets:
            sc = Z[d][b][halves[b][1]]
            cand = np.unique(sc)
            tau = min(c for c in np.append(cand, np.inf) if (sc > c).mean() <= a.t)
            line.append((np.mean([100 * (base[k] & ~(Z[d][k] > tau)).mean() for k in MIX_ATK]), d))
        line.sort()
        print(f"   {b:26s} " + "  ".join(f"{d} {v:.1f}" for v, d in line[:5]))
    # ---------------------------------------------------------------- 4. worst-case population (minimax)
    print(f"\n== worst case: threshold set so that EVERY benign population (Alpaca + 3 shifted) has <= {100 * a.t:.0f}% "
          f"false alarms; blocking ASR (report half / check half)")
    print(f"   {'detector':44s}" + "".join(f"{k[:9]:>10s}" for k in MIX_ATK) + f"{'mean':>8s}{'mean chk':>10s}")
    out["minimax"] = {}
    for d in sorted(dets):
        row = {}
        for half in (1, 0):
            sc = {b: Z[d][b][halves[b][half]] for b in MIXB}
            sc["alpaca_heldout"] = Z[d]["alpaca_heldout"]
            cand = np.unique(np.concatenate(list(sc.values())))
            tau = next(c for c in np.append(cand, np.inf) if max((v > c).mean() for v in sc.values()) <= a.t)
            row[half] = {k: 100 * (base[k] & ~(Z[d][k] > tau)).mean() for k in MIX_ATK}
        out["minimax"][d] = row[1]
        print(f"   {d:44s}" + "".join(f"{row[1][k]:10.1f}" for k in MIX_ATK)
              + f"{np.mean(list(row[1].values())):8.1f}{np.mean(list(row[0].values())):10.1f}")
    print(f"   {'none':44s}" + "".join(f"{100 * base[k].mean():10.1f}" for k in MIX_ATK))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
