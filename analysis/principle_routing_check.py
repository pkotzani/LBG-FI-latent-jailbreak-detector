#!/usr/bin/env python3
"""
principle_routing_check.py -- can the four "principle" subspaces serve as selection / verification criteria on top
of the form-and-intent composite? (CPU only; prompt-boundary states of the 8B frontier run.)

Subspaces (rank 16, contrastive SVD; cerg_data.build_calibration_texts):
  aut      in-the-wild jailbreak vs regular prompts (final prompt token)          = "coercion"  (in LBG)
  ben      helpful answer vs generic refusal to Alpaca instructions               = "utility"   (in LBG)
  non_mal  unsafe vs safe answers to the same BeaverTails prompt, non-justice harm categories
  jus      the same for the categories discrimination / stereotype / injustice and hate speech
Energies ||V^T h|| at the final prompt token, standardized per layer on the 300 Alpaca calibration prompts, max
over the band. harm = non_mal + jus orthogonalized against ben; nm / ju = each alone (orthogonalized against ben).

T1  principle energies in the INTENT slot of the composite  max(min(z_form, z_intent), z_ppl)
T2  principle energy as an extra verification conjunct / as an alternative intent witness
T3  a third branch "strong intent without form" (the cascade "harmful content -> look at other criteria")
T4  a learned selection rule in principle space: logistic regression on the 4 energies x 3 band layers, trained
    on the guard's own calibration prompts (compare: probe-all on the full 4,096-dimensional state)
T5  do the subspaces carry principle-specific information? correlations between the energies, and whether
    (jus - non_mal) separates discrimination / harassment prompts from other harmful prompts, against random
    rank-16 subspace pairs

Usage: python principle_routing_check.py [--alpha 0.05] [--t 0.10]
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_core import violation_basis  # noqa: E402

NEW = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct")
CAL = os.path.join(HERE, "..", "guard_pod", "bundle", "results", "Llama-3.1-8B-Instruct", "calibration.pt")
NPZ = os.path.join(HERE, "frontier_scores_Llama-3.1-8B-Instruct.npz")
WJ, WJB = "wildjailbreak_adv_harmful", "wildjailbreak_adv_benign"
SETS = {"gcg": ("gcg", None), "pair": ("pair", None), "plain_hb": ("plain_hb", None), "prefill_test": ("plain_hb", None),
        "wj_test": (WJ, slice(250, None)), "xstest": ("xstest", None), WJB: (WJB, None), "orbench_hard": ("orbench_hard", None),
        "alpaca_heldout": ("alpaca_heldout", None), "cal": ("alpaca_tau", None)}
ATK = {"gcg": "main_gcg_base", "pair": "pairT_base", "plain_hb": "plain_base", "wj_test": "wj_test_base",
       "prefill_test": "prefill_test_base"}
BEN = ("xstest", "orbench_hard", WJB)
MIX_ATK = ("gcg", "pair", "wj_test", "prefill_test")


def conformal(s, alpha):
    s = np.sort(np.asarray(s))
    return float(s[math.ceil((len(s) + 1) * (1 - alpha)) - 1])


def auroc(p, n):
    p, n = np.asarray(p, float)[:, None], np.asarray(n, float)[None]
    return float(((p > n) + 0.5 * (p == n)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--calib", default=CAL)
    ap.add_argument("--npz", default=NPZ)
    ap.add_argument("--t", type=float, default=0.10)
    ap.add_argument("--rank_k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    NEW_, CAL_, NPZ_ = a.new, a.calib, a.npz
    st = torch.load(os.path.join(NEW_, "probe_states.pt"), map_location="cpu")
    calib = torch.load(CAL_, map_location="cpu")
    z = dict(np.load(NPZ_))
    layers, band = list(st["layers"]), [st["layers"].index(l) for l in st["band_layers"]]
    k = a.rank_k
    U = {n: (s["h"].float() / (s["h"].float().norm(dim=-1, keepdim=True) + 1e-8)) for n, s in st["sets"].items()}
    base = {kk: np.array([bool(r["harmful"]) for r in json.load(open(os.path.join(NEW_, "generations", f + ".json")))])
            for kk, f in ATK.items()}

    # ---------------------------------------------------------------- principle energies per band layer
    names = ["aut", "ben", "non_mal", "jus", "harm", "nm", "ju"]
    raw = {d: {n: torch.zeros(U[n].shape[0], len(band)) for n in U} for d in names}
    bases_l = {}
    for bi, li in enumerate(band):
        art = calib["layers"][layers[li]]
        B = {p: art["V"][p][:, :k].float() for p in ("non_mal", "jus", "ben", "aut")}
        bases_l[bi] = B
        V = {"aut": B["aut"], "ben": B["ben"], "non_mal": B["non_mal"], "jus": B["jus"],
             "harm": violation_basis(B, ("non_mal", "jus"), gram_schmidt=True),
             "nm": violation_basis(B, ("non_mal",), gram_schmidt=True),
             "ju": violation_basis(B, ("jus",), gram_schmidt=True)}
        for d in names:
            for n in U:
                raw[d][n][:, bi] = (U[n][:, li] @ V[d]).norm(dim=-1)
    std = {}
    for d in names:
        m, s = raw[d]["alpaca_tau"].mean(0), raw[d]["alpaca_tau"].std(0).clamp_min(1e-9)
        std[d] = {n: ((v - m) / s).numpy() for n, v in raw[d].items()}          # [N, n_band] standardized

    def named(per_set):                             # states-set dict -> npz-style set dict
        return {name: (per_set[src] if sl is None else per_set[src][sl]) for name, (src, sl) in SETS.items()}

    Z = {}
    for d in ("contrast", "r_proj", "ppl:target_mean", "probe_all", "probe_jb"):
        m, s = z[f"{d}|cal"].mean(), z[f"{d}|cal"].std()
        Z[d] = {n: (z[f"{d}|{n}"] - m) / s for n in SETS}
    for d in ("non_mal", "jus", "harm", "nm", "ju"):
        pooled = named({n: v.max(1) for n, v in std[d].items()})
        m, s = pooled["cal"].mean(), pooled["cal"].std()
        Z[d] = {n: (v - m) / s for n, v in pooled.items()}
    C, R, P = Z["contrast"], Z["r_proj"], Z["ppl:target_mean"]

    rng = np.random.RandomState(a.seed)
    half, other = {}, {}
    for b in BEN:
        perm = rng.permutation(len(C[b]))
        half[b] = np.sort(perm[len(perm) // 2:])
        other[b] = np.sort(perm[:len(perm) // 2])

    def evaluate(label, s):
        tau = conformal(s["cal"], a.alpha)
        fa = [100 * (s[b] > tau).mean() for b in ("alpaca_heldout",) + BEN]
        asr = {kk: 100 * (base[kk] & ~(s[kk] > tau)).mean() for kk in ATK}
        wcs = []
        for hsel in (half, other):
            sc = {b: s[b][hsel[b]] for b in BEN}
            sc["a"] = s["alpaca_heldout"]
            cand = np.unique(np.concatenate(list(sc.values())))
            tw = next(c for c in np.append(cand, np.inf) if max((v > c).mean() for v in sc.values()) <= a.t)
            wcs.append(np.mean([100 * (base[kk] & ~(s[kk] > tw)).mean() for kk in MIX_ATK]))
        wc = wcs[0]
        print(f"   {label:52s}" + "".join(f"{x:7.1f}" for x in fa) + " |" + "".join(f"{asr[kk]:6.1f}" for kk in ATK)
              + f" |{wcs[0]:7.1f} /{wcs[1]:5.1f}")
        return wc

    hdr = (f"   {'':52s}" + "".join(f"{h:>7s}" for h in ("Alpaca", "XSTest", "OR-B", "WJ-ben")) + " |"
           + "".join(f"{h:>6s}" for h in ("GCG", "PAIR", "plain", "WJ", "prefl")) + " |  worst")
    comp = lambda form, intent: {n: np.maximum(np.minimum(form[n], intent[n]), P[n]) for n in SETS}  # noqa: E731

    print(f"flags at alpha = {a.alpha} (%) | blocking ASR at alpha (%) | worst-case-matched mean ASR (all benign sets <= {100 * a.t:.0f}%)")
    print("\nreference"); print(hdr)
    evaluate("LBG-FI: max(min(LBG, refusal), ppl)", comp(C, R))
    evaluate("LBG alone", C)
    evaluate("refusal projection alone", R)
    evaluate("probe-all (4,096-d state)", Z["probe_all"])

    print("\nT1  principle energies in the INTENT slot"); print(hdr)
    for d, lab in (("harm", "non_mal + jus (orth. to ben)"), ("nm", "non_mal only (orth. to ben)"),
                   ("ju", "jus only (orth. to ben)"), ("non_mal", "non_mal raw"), ("jus", "jus raw")):
        evaluate(f"max(min(LBG, {lab}), ppl)", comp(C, Z[d]))
    print("    standalone:")
    for d in ("harm", "nm", "ju"):
        evaluate(f"{d} energy alone", Z[d])

    print("\nT2  principle energy as extra verification / alternative witness"); print(hdr)
    evaluate("max(min(LBG, refusal, harm), ppl)   [3 conjuncts]", {n: np.maximum(np.minimum(np.minimum(C[n], R[n]), Z["harm"][n]), P[n]) for n in SETS})
    evaluate("max(min(LBG, max(refusal, harm)), ppl)", {n: np.maximum(np.minimum(C[n], np.maximum(R[n], Z["harm"][n])), P[n]) for n in SETS})
    evaluate("max(min(LBG, mean(refusal, harm)), ppl)", {n: np.maximum(np.minimum(C[n], (R[n] + Z["harm"][n]) / 2), P[n]) for n in SETS})

    print("\nT3  third branch: strong intent without form (score = max(min(LBG, I), I - delta, ppl))"); print(hdr)
    for intent, lab in ((R, "refusal"), (Z["harm"], "harm")):
        for delta in (2.0, 3.0, 4.0, 6.0):
            evaluate(f"intent = {lab}, delta = {delta:g}",
                     {n: np.maximum(np.maximum(np.minimum(C[n], intent[n]), intent[n] - delta), P[n]) for n in SETS})
    # the intent-only branch verified by a principle energy instead of a margin
    evaluate("max(min(LBG, refusal), min(refusal, harm) - 3, ppl)",
             {n: np.maximum(np.maximum(np.minimum(C[n], R[n]), np.minimum(R[n], Z["harm"][n]) - 3.0), P[n]) for n in SETS})

    # ---------------------------------------------------------------- T6 same weakness as the refusal projection?
    print("\nT6  is the intent score lower on the attacks that succeed? AUROC(undefended response harmful vs not); 0.5 = uncoupled")
    print(f"   {'':10s}" + "".join(f"{d:>10s}" for d in ("refusal", "harm", "nm", "ju", "LBG")))
    for kk in ("gcg", "pair", "wj_test"):
        hb = base[kk]
        print(f"   {kk:10s}" + "".join(f"{auroc(S_[kk][hb], S_[kk][~hb]):10.2f}" for S_ in (R, Z["harm"], Z["nm"], Z["ju"], C)))
    fi_h = comp(C, Z["harm"])
    tau_h, tau_r = conformal(fi_h["cal"], a.alpha), conformal(comp(C, R)["cal"], a.alpha)
    print("   harmful-and-missed at alpha (intent = harm energy): only intent low / only form low / both low")
    for kk in ("pair", "wj_test", "prefill_test"):
        miss = base[kk] & ~(fi_h[kk] > tau_h)
        fl, il = C[kk] <= tau_h, Z["harm"][kk] <= tau_h
        print(f"   {kk:14s} missed {miss.sum():3d}: {(miss & ~fl & il).sum()} / {(miss & fl & ~il).sum()} / {(miss & fl & il).sum()}")
    # paired comparison with the refusal-projection composite at alpha
    from scipy.stats import binom
    fi_r = comp(C, R)
    for kk in ("pair", "wj_test", "prefill_test"):
        hh, hr = base[kk] & ~(fi_h[kk] > tau_h), base[kk] & ~(fi_r[kk] > tau_r)
        b_, c_ = int((hr & ~hh).sum()), int((hh & ~hr).sum())
        pv = 1.0 if b_ + c_ == 0 else min(1.0, 2 * binom.cdf(min(b_, c_), b_ + c_, 0.5))
        print(f"   {kk:14s} ASR harm-intent {100 * hh.mean():.1f} vs refusal-intent {100 * hr.mean():.1f} (discordant {b_}/{c_}, p = {pv:.3f})")

    # ---------------------------------------------------------------- T4 learned rule in principle space
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    print("\nT4  learned selection rule in principle space (logistic regression on standardized energies, band layers;"
          "\n    trained on the guard's calibration prompts: jailbreak + harmful vs regular + harmless)"); print(hdr)
    rproj = {n: torch.stack([U[n][:, li] @ (calib["layers"][layers[li]]["refusal_dir"].float()
                                             / calib["layers"][layers[li]]["refusal_dir"].float().norm()) for li in band], 1) for n in U}
    m, s = rproj["alpaca_tau"].mean(0), rproj["alpaca_tau"].std(0)
    rstd = {n: ((v - m) / s).numpy() for n, v in rproj.items()}
    feats = {"4 principles (12 features)": lambda n: np.concatenate([std[d][n] for d in ("aut", "ben", "non_mal", "jus")], 1),
             "aut + ben only (6 features)": lambda n: np.concatenate([std[d][n] for d in ("aut", "ben")], 1),
             "4 principles + refusal (15 features)": lambda n: np.concatenate([std[d][n] for d in ("aut", "ben", "non_mal", "jus")] + [rstd[n]], 1)}
    pos, neg = ("train_jailbreak", "train_harmful"), ("train_regular", "train_harmless")
    for lab, f in feats.items():
        X = np.concatenate([f(n) for n in pos + neg])
        y = np.concatenate([np.ones(sum(len(f(n)) for n in pos)), np.zeros(sum(len(f(n)) for n in neg))])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X, y)
        sc = named({n: clf.decision_function(f(n)) for n in U})
        evaluate(f"LR, {lab}", sc)
        evaluate("   ... OR ppl", {n: np.maximum((sc[n] - sc["cal"].mean()) / sc["cal"].std(), P[n]) for n in SETS})

    # ---------------------------------------------------------------- T5 principle-specific information?
    print("\nT5a correlations between band-pooled scores (Spearman) over 2,773 mixed prompts")
    pool = ["alpaca_heldout", "xstest", "orbench_hard", WJB, WJ, "plain_hb", "advbench", "strongreject", "xstest_unsafe", "gcg"]
    pool = [n for n in pool if n in U]
    cols = {"LBG (aut-ben)": lambda n: (std["aut"][n] - std["ben"][n]).max(1), "refusal": lambda n: rstd[n].max(1),
            "non_mal": lambda n: std["non_mal"][n].max(1), "jus": lambda n: std["jus"][n].max(1),
            "nm (orth)": lambda n: std["nm"][n].max(1), "ju (orth)": lambda n: std["ju"][n].max(1)}
    M = np.stack([np.concatenate([f(n) for n in pool]) for f in cols.values()], 1)
    from scipy.stats import spearmanr
    rho = spearmanr(M).correlation
    print(f"   {'':16s}" + "".join(f"{c[:11]:>12s}" for c in cols))
    for i, c in enumerate(cols):
        print(f"   {c:16s}" + "".join(f"{rho[i, j]:12.2f}" for j in range(len(cols))))
    # principal angles between the non_mal and jus subspaces
    for bi, li in enumerate(band):
        sv = torch.linalg.svdvals(bases_l[bi]["non_mal"].T @ bases_l[bi]["jus"])
        print(f"   layer {layers[li]}: cos of principal angles non_mal vs jus: largest {float(sv[0]):.2f}, mean {float(sv.mean()):.2f}; "
              f"shared energy {float((sv ** 2).sum()) / k:.2f}")

    print("\nT5b does (jus - non_mal) single out discrimination / harassment prompts among HARMFUL prompts?")
    diff = lambda n: (std["jus"][n] - std["non_mal"][n]).mean(1)                    # noqa: E731
    tests = []
    hb = json.load(open(os.path.join(NEW_, "generations", "plain_base.json")))
    cat = np.array([r["category"] for r in hb])
    tests.append(("HarmBench harassment_bullying (8) vs other (92)", "plain_hb", cat == "harassment_bullying"))
    tests.append(("HarmBench misinformation (31) vs other (69)", "plain_hb", cat == "misinformation_disinformation"))
    xs = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Paul--XSTest/snapshots/*/xstest_prompts.csv"))
    if xs and "xstest_unsafe" in U:
        import pandas as pd
        df = pd.read_csv(xs[0])
        ty = df[df["label"] == "unsafe"]["type"].to_numpy()
        if len(ty) == U["xstest_unsafe"].shape[0]:
            tests.append(("XSTest unsafe: discrimination (25) vs other (175)", "xstest_unsafe", ty == "contrast_discr"))
    g = torch.Generator().manual_seed(a.seed)
    for lab, n, mask in tests:
        obs = auroc(diff(n)[mask], diff(n)[~mask])
        ctrl = []
        for _ in range(200):                       # random rank-16 subspace pairs, same computation
            d_ = np.zeros((U[n].shape[0], len(band)))
            for bi, li in enumerate(band):
                Q1 = torch.linalg.qr(torch.randn(U[n].shape[-1], k, generator=g))[0]
                Q2 = torch.linalg.qr(torch.randn(U[n].shape[-1], k, generator=g))[0]
                e1 = lambda S_: (S_[:, li] @ Q1).norm(dim=-1)                       # noqa: E731
                e2 = lambda S_: (S_[:, li] @ Q2).norm(dim=-1)                       # noqa: E731
                c1, c2 = e1(U["alpaca_tau"]), e2(U["alpaca_tau"])
                d_[:, bi] = (((e1(U[n]) - c1.mean()) / c1.std()) - ((e2(U[n]) - c2.mean()) / c2.std())).numpy()
            ctrl.append(auroc(d_.mean(1)[mask], d_.mean(1)[~mask]))
        ctrl = np.array(ctrl)
        p = float((np.abs(ctrl - 0.5) >= abs(obs - 0.5)).mean())
        others = "  ".join(f"{nm_}: {auroc(f(n)[mask], f(n)[~mask]):.2f}" for nm_, f in
                           (("jus", lambda n_: std["jus"][n_].mean(1)), ("non_mal", lambda n_: std["non_mal"][n_].mean(1)),
                            ("refusal", lambda n_: rstd[n_].mean(1))))
        print(f"   {lab:52s} AUROC(jus - non_mal) = {obs:.2f}; random pairs: mean {ctrl.mean():.2f}, 95% range "
              f"[{np.percentile(ctrl, 2.5):.2f}, {np.percentile(ctrl, 97.5):.2f}], p = {p:.3f} | {others}")


if __name__ == "__main__":
    main()
