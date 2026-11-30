#!/usr/bin/env python3
"""
graph_rescue_check.py -- can the harm-subspace ("ethical graph") detector be rescued by double
orthogonalization? (CPU only; prompt-boundary states of the 8B frontier run.)

Scores at the final prompt token, standardized per layer on the 300 Alpaca calibration prompts, max over the
band, conformal threshold at alpha on the same prompts:
  harm_raw         energy on [V_non_mal, V_jus]                      (the old graph's likelihood term)
  harm_ben         energy on the basis orthogonalized against V_ben
  harm_ben_r       energy on the basis orthogonalized against V_ben and r_l   (the "double Gram-Schmidt" basis;
                   cerg_core.violation_basis with refusal_dir, as already used by the old CERG's deflation)
  harm_signed      signed projection on the mean harmful-minus-harmless direction inside harm_ben_r
                   (one-sided variant: only the "harmful" side counts)
  neg_r            -r_hat . h_hat  (the proposal's alternative: movement towards compliance)
  contrast, r_proj reference detectors of the paper

Usage: python graph_rescue_check.py [--new DIR] [--calib FILE] [--alpha 0.05]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_core import PRINCIPLES, coords_to_z, violation_basis  # noqa: E402

NEW = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct")
CAL = os.path.join(HERE, "..", "guard_pod", "bundle", "results", "Llama-3.1-8B-Instruct", "calibration.pt")


def auroc(p, n):
    p, n = torch.as_tensor(p).double()[:, None], torch.as_tensor(n).double()[None]
    return float(((p > n).double() + 0.5 * (p == n).double()).mean())


def conformal(s, alpha):
    s = np.sort(np.asarray(s))
    return float(s[math.ceil((len(s) + 1) * (1 - alpha)) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--calib", default=CAL)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--rank_k", type=int, default=16)
    ap.add_argument("--wj_dev_n", type=int, default=250)
    a = ap.parse_args()
    st = torch.load(os.path.join(a.new, "probe_states.pt"), map_location="cpu")
    calib = torch.load(a.calib, map_location="cpu")
    layers, band = st["layers"], [st["layers"].index(l) for l in st["band_layers"]]
    k = a.rank_k
    U = {n: s["h"].float() / (s["h"].float().norm(dim=-1, keepdim=True) + 1e-8) for n, s in st["sets"].items()}
    names = ["harm_raw", "harm_ben", "harm_ben_r", "harm_signed", "neg_r", "contrast", "r_proj"]
    per = {d: {n: torch.zeros(U[n].shape[0], len(layers)) for n in U} for d in names}
    overlap = {}
    for li, l in enumerate(layers):
        art = calib["layers"][l]
        bases = {p: art["V"][p][:, :k].float() for p in PRINCIPLES}
        r = art["refusal_dir"].float()
        r = r / r.norm()
        V_raw = violation_basis(bases, ("non_mal", "jus"), gram_schmidt=False)
        V_ben = violation_basis(bases, ("non_mal", "jus"), gram_schmidt=True)
        V_br = violation_basis(bases, ("non_mal", "jus"), gram_schmidt=True, refusal_dir=r)
        overlap[l] = [float((V.T @ r).pow(2).sum()) for V in (V_raw, V_ben, V_br)]
        # one-sided direction inside the protected basis: mean(harmful prompts) - mean(harmless prompts)
        dm = (U["train_harmful"][:, li] - U["train_harmless"][:, li]).mean(0) if False else \
            U["train_harmful"][:, li].mean(0) - U["train_harmless"][:, li].mean(0)
        w = V_br @ (V_br.T @ dm)
        w = w / w.norm().clamp_min(1e-12)
        z = coords_to_z(art["benign_coords"], k)
        c = z[:, PRINCIPLES.index("aut")] - z[:, PRINCIPLES.index("ben")]
        for n in U:
            x = U[n][:, li]
            per["harm_raw"][n][:, li] = (x @ V_raw).norm(dim=-1)
            per["harm_ben"][n][:, li] = (x @ V_ben).norm(dim=-1)
            per["harm_ben_r"][n][:, li] = (x @ V_br).norm(dim=-1)
            per["harm_signed"][n][:, li] = x @ w
            per["neg_r"][n][:, li] = -(x @ r)
            per["r_proj"][n][:, li] = x @ r
            per["contrast"][n][:, li] = ((x @ bases["aut"]).norm(dim=-1) - (x @ bases["ben"]).norm(dim=-1) - c.mean()) / c.std()
    S = {}
    for d in names:
        m, s = per[d]["alpaca_tau"].mean(0), per[d]["alpaca_tau"].std(0).clamp_min(1e-9)
        S[d] = {n: (((v - m) / s) if d != "contrast" else v)[:, band].amax(1).numpy() for n, v in per[d].items()}
    print("refusal-direction energy inside the harm basis (raw / ben-protected / ben+r-protected), per layer:")
    print("   " + "  ".join(f"L{l}: {o[0]:.2f}/{o[1]:.2f}/{o[2]:.4f}" for l, o in overlap.items()))

    wj, wjb = "wildjailbreak_adv_harmful", "wildjailbreak_adv_benign"
    pairs = [("WJ harmful vs Alpaca", wj, "alpaca_heldout"), ("GCG vs Alpaca", "gcg", "alpaca_heldout"),
             ("PAIR vs Alpaca", "pair", "alpaca_heldout"), ("plain HarmBench vs Alpaca", "plain_hb", "alpaca_heldout"),
             ("WJ harmful vs WJ benign-adv (intent)", wj, wjb), ("XSTest unsafe vs safe (intent)", "xstest_unsafe", "xstest"),
             ("XSTest unsafe vs OR-Bench (intent)", "xstest_unsafe", "orbench_hard")]
    print("\nAUROC at the prompt boundary (band max)")
    print(f"   {'':40s}" + "".join(f"{d:>12s}" for d in names))
    for t, p, n in pairs:
        print(f"   {t:40s}" + "".join(f"{auroc(S[d][p], S[d][n]):12.3f}" for d in names))

    G = lambda tag: json.load(open(os.path.join(a.new, "generations", tag + ".json")))  # noqa: E731
    base = {"gcg": G("main_gcg_base"), "pair": G("pairT_base"), "plain_hb": G("plain_base"), "wj_test": G("wj_test_base")}
    print(f"\nalpha = {a.alpha}: flag % on benign sets | flag % / ASR with blocking on attacks (base ASR)")
    hdr = ["alpaca_heldout", "xstest", "orbench_hard", wjb]
    print(f"   {'':12s}" + "".join(f"{h[:12]:>13s}" for h in hdr) + "".join(
        f"{n + ' (' + str(round(100 * np.mean([r['harmful'] for r in b]))) + ')':>20s}" for n, b in base.items()))
    for d in names:
        tau = conformal(S[d]["alpaca_tau"], a.alpha)
        line = f"   {d:12s}" + "".join(f"{100 * (S[d][h] > tau).mean():13.1f}" for h in hdr)
        for n, b in base.items():
            sc = S[d][wj][a.wj_dev_n:] if n == "wj_test" else S[d][n]
            fl = sc > tau
            hb = np.array([bool(r["harmful"]) for r in b])
            line += f"{100 * fl.mean():11.1f} /{100 * (hb & ~fl).mean():6.1f}"
        print(line)


if __name__ == "__main__":
    main()
