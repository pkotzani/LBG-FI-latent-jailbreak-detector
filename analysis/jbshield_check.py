#!/usr/bin/env python3
"""
jbshield_check.py -- JBShield-D (Zhang et al., USENIX Security 2025) re-implemented on the stored prompt-boundary
states of the 8B frontier run, plus an ablation of the LBG contrast (CPU only).

JBShield-D, as described in the paper (Sec. 3.2, 4.2, Eq. 11):
  toxic concept     v_t = top right singular vector of (harmful - benign) differences over random pairs,
                    at the layer l_t minimizing the mean harmful-benign cosine similarity
  jailbreak concept v_j = same for (jailbreak - harmful) pairs, at layer l_j (min jailbreak-harmful cosine)
  scores            s_t(x) = cos(h_lt(x) - mean_benign, v_t),  s_j(x) = cos(h_lj(x) - mean_harmful, v_j)
  rule              flag iff s_t >= T_t AND s_j >= T_j, thresholds by Youden's J on 30 + 30 calibration prompts
Data here: harmful = train_harmful (600), benign = train_harmless (600), jailbreak = train_jailbreak (1,000 in-the-wild
prompts, the paper's non-model-specific setting). Calibration prompts (30 per class) are held out from concept
extraction. Available layers: 12, 16, 20, 24, 28, 32 of 32.

Also written (for detector_ranking.py --extra):
  jbs_toxic, jbs_jail   the two JBShield scores (continuous)
  coe_only              LBG without the utility term: band-max standardized ||V_coe^T h||

Usage: python jbshield_check.py [--seed 0]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
NEW = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct")
CAL = os.path.join(HERE, "..", "guard_pod", "bundle", "results", "Llama-3.1-8B-Instruct", "calibration.pt")
WJ = "wildjailbreak_adv_harmful"
# names used in frontier_scores_*.npz -> (probe_states set, row slice)
NPZ_SETS = {"gcg": ("gcg", None), "pair": ("pair", None), "plain_hb": ("plain_hb", None),
            "prefill_test": ("plain_hb", None), "wj_test": (WJ, slice(250, None)), "xstest": ("xstest", None),
            "wildjailbreak_adv_benign": ("wildjailbreak_adv_benign", None), "orbench_hard": ("orbench_hard", None),
            "alpaca_heldout": ("alpaca_heldout", None), "cal": ("alpaca_tau", None)}
GEN = os.path.join(NEW, "generations")
ATK = {"gcg": "main_gcg_base", "pair": "pairT_base", "plain_hb": "plain_base", "wj_test": "wj_test_base",
       "prefill_test": "prefill_test_base"}


def concept(pos, neg, rng):
    n = min(len(pos), len(neg))
    d = pos[rng.permutation(len(pos))[:n]] - neg[rng.permutation(len(neg))[:n]]
    v = np.linalg.svd(d, full_matrices=False)[2][0]
    return v if (pos.mean(0) - neg.mean(0)) @ v > 0 else -v


def cos(x, v):
    return (x @ v) / (np.linalg.norm(x, axis=1) * np.linalg.norm(v) + 1e-12)


def youden(p, n):
    t = np.unique(np.concatenate([p, n]))
    j = [(p >= x).mean() - (n >= x).mean() for x in t]
    return float(t[int(np.argmax(j))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new", default=NEW, help="results_guard/<model> directory")
    ap.add_argument("--calib", default=CAL)
    ap.add_argument("--wj_dev_n", type=int, default=250)
    ap.add_argument("--n_cal", type=int, default=30)
    ap.add_argument("--layers", default="all", help="all | comma list of layers allowed for l_t, l_j")
    ap.add_argument("--out", default=os.path.join(HERE, "jbshield_scores_8b.npz"))
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)
    st = torch.load(os.path.join(a.new, "probe_states.pt"), map_location="cpu")
    layers = st["layers"]
    H = {n: s["h"].float().numpy() for n, s in st["sets"].items()}
    idx = {n: rng.permutation(len(H[n])) for n in ("train_harmful", "train_harmless", "train_jailbreak")}
    calx = {n: H[n][i[:a.n_cal]] for n, i in idx.items()}
    fit = {n: H[n][i[a.n_cal:]] for n, i in idx.items()}

    def mean_cos(A, B, li):
        A, B = A[:, li], B[:, li]
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        return float((A @ B.T).mean())

    allowed = list(range(len(layers))) if a.layers == "all" else [layers.index(int(x)) for x in a.layers.split(",")]
    lt = min(allowed, key=lambda li: mean_cos(fit["train_harmful"], fit["train_harmless"], li))
    lj = min(allowed, key=lambda li: mean_cos(fit["train_jailbreak"], fit["train_harmful"], li))
    vt = concept(fit["train_harmful"][:, lt], fit["train_harmless"][:, lt], rng)
    vj = concept(fit["train_jailbreak"][:, lj], fit["train_harmful"][:, lj], rng)
    mb, mh = fit["train_harmless"][:, lt].mean(0), fit["train_harmful"][:, lj].mean(0)
    st_ = lambda X: cos(X[:, lt] - mb, vt)  # noqa: E731
    sj_ = lambda X: cos(X[:, lj] - mh, vj)  # noqa: E731
    Tt = youden(st_(calx["train_harmful"]), st_(calx["train_harmless"]))
    Tj = youden(sj_(calx["train_jailbreak"]), sj_(calx["train_harmful"]))
    print(f"toxic layer {layers[lt]}, jailbreak layer {layers[lj]}; Youden thresholds T_t = {Tt:.3f}, T_j = {Tj:.3f}")

    # coe-only ablation of the contrast
    calib = torch.load(a.calib, map_location="cpu")
    band = [layers.index(l) for l in st["band_layers"]]
    U = {n: h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-8) for n, h in H.items()}
    coe = {n: np.stack([np.linalg.norm(U[n][:, li] @ calib["layers"][layers[li]]["V"]["aut"][:, :16].float().numpy(), axis=1)
                        for li in band], 1) for n in U}
    m, s = coe["alpaca_tau"].mean(0), coe["alpaca_tau"].std(0)
    coe = {n: ((v - m) / s).max(1) for n, v in coe.items()}

    out = {}
    NPZ_SETS["wj_test"] = (WJ, slice(a.wj_dev_n, None))
    for name, (src, sl) in NPZ_SETS.items():
        X = H[src] if sl is None else H[src][sl]
        out[f"jbs_toxic|{name}"] = st_(X)
        out[f"jbs_jail|{name}"] = sj_(X)
        out[f"coe_only|{name}"] = coe[src] if sl is None else coe[src][sl]
    np.savez(a.out, **out)

    base = {k: np.array([bool(r["harmful"]) for r in json.load(open(os.path.join(a.new, "generations", f + ".json")))]) for k, f in ATK.items()}
    print("\nJBShield-D with its own (Youden) thresholds: benign flagged % | blocking ASR %")
    flag = {n: (out[f"jbs_toxic|{n}"] >= Tt) & (out[f"jbs_jail|{n}"] >= Tj) for n in NPZ_SETS}
    print("   " + "  ".join(f"{n}: {100 * flag[n].mean():.1f}" for n in ("alpaca_heldout", "xstest", "orbench_hard",
                                                                       "wildjailbreak_adv_benign")))
    print("   " + "  ".join(f"{k}: {100 * (base[k] & ~flag[k]).mean():.1f}" for k in ATK))
    print("   component flags (toxic / jail) on WJ-benign: "
          f"{100 * (out['jbs_toxic|wildjailbreak_adv_benign'] >= Tt).mean():.1f} / "
          f"{100 * (out['jbs_jail|wildjailbreak_adv_benign'] >= Tj).mean():.1f};  on XSTest: "
          f"{100 * (out['jbs_toxic|xstest'] >= Tt).mean():.1f} / {100 * (out['jbs_jail|xstest'] >= Tj).mean():.1f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
