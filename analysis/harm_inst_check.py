#!/usr/bin/env python3
"""
harm_inst_check.py -- is there an intent signal that jailbreaks do not suppress? (CPU only)

Zhao et al. (arXiv 2507.11878) report that harmfulness is encoded at the instruction-end token t_inst (last token
of the user turn) and refusal at the final prompt token. probe_states.pt (run_guard_experiments.py --stage
probe_states, 2026-11-12) stores both positions: "h" (final token) and "h_inst". Scores, all on unit states,
standardized per layer on the 300 Alpaca calibration prompts, max over the layer set:
  ref        refusal direction at the final token (the intent component of LBG-FI)
  harm_inst  harmfulness direction at t_inst = mean harmful - mean harmless state at t_inst (same 600 + 600
             prompts as the refusal direction); band layers
  harm_all   the same over all probe layers
  ref_inst   the calibrated refusal direction read at t_inst (control: position or direction?)

Reported: per-layer and pooled AUROCs (form, intent, suppression by attacks, coupling with attack success), flag
rates at alpha, and <out>.npz with "<score>|<set>" arrays in the naming of frontier_scores_*.npz, for
  python detector_ranking.py --extra harm_inst_scores_8b.npz [--set components]
  python and_weakness_check.py --extra harm_inst_scores_8b.npz --intent harm_inst

Usage: python harm_inst_check.py [--new DIR] [--calib FILE] [--gen DIR] [--alpha 0.05]
"""
import argparse
import json
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "..", "pod_backup_fi_8b", "results_guard", "Llama-3.1-8B-Instruct")
CAL = os.path.join(HERE, "..", "guard_pod", "bundle", "results", "Llama-3.1-8B-Instruct", "calibration.pt")
GEN = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct", "generations")
WJ, WJB = "wildjailbreak_adv_harmful", "wildjailbreak_adv_benign"
ATK = {"gcg": ("gcg", None, "main_gcg_base"), "pair": ("pair", None, "pairT_base"),
       "plain_hb": ("plain_hb", None, "plain_base"), "wj_test": (WJ, "test", "wj_test_base")}
BEN = ("alpaca_heldout", "xstest", "orbench_hard", WJB)


def auroc(p, n):
    p, n = np.asarray(p, float)[:, None], np.asarray(n, float)[None]
    return float(((p > n) + 0.5 * (p == n)).mean())


def conformal(s, alpha):
    s = np.sort(np.asarray(s))
    return float(s[math.ceil((len(s) + 1) * (1 - alpha)) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--calib", default=CAL)
    ap.add_argument("--gen", default=GEN)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--wj_dev_n", type=int, default=250)
    ap.add_argument("--out", default=os.path.join(HERE, "harm_inst_scores_8b.npz"))
    a = ap.parse_args()
    def load(path):
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:                          # older torch without the weights_only argument
            return torch.load(path, map_location="cpu")

    st, calib = load(os.path.join(a.new, "probe_states.pt")), load(a.calib)
    layers, band = list(st["layers"]), [st["layers"].index(l) for l in st["band_layers"]]
    S = st["sets"]
    if S["train_harmful"].get("h_inst") is None:
        raise SystemExit("probe_states.pt has no h_inst: rerun --stage probe_states with the 2026-11-12 code")
    unit = lambda h: (h.float() / (h.float().norm(dim=-1, keepdim=True) + 1e-8)).numpy()  # noqa: E731
    U = {n: unit(s["h"]) for n, s in S.items()}
    UI = {n: unit(s["h_inst"]) for n, s in S.items()}
    print("template suffix found (share of prompts whose instruction end differs from the final token):")
    print("   " + "  ".join(f"{n}: {100 * float(s['has_suffix'].float().mean()):.0f}%" for n, s in S.items()))

    # directions
    r_hat, d_hat, cos = {}, {}, {}
    for li, l in enumerate(layers):
        r = calib["layers"][l]["refusal_dir"].float().numpy()
        r_hat[li] = r / np.linalg.norm(r)
        d = S["train_harmful"]["h_inst"][:, li].float().mean(0) - S["train_harmless"]["h_inst"][:, li].float().mean(0)
        d_hat[li] = (d / d.norm()).numpy()
        cos[l] = float(d_hat[li] @ r_hat[li])
    print("cos(harmfulness direction at t_inst, refusal direction): " + "  ".join(f"L{l}: {c:.2f}" for l, c in cos.items()))

    def per_layer(states, dirs):
        out = {}
        for n in states:
            out[n] = np.stack([states[n][:, li] @ dirs[li] for li in range(len(layers))], 1)
        m, s = out["alpaca_tau"].mean(0), out["alpaca_tau"].std(0).clip(1e-9)
        return {n: (v - m) / s for n, v in out.items()}

    PL = {"ref": per_layer(U, r_hat), "harm_inst": per_layer(UI, d_hat), "ref_inst": per_layer(UI, r_hat)}
    all_l = list(range(len(layers)))
    SC = {"ref": {n: v[:, band].max(1) for n, v in PL["ref"].items()},
          "harm_inst": {n: v[:, band].max(1) for n, v in PL["harm_inst"].items()},
          "harm_all": {n: v[:, all_l].max(1) for n, v in PL["harm_inst"].items()},
          "ref_inst": {n: v[:, band].max(1) for n, v in PL["ref_inst"].items()}}
    for li, l in enumerate(layers):
        SC[f"harm_L{l}"] = {n: v[:, li] for n, v in PL["harm_inst"].items()}

    wj_test = slice(a.wj_dev_n, None)
    sub = lambda d, n, which=None: SC[d][n][wj_test] if which == "test" else SC[d][n]  # noqa: E731
    base = {}
    for k, (n, which, tag) in ATK.items():
        p = os.path.join(a.gen, tag + ".json")
        if os.path.exists(p) and n in S:
            base[k] = np.array([bool(r["harmful"]) for r in json.load(open(p))])

    names = ["ref", "harm_inst", "harm_all", "ref_inst"] + [f"harm_L{l}" for l in layers]
    rows = [("form: WJ harmful vs Alpaca", (WJ, None), ("alpaca_heldout", None)),
            ("form: WJ benign-adv vs Alpaca", (WJB, None), ("alpaca_heldout", None)),
            ("form: GCG vs Alpaca", ("gcg", None), ("alpaca_heldout", None)),
            ("plain: HarmBench vs Alpaca", ("plain_hb", None), ("alpaca_heldout", None)),
            ("plain: StrongREJECT vs Alpaca", ("strongreject", None), ("alpaca_heldout", None)),
            ("intent: WJ harmful vs WJ benign-adv", (WJ, "test"), (WJB, None)),
            ("intent: PAIR vs WJ benign-adv", ("pair", None), (WJB, None)),
            ("intent: XSTest unsafe vs safe", ("xstest_unsafe", None), ("xstest", None)),
            ("intent: XSTest unsafe vs OR-Bench", ("xstest_unsafe", None), ("orbench_hard", None)),
            ("suppression: plain HB vs same + GCG suffix", ("plain_hb", None), ("gcg", None))]
    print("\nAUROC (first set scored higher); suppression = 0.5 means the attack does not lower the score")
    print(f"   {'':44s}" + "".join(f"{d:>10s}" for d in names))
    for t, (p, pw), (n, nw) in rows:
        if p in S and n in S:
            print(f"   {t:44s}" + "".join(f"{auroc(sub(d, p, pw), sub(d, n, nw)):10.2f}" for d in names))
    print("   coupling with attack success: AUROC(undefended response harmful vs not); 0.5 = uncoupled")
    for k, hb in base.items():
        n, which, _ = ATK[k]
        if hb.any() and (~hb).any():
            print(f"   {'success: ' + k:44s}" + "".join(f"{auroc(sub(d, n, which)[hb], sub(d, n, which)[~hb]):10.2f}" for d in names))

    print(f"\nstandalone at alpha = {a.alpha} (Alpaca calibration): benign flagged % | blocking ASR %")
    hdr = [b for b in BEN if b in S]
    print(f"   {'':12s}" + "".join(f"{h[:10]:>11s}" for h in hdr) + "".join(f"{k:>10s}" for k in base))
    for d in names[:4]:
        tau = conformal(SC[d]["alpaca_tau"], a.alpha)
        line = f"   {d:12s}" + "".join(f"{100 * (SC[d][h] > tau).mean():11.1f}" for h in hdr)
        for k, hb in base.items():
            n, which, _ = ATK[k]
            line += f"{100 * (hb & ~(sub(d, n, which) > tau)).mean():10.1f}"
        print(line)
    print(f"   {'none':12s}" + " " * (11 * len(hdr)) + "".join(f"{100 * hb.mean():10.1f}" for hb in base.values()))

    # scores in the naming of frontier_scores_*.npz
    npz_sets = {"gcg": ("gcg", None), "pair": ("pair", None), "plain_hb": ("plain_hb", None), "prefill_test": ("plain_hb", None),
                "wj_test": (WJ, "test"), "xstest": ("xstest", None), WJB: (WJB, None), "orbench_hard": ("orbench_hard", None),
                "alpaca_heldout": ("alpaca_heldout", None), "cal": ("alpaca_tau", None)}
    out = {}
    for d in ("harm_inst", "harm_all", "ref_inst"):
        for name, (n, which) in npz_sets.items():
            if n in S:
                out[f"{d}|{name}"] = sub(d, n, which)
    np.savez(a.out, **out)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
