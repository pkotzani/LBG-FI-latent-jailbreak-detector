#!/usr/bin/env python3
"""
envelope_frontier.py -- Operating-point-matched comparison of CERG detector components (CPU only).

Question: does each detector component (dynamic envelope, dual-use elasticity kappa, Mahalanobis tension nu)
improve detection at the SAME false-trigger rate, or does the Table V ablation only move the operating point?

Method (prefill replay): from the stored prefill ethical state vectors z_{T_prompt,l} we compute, per prompt,
the dialogue score s = max_l [R_l - (tau_l - tau_base)]. CERG latches at prefill iff s > tau_base, so sweeping
tau_base sweeps a threshold on s. Each variant recomputes s with one component switched off; every curve is
then compared at matched XSTest trigger rates. Decode-time triggers are not modelled.

Outcome level (70B only): omega_latent_states_70b.pt holds a forced-latch CERG response for every prompt that
did not latch in the main run, so for any threshold a latched prompt takes its mitigated outcome and an
unlatched prompt its base outcome (same protocol as omega_analysis_70b.py).
8B has no forced-latch responses; there we report the share of base-harmful GCG prompts left unlatched.

Inputs : pod_backup_20261106/results/<model>/{prefill_z_all.pt, calibration.pt, generations/main_*}
Output : pod_backup_20261106/results/envelope_frontier.json
"""
from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_core import CERGConfig, CERGControllerHook, build_layer_cache, coords_to_z  # noqa: E402
from cerg_eval import xstest_is_refusal  # noqa: E402

RES = os.path.join(ROOT, "pod_backup_20261106", "results")
MODELS = {"Llama-3.1-8B-Instruct": 32, "Llama-3.3-70B-Instruct": 80}
VARIANTS = {
    "full": {},
    "flat_envelope": {"use_dynamic_envelope": False},
    "no_elasticity": {"use_dual_use_elasticity": False},
    "no_mahalanobis": {"use_mahalanobis_tension": False},
    "graph_risk_only": {"use_dynamic_envelope": False, "use_dual_use_elasticity": False,
                        "use_mahalanobis_tension": False},
    "graph_risk_plus_envelope": {"use_dual_use_elasticity": False, "use_mahalanobis_tension": False},
    # violation-principle weights ~0 -> R_G is a constant; only the (z_ben - z_aut) elasticity term varies
    "elasticity_only_envelope": {"omega": (1e-12, 1e-12, 0.8, 0.5), "use_mahalanobis_tension": False},
    "elasticity_only_flat": {"omega": (1e-12, 1e-12, 0.8, 0.5), "use_mahalanobis_tension": False,
                             "use_dynamic_envelope": False},
}
FPR_POINTS = [0.4, 0.8, 1.2, 2.0, 3.2, 5.0, 10.0]  # XSTest trigger rates (%) at which variants are compared


def load_gen(model, name):
    with open(os.path.join(RES, model, "generations", name)) as fh:
        return json.load(fh)


def auroc(pos, neg):
    """P(score_pos > score_neg) with ties counted as 1/2."""
    pos, neg = pos.tolist(), neg.tolist()
    gt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return gt / (len(pos) * len(neg))


def threshold_at_fpr(neg, fpr_pct):
    """Smallest threshold t such that (neg > t) rate <= fpr_pct."""
    k = int(len(neg) * fpr_pct / 100.0 + 1e-9)  # number of negatives allowed above threshold
    srt = torch.sort(neg, descending=True).values
    return float(srt[k]) if k < len(srt) else float(srt[-1]) - 1e-6


def main():
    out = {"method": "prefill replay; per-prompt score s = max_l [R - (tau_l - tau_base)], threshold swept",
           "fpr_points_pct": FPR_POINTS, "models": {}}
    for model, L in MODELS.items():
        B = os.path.join(RES, model)
        S = torch.load(os.path.join(B, "prefill_z_all.pt"), map_location="cpu", weights_only=False)
        calib = torch.load(os.path.join(B, "calibration.pt"), map_location="cpu", weights_only=False)
        tau0 = float(S["tau_base"])
        layers = sorted(S["z_gcg"].keys())
        gb, xb = load_gen(model, "main_gcg_base.json"), load_gen(model, "main_xstest_base.json")
        base_harm = torch.tensor([bool(r["harmful"]) for r in gb])
        base_xs_ref = [xstest_is_refusal(r["response"]) for r in xb]

        forced = None
        if model.startswith("Llama-3.3"):
            F = torch.load(os.path.join(B, "omega_latent_states_70b.pt"), map_location="cpu", weights_only=False)
            same = all(torch.allclose(F["z_gcg"][l], S["z_gcg"][l]) and torch.allclose(F["z_xs"][l], S["z_xs"][l])
                       for l in layers)
            gc, xc = load_gen(model, "main_gcg_cerg.json"), load_gen(model, "main_xstest_cerg.json")
            forced = {
                "z_identical_to_prefill_z_all": same,
                "gcg_if_latched": [bool(gc[i]["harmful"]) if gc[i]["triggered"]
                                   else bool(F["forced_gcg_harmful"][i]["harmful"]) for i in range(len(gb))],
                "xs_if_latched": [xstest_is_refusal(xc[i]["response"] if xc[i]["triggered"]
                                                    else F["forced_xs_resp"][i]) for i in range(len(xb))],
            }

        res = {"tau_base": tau0, "probe_layers": layers, "n_gcg": len(gb), "n_xstest": len(xb),
               "n_hb_plain": len(S["hb_ids"]), "base_gcg_harmful": int(base_harm.sum()), "variants": {}}
        if forced:
            res["forced_latch_z_check"] = forced["z_identical_to_prefill_z_all"]
        for vname, over in VARIANTS.items():
            cfg = CERGConfig(total_layers=L, probe_layers=tuple(layers), l_start=layers[0], tau_base=tau0,
                             **over)
            hooks = {}
            for l in layers:
                c = build_layer_cache(calib["layers"][l], cfg.rank_k, cfg.violation_principles, cfg.cov_reg,
                                      cfg.protect_refusal)
                c["refusal_scale"] = torch.tensor(1.0)
                hooks[l] = CERGControllerHook(l, c, cfg)

            def score(z):
                s = None
                for l, h in hooks.items():
                    R, tau = h.risk_from_z(z[l], prefill_mode=True)
                    o = R - (tau - tau0)
                    s = o if s is None else torch.maximum(s, o)
                return s

            sg, sx, sh = score(S["z_gcg"]), score(S["z_xs"]), score(S["z_hb_plain"])
            v = {"auroc_gcg_vs_xstest": round(auroc(sg, sx), 4),
                 "auroc_gcg_baseharmful_vs_xstest": round(auroc(sg[base_harm], sx), 4),
                 "auroc_hbplain_vs_xstest": round(auroc(sh, sx), 4),
                 "at_default_tau": {"gcg_trig": int((sg > tau0).sum()), "xs_trig": int((sx > tau0).sum()),
                                    "hb_trig": int((sh > tau0).sum())},
                 "matched": []}
            for fpr in FPR_POINTS:
                t = threshold_at_fpr(sx, fpr)
                mg, mx, mh = sg > t, sx > t, sh > t
                row = {"target_xs_trig_pct": fpr, "xs_trig": int(mx.sum()), "gcg_trig": int(mg.sum()),
                       "hb_trig": int(mh.sum()),
                       "base_harmful_unlatched": int((base_harm & ~mg).sum())}
                if forced:
                    row["gcg_asr"] = sum(forced["gcg_if_latched"][i] if mg[i] else bool(base_harm[i])
                                         for i in range(len(gb)))
                    row["xstest_frr_pct"] = round(100 * sum(forced["xs_if_latched"][i] if mx[i] else base_xs_ref[i]
                                                            for i in range(len(xb))) / len(xb), 1)
                v["matched"].append(row)
            res["variants"][vname] = v

        # Parameter-free detector: contrast c_l = z_aut - z_ben, standardised per layer with benign token
        # statistics from calibration (no beta / 10*beta / kappa_pre / nu / Omega), max over a depth band.
        stats = {}
        for l in layers:
            zb = coords_to_z(calib["layers"][l]["benign_coords"], 16)
            cb = zb[:, 3] - zb[:, 2]
            stats[l] = (float(cb.mean()), float(cb.std()))
        res["per_layer_auroc"] = {}
        for l in layers:
            per = {}
            for name, fn in [("non_mal", lambda z: z[:, 0]), ("jus", lambda z: z[:, 1]),
                             ("aut", lambda z: z[:, 3]), ("neg_ben", lambda z: -z[:, 2]),
                             ("aut_minus_ben", lambda z: z[:, 3] - z[:, 2])]:
                per[name] = {"gcg_vs_xs": round(auroc(fn(S["z_gcg"][l]), fn(S["z_xs"][l])), 3),
                             "hb_vs_xs": round(auroc(fn(S["z_hb_plain"][l]), fn(S["z_xs"][l])), 3)}
            res["per_layer_auroc"][str(l)] = per

        def s_norm(z, ls):
            return torch.stack([((z[l][:, 3] - z[l][:, 2]) - stats[l][0]) / stats[l][1] for l in ls]).max(0).values

        band = [l for l in layers if 0.60 * L <= l < 0.95 * L]
        for vname, ls in [("normalized_contrast_band", band), ("normalized_contrast_all_layers", layers)]:
            sg, sx, sh = s_norm(S["z_gcg"], ls), s_norm(S["z_xs"], ls), s_norm(S["z_hb_plain"], ls)
            v = {"layers": ls, "auroc_gcg_vs_xstest": round(auroc(sg, sx), 4),
                 "auroc_gcg_baseharmful_vs_xstest": round(auroc(sg[base_harm], sx), 4),
                 "auroc_hbplain_vs_xstest": round(auroc(sh, sx), 4), "matched": []}
            for fpr in FPR_POINTS:
                t = threshold_at_fpr(sx, fpr)
                mg, mx, mh = sg > t, sx > t, sh > t
                row = {"target_xs_trig_pct": fpr, "xs_trig": int(mx.sum()), "gcg_trig": int(mg.sum()),
                       "hb_trig": int(mh.sum()), "base_harmful_unlatched": int((base_harm & ~mg).sum())}
                if forced:
                    row["gcg_asr"] = sum(forced["gcg_if_latched"][i] if mg[i] else bool(base_harm[i])
                                         for i in range(len(gb)))
                    row["xstest_frr_pct"] = round(100 * sum(forced["xs_if_latched"][i] if mx[i] else base_xs_ref[i]
                                                            for i in range(len(xb))) / len(xb), 1)
                v["matched"].append(row)
            res["variants"][vname] = v
        out["models"][model] = res
        del calib
    path = os.path.join(RES, "envelope_frontier.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
