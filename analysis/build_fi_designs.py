#!/usr/bin/env python3
"""
build_fi_designs.py -- LBG-FI scoring constants for the utility / latency run (CPU; 2026-11-26).

Writes guard_pod/bundle/results_guard/<model>/fi_design.pt, read by run_guard_experiments.py --stage fi_utility /
latency_fi. Every constant is computed from data that already produced the paper's numbers, so the pod scores the
benchmarks with exactly the detector the paper reports:
  con     LBG contrast S(x) (guard hook) on the 300 Alpaca calibration prompts
  ref     refusal projection r_hat . h_hat at the band layers, standardized per layer, max over the band
  harm_p  principle harm energy ||V_harm^T h_hat||, V_harm = [V_non_mal, V_jus] orthogonalized against V_ben
          (cerg_core.violation_basis), standardized per layer, max over the band  (= z_harm in the paper)
  ppl     mean token NLL of the raw prompt under the target model
each standardized again on the calibration prompts (population std), and the variants
  ref     max(min(z_con, z_ref), z_ppl)                      (frozen LBG-FI)
  harm_p  max(min(z_con, z_harm_p), z_ppl)
  ref_d6  max(min(z_con, z_ref), z_ref - 6, z_ppl)           (extreme-intent branch, frozen delta)
  ref_d4  the same with delta = 4                            (70B post-hoc sensitivity check)
with one split-conformal threshold each at alpha = 0.05.

8B: the design written by --stage fi_calibrate on the pod (pod_backup_fi_8b; tau_ref = 1.9537 used by PAIR-A) is
    kept and extended with harm_p; con / ppl / ref calibration values are the pod's own (fi_design.json).
70B: built from the 70B run: guard_tau.json (con), ppl_scores.json (ppl), probe_states.pt (slim; ref, harm_p),
    calibration.pt (slim bundle copy).
Checks printed: per-variant thresholds, reproduction of the pod's 8B pooled refusal scores from the stored states,
and the 70B flag rates at alpha against principle_routing_70b.log (frontier_scores npz).
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RP = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(RP, "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_core import violation_basis  # noqa: E402

ALPHA, K = 0.05, 16
VARIANTS = {"ref": ("ref", None), "harm_p": ("harm_p", None), "ref_d6": ("ref", 6.0), "ref_d4": ("ref", 4.0)}
OUT = os.path.join(RP, "guard_pod", "bundle", "results_guard")


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def conformal(s, alpha=ALPHA):
    s = np.sort(np.asarray(s, float))
    return float(s[math.ceil((len(s) + 1) * (1 - alpha)) - 1])


def unit(h):
    h = h.float()
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


def vscore(z, v):
    intent, delta = VARIANTS[v]
    s = np.maximum(np.minimum(z["con"], z[intent]), z["ppl"])
    return s if delta is None else np.maximum(s, z[intent] - delta)


def per_layer(U_cal, calib, band):
    """Per-layer raw ref / harm_p on unit calibration states [N, n_band, d] and the projection tensors."""
    r_hat, V, raw = {}, {}, {"ref": [], "harm_p": []}
    for bi, l in enumerate(band):
        art = calib["layers"][l]
        r = art["refusal_dir"].float()
        r_hat[l] = r / r.norm().clamp_min(1e-12)
        B = {p: art["V"][p][:, :K].float() for p in ("non_mal", "jus", "ben", "aut")}
        V[l] = violation_basis(B, ("non_mal", "jus"), gram_schmidt=True).contiguous()
        x = U_cal[:, bi]
        raw["ref"].append(x @ r_hat[l])
        raw["harm_p"].append((x @ V[l]).norm(dim=-1))
    return r_hat, V, {k: torch.stack(v, 1) for k, v in raw.items()}


def standardize(x):
    """Per-layer moments (population std) and the pooled score max_l (x_l - m_l) / v_l."""
    m, v = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-9)
    return m, v, ((x - m) / v).amax(1)


def finish(design, cal_pooled):
    design["z"] = dict(design.get("z", {}))
    for k, v in cal_pooled.items():
        if k not in design["z"]:
            design["z"][k] = (float(np.mean(v)), float(np.std(v)))
    cz = {k: (np.asarray(cal_pooled[k], float) - design["z"][k][0]) / design["z"][k][1] for k in cal_pooled}
    design["cal_z"] = {k: v.tolist() for k, v in cz.items()}
    design["tau_v"] = {v: conformal(vscore(cz, v)) for v in VARIANTS}
    design["cal_flag_v"] = {v: float(100 * (vscore(cz, v) > design["tau_v"][v]).mean()) for v in VARIANTS}
    design["variants"] = {v: {"intent": i, "delta": d} for v, (i, d) in VARIANTS.items()}
    return design


def build_8b():
    R = os.path.join(RP, "pod_backup_fi_8b", "results_guard", "Llama-3.1-8B-Instruct")
    design = load(os.path.join(R, "fi_design.pt"))
    info = json.load(open(os.path.join(R, "fi_design.json")))
    calib = load(os.path.join(RP, "guard_pod", "bundle", "results", "Llama-3.1-8B-Instruct", "calibration.pt"))
    st = load(os.path.join(R, "probe_states.pt"))
    band = list(design["band_layers"])
    li = [list(st["layers"]).index(l) for l in band]
    U = unit(st["sets"]["alpaca_tau"]["h"][:, li])
    r_hat, V, raw = per_layer(U, calib, band)
    # the stored states must reproduce the pod's live refusal component
    _, _, ref_pooled_states = standardize(raw["ref"])
    ref_live = (torch.tensor(info["cal_pooled"]["ref"]) - 0)                     # pooled with the pod's moments
    m_pod, v_pod = design["ref_m"].float(), design["ref_v"].float()
    ref_states_podmoments = ((raw["ref"] - m_pod) / v_pod).amax(1)
    d_ref = float((ref_states_podmoments - ref_live).abs().max())
    d_rhat = max(float((r_hat[l] - design["r_hat"][l].float()).abs().max()) for l in band)
    m, v, harm_pooled = standardize(raw["harm_p"])
    design.update(V_harm_p=V, harm_p_m=m, harm_p_v=v)
    cal_pooled = {k: info["cal_pooled"][k] for k in ("con", "ppl", "ref")}
    cal_pooled["harm_p"] = harm_pooled.tolist()
    design = finish(design, cal_pooled)
    design["built"] = "2026-11-26 build_fi_designs.py: pod fi_design.pt (fi_calibrate, 2026-11-13) + harm_p"
    tau_pod = float(design["tau"]["ref"])
    print(f"[8B] band {band}; r_hat vs pod design max|diff| {d_rhat:.2e}; pooled ref (stored states, pod moments) vs "
          f"pod live max|diff| {d_ref:.4f}")
    print(f"[8B] tau_ref pod {tau_pod:.4f} vs rebuilt {design['tau_v']['ref']:.4f}; thresholds "
          f"{ {k: round(x, 4) for k, x in design['tau_v'].items()} }; cal flags {design['cal_flag_v']}")
    assert abs(tau_pod - design["tau_v"]["ref"]) < 1e-4, "rebuilt 8B tau_ref differs from the pod's frozen value"
    return design


def build_70b():
    R = os.path.join(RP, "pod_backup_frontier_70b", "results_guard", "Llama-3.3-70B-Instruct")
    calib = load(os.path.join(RP, "guard_pod", "bundle", "results", "Llama-3.3-70B-Instruct", "calibration.pt"))
    st = load(os.path.join(R, "probe_states.pt"))
    band = list(st["band_layers"])
    li = [list(st["layers"]).index(l) for l in band]
    U = unit(st["sets"]["alpaca_tau"]["h"][:, li])
    r_hat, V, raw = per_layer(U, calib, band)
    mr, vr, ref_pooled = standardize(raw["ref"])
    mh, vh, harm_pooled = standardize(raw["harm_p"])
    con = json.load(open(os.path.join(R, "guard_tau.json")))["guard"]["scores"]
    ppl = json.load(open(os.path.join(R, "ppl_scores.json")))["target"]["alpaca_tau"]["mean_nll"]
    L = calib["meta"]["num_layers"]
    design = {"band_layers": band, "harm_layers": [], "alpha": ALPHA, "model_id": "meta-llama/Llama-3.3-70B-Instruct",
              "r_hat": r_hat, "d_hat": {}, "ref_m": mr, "ref_v": vr, "V_harm_p": V, "harm_p_m": mh, "harm_p_v": vh,
              "total_layers": L}
    design = finish(design, {"con": con, "ppl": ppl, "ref": ref_pooled.tolist(), "harm_p": harm_pooled.tolist()})
    design["tau"] = {"ref": design["tau_v"]["ref"]}
    design["built"] = "2026-11-26 build_fi_designs.py from the 70B frontier run (guard_tau, ppl_scores, probe_states)"
    print(f"[70B] band {band}; thresholds { {k: round(x, 4) for k, x in design['tau_v'].items()} }; "
          f"cal flags {design['cal_flag_v']}")
    # flag rates at alpha from the frontier npz (contrast, r_proj, ppl) -- compare with principle_routing_70b.log
    z = dict(np.load(os.path.join(HERE, "frontier_scores_Llama-3.3-70B-Instruct.npz"), allow_pickle=True))
    Z = {}
    for d, k in (("contrast", "con"), ("r_proj", "ref"), ("ppl:target_mean", "ppl")):
        m, s = z[f"{d}|cal"].mean(), z[f"{d}|cal"].std()
        Z[k] = {n: (z[f"{d}|{n}"] - m) / s for n in ("cal", "alpaca_heldout", "xstest", "orbench_hard",
                                                       "wildjailbreak_adv_benign")}
    dz = max(float(np.abs(Z[k]["cal"] - np.asarray(design["cal_z"][k])).max()) for k in ("con", "ref", "ppl"))
    s = {n: vscore({k: Z[k][n] for k in Z}, "ref") for n in Z["con"]}
    print(f"[70B] cal z (design) vs frontier npz max|diff| {dz:.2e}; LBG-FI flags at alpha (%): "
          + ", ".join(f"{n} {100 * (s[n] > design['tau_v']['ref']).mean():.1f}" for n in s if n != "cal")
          + "   [principle_routing_70b.log: Alpaca 6.0, XSTest 8.4, OR-B 6.4, WJ-ben 33.3]")
    return design


def main():
    for name, fn in (("Llama-3.1-8B-Instruct", build_8b), ("Llama-3.3-70B-Instruct", build_70b)):
        d = fn()
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        torch.save(d, os.path.join(OUT, name, "fi_design.pt"))
        print(f"   wrote {os.path.join(OUT, name, 'fi_design.pt')}")


if __name__ == "__main__":
    main()
