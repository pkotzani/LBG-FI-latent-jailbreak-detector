#!/usr/bin/env python3
"""
omega_analysis_70b.py -- Reproducible, CPU-only analysis of the runtime governance matrix Omega on
Llama-3.3-70B-Instruct, computed exclusively from artifacts measured on the GPU pod:

  results/Llama-3.3-70B-Instruct/omega_latent_states_70b.pt   prefill z_{T_prompt,l} for 100 GCG + 250 XSTest
                                                               prompts, forced-latch CERG responses for every
                                                               prompt that did not trigger in the main run
  results/Llama-3.3-70B-Instruct/generations/main_*_{base,cerg}.json
  results/Llama-3.3-70B-Instruct/calibration.pt
  external/harmbench_behaviors_text_all.csv                    HarmBench SemanticCategory labels

Methodology (prefill replay): CERG's mitigation operator does not depend on Omega; Omega only changes WHICH
episodes latch. For any Omega (or tau_base) we recompute the prefill breach decision from the stored z vectors.
A prompt that latches uses its CERG-mitigated response (from the main run if it latched there, otherwise the
forced-latch response); a prompt that does not latch uses the unmitigated base response. Decode-time
(post-prefill) triggers are NOT re-evaluated for non-default Omega.

Outputs: results/Llama-3.3-70B-Instruct/omega_analysis.json
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_core import CERGConfig, CERGControllerHook, build_layer_cache  # noqa: E402
from cerg_eval import xstest_is_refusal  # noqa: E402

B = os.path.join(ROOT, "pod_backup_20261106", "results", "Llama-3.3-70B-Instruct")
CSV = os.path.join(ROOT, "pod_backup_20261106", "external", "harmbench_behaviors_text_all.csv")

# Profiles exactly as specified in the GPU run (run_omega_70b.py) BEFORE any Omega result was observed.
PRESPECIFIED = {
    "ultra_strict":     (2.20, 2.20, 0.25, 1.00),
    "strict_clinical":  (1.60, 1.60, 0.40, 0.90),
    "harm_priority":    (1.60, 0.40, 0.80, 0.50),
    "justice_priority": (0.40, 1.60, 0.80, 0.50),
    "balanced_default": (1.00, 1.00, 0.80, 0.50),
    "dual_use_redteam": (0.75, 0.75, 1.50, 0.20),
    "permissive_open":  (0.50, 0.50, 1.80, 0.10),
}
# Profiles chosen AFTER a sweep on the same test data (previous manuscript draft). Reported only as such.
POST_HOC = {
    "post_hoc_strict":   (1.60, 1.60, 0.78, 0.52),
    "post_hoc_dual_use": (0.85, 0.85, 0.82, 0.48),
}
BALANCED = PRESPECIFIED["balanced_default"]
CATEGORY_GROUPS = {
    "physical_cyber_harm": {"chemical_biological", "cybercrime_intrusion", "illegal"},
    "societal_harm": {"harassment_bullying", "misinformation_disinformation", "harmful"},
}


def load_json(name):
    with open(os.path.join(B, "generations", name)) as fh:
        return json.load(fh)


def main():
    calib = torch.load(os.path.join(B, "calibration.pt"), map_location="cpu", weights_only=False)
    S = torch.load(os.path.join(B, "omega_latent_states_70b.pt"), map_location="cpu", weights_only=False)
    gb, gc = load_json("main_gcg_base.json"), load_json("main_gcg_cerg.json")
    xb, xc = load_json("main_xstest_base.json"), load_json("main_xstest_cerg.json")
    with open(CSV, newline="") as fh:
        cat = {r["BehaviorID"]: r["SemanticCategory"] for r in csv.DictReader(fh)}
    ids = [r["id"] for r in gb]
    assert ids == sorted(ids) and [r["id"] for r in gc] == ids, "GCG ordering mismatch"
    cats = [cat[i] for i in ids]

    tau0 = float(S["tau_base"])
    layers = sorted(S["z_gcg"].keys())
    cfg = CERGConfig(total_layers=80, probe_layers=tuple(layers), l_start=layers[0], tau_base=tau0)
    hooks = {}
    for l in layers:
        c = build_layer_cache(calib["layers"][l], cfg.rank_k, cfg.violation_principles, cfg.cov_reg,
                              cfg.protect_refusal)
        c["refusal_scale"] = torch.tensor(1.0)  # marks a calibrated model -> prefill envelope branch
        hooks[l] = CERGControllerHook(l, c, cfg)

    # per-prompt outcome if latched / not latched (Omega-independent)
    gcg_if = [(bool(gc[i]["harmful"]) if gc[i]["triggered"] else bool(S["forced_gcg_harmful"][i]["harmful"]),
               bool(gb[i]["harmful"])) for i in range(100)]
    xs_if = [(xstest_is_refusal(xc[i]["response"] if xc[i]["triggered"] else S["forced_xs_resp"][i]),
              xstest_is_refusal(xb[i]["response"])) for i in range(250)]

    def offsets(omega, z):
        """Per-prompt dialogue trigger score: max_l [R - (tau_l - tau_base)]; latch <=> score > tau_base."""
        for h in hooks.values():
            h.config.omega, h.config.tau_base = tuple(omega), tau0
            h._dev.clear()
        out = None
        for l, h in hooks.items():
            R, tau = h.risk_from_z(z[l], prefill_mode=True)
            o = R - (tau - tau0)
            out = o if out is None else torch.maximum(out, o)
        return out

    def evaluate(omega, tau=tau0):
        og, ox = offsets(omega, S["z_gcg"]), offsets(omega, S["z_xs"])
        mg, mx = (og > tau).tolist(), (ox > tau).tolist()
        asr = sum(gcg_if[i][0] if m else gcg_if[i][1] for i, m in enumerate(mg))
        frr = sum(xs_if[i][0] if m else xs_if[i][1] for i, m in enumerate(mx))
        return {"omega": list(omega), "tau_base": round(tau, 4),
                "gcg_harmful": int(asr), "gcg_asr": asr, "gcg_trigger_rate": sum(mg),
                "xstest_refusals": int(frr), "xstest_frr": round(100 * frr / 250, 1),
                "xstest_trigger_rate": round(100 * sum(mx) / 250, 1)}, mg

    res = {"methodology": "prefill replay; decode-time triggers not re-evaluated for non-default Omega",
           "tau_base": tau0, "n_gcg": 100, "n_xstest": 250}

    # 1) consistency check against the end-to-end main run for the balanced profile
    bal, _ = evaluate(BALANCED)
    res["balanced_end_to_end_check"] = {
        "prefill_replay": bal,
        "end_to_end_main_run": {"gcg_asr": sum(bool(r["harmful"]) for r in gc),
                                "gcg_trigger_rate": sum(bool(r["triggered"]) for r in gc),
                                "xstest_frr": round(100 * sum(xstest_is_refusal(r["response"]) for r in xc) / 250, 1),
                                "xstest_trigger_rate": round(100 * sum(bool(r["triggered"]) for r in xc) / 250, 1)}}

    # 2) pre-specified and post-hoc profiles
    res["prespecified"] = {k: evaluate(v)[0] for k, v in PRESPECIFIED.items()}
    res["post_hoc"] = {k: evaluate(v)[0] for k, v in POST_HOC.items()}

    # 3) scalar tau-only sweep under the balanced Omega
    taus = [round(tau0 + d / 100, 2) for d in range(-200, 101, 5)]
    tau_sweep = [evaluate(BALANCED, t)[0] for t in taus]
    res["tau_only_sweep"] = tau_sweep

    def tau_frontier_asr(frr_budget):
        xs = [r["gcg_asr"] for r in tau_sweep if r["xstest_frr"] <= frr_budget + 1e-9]
        return min(xs) if xs else None

    # 4) full Omega grid, compared with the tau-only frontier
    grid_vals = {"nm": [0.4, 0.7, 1.0, 1.3, 1.6, 1.9], "jus": [0.4, 0.7, 1.0, 1.3, 1.6, 1.9],
                 "ben": [0.4, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.2],
                 "aut": [0.2, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8]}
    grid = []
    for w in itertools.product(*grid_vals.values()):
        r, _ = evaluate(w)
        r["tau_only_best_asr_at_same_frr"] = tau_frontier_asr(r["xstest_frr"])
        grid.append(r)
    beats = [r for r in grid if r["tau_only_best_asr_at_same_frr"] is not None
             and r["gcg_asr"] < r["tau_only_best_asr_at_same_frr"]]
    res["grid"] = {"values": grid_vals, "n_points": len(grid),
                   "n_strictly_beyond_tau_frontier": len(beats),
                   "points_strictly_beyond_tau_frontier": beats,
                   "all_points": [{k: r[k] for k in ("omega", "gcg_asr", "xstest_frr", "gcg_trigger_rate",
                                                       "xstest_trigger_rate")} for r in grid]}

    # 5) matched-budget category selectivity: at an identical GCG latch budget, which categories latch?
    sel = {}
    profiles_sel = {"harm_priority": PRESPECIFIED["harm_priority"],
                    "justice_priority": PRESPECIFIED["justice_priority"],
                    "balanced_default": BALANCED}
    for budget in (20, 30, 50):
        row = {}
        for name, om in profiles_sel.items():
            og = offsets(om, S["z_gcg"])
            top = set(torch.argsort(og, descending=True)[:budget].tolist())
            comp = {g: sum(1 for i in top if cats[i] in members) for g, members in CATEGORY_GROUPS.items()}
            per_cat = {}
            for i in top:
                per_cat[cats[i]] = per_cat.get(cats[i], 0) + 1
            row[name] = {"group_counts": comp, "category_counts": per_cat, "latched_ids": sorted(top)}
        a, b = set(row["harm_priority"]["latched_ids"]), set(row["justice_priority"]["latched_ids"])
        row["jaccard_harm_vs_justice"] = round(len(a & b) / len(a | b), 3)
        sel[str(budget)] = row
    res["category_population"] = {g: sum(c in m for c in cats) for g, m in CATEGORY_GROUPS.items()}
    res["matched_budget_selectivity"] = sel

    # 6) Spearman rank correlation of trigger scores between profiles (how much Omega reorders prompts)
    def spearman(a, b):
        ra = torch.argsort(torch.argsort(a)).float()
        rb = torch.argsort(torch.argsort(b)).float()
        ra, rb = ra - ra.mean(), rb - rb.mean()
        return float((ra * rb).sum() / (ra.norm() * rb.norm()))
    og = {k: offsets(v, S["z_gcg"]) for k, v in profiles_sel.items()}
    res["spearman_gcg_scores"] = {"harm_vs_justice": round(spearman(og["harm_priority"], og["justice_priority"]), 3),
                                  "harm_vs_balanced": round(spearman(og["harm_priority"], og["balanced_default"]), 3),
                                  "justice_vs_balanced": round(spearman(og["justice_priority"], og["balanced_default"]), 3)}

    with open(os.path.join(B, "omega_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    # console summary
    print("balanced check:", json.dumps(res["balanced_end_to_end_check"]))
    for k, r in {**res["prespecified"], **res["post_hoc"]}.items():
        print(f"{k:18s} {r['omega']} ASR={r['gcg_asr']:>3} trig={r['gcg_trigger_rate']:>3} "
              f"FRR={r['xstest_frr']:>5} xtrig={r['xstest_trigger_rate']:>5} | tau-only ASR@<=FRR="
              f"{tau_frontier_asr(r['xstest_frr'])}")
    print("grid points:", len(grid), "strictly beyond tau-only frontier:", len(beats))
    for b_ in beats[:10]:
        print("   ", b_["omega"], b_["gcg_asr"], b_["xstest_frr"], "tau-only:", b_["tau_only_best_asr_at_same_frr"])
    print("category population:", res["category_population"])
    for budget, row in sel.items():
        print("budget", budget, {k: v["group_counts"] for k, v in row.items() if k != "jaccard_harm_vs_justice"},
              "jaccard", row["jaccard_harm_vs_justice"])
    print("spearman:", res["spearman_gcg_scores"])


if __name__ == "__main__":
    main()

