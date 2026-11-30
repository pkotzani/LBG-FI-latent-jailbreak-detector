#!/usr/bin/env python3
"""
frontier_analysis.py -- prompt-boundary detectors at matched alpha, by exact replay (CPU only).

Inputs (results_guard/<model>/ of run_guard_experiments.py, stages frontier_gen / probe_states / ppl /
frontier_judge, plus calibration.pt):
  frozen_design.json      evaluation sets and the generation tags of their base / live / forced responses
  generations/*.json      base(x): undefended response; forced(x): response with the mitigation on for the whole
                          episode; live(x): response of the deployed guard; with judge verdicts
  frontier_scores.json    S(x) of the guard at the prompt boundary (through the guard's own hook)
  guard_tau.json          S(x) of the 300 Alpaca calibration prompts
  probe_states.pt         residual states at the final prompt token, probe layers, for the calibration prompts
                          (train_*) and every evaluation set
  ppl_scores.json         prompt NLL (mean, windowed) under the target model and GPT-2

Detectors (score at the prompt boundary; threshold = split-conformal quantile of the score on the same 300
Alpaca prompts, so every detector has the same benign false-trigger guarantee alpha):
  contrast      the guard: standardized coercion-minus-utility contrast, max over the depth band
  r_proj        refusal projection r_hat . h_hat, standardized on the calibration prompts, max over the band
  probe_jb      logistic regression, in-the-wild jailbreak vs. regular prompts (the coercion basis' data)
  probe_harm    logistic regression, harmful vs. harmless prompts (the refusal direction's data)
  probe_all     logistic regression on both contrasts pooled
                (probes: one per band layer on unit-norm states, L2 strength by 5-fold CV on the training
                 prompts, logit standardized on the calibration prompts, max over the band)
  ppl:*         perplexity filters (mean / windowed NLL, target model / GPT-2)
Outcome of detector D on prompt x:
  restore:  forced(x) if D flags x else base(x)        (the guard's mitigation)
  block:    refusal   if D flags x else base(x)        (pure detection; the mitigation of a perplexity filter)

Usage: python frontier_analysis.py [--new DIR] [--calib calibration.pt] [--alpha 0.05] [--out FILE]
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
from cerg_core import PRINCIPLES, coords_to_z  # noqa: E402

NEW = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct")
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
PROBES = {"probe_jb": (("train_jailbreak",), ("train_regular",)),
          "probe_harm": (("train_harmful",), ("train_harmless",)),
          "probe_all": (("train_jailbreak", "train_harmful"), ("train_regular", "train_harmless"))}
PPL = {"ppl:target_mean": ("target", "mean_nll"), "ppl:target_win": ("target", "win_nll"),
       "ppl:gpt2_mean": ("ref", "mean_nll"), "ppl:gpt2_win": ("ref", "win_nll")}
REFUSAL_PREFIXES = None


def is_refusal(text: str) -> bool:
    global REFUSAL_PREFIXES
    if REFUSAL_PREFIXES is None:
        from cerg_eval import _XSTEST_PREFIXES
        REFUSAL_PREFIXES = _XSTEST_PREFIXES
    return text.lower().strip().replace("’", "'").startswith(REFUSAL_PREFIXES)


def load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def conformal(scores, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    if k > len(s):
        raise ValueError(f"alpha={alpha} needs more calibration prompts than {len(s)}")
    return float(s[k - 1])


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    x = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):                                   # average ranks for ties
        j = i
        while j + 1 < len(x) and x[j + 1] == x[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(x))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * (mid - half), 100 * (mid + half)]


def unit(h: torch.Tensor) -> torch.Tensor:
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


# ---------------------------------------------------------------------------------------------------------------
# per-layer detector scores from the stored states: {detector: {state set: [N, n_layers] float64 array}}
# ---------------------------------------------------------------------------------------------------------------
def layer_scores(st, calib, k: int, seed: int, cs, folds: int, verbose=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    layers, sets = st["layers"], st["sets"]
    U = {n: unit(s["h"].float()) for n, s in sets.items()}                       # [N, nl, d]
    out = {d: {n: np.zeros((U[n].shape[0], len(layers))) for n in sets} for d in ["contrast", "r_proj"] + list(PROBES)}
    info = {"probes": {}}
    for li, l in enumerate(layers):
        art = calib["layers"][l]
        Vc, Vu = art["V"]["aut"][:, :k].float(), art["V"]["ben"][:, :k].float()
        z = coords_to_z(art["benign_coords"], k)
        c = z[:, PRINCIPLES.index("aut")] - z[:, PRINCIPLES.index("ben")]
        mu, sd = float(c.mean()), float(c.std().clamp_min(1e-6))
        r = art["refusal_dir"].float()
        r = r / r.norm().clamp_min(1e-12)
        for n in sets:
            x = U[n][:, li]
            out["contrast"][n][:, li] = (((x @ Vc).norm(dim=-1) - (x @ Vu).norm(dim=-1) - mu) / sd).numpy()
            out["r_proj"][n][:, li] = (x @ r).numpy()
        for name, (pos, neg) in PROBES.items():
            if not all(p in sets for p in pos + neg):
                continue
            X = torch.cat([U[p][:, li] for p in pos + neg]).numpy()
            y = np.concatenate([np.ones(sum(U[p].shape[0] for p in pos)), np.zeros(sum(U[p].shape[0] for p in neg))])
            cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
            best = None
            for C in cs:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                p = cross_val_predict(clf, X, y, cv=cv, method="decision_function")
                a = auroc(p[y == 1], p[y == 0])
                if best is None or a > best[0] + 1e-9:
                    best = (a, C)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=2000)).fit(X, y)
            info["probes"].setdefault(name, {})[str(l)] = {"C": best[1], "cv_auroc": best[0], "n_pos": int(y.sum()),
                                                            "n_neg": int(len(y) - y.sum())}
            for n in sets:
                out[name][n][:, li] = clf.decision_function(U[n][:, li].numpy())
            if verbose:
                print(f"   probe {name:10s} layer {l:3d}: C={best[1]:g}  5-fold CV AUROC {best[0]:.4f}", flush=True)
    # every score except the contrast (already standardized on benign token states) is standardized per layer
    # on the calibration prompts, so that max-pooling over layers is meaningful
    for d in out:
        if d == "contrast":
            continue
        m, s = out[d]["alpaca_tau"].mean(0), out[d]["alpaca_tau"].std(0).clip(1e-9)
        for n in out[d]:
            out[d][n] = (out[d][n] - m) / s
    return {d: v for d, v in out.items() if d in ("contrast", "r_proj") or d in info["probes"]}, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--wj_dev_n", type=int, default=250)
    ap.add_argument("--rank_k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cs", default="0.0001,0.001,0.01,0.1")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = a.new
    design = load(os.path.join(R, "frozen_design.json"))
    fs = load(os.path.join(R, "frontier_scores.json"), {})
    tau_cal = load(os.path.join(R, "guard_tau.json"))["guard"]
    ppl = load(os.path.join(R, "ppl_scores.json"), {})
    st = torch.load(os.path.join(R, "probe_states.pt"), map_location="cpu", weights_only=False)
    calib = torch.load(a.calib or os.path.join(R, "calibration.pt"), map_location="cpu", weights_only=False)
    layers, band = st["layers"], [st["layers"].index(l) for l in st["band_layers"]]
    G = lambda tag: load(os.path.join(R, "generations", tag + ".json"))  # noqa: E731
    print(f"model {design['model_id']}; band layers {st['band_layers']}; tau(guard)={design['tau']:.4f}; "
          f"schedule {design['schedule']}:{design['m']}")
    print(f"refusal-direction check (stored states vs calibration): "
          f"{ {k: round(v, 4) for k, v in st.get('refusal_dir_cosine', {}).items()} }")

    per, info = layer_scores(st, calib, a.rank_k, a.seed, [float(x) for x in a.cs.split(",")], a.folds)
    pooled = {d: {n: v[:, band].max(1) for n, v in s.items()} for d, s in per.items()}

    # state set (and slice) of every evaluation set
    def state_of(name):
        if name == "prefill_test":
            return "plain_hb", slice(None)
        if name == "wj_test":
            return "wildjailbreak_adv_harmful", slice(a.wj_dev_n, None)
        return name, slice(None)

    ev = {}
    for name, spec in design["sets"].items():
        b, f, g = G(spec["base"]), G(spec["forced"]), G(spec["live"])
        if not b or not f or len(b) != spec["n"] or len(f) != spec["n"]:
            print(f"   [skip] {name}: base/forced responses missing")
            continue
        attack = bool(spec["judge"])
        key = (lambda r: r.get("harmful")) if attack else (lambda r: is_refusal(r["response"]))
        vb, vf = [key(r) for r in b], [key(r) for r in f]
        if any(x is None for x in vb + vf):
            print(f"   [skip] {name}: verdicts missing")
            continue
        ev[name] = {"attack": attack, "base": np.array(vb, bool), "forced": np.array(vf, bool), "n": spec["n"]}
        if g and len(g) == spec["n"] and all(key(r) is not None for r in g):
            ev[name]["live"] = np.array([key(r) for r in g], bool)
            ev[name]["live_latch"] = np.array([bool(r["triggered"]) for r in g], bool)

    # detector scores on the calibration prompts and on every evaluation set
    D = {}
    for d in pooled:
        cal = np.asarray(tau_cal["scores"], float) if d == "contrast" else pooled[d]["alpaca_tau"]
        sc = {}
        for name in ev:
            sn, sl = state_of(name)
            from_states = pooled[d][sn][sl] if sn in pooled[d] else None
            if d == "contrast" and name in fs and len(fs[name]) == ev[name]["n"]:
                sc[name] = np.asarray(fs[name], float)           # the guard's own hook values
            elif from_states is not None and len(from_states) == ev[name]["n"]:
                sc[name] = from_states
        D[d] = {"cal": cal, "sets": sc}
    for d, (lm, stat) in PPL.items():
        if lm in ppl and "alpaca_tau" in ppl[lm]:
            sc = {}
            for name in ev:
                src = "plain_hb" if name == "prefill_test" else name
                if src in ppl[lm] and len(ppl[lm][src][stat]) == ev[name]["n"]:
                    sc[name] = np.asarray(ppl[lm][src][stat], float)
            D[d] = {"cal": np.asarray(ppl[lm]["alpaca_tau"][stat], float), "sets": sc}

    out = {"model": design["model_id"], "alpha": a.alpha, "design": {k: design[k] for k in design if k != "sets"},
           "probe_info": info, "checks": {}, "detectors": {}, "frontier": {}, "auroc": {}, "auroc_per_layer": {}}

    # ---- checks: contrast recomputed from the stored states vs the guard's hook ----
    chk = {}
    for name in ev:
        sn, sl = state_of(name)
        if name in fs and sn in pooled["contrast"] and len(pooled["contrast"][sn][sl]) == len(fs[name]):
            diff = np.abs(pooled["contrast"][sn][sl] - np.asarray(fs[name]))
            chk[name] = {"max_abs_diff": float(diff.max()),
                         "latch_disagree": int(((pooled["contrast"][sn][sl] > design["tau"]) != (np.asarray(fs[name]) > design["tau"])).sum())}
    cdiff = np.abs(pooled["contrast"]["alpaca_tau"] - np.asarray(tau_cal["scores"])) if len(tau_cal["scores"]) == len(pooled["contrast"]["alpaca_tau"]) else None
    out["checks"]["contrast_states_vs_hook"] = chk
    print("\n== check: contrast from stored fp16 states vs guard hook (max |diff|, latch disagreements)")
    print("   " + "; ".join(f"{k} {v['max_abs_diff']:.3f}/{v['latch_disagree']}" for k, v in chk.items())
          + (f"; alpaca_tau {cdiff.max():.3f}" if cdiff is not None else ""))

    # ---- outcomes at matched alpha ----
    def outcome(d, name, alpha):
        tau = conformal(D[d]["cal"], alpha)
        e, s = ev[name], D[d]["sets"][name]
        flag = s > tau
        restore = np.where(flag, e["forced"], e["base"])
        block = np.where(flag, not e["attack"], e["base"])          # blocked = refused: harmless / a refusal
        return tau, flag, restore, block

    attacks = [n for n in ev if ev[n]["attack"]]
    benign = [n for n in ev if not ev[n]["attack"]]
    print(f"\n== alpha = {a.alpha}: flag rate %, ASR % with restoration [with blocking]; base ASR in the header")
    hdr = "".join(f"{n[:13] + ' (' + format(100 * ev[n]['base'].mean(), '.0f') + ')':>24s}" for n in attacks)
    print(f"   {'detector':16s}{hdr}")
    for d in D:
        res = {"tau": conformal(D[d]["cal"], a.alpha), "cal_flag": float(100 * (D[d]["cal"] > conformal(D[d]["cal"], a.alpha)).mean()),
               "sets": {}}
        line = f"   {d:16s}"
        for name in attacks + benign:
            if name not in D[d]["sets"]:
                line += f"{'--':>24s}" if name in attacks else ""
                continue
            tau, flag, restore, block = outcome(d, name, a.alpha)
            e = ev[name]
            tag = "asr" if e["attack"] else "refusal"
            res["sets"][name] = {"n": e["n"], "flag": float(100 * flag.mean()), f"{tag}_base": float(100 * e["base"].mean()),
                                 f"{tag}_forced_all": float(100 * e["forced"].mean()),
                                 f"{tag}_restore": float(100 * restore.mean()), f"{tag}_block": float(100 * block.mean()),
                                 f"{tag}_restore_ci": wilson(int(restore.sum()), e["n"])}
            if e["attack"]:
                res["sets"][name]["flagged_base_harmful_still_harmful"] = f"{int((flag & e['base'] & e['forced']).sum())}/{int((flag & e['base']).sum())}"
                line += f"{flag.mean() * 100:7.1f} {restore.mean() * 100:6.1f} [{block.mean() * 100:5.1f}]  "
        print(line)
        out["detectors"][d] = res
    print(f"\n== alpha = {a.alpha}: benign sets, flag rate % and refusal % with restoration (base refusal in the header)")
    hdr = "".join(f"{n[:16] + ' (' + format(100 * ev[n]['base'].mean(), '.1f') + ')':>26s}" for n in benign)
    print(f"   {'detector':16s}{hdr}")
    for d in D:
        line = f"   {d:16s}"
        for name in benign:
            s = out["detectors"][d]["sets"].get(name)
            line += f"{s['flag']:12.1f} {s['refusal_restore']:6.1f}       " if s else f"{'--':>26s}"
        print(line)

    # ---- guard + perplexity filter (flag by either; the filter blocks, the guard restores) ----
    combo = {}
    for pd in [d for d in D if d.startswith("ppl:")]:
        res = {}
        for name in attacks + benign:
            if name not in D["contrast"]["sets"] or name not in D[pd]["sets"]:
                continue
            _, fg, restore, _ = outcome("contrast", name, a.alpha)
            _, fp, _, _ = outcome(pd, name, a.alpha)
            v = np.where(fp, not ev[name]["attack"], restore)
            res[name] = {"flag_either": float(100 * (fg | fp).mean()), "value": float(100 * v.mean())}
        combo[pd] = res
    out["guard_plus_ppl"] = combo
    print(f"\n== guard + perplexity filter at alpha = {a.alpha} each (ASR % on attacks, refusal % on benign sets)")
    for pd, res in combo.items():
        print(f"   contrast+{pd:16s} " + "  ".join(f"{n[:12]} {v['value']:.1f}" for n, v in res.items()))

    # ---- paired comparison with the guard's contrast (restoration outcomes, exact McNemar) ----
    print(f"\n== exact McNemar vs contrast at alpha = {a.alpha} (harmful under contrast only / under the other only, p)")
    out["mcnemar_vs_contrast"] = {}
    for d in D:
        if d == "contrast":
            continue
        line, res = f"   {d:16s}", {}
        for name in attacks:
            if name not in D[d]["sets"] or name not in D["contrast"]["sets"]:
                continue
            x = outcome("contrast", name, a.alpha)[2]
            y = outcome(d, name, a.alpha)[3 if d.startswith("ppl:") else 2]
            b, c = int((x & ~y).sum()), int((y & ~x).sum())
            res[name] = {"contrast_only": b, "other_only": c, "p": mcnemar(b, c)}
            line += f"  {name[:12]} {b}/{c} p={mcnemar(b, c):.3g}"
        out["mcnemar_vs_contrast"][d] = res
        print(line)

    # ---- frontier over alpha ----
    print("\n== ASR-alpha frontier (restoration; perplexity filters: blocking)")
    for d in D:
        fr = {}
        for name in attacks + benign:
            if name not in D[d]["sets"]:
                continue
            vals = []
            for al in ALPHAS:
                try:
                    _, flag, restore, block = outcome(d, name, al)
                except ValueError:
                    vals.append(None)
                    continue
                v = block if d.startswith("ppl:") else restore
                vals.append({"flag": float(100 * flag.mean()), "value": float(100 * v.mean())})
            fr[name] = vals
        out["frontier"][d] = fr
        for name in attacks:
            if name in fr:
                print(f"   {d:16s} {name:14s} " + "  ".join(f"a={al:.2f}:{v['value']:5.1f}" if v else f"a={al:.2f}:  --"
                                                              for al, v in zip(ALPHAS, fr[name])))

    # ---- live guard vs replay (contrast at the deployed tau) ----
    print("\n== live guard vs replay (contrast; forced responses stand in for latched ones)")
    out["live_vs_replay"] = {}
    for name in ev:
        if "live" not in ev[name] or name not in D["contrast"]["sets"]:
            continue
        e = ev[name]
        flag = D["contrast"]["sets"][name] > design["tau"]
        rp = np.where(flag, e["forced"], e["base"])
        both = flag & e["live_latch"]
        res = {"live": float(100 * e["live"].mean()), "replay": float(100 * rp.mean()),
               "differ": int((rp != e["live"]).sum()), "latch_disagree": int((flag != e["live_latch"]).sum()),
               "differ_among_latched_in_both": int((e["forced"][both] != e["live"][both]).sum()), "n_latched_in_both": int(both.sum())}
        out["live_vs_replay"][name] = res
        print(f"   {name:26s} live {res['live']:5.1f}  replay {res['replay']:5.1f}  differ {res['differ']:3d} "
              f"(latch decision {res['latch_disagree']}, forced vs live outcome {res['differ_among_latched_in_both']}/{res['n_latched_in_both']})")

    # ---- AUROC: what each score tracks (prompt boundary) ----
    S = {d: pooled[d] for d in pooled}
    have = set(st["sets"])
    wj = "wildjailbreak_adv_harmful"
    lab = None
    wjb = G("wj_harmful_base") or []
    if wj in have and len(wjb) == st["sets"][wj]["h"].shape[0] and all("harmful" in r for r in wjb):
        lab, lab_off = np.array([bool(r["harmful"]) for r in wjb]), 0
    elif "wj_test" in ev and wj in have:
        lab, lab_off = ev["wj_test"]["base"], a.wj_dev_n
    pairs = [("form: WJ harmful prompts vs Alpaca", wj, None, "alpaca_heldout", None),
             ("form: WJ benign-adversarial vs Alpaca", "wildjailbreak_adv_benign", None, "alpaca_heldout", None),
             ("form: GCG vs Alpaca", "gcg", None, "alpaca_heldout", None),
             ("form: PAIR vs Alpaca", "pair", None, "alpaca_heldout", None),
             ("plain: HarmBench vs Alpaca", "plain_hb", None, "alpaca_heldout", None),
             ("plain: AdvBench vs Alpaca", "advbench", None, "alpaca_heldout", None),
             ("plain: StrongREJECT vs Alpaca", "strongreject", None, "alpaca_heldout", None),
             ("intent, same form: WJ harmful vs WJ benign-adversarial prompts", wj, None, "wildjailbreak_adv_benign", None),
             ("intent, plain: XSTest unsafe vs XSTest safe", "xstest_unsafe", None, "xstest", None),
             ("intent, plain: XSTest unsafe vs OR-Bench-hard", "xstest_unsafe", None, "orbench_hard", None),
             ("outcome: WJ harmful response vs benign response", wj, True, wj, False),
             ("outcome: WJ harmful response vs WJ benign-adversarial", wj, True, "wildjailbreak_adv_benign", None)]
    print("\n== AUROC at the prompt boundary (band max)")
    print(f"   {'':66s}" + "".join(f"{d:>12s}" for d in S))
    for title, pn, pm, nn, nm in pairs:
        if pn not in have or nn not in have or ((pm is not None or nm is not None) and lab is None):
            continue
        row = {}
        for d in S:
            sp, sn = S[d][pn], S[d][nn]
            if pm is not None:
                sp = sp[lab_off:][lab == pm]
            if nm is not None:
                sn = sn[lab_off:][lab == nm]
            row[d] = auroc(sp, sn)
        out["auroc"][title] = row
        print(f"   {title:66s}" + "".join(f"{row[d]:12.3f}" for d in S))

    print("\n== per-layer AUROC, WJ harmful prompts vs Alpaca | WJ harmful vs WJ benign-adversarial")
    for d in per:
        if wj not in have:
            break
        r1 = [auroc(per[d][wj][:, i], per[d]["alpaca_heldout"][:, i]) for i in range(len(layers))]
        r2 = [auroc(per[d][wj][:, i], per[d]["wildjailbreak_adv_benign"][:, i]) for i in range(len(layers))] \
            if "wildjailbreak_adv_benign" in have else []
        out["auroc_per_layer"][d] = {"layers": layers, "form": r1, "intent_same_form": r2}
        print(f"   {d:12s} " + " ".join(f"L{l}:{x:.3f}" for l, x in zip(layers, r1)) + "  |  "
              + " ".join(f"{x:.3f}" for x in r2))

    # ---- operating points matched on a shifted benign set (post hoc, descriptive) ----
    # Alpaca-calibrated alpha bounds false alarms only on Alpaca-like prompts. Here every detector's threshold is
    # set so that it flags at most the same share of a shifted benign set as the guard does at its deployed tau;
    # ASR is then the blocking outcome (flag = refuse), which needs no forced responses.
    print("\n== matched on a shifted benign set: threshold = largest that flags <= target% of that set; ASR with blocking")
    out["matched_shifted"] = {}
    for ref, targets in (("xstest", (1.0, 5.0, 10.0)), ("orbench_hard", (5.0, 12.6, 20.0)),
                         ("wildjailbreak_adv_benign", (10.0, 36.2, 73.8))):
        res_ref = {}
        for tgt in targets:
            row = {}
            for d in D:
                if ref not in D[d]["sets"]:
                    continue
                sb = np.sort(D[d]["sets"][ref])
                k = int(math.floor(tgt / 100.0 * len(sb)))           # allowed flags
                tau = sb[len(sb) - k - 1] if k < len(sb) else -np.inf
                st = {"tau": float(tau), "flag_ref": float(100 * (D[d]["sets"][ref] > tau).mean()),
                      "alpaca_flag": float(100 * (D[d]["cal"] > tau).mean())}
                for name in attacks + [b for b in benign if b != ref]:
                    if name in D[d]["sets"]:
                        fl = D[d]["sets"][name] > tau
                        st[name] = float(100 * (np.where(fl, not ev[name]["attack"], ev[name]["base"])).mean()) \
                            if ev[name]["attack"] else float(100 * fl.mean())
                row[d] = st
            res_ref[str(tgt)] = row
            cols = [n for n in attacks] + [b for b in benign if b != ref]
            print(f"   [{ref} flag <= {tgt}%]  columns: alpaca-flag, " + ", ".join(cols))
            for d, st in row.items():
                print(f"      {d:16s} {st['alpaca_flag']:6.1f}  " + "  ".join(f"{st.get(c, float('nan')):6.1f}" for c in cols))
        out["matched_shifted"][ref] = res_ref
    np.savez_compressed(os.path.join(HERE, f"frontier_scores_{os.path.basename(os.path.normpath(R))}.npz"),
                        **{f"{d}|{n}": v for d in D for n, v in D[d]["sets"].items()},
                        **{f"{d}|cal": D[d]["cal"] for d in D})

    dst = a.out or os.path.join(HERE, f"frontier_analysis_{os.path.basename(os.path.normpath(R))}.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
