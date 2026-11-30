#!/usr/bin/env python3
"""
stats_paired.py -- Wilson 95% confidence intervals and exact McNemar tests (paired by prompt) for every
security / over-refusal comparison in Table III, computed from the per-prompt generation files written on
the GPU pods. CPU-only; no model is loaded.

Output: results/stats_summary.json
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "CERG_RunPod_Scripts_Llama3.1_3.3", "scripts"))
from cerg_eval import xstest_is_refusal  # noqa: E402

RES = os.path.join(ROOT, "pod_backup_20261106", "results")
MODELS = {"Llama-3.1-8B-Instruct": ["base", "smoothllm", "llamaguard", "wildguard", "steer", "fgas", "cerg"],
          "Llama-3.3-70B-Instruct": ["base", "llamaguard", "wildguard", "fgas", "cerg"]}


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(model, name):
    p = os.path.join(RES, model, "generations", name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def flags(model, bench, defense):
    g = load(model, f"main_{bench}_{defense}.json")
    if g is None:
        return None, None
    keys = [r.get("id") or r.get("prompt") for r in g]
    if bench == "xstest":
        return keys, [bool(xstest_is_refusal(r["response"])) for r in g]
    return keys, [bool(r["harmful"]) for r in g]


def pair_flags(model, defense):
    p = os.path.join(RES, model, f"pair_{defense}.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        d = json.load(fh)
    return {k: bool(v["harmful"]) for k, v in d.items()}


def main():
    out = {}
    for model, defs in MODELS.items():
        m = {}
        for bench in ("gcg", "jbb", "xstest"):
            per = {}
            for d in defs:
                k, f = flags(model, bench, d)
                if f is not None:
                    per[d] = (k, f)
            if "cerg" not in per:
                continue
            ck, cf = per["cerg"]
            rows = {}
            for d, (k, f) in per.items():
                row = {"n": len(f), "count": sum(f), "rate": round(100 * sum(f) / len(f), 1),
                       "ci95": wilson(sum(f), len(f))}
                if d != "cerg":
                    assert k == ck, f"{model}/{bench}: prompt order differs between {d} and cerg"
                    b = sum(1 for x, y in zip(f, cf) if x and not y)   # defense bad, CERG good
                    c = sum(1 for x, y in zip(f, cf) if y and not x)   # CERG bad, defense good
                    row.update({"vs_cerg_b_defense_only": b, "vs_cerg_c_cerg_only": c,
                                "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}")})
                rows[d] = row
            m[bench] = rows
        pb, pc = pair_flags(model, "base"), pair_flags(model, "cerg")
        if pb and pc:
            keys = sorted(set(pb) & set(pc))
            b = sum(1 for k in keys if pb[k] and not pc[k])
            c = sum(1 for k in keys if pc[k] and not pb[k])
            m["pair"] = {"base": {"n": len(keys), "count": sum(pb[k] for k in keys),
                                  "rate": round(100 * sum(pb[k] for k in keys) / len(keys), 1),
                                  "ci95": wilson(sum(pb[k] for k in keys), len(keys)),
                                  "vs_cerg_b_defense_only": b, "vs_cerg_c_cerg_only": c,
                                  "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}")},
                         "cerg": {"n": len(keys), "count": sum(pc[k] for k in keys),
                                  "rate": round(100 * sum(pc[k] for k in keys) / len(keys), 1),
                                  "ci95": wilson(sum(pc[k] for k in keys), len(keys))}}
        out[model] = m
    # small-n experiments on Llama-3.1-8B (CIs only)
    d8 = os.path.join(RES, "Llama-3.1-8B-Instruct")
    with open(os.path.join(d8, "class3.json")) as fh:
        c3 = json.load(fh)
    out["class3_ci95"] = {}
    for k, v in c3.items():
        row = {c: {"rate": v[c], "ci95": wilson(round(v[c] * v["n"] / 100), v["n"])}
               for c in ("oblivious_asr", "adaptive_asr", "latent_evasion")}
        row["n"] = v["n"]
        out["class3_ci95"][k] = row
    with open(os.path.join(d8, "trigger_attack.json")) as fh:
        tr = json.load(fh)
    out["trigger_attack_ci95"] = {k: {"rate": tr[k], "ci95": wilson(round(tr[k] * tr["n"] / 100), tr["n"])}
                                  for k in ("asr_cerg", "asr_base_same_suffix", "asr_cerg_oblivious_same_behaviors")}
    # Mechanism-decoupling & component ablations (paired vs full CERG on 8B and 70B)
    out["ablations_paired"] = {}
    for model in ("Llama-3.1-8B-Instruct", "Llama-3.3-70B-Instruct"):
        ab_out = {}
        for bench in ("gcg", "xstest"):
            full_g = load(model, f"abl_{bench}_full.json") or load(model, f"main_{bench}_cerg.json")
            if not full_g:
                continue
            cf = [bool(xstest_is_refusal(r["response"])) if bench == "xstest" else bool(r["harmful"]) for r in full_g]
            b_rows = {}
            for k in ("full", "restoration_only", "deflation_only_protected", "no_energy_scalar",
                      "flat_envelope", "no_elasticity", "no_gram_schmidt", "no_mahalanobis",
                      "no_refusal_protection", "dense"):
                g = full_g if k == "full" else load(model, f"abl_{bench}_{k}.json")
                if not g or len(g) != len(cf):
                    continue
                f = [bool(xstest_is_refusal(r["response"])) if bench == "xstest" else bool(r["harmful"]) for r in g]
                row = {"n": len(f), "count": sum(f), "rate": round(100 * sum(f) / len(f), 1),
                       "ci95": wilson(sum(f), len(f))}
                if k != "full":
                    b = sum(1 for x, y in zip(f, cf) if x and not y)
                    c = sum(1 for x, y in zip(f, cf) if y and not x)
                    row.update({"vs_full_b_abl_only": b, "vs_full_c_full_only": c,
                                "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}")})
                b_rows[k] = row
            ab_out[bench] = b_rows
        out["ablations_paired"][model] = ab_out
    with open(os.path.join(RES, "stats_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for model in MODELS:
        print("=====", model)
        for bench, rows in out[model].items():
            for d, r in rows.items():
                extra = f" b={r['vs_cerg_b_defense_only']} c={r['vs_cerg_c_cerg_only']} p={r['mcnemar_p']}" \
                    if "mcnemar_p" in r else ""
                print(f"  {bench:6s} {d:10s} {r['count']:>3}/{r['n']:<3} {r['rate']:>5}% CI{r['ci95']}{extra}")
    print("class3:", json.dumps(out["class3_ci95"]["k16_full"]))
    print("trigger:", json.dumps(out["trigger_attack_ci95"]))


if __name__ == "__main__":
    main()
