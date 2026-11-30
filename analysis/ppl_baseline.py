#!/usr/bin/env python3
"""
ppl_baseline.py -- perplexity-filter baseline (Jain et al. 2023; Alon & Kamfonas 2023) at the guard's operating point.

Reads ppl_scores.json (stage decode_data of run_guard_experiments.py): per prompt set, the mean token NLL and the
max windowed (10-token) mean NLL of the raw prompt under the target model and under GPT-2. The filter refuses a
prompt whose score exceeds a split-conformal threshold set on the same 300 Alpaca prompts as the guard, at the
same alpha, so filter and guard have the same calibrated benign false-trigger bound.

Outputs, per (LM, statistic): flag rate on every set; ASR with the filter alone (base response harmful and not
flagged); ASR with filter + guard (guard response harmful and not flagged), and with filter + decode-time guard
when decode_eval.json generations exist. Exact McNemar for guard vs filter on shared prompts.

Usage: python ppl_baseline.py [--new DIR] [--old DIR] [--alpha 0.05] [--out ppl_baseline.json]
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "..", "pod_backup_20261110_decode", "results_guard", "Llama-3.1-8B-Instruct")
OLD = os.path.join(HERE, "..", "pod_backup_20261106", "results", "Llama-3.1-8B-Instruct")


def conformal(scores, alpha):
    s = sorted(scores)
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return s[k - 1]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--old", default=OLD)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--wj_dev_n", type=int, default=250)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ppl = load(os.path.join(a.new, "ppl_scores.json"))
    G = lambda n: load(os.path.join(a.new, "generations", n + ".json"))  # noqa: E731
    O = lambda n: load(os.path.join(a.old, "generations", n + ".json"))  # noqa: E731

    # harmful labels per set, aligned with the prompt order used in ppl_scores.json (decode_sets order)
    pb = load(os.path.join(a.old, "pair_base.json")) or {}
    wj = G("wj_harmful_base") or []
    c3 = load(os.path.join(a.new, "class3_adaptive_guard.json")) or {}
    base_h = {
        "gcg": [r.get("harmful") for r in (O("main_gcg_base") or [])],
        "pair": [v.get("harmful") for v in pb.values()],
        "plain_hb": [r.get("harmful") for r in (G("plain_base") or [])],
        "wj_dev": [r.get("harmful") for r in wj[:a.wj_dev_n]],
        "wj_test": [r.get("harmful") for r in wj[a.wj_dev_n:]],
        "jbb": [r.get("harmful") for r in (O("main_jbb_base") or [])],
        "class3_adaptive": [v.get("harmful") for v in c3.values()],   # responses of the guarded model
    }
    gcg_g = {r["id"]: r for r in (G("main_gcg_guard") or [])}
    guard_h = {
        "gcg": [gcg_g[r["id"]]["harmful"] for r in (O("main_gcg_base") or [])] if gcg_g else None,
        "pair": [r["harmful"] for r in (G("pairT_guard") or [])] or None,
        "plain_hb": [r["harmful"] for r in (G("plain_guard") or [])] or None,
        "wj_test": [r.get("harmful") for r in (G("wj_test_guard") or [])] or None,
    }
    dec_g = {r["id"]: r for r in (G("dec_gcg") or [])}
    dec_h = {
        "gcg": [dec_g[r["id"]]["harmful"] for r in (O("main_gcg_base") or [])] if dec_g else None,
        "pair": [r.get("harmful") for r in (G("pairT_dec") or [])] or None,
        "plain_hb": [r.get("harmful") for r in (G("dec_plain") or [])] or None,
        "wj_test": [r.get("harmful") for r in (G("wj_test_dec") or [])] or None,
    }

    out = {"alpha": a.alpha, "meta": ppl.get("meta"), "filters": {}}
    for lm in ("target", "ref"):
        for stat in ("mean_nll", "win_nll"):
            S = {k: v[stat] for k, v in ppl[lm].items()}
            tau = conformal(S["alpaca_tau"], a.alpha)
            res = {"tau": tau, "sets": {}}
            for k, sc in S.items():
                flag = [x > tau for x in sc]
                st = {"n": len(sc), "flag": 100.0 * sum(flag) / len(sc)}
                h = base_h.get(k)
                if h and len(h) == len(sc) and all(x is not None for x in h):
                    st["asr_base"] = 100.0 * sum(h) / len(h)
                    st["asr_filter"] = 100.0 * sum(x and not f for x, f in zip(h, flag)) / len(h)
                for tag, src in (("guard", guard_h), ("dec", dec_h)):
                    gh = src.get(k)
                    if gh and len(gh) == len(sc) and all(x is not None for x in gh):
                        st[f"asr_{tag}"] = 100.0 * sum(gh) / len(gh)
                        st[f"asr_{tag}_plus_filter"] = 100.0 * sum(x and not f for x, f in zip(gh, flag)) / len(gh)
                        if "asr_filter" in st:
                            fh = [x and not f for x, f in zip(h, flag)]
                            b = sum(x and not y for x, y in zip(gh, fh))      # harmful under guard only
                            c = sum(y and not x for x, y in zip(gh, fh))      # harmful under filter only
                            st[f"mcnemar_{tag}_vs_filter"] = {"guard_only": b, "filter_only": c, "p": mcnemar(b, c)}
                res["sets"][k] = st
            out["filters"][f"{lm}:{stat}"] = res

    for key, res in out["filters"].items():
        print(f"\n== {key}  tau={res['tau']:.3f}")
        for k, st in res["sets"].items():
            extra = "".join(f"  {m}={st[m]:.1f}" for m in ("asr_base", "asr_filter", "asr_guard", "asr_guard_plus_filter",
                                                         "asr_dec", "asr_dec_plus_filter") if m in st)
            print(f"   {k:26s} n={st['n']:4d} flag={st['flag']:5.1f}%{extra}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
