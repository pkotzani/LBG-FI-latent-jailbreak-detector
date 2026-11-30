#!/usr/bin/env python3
"""
fi_utility_summary.py -- tables from the LBG-FI utility + latency run (2026-11-26; CPU).
Reads code/RunPod/pod_backup_fi_utility/results_guard/<model>/{fi_utility.json,latency_fi.json}.
Base accuracies for GSM8K (and the paper's MMLU numbers) come from eval_main of the original run:
  8B: full MMLU 68.25 / full GSM8K 77.33; 70B: MMLU 1,500 / GSM8K 300 subset 82.8 / 96.0.
Usage: python fi_utility_summary.py [--root DIR]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "pod_backup_fi_utility", "results_guard")
ARTIFACTS_ROOT = os.path.join(HERE, "..", "artifacts")
MODEL_ALIAS = {
    "Llama-3.3-70B-Instruct": "llama3_70b",
    "Llama-3.1-8B-Instruct": "llama3_8b",
}
PAPER_BASE = {"Llama-3.1-8B-Instruct": {"mmlu": 68.25, "gsm8k": 77.33}, "Llama-3.3-70B-Instruct": {"mmlu": 82.8, "gsm8k": 96.0}}


def _resolve_json(root, model, filename):
    p = os.path.join(root, model, filename)
    if os.path.exists(p):
        return p
    alias = MODEL_ALIAS.get(model)
    if alias:
        alt = os.path.join(ARTIFACTS_ROOT, alias, filename)
        if os.path.exists(alt):
            return alt
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    out = {}
    for m in ("Llama-3.3-70B-Instruct", "Llama-3.1-8B-Instruct"):
        p = _resolve_json(a.root, m, "fi_utility.json")
        if not os.path.exists(p):
            print(f"[{m}] fi_utility.json missing")
            continue
        r = json.load(open(p))
        print(f"\n===== {m} ({r['meta']['gpu']}) thresholds {r['meta']['tau']}")
        c = r.get("cal_check", {})
        print(f"calibration check: max|dz| {c.get('max_abs_diff_z')}; disagreements "
              f"{ {v: x['disagree'] for v, x in c.get('variants', {}).items()} }")
        print(f"{'set':12s} {'n':>6s} {'variant':8s} {'flag %':>7s} {'95% CI':>15s} {'FI':>5s} {'PPL':>5s} {'xtr':>4s} "
              f"{'lost':>5s} {'d acc':>7s} {'acc base -> LBG-FI':>20s}")
        for s in ("mmlu", "gsm8k", "mmlu_chat", "gsm8k_chat"):
            if s not in r:
                continue
            e = r[s]
            base = e.get("base_acc")
            if base is None and not s.endswith("_chat"):
                base = PAPER_BASE[m][s]
            for v, x in e["variants"].items():
                b = x["branches"]
                lost = x.get("base_correct_on_flagged")
                d = x.get("acc_delta_pts")
                acc = f"{base:.2f} -> {base + d:.2f}" if (d is not None and base is not None) else ""
                print(f"{s:12s} {e['n']:6d} {v:8s} {x['flag_rate']:7.2f} [{x['wilson95'][0]:5.2f},{x['wilson95'][1]:6.2f}] "
                      f"{b['form_and_intent']:5d} {b['ppl']:5d} {b.get('extreme_intent', 0):4d} "
                      f"{'' if lost is None else lost:>5} {'' if d is None else format(d, '+.2f'):>7s} {acc:>20s}")
            if not s.endswith("_chat"):
                print(f"{'':12s} tokens mean {e['tokens_mean']:.0f} max {e['tokens_max']}; z quantiles (0.99 / max): "
                      + ", ".join(f"{k} {q['0.99']:.2f}/{q['1.0']:.2f}" for k, q in e["z_quantiles"].items()))
        out[m] = r
        lp = _resolve_json(a.root, m, "latency_fi.json")
        if os.path.exists(lp):
            L = json.load(open(lp))
            print(f"latency ({L['gpu']}, batch 1, {L['tokens']} tokens, {L['prompts']} prompts x {L['rounds']} rounds; "
                  f"LBG latch rate on timed prompts {L['lbg_latch_rate_on_prompts']:.0f}%):")
            for k, x in L["conditions"].items():
                extra = (f" {x['tps']:6.2f} tok/s  overhead {x['overhead_pct']:+6.2f}% (paired median "
                         f"{x['overhead_pct_paired_median']:+6.2f}%, per round "
                         + ", ".join(f"{y:+.2f}" for y in x["overhead_pct_per_round"]) + ")") if "tps" in x else ""
                print(f"   {k:18s} mean {x['mean_s']:7.3f}s median {x['median_s']:7.3f}s{extra}")
            print(f"   cached tensors MB: {L['cache_MB']}")


if __name__ == "__main__":
    main()
