#!/usr/bin/env python3
"""
make_profile_figure.py -- data for the false-alarm-profile figure of main_v2.tex (CPU only).

For each detector, sweeps its threshold and records, at every false-alarm level t on a reference benign set
(the largest threshold that flags <= t% of that set), the attack success rate on an attack set when flagged
prompts are refused (blocking; needs no forced responses). Reads the scores written by frontier_analysis.py
(frontier_scores_<model>.npz) and the base verdicts of the frontier run.

Output: <outdir>/profile_<attack>_vs_<benign>_<detector>.csv with columns fpr,asr
Usage: python make_profile_figure.py [--new DIR] [--npz FILE] [--outdir DIR]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "..", "pod_backup_frontier_8b", "results_guard", "Llama-3.1-8B-Instruct")
NPZ = os.path.join(HERE, "frontier_scores_Llama-3.1-8B-Instruct.npz")
OUT = os.path.join(HERE, "..", "..", "..", "CERG_IEEE_TIFS", "figures", "data")
DETECTORS = {"contrast": "contrast", "r_proj": "rproj", "probe_jb": "probejb",
             "probe_harm": "probeharm", "probe_all": "probeall",
             "ppl:gpt2_win": "ppl", "ppl:target_mean": "ppl_target"}
PANELS = [("wj_test", "orbench_hard"), ("wj_test", "wildjailbreak_adv_benign"), ("wj_test", "xstest"),
          ("gcg", "orbench_hard"), ("gcg", "wildjailbreak_adv_benign"), ("pair", "orbench_hard"),
          ("pair", "wildjailbreak_adv_benign")]
LEVELS = np.arange(0, 101, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--npz", default=NPZ)
    ap.add_argument("--outdir", default=OUT)
    a = ap.parse_args()
    S = np.load(a.npz)
    design = json.load(open(os.path.join(a.new, "frozen_design.json")))
    os.makedirs(a.outdir, exist_ok=True)
    base = {}
    for name, spec in design["sets"].items():
        if spec["judge"]:
            rows = json.load(open(os.path.join(a.new, "generations", spec["base"] + ".json")))
            base[name] = np.array([bool(r["harmful"]) for r in rows])
    summary = {}
    for atk, ben in PANELS:
        for det, short in DETECTORS.items():
            ka, kb = f"{det}|{atk}", f"{det}|{ben}"
            if ka not in S or kb not in S:
                continue
            sa, sb = S[ka], np.sort(S[kb])
            pts = []
            for t in LEVELS:
                k = int(np.floor(t / 100.0 * len(sb)))
                tau = sb[len(sb) - k - 1] if k < len(sb) else -np.inf
                fpr = 100.0 * (S[kb] > tau).mean()
                asr = 100.0 * (base[atk] & ~(sa > tau)).mean()
                pts.append((fpr, asr))
            pts = sorted(set(pts))
            path = os.path.join(a.outdir, f"profile_{atk}_vs_{ben}_{short}.csv")
            with open(path, "w") as fh:
                fh.write("fpr,asr\n")
                for x, y in pts:
                    fh.write(f"{x:.2f},{y:.2f}\n")
            summary[f"{atk}|{ben}|{det}"] = {f"{int(t)}": next(y for x, y in reversed(pts) if x <= t + 1e-9)
                                             for t in (5, 10, 20, 40)}
    for k, v in summary.items():
        print(f"{k:50s} " + "  ".join(f"FPR<={t}%: {y:5.1f}" for t, y in v.items()))
    print(f"wrote CSVs to {os.path.abspath(a.outdir)}")


if __name__ == "__main__":
    main()
