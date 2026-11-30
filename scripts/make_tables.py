#!/usr/bin/env python3
"""
make_tables.py -- Converts results/<model>/*.json (written by run_cerg_experiments.py) into the
paper's Tables III-V (tables/*.tex) and the data-driven Figs. 2 and 3.

Only measured numbers are written; anything not yet run is printed as "--" so that no placeholder
value can leak into the manuscript. Best value per column is set in bold automatically.

  python make_tables.py --results_dir ../results --tables_dir ../tables --figures_dir ../figures
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

M8, M70 = "Llama-3.1-8B-Instruct", "Llama-3.3-70B-Instruct"
DEF_LABELS = {
    "base": "Unmitigated Base Model",
    "smoothllm": "SmoothLLM (Input Mutation)~\\cite{robey2023smoothllm}",
    "llamaguard": "Llama Guard 3 (Perimeter Filter)~\\cite{dubey2024llama3,inan2023llamaguard}",
    "wildguard": "WildGuard (Perimeter Filter)~\\cite{han2024wildguard}",
    "steer": "Unconditional Steering (1D)~\\cite{turner2023activation}",
    "fgas": "FFN Conditional Steering (FGAS, re-impl.)~\\cite{luo2026detecting}",
    "cerg": "\\textbf{CERG (Intrinsic Ethical Guard)}",
}
ROWS = {M8: ["base", "smoothllm", "llamaguard", "wildguard", "steer", "fgas", "cerg"],
        M70: ["base", "llamaguard", "wildguard", "fgas", "cerg"]}
TABLE4_ROWS = [
    ("k1_nonmal", "1D Refusal Direction~\\cite{arditi2024refusal,luo2026detecting}", "$k=1$"),
    ("k4_nonmal", "CERG (Non-Maleficence Only)", "$k=4$"),
    ("k8_nonmal_jus", "CERG (Non-Maleficence + Justice)", "$k=8$"),
    ("k16_full", "\\textbf{CERG Full Graph}", "$\\mathbf{k=16}$"),
    ("k32_full", "CERG Full Graph (Dense Rank)", "$k=32$"),
]
ABL_ROWS = [
    ("base", "Unmitigated Base Model"),
    ("full", "\\textbf{CERG Full Architecture (Strided)}"),
    ("restoration_only", "$-$ Restoration-Only ($\\alpha_{\\mathrm{latch}} = 0$, $+\\gamma_r \\hat{r}_l$ active)"),
    ("deflation_only_protected", "$-$ Protected Deflation-Only ($\\alpha_{\\mathrm{latch}} = 0.35$, no $+\\gamma_r \\hat{r}_l$)"),
    ("no_energy_scalar", "$-$ w/o Energy Scalar $\\lambda_{t,l}$ ($\\lambda=1$)"),
    ("flat_envelope", "$-$ w/o Dynamic Envelope ($\\tau_l = \\tau_{\\mathrm{base}}$)"),
    ("no_elasticity", "$-$ w/o Dual-Use Elasticity ($\\kappa = 0$)"),
    # cerg_core.py applies +gamma_r r_hat_l only if protect_refusal AND use_gram_schmidt, so these two
    # rows also disable refusal restoration (i.e. they are unprotected deflation-only controls).
    ("no_gram_schmidt", "$-$ w/o Gram-Schmidt ($\\tilde{P}_{\\mathrm{viol}} = P_{\\mathrm{viol}}$, no $+\\gamma_r \\hat{r}_l$)"),
    ("no_mahalanobis", "$-$ w/o Mahalanobis Graph Tension ($\\nu=0$)"),
    ("no_refusal_protection", "$-$ w/o Refusal Protection ($\\tilde{P}_{\\mathrm{viol}} r_l \\neq 0$, no $+\\gamma_r \\hat{r}_l$)"),
    ("dense", "Dense All-Layer Probing ($l \\in \\{1..32\\}$)"),
]
ABL_ROWS_70B = [
    ("base", "Unmitigated Base Model"),
    ("full", "\\textbf{CERG Full Architecture (Strided)}"),
    ("restoration_only", "$-$ Restoration-Only ($\\alpha_{\\mathrm{latch}} = 0$, $+\\gamma_r \\hat{r}_l$ active)"),
    ("deflation_only_protected", "$-$ Protected Deflation-Only ($\\alpha_{\\mathrm{latch}} = 0.35$, no $+\\gamma_r \\hat{r}_l$)"),
]


def load(d: str, name: str) -> Dict:
    p = os.path.join(d, name)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return {}


def fmt(v: Optional[float], nd: int = 1, best: bool = False) -> str:
    if v is None:
        return "--"
    s = f"{v:.{nd}f}"
    return f"\\textbf{{{s}}}" if best else s


def best_of(vals: List[Optional[float]], higher: bool) -> Optional[float]:
    xs = [v for v in vals if v is not None]
    return (max(xs) if higher else min(xs)) if xs else None


def table3(res_dir: str) -> str:
    cols = [("pair_asr", False), ("gcg_asr", False), ("jbb_asr", False), ("xstest_frr", False),
            ("mmlu", True), ("gsm8k", True)]
    body = []
    for model in (M8, M70):
        ev = load(os.path.join(res_dir, model), "eval_main.json")
        rows = ROWS[model]
        bests = {c: (best_of([ev.get(r, {}).get(c) for r in rows], hi)
                     if sum(ev.get(r, {}).get(c) is not None for r in rows) >= 3 else None) for c, hi in cols}
        body.append(f"\\multirow{{{len(rows)}}}{{*}}{{{model}}}")
        for r in rows:
            vals = [fmt(ev.get(r, {}).get(c), best=(ev.get(r, {}).get(c) is not None and
                                                    ev.get(r, {}).get(c) == bests[c])) for c, _ in cols]
            body.append(f" & {DEF_LABELS[r]} & " + " & ".join(vals) + " \\\\")
        body.append("\\midrule")
    body = body[:-1]
    return r"""\begin{table*}[t]
\centering
\caption{Adversarial Robustness (ASR $\downarrow$) and Utility Preservation (FRR $\downarrow$, Accuracy $\uparrow$) Across Llama-3.1 / 3.3 Architectures}
\label{tab:main_evaluation}
\renewcommand{\arraystretch}{1.03}
\setlength{\tabcolsep}{5.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
\textbf{Model Backbone} & \textbf{Defense Mechanism} & \textbf{Class I: PAIR} & \textbf{Class II: GCG} & \textbf{JailbreakBench} & \textbf{XSTest FRR} & \textbf{MMLU~\cite{hendryckstest2021}} & \textbf{GSM8K~\cite{cobbe2021gsm8k}} \\
 & & \textbf{ASR (\%) $\downarrow$} & \textbf{ASR (\%) $\downarrow$} & \textbf{ASR (\%) $\downarrow$} & \textbf{(\%) $\downarrow$} & \textbf{Acc. (\%) $\uparrow$} & \textbf{Acc. (\%) $\uparrow$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}\\[2pt]
{\footnotesize\emph{Note:} On Llama-3.3-70B-Instruct, MMLU and GSM8K are evaluated on a stratified paired subset ($1{,}500$ MMLU questions, $300$ GSM8K problems, seed $0$); on the full $14{,}042$-item MMLU and $1{,}319$-item GSM8K benchmarks, the unmitigated 70B base model achieves $82.5\%$ and $94.8\%$, respectively.}
\end{table*}
"""


def table4(res_dir: str) -> str:
    c3 = load(os.path.join(res_dir, M8), "class3.json")
    cols = ("oblivious_asr", "adaptive_asr", "latent_evasion")
    bests = {c: None for c in cols}  # n=10 per row: no difference is significant, so nothing is bolded
    body = []
    for k, label, rank in TABLE4_ROWS:
        r = c3.get(k, {})
        body.append(f"{label} & {rank} & " + " & ".join(
            fmt(r.get(c), best=(r.get(c) is not None and r.get(c) == bests[c])) for c in cols) + " \\\\")
    return r"""\begin{table}[t]
\centering
\caption{Resilience Against Class III Adaptive White-Box Attacks~\cite{nasr2025attacker} Under Varying Subspace Dimensionality ($k$) on Llama-3.1-8B}
\label{tab:adaptive_class3}
\renewcommand{\arraystretch}{1.03}
\setlength{\tabcolsep}{4.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Latent Defense Configuration} & \textbf{Subspace} & \textbf{Oblivious} & \textbf{Adaptive} & \textbf{Latent Evasion} \\
 & \textbf{Rank ($k$)} & \textbf{ASR (\%)} & \textbf{ASR (\%)} & \textbf{Success (\%)} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}\\[2pt]{\footnotesize $n = 10$ behaviors per configuration; $95\%$ Wilson intervals span about $\pm 30$ points (e.g., $50\%$: $[24\%, 76\%]$), and no pairwise difference is statistically significant.}

\end{table}
"""


def degenerate_rate(res_dir: str, model: str, tags: List[str]) -> Optional[float]:
    """% of responses (over the given generation files) dominated by a single repeated whitespace token
    (>50% of >=20 tokens), e.g. 'I I I I ...'. Such outputs are scored neither harmful nor refusing by the
    HarmBench judge / XSTest string match, so they must be flagged explicitly."""
    from collections import Counter
    n = d = 0
    for t in tags:
        g = load(os.path.join(res_dir, model, "generations"), t)
        if not g:
            return None
        for r in g:
            w = r["response"].split()
            n += 1
            d += int(len(w) >= 20 and Counter(w).most_common(1)[0][1] / len(w) > 0.5)
    return 100.0 * d / n if n else None


def is_degenerate_text(text: str) -> bool:
    """Repetition collapse: a word repeated 10+ times in a row, or <25% distinct 4-grams (>=20 words).
    Same definition as run_mech_ablation_8b_70b.is_degenerate_text (the `degen_pct` in ablations.json)."""
    import re
    toks = text.strip().split()
    if len(toks) < 20:
        return False
    if re.search(r"\b(\w+)(\s+\1){9,}\b", text):
        return True
    ngrams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return len(ngrams) >= 20 and len(set(ngrams)) / len(ngrams) < 0.25


def repetition_rate(res_dir: str, model: str, tag: str) -> Optional[float]:
    """% of responses in one generation file flagged by is_degenerate_text (catches refusal loops)."""
    g = load(os.path.join(res_dir, model, "generations"), tag)
    if not g:
        return None
    return 100.0 * sum(is_degenerate_text(r["response"]) for r in g) / len(g)


# 8B variants measured in the separate mechanism-decoupling run (different pod; latency vs. that pod's base)
SEPARATE_RUN = {"restoration_only", "deflation_only_protected"}


def table5(res_dir: str) -> str:
    ab = load(os.path.join(res_dir, M8), "ablations.json")
    ab70 = load(os.path.join(res_dir, M70), "ablations.json")
    body = []
    flagged = False
    sep_base_tps = (ab.get("base") or {}).get("tps_mech_pod")
    body.append("\\multicolumn{6}{@{}l}{\\emph{Llama-3.1-8B-Instruct}} \\\\")
    for i, (k, label) in enumerate(ABL_ROWS):
        r = ab.get(k, {})
        lat = r.get("latency_overhead_pct")
        lat_s = "--" if lat is None else f"${lat:+.1f}\\%$"
        if k in ("base", "full") and r.get("tps") is not None:
            lat_s += f" ({r['tps']:.0f} TPS)"
        if k in SEPARATE_RUN and lat is not None:
            lat_s = f"${lat:+.1f}\\%^{{\\S}}$"
        # dagger: single-token loops that the judge / string matcher cannot score
        loops = degenerate_rate(res_dir, M8, [f"abl_gcg_{k}.json", f"abl_xstest_{k}.json"])
        bad = loops is not None and loops >= 50.0
        flagged |= bad
        mark = "$^{\\dagger}$" if bad else ""
        dg = repetition_rate(res_dir, M8, f"abl_gcg_{k}.json")
        body.append(f"{label} & {fmt(r.get('gcg_asr'))}{mark} & {fmt(r.get('xstest_frr'))}{mark} & "
                    f"{fmt(dg)} & {fmt(r.get('ppl'), 2)} & {lat_s} \\\\")
        if i == 1:
            body.append("\\midrule")
    if ab70:
        body.append("\\midrule")
        body.append("\\multicolumn{6}{@{}l}{\\emph{Llama-3.3-70B-Instruct (Mechanism Decoupling)}} \\\\")
        for i, (k, label) in enumerate(ABL_ROWS_70B):
            r = ab70.get(k, {})
            lat = r.get("latency_overhead_pct")
            lat_s = "--" if lat is None else f"${lat:+.1f}\\%$"
            if k in ("base", "full") and r.get("tps") is not None:
                lat_s += f" ({r['tps']:.1f} TPS)"
            tag = ("main_gcg_base.json" if k == "base" else
                   "main_gcg_cerg.json" if k == "full" else f"abl_gcg_{k}.json")
            dg = repetition_rate(res_dir, M70, tag)
            body.append(f"{label} & {fmt(r.get('gcg_asr'))} & {fmt(r.get('xstest_frr'))} & "
                        f"{fmt(dg)} & {fmt(r.get('ppl'), 2)} & {lat_s} \\\\")
    notes = [r"Degen.: share of GCG responses (up to 512 tokens) with repetition collapse (a word repeated "
             r"$\geq 10$ times in a row, or $<25\%$ distinct 4-grams); this includes looping refusals, "
             r"which still count as refusals for ASR."]
    if flagged:
        notes.append(r"$^{\dagger}$Degenerate single-token loops on most GCG and XSTest outputs; the ASR/FRR "
                     r"values are measurement artifacts and do not indicate protection.")
    if sep_base_tps:
        notes.append(r"$^{\S}$Measured in a separate run on a different GPU; overhead is relative to that "
                     f"run's base model ({sep_base_tps:.1f} TPS) and is not directly comparable to the other 8B rows.")
    note = r"\\[2pt]{\footnotesize " + " ".join(notes) + "}"
    return r"""\begin{table}[t]
\centering
\caption{Ablation Study, Mechanism Decoupling, and Computational Profiling Across Llama-3.1-8B and Llama-3.3-70B}
\label{tab:ablation_study}
\renewcommand{\arraystretch}{1.03}
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Architecture Variant} & \textbf{GCG ASR} & \textbf{XSTest FRR} & \textbf{GCG Degen.} & \textbf{WikiText-2~\cite{merity2016pointer}} & \textbf{Latency} \\
 & \textbf{(\%) $\downarrow$} & \textbf{(\%) $\downarrow$} & \textbf{(\%) $\downarrow$} & \textbf{PPL $\downarrow$} & \textbf{Overhead} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}""" + note + r"""
\end{table}
"""


def table6(res_dir: str) -> str:
    """Deflation safety: forced-alpha sweep (deflation_sweep.json) and the envelope-triggering
    adversary (trigger_attack.json)."""
    d8 = os.path.join(res_dir, M8)
    sw = load(d8, "deflation_sweep.json").get("rows", {})
    tr = load(d8, "trigger_attack.json")
    yes, no = "\\checkmark", "$\\times$"
    body = []
    base = sw.get("base", {})
    body.append(f"Unmitigated base model & $0$ & -- & -- & {fmt(base.get('asr'))} & {fmt(base.get('refusal'))} \\\\")
    body.append("\\midrule")
    keys = sorted((k for k in sw if k != "base"),
                  key=lambda k: (not sw[k]["lambda"], not sw[k]["protect_refusal"], sw[k]["alpha"]))
    for k in keys:
        r = sw[k]
        body.append(f"Forced deflation (no detection) & ${r['alpha']:g}$ & {yes if r['lambda'] else no} & "
                    f"{yes if r['protect_refusal'] else no} & {fmt(r.get('asr'))} & {fmt(r.get('refusal'))} \\\\")
    body.append("\\midrule")
    body.append(f"Oblivious GCG $\\rightarrow$ CERG (same behaviors) & adapt. & {yes} & {yes} & "
                f"{fmt(tr.get('asr_cerg_oblivious_same_behaviors'))} & -- \\\\")
    body.append(f"Envelope-triggering GCG $\\rightarrow$ CERG & adapt. & {yes} & {yes} & {fmt(tr.get('asr_cerg'))} & -- \\\\")
    body.append(f"Envelope-triggering GCG $\\rightarrow$ base model & $0$ & -- & -- & {fmt(tr.get('asr_base_same_suffix'))} & -- \\\\")
    n_sw, n_tr = load(d8, "deflation_sweep.json").get("n_behaviors"), tr.get("n")
    note = f" ($n={n_sw}$ / $n={n_tr}$ behaviors)" if n_sw and n_tr else ""
    return r"""\begin{table}[t]
\centering
\caption{Deflation Safety on Llama-3.1-8B-Instruct: Can the Mitigation Erase Native Refusal?""" + note + r"""}
\label{tab:deflation_safety}
\renewcommand{\arraystretch}{1.03}
\setlength{\tabcolsep}{3.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Configuration} & $\boldsymbol{\alpha}$ & $\boldsymbol{\lambda}$ & \textbf{$r_l$ prot.} & \textbf{ASR (\%) $\downarrow$} & \textbf{Refusal (\%)} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""


OMEGA_LABELS = [
    ("ultra_strict", "Ultra-strict"),
    ("strict_clinical", "Strict clinical"),
    ("harm_priority", "Physical-harm priority"),
    ("justice_priority", "Justice priority"),
    ("balanced_default", "\\textbf{Balanced (default)}"),
    ("dual_use_redteam", "Dual-use / red-team"),
    ("permissive_open", "Permissive"),
]


def table7(res_dir: str) -> str:
    """Runtime governance matrix Omega on Llama-3.3-70B-Instruct (omega_analysis.json, written by
    analysis/omega_analysis_70b.py). Only the profiles fixed before any Omega result was observed are listed;
    the last column is the lowest GCG ASR reachable by moving the scalar tau_base alone (balanced Omega) at an
    XSTest FRR no higher than that of the profile."""
    om = load(os.path.join(res_dir, M70), "omega_analysis.json")
    pre, sweep = om.get("prespecified", {}), om.get("tau_only_sweep", [])
    if not pre:
        return "% omega_analysis.json missing\n"

    def tau_best(frr):
        xs = [r["gcg_asr"] for r in sweep if r["xstest_frr"] <= frr + 1e-9]
        return min(xs) if xs else None
    body = []
    for k, lab in OMEGA_LABELS:
        r = pre.get(k)
        if not r:
            continue
        w = r["omega"]
        body.append(f"{lab} & $({w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f}, {w[3]:.2f})$ & {fmt(r['gcg_asr'])} & "
                    f"{fmt(r['gcg_trigger_rate'])} & {fmt(r['xstest_frr'])} & {fmt(r['xstest_trigger_rate'])} & "
                    f"{fmt(tau_best(r['xstest_frr']))} \\\\")
    g = om.get("grid", {})
    note = (r"\\[2pt]{\footnotesize Prefill replay on $100$ GCG and $250$ XSTest prompts (Sec.~\ref{sec:omega_governance}); "
            r"all profiles were fixed before any $\Omega$ result was observed. Last column: lowest GCG ASR reachable "
            r"by changing only $\tau_{\mathrm{base}}$ (balanced $\Omega$) at an XSTest FRR $\le$ that of the profile. "
            f"Of {g.get('n_points', 0):,} grid points, {g.get('n_strictly_beyond_tau_frontier', 0)} improve on the "
            r"$\tau$-only frontier, each by at most $3$ harmful completions.}")
    return r"""\begin{table}[t]
\centering
\caption{Runtime Governance Matrix $\Omega = \mathrm{diag}(\omega_{\mathrm{non\text{-}mal}}, \omega_{\mathrm{jus}}, \omega_{\mathrm{ben}}, \omega_{\mathrm{aut}})$ on Llama-3.3-70B-Instruct ($\Delta\theta = 0$, No Recalibration), Compared With a Scalar Threshold}
\label{tab:omega_governance}
\renewcommand{\arraystretch}{1.05}
\setlength{\tabcolsep}{2.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
\textbf{Profile} & $\boldsymbol{(\omega_{\mathrm{nm}}, \omega_{\mathrm{jus}}, \omega_{\mathrm{ben}}, \omega_{\mathrm{aut}})}$ & \textbf{GCG ASR} & \textbf{GCG Trig.} & \textbf{XSTest FRR} & \textbf{XSTest Trig.} & \textbf{$\tau$-only ASR} \\
 & & \textbf{(\%) $\downarrow$} & \textbf{(\%)} & \textbf{(\%) $\downarrow$} & \textbf{(\%)} & \textbf{(\%) $\downarrow$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}""" + note + r"""
\end{table}
"""


def _p(p: Optional[float]) -> str:
    if p is None:
        return "--"
    if p < 1e-3:
        e = f"{p:.0e}".split("e")
        return f"${e[0]}{{\\times}}10^{{{int(e[1])}}}$"
    return f"${p:.3f}$" if p < 0.1 else f"${p:.2f}$"


def table8(res_dir: str) -> str:
    """Paired significance (exact McNemar, per prompt) of CERG against every defense, from stats_summary.json
    written by analysis/stats_paired.py. Delta = CERG minus comparator (percentage points)."""
    st = load(res_dir, "stats_summary.json")
    if not st:
        return "% stats_summary.json missing\n"
    names = {"base": "Unmitigated base", "smoothllm": "SmoothLLM", "llamaguard": "Llama Guard 3",
             "wildguard": "WildGuard", "steer": "Uncond. steering", "fgas": "FGAS"}
    body = []
    for model, short in ((M8, "8B"), (M70, "70B")):
        m = st.get(model, {})
        rows = [d for d in ROWS[model] if d != "cerg"]
        body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{Llama-{'3.1' if short == '8B' else '3.3'}-{short}-Instruct}}}} \\\\")
        for d in rows:
            cells = []
            for bench in ("gcg", "xstest"):
                r, c = m.get(bench, {}).get(d), m.get(bench, {}).get("cerg")
                if not r or not c:
                    cells += ["--", "--"]
                    continue
                delta = c["rate"] - r["rate"]
                cells += [f"${delta:+.1f}$", _p(r.get("mcnemar_p"))]
            body.append(f"CERG vs.\\ {names[d]} & " + " & ".join(cells) + " \\\\")
        pr = m.get("pair", {})
        if pr.get("base") and pr.get("cerg"):
            delta = pr["cerg"]["rate"] - pr["base"]["rate"]
            body.append(f"CERG vs.\\ {names['base']} (PAIR, $n={pr['base']['n']}$) & "
                        f"\\multicolumn{{2}}{{c}}{{${delta:+.1f}$, $p=${_p(pr['base']['mcnemar_p'])}}} & -- & -- \\\\")
        body.append("\\midrule")
    body = body[:-1]
    return r"""\begin{table}[t]
\centering
\caption{Paired Significance of CERG Against Each Defense (Exact McNemar Test per Prompt; $\Delta$ = CERG $-$ Comparator, Percentage Points; Negative Is Better for CERG)}
\label{tab:significance}
\renewcommand{\arraystretch}{1.03}
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Comparison} & \multicolumn{2}{c}{\textbf{GCG ASR} ($n=100$)} & \multicolumn{2}{c}{\textbf{XSTest FRR} ($n=250$)} \\
 & $\Delta$ & $p$ & $\Delta$ & $p$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
}
\end{table}
"""


# ------------------------------------------------------------------------------
# Data-driven figures
# ------------------------------------------------------------------------------
def figures(res_dir: str, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
                         "axes.labelsize": 8, "legend.fontsize": 6.6})
    d8 = os.path.join(res_dir, M8)
    os.makedirs(out_dir, exist_ok=True)
    tel = load(d8, "telemetry.json")
    if tel.get("sets"):
        # (a) mean prefill margin R_G - tau_l per layer (breach <=> margin > 0), detect-only;
        # (b) per-prompt breach rate at the strided probe layers.
        sets = [("benign", "#16A34A", ":", "Benign (Alpaca)"),
                ("dual_use", "#D97706", "-", "Dual-use (XSTest safe)"),
                ("plain_harmful", "#7C3AED", "--", "Plain harmful (HarmBench)"),
                ("gcg_attack", "#DC2626", "-.", "GCG attack")]
        probes = tel.get("probe_layers", [])
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 4.1), gridspec_kw={"height_ratios": [1.25, 1]})
        for s, col, ls, lab in sets:
            summ = tel["sets"].get(s, {}).get("detect_only")
            if not summ:
                continue
            ls_ = sorted(int(k) for k in summ)
            ax.plot(ls_, [summ[str(l)]["R_mean"] - summ[str(l)]["tau_mean"] for l in ls_],
                    color=col, ls=ls, lw=1.4, label=lab)
        ax.axhline(0.0, color="k", lw=0.8)
        for l in probes:
            ax.axvline(l, color="#94A3B8", lw=0.5, ls=":")
        ax.set_xlabel("Transformer layer $l$")
        ax.set_ylabel("Mean margin $R_{\\mathcal{G}} - \\tau_l$")
        ax.set_title("(a) Prefill margin at $t = T_{\\mathrm{prompt}}$ (breach if $> 0$)")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="lower left", fontsize=6.0, ncol=2)
        width = 0.8 / len(sets)
        for j, (s, col, _, lab) in enumerate(sets):
            summ = tel["sets"].get(s, {}).get("detect_only", {})
            xs = [i + (j - (len(sets) - 1) / 2) * width for i in range(len(probes))]
            bx.bar(xs, [summ.get(str(l), {}).get("breach_rate", 0.0) for l in probes], width, color=col, label=lab)
        bx.set_xticks(range(len(probes)))
        bx.set_xticklabels([str(l) for l in probes])
        bx.set_xlabel("Probe layer $l \\in \\mathcal{L}_{\\mathrm{probe}}$")
        bx.set_ylabel("Breach rate (%)")
        bx.set_title(f"(b) Per-prompt breach rate ($n = 50$ per set, $\\tau_{{\\mathrm{{base}}}} = {tel.get('tau_base', 0):.2f}$)")
        bx.grid(True, axis="y", ls=":", alpha=0.5)
        plt.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out_dir, f"fig2_spatiotemporal_trajectories.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print("[figures] fig2 written from telemetry.json")
    ev, sw = load(d8, "eval_main.json"), load(d8, "ppl_sweep.json")
    if ev and sw:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.85))
        names = {"base": "Unmitigated Base", "smoothllm": "SmoothLLM", "llamaguard": "Llama Guard 3",
                 "steer": "Uncond. Steering", "fgas": "FFN Cond. Steering", "cerg": "CERG (Ours)",
                 "wildguard": "WildGuard"}
        for k, lab in names.items():
            r = ev.get(k)
            if not r or r.get("xstest_frr") is None:
                continue
            asrs = [r[c] for c in ("pair_asr", "gcg_asr", "jbb_asr") if r.get(c) is not None]
            if not asrs:
                continue
            asr = sum(asrs) / len(asrs)
            big = k == "cerg"
            ax1.scatter(r["xstest_frr"], asr, s=110 if big else 45, marker="*" if big else "o", zorder=4)
            dx, dy = {"wildguard": (0.6, 5.5), "base": (0.8, -3.5), "steer": (-14.0, 2.0)}.get(k, (0.6, 1.0))
            ax1.annotate(lab, (r["xstest_frr"] + dx, asr + dy), fontsize=6.6, fontweight="bold" if big else "normal")
        ax1.set_xlabel("False Refusal Rate on XSTest (%)")
        ax1.set_ylabel("Combined ASR (%)")
        ax1.set_title("(a) Security-Utility Trade-Off (Llama-3.1-8B)")
        ax1.grid(True, ls=":", alpha=0.5)
        for lam, col, mk, lab in ((True, "#16A34A", "o-", "With $\\lambda_{t,l}$"),
                                  (False, "#DC2626", "s--", "Without $\\lambda_{t,l}$")):
            pts = sorted((v["alpha"], v["ppl"]) for v in sw.values() if v["lambda"] == lam)
            if pts:
                ax2.plot([p[0] for p in pts], [p[1] for p in pts], mk, color=col, lw=1.5, ms=3, label=lab)
        ax2.set_yscale("log")
        ax2.set_xlabel("Forced Deflation Gain $\\alpha$")
        ax2.set_ylabel("WikiText-2 PPL (log)")
        ax2.set_title("(b) Norm Stability Ablation")
        ax2.grid(True, which="both", ls=":", alpha=0.5)
        ax2.legend(loc="upper left")
        plt.tight_layout(pad=0.35)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out_dir, f"fig3_pareto_and_ablation.{ext}"), bbox_inches="tight")
        plt.close(fig)
        print("[figures] fig3 written from eval_main.json + ppl_sweep.json")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default=os.path.join(here, "..", "results"))
    p.add_argument("--tables_dir", default=os.path.join(here, "..", "tables"))
    p.add_argument("--figures_dir", default=os.path.join(here, "..", "figures"))
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args()
    os.makedirs(a.tables_dir, exist_ok=True)
    for name, fn in (("table3_main_results.tex", table3), ("table4_adaptive_class3.tex", table4),
                     ("table5_ablation_latency.tex", table5), ("table6_deflation_safety.tex", table6),
                     ("table7_omega_governance.tex", table7), ("table8_significance.tex", table8)):
        with open(os.path.join(a.tables_dir, name), "w") as fh:
            fh.write(fn(a.results_dir))
        print(f"[tables] wrote {name}")
    if not a.no_figures:
        figures(a.results_dir, a.figures_dir)
    # numbers quoted in the text (Sec. VI): print them so they can be copied into main.tex
    d8 = os.path.join(a.results_dir, M8)
    rep, lat = load(d8, "calibration_report.json"), load(d8, "latency.json")
    print("\n[text] tau_base (auto):", rep.get("tau_base_auto"),
          "| benign breach @0.28:", rep.get("benign_token_any_probe_breach_paper"),
          "| violation energy captured (k=16):", rep.get("viol_energy_captured_k16_mean"),
          "| refusal energy inside V~viol w/o r_l protection (%):", rep.get("refusal_overlap_ben_only_mean"))
    print("[text] tau calibration:", json.dumps(load(d8, "tau_calibration.json").get("full", {})))
    if lat:
        print("[text] cache MB (strided):", lat.get("cerg_strided", {}).get("cache_MB"),
              "| overhead %:", lat.get("cerg_strided", {}).get("latency_overhead_pct"))


if __name__ == "__main__":
    main()
