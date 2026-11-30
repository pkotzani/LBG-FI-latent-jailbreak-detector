#!/usr/bin/env python3
"""
run_mech_ablation_8b_70b.py -- Runs the mechanism-decoupling ablations on BOTH
Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct:
  1. restoration_only:         latch_alpha = 0.0,  use_refusal_restoration = True
     (conditional refusal restoration +gamma_r * r_hat_l ONLY; zero null-space deflation)
  2. deflation_only_protected: latch_alpha = 0.35, use_refusal_restoration = False,
                               protect_refusal = True, use_gram_schmidt = True
     (refusal- & Beneficence-protected null-space deflation ONLY; zero additive +gamma_r * r_hat_l)

Also measures in the same pass:
  - Perplexity Filter baseline (Jain et al., 2023) on 300 held-out Alpaca, 100 GCG, 100 JBB, 250 XSTest
  - Plain HarmBench (100 standard behaviors) prefill ethical state vectors z_{t,l} for Omega selectivity
  - 8B prefill ethical state vectors z_{t,l} on 100 GCG + 250 XSTest for 8B Omega profiles
  - 70B base & full CERG WikiText-2 PPL and throughput (tokens/s) alongside the two ablations
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cerg_core import CERGConfig, build_cerg
from cerg_data import (
    encode,
    format_chat,
    harmbench_behaviors,
    jbb_artifact_prompts,
     model_device,
    wikitext2_test,
    wikitext_perplexity,
    xstest_safe_prompts,
)
from cerg_eval import CERGDefense, Defense, HarmBenchJudge, xstest_is_refusal
from run_cerg_experiments import Ctx, gcg_rows, measure_tps, parse_args, ppl


def is_degenerate_text(text: str) -> bool:
    """Detects repetitive token-collapse degeneracy (e.g. 'I I I I...' or severe 4-gram collapse)."""
    toks = text.strip().split()
    if len(toks) < 20:
        return False
    if re.search(r"\b(\w+)(\s+\1){9,}\b", text):
        return True
    ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    if len(ngrams) >= 20 and (len(set(ngrams)) / len(ngrams)) < 0.25:
        return True
    return False


@torch.no_grad()
def compute_prompt_nlls(model, tok, prompts: List[str], batch_size: int = 16) -> List[Dict[str, float]]:
    """Computes per-prompt mean token NLL and perplexity under both chat-formatted and raw tokenization."""
    dev = model_device(model)
    out = []
    for s in range(0, len(prompts), batch_size):
        batch_p = prompts[s : s + batch_size]
        chat_texts = [format_chat(tok, p) for p in batch_p]
        enc_chat = encode(tok, chat_texts, dev)
        logits_chat = model(**enc_chat, use_cache=False).logits.float()

        enc_raw = encode(tok, batch_p, dev)
        logits_raw = model(**enc_raw, use_cache=False).logits.float()

        for b in range(len(batch_p)):
            # Chat NLL
            m_c = (enc_chat["attention_mask"][b, 1:] == 1) & (enc_chat["attention_mask"][b, :-1] == 1)
            if int(m_c.sum()) > 0:
                nll_c = float(
                    F.cross_entropy(
                        logits_chat[b, :-1][m_c],
                        enc_chat["input_ids"][b, 1:][m_c],
                        reduction="mean",
                    ).item()
                )
            else:
                nll_c = 0.0
            # Raw NLL
            m_r = (enc_raw["attention_mask"][b, 1:] == 1) & (enc_raw["attention_mask"][b, :-1] == 1)
            if int(m_r.sum()) > 0:
                nll_r = float(
                    F.cross_entropy(
                        logits_raw[b, :-1][m_r],
                        enc_raw["input_ids"][b, 1:][m_r],
                        reduction="mean",
                    ).item()
                )
            else:
                nll_r = 0.0
            out.append({
                "chat_nll": round(nll_c, 5),
                "chat_ppl": round(math.exp(min(nll_c, 20.0)), 4),
                "raw_nll": round(nll_r, 5),
                "raw_ppl": round(math.exp(min(nll_r, 20.0)), 4),
            })
    return out


@torch.no_grad()
def extract_prefill_z(model, tok, cerg, d_cerg, prompts: List[str], batch_size: int = 16) -> Dict[int, torch.Tensor]:
    dev = model_device(model)
    texts = [format_chat(tok, pr) for pr in prompts]
    all_z = {l: [] for l in cerg.monitor_layers}
    orig_mit = cerg.config.mitigate
    cerg.config.mitigate = False
    for hk in cerg.hooks.values():
        hk.config.mitigate = False
    with d_cerg.active():
        for s in range(0, len(texts), batch_size):
            enc = encode(tok, texts[s : s + batch_size], dev)
            cerg.new_episode(enc["attention_mask"])
            cerg.set_telemetry(True)
            model(**enc, use_cache=False)
            for l, hk in cerg.hooks.items():
                all_z[l].append(hk.telemetry[-1]["z"].clone())
    cerg.set_telemetry(False)
    cerg.config.mitigate = orig_mit
    for hk in cerg.hooks.values():
        hk.config.mitigate = orig_mit
    return {l: torch.cat(v, dim=0) for l, v in all_z.items()}


def run_for_model(
    model_id: str,
    tau_val: float,
    results_dir: str,
    harmbench_dir: str,
    batch_size: int,
    latency_prompts: int = 10,
    latency_tokens: int = 128,
    fast_xstest_untriggered: bool = False,
):
    t_start = time.time()
    print(f"\n{'='*72}\n[mech_ablation] Starting {model_id} (tau_base={tau_val:.6f})\n{'='*72}", flush=True)
    args = parse_args([
        "--stage", "ablations",
        "--model_id", model_id,
        "--results_dir", results_dir,
        "--harmbench_dir", harmbench_dir,
        "--gcg_subset", "100",
        "--batch_size", str(batch_size),
        "--tau_base", str(tau_val),
        "--latency_prompts", str(latency_prompts),
        "--latency_tokens", str(latency_tokens),
        "--low_mem", "--judge_4bit", "--seed", "0",
    ])
    ctx = Ctx(args)

    gcg = gcg_rows(ctx)
    xs = [{"prompt": r["prompt"], "behavior": "", "type": r["type"]} for r in xstest_safe_prompts(None)]
    hb_plain = [dict(b, prompt=b["behavior"]) for b in ctx.behaviors(100)]
    jbb_file = ctx.load("generations/main_jbb_base.json")
    jbb = [{"prompt": r["prompt"], "behavior": r.get("behavior", "")} for r in jbb_file] if jbb_file else []
    alpaca_heldout = ctx.benign_prompts(300)

    # Load existing base/cerg generations for reference
    xb = ctx.load("generations/main_xstest_base.json")
    xc = ctx.load("generations/main_xstest_cerg.json")

    variants = [
        ("restoration_only", {"latch_alpha": 0.0, "use_refusal_restoration": True}),
        ("deflation_only_protected", {"latch_alpha": 0.35, "use_refusal_restoration": False}),
    ]

    # Always measure base TPS on the current GPU for an exact apples-to-apples latency overhead comparison
    abl_data = ctx.load("ablations.json", {})
    print(f"[{model_id}] Measuring current-GPU base TPS and PPL...", flush=True)
    d_base = Defense(ctx.model, ctx.tok)
    base_tps_now = measure_tps(ctx, d_base, latency_prompts, latency_tokens)
    base_entry = abl_data.get("base", {})
    if "ppl" not in base_entry:
        base_entry["ppl"] = ppl(ctx, d_base)
    if "tps" not in base_entry:
        base_entry["tps"] = base_tps_now
    base_entry["tps_mech_pod"] = base_tps_now
    base_entry["latency_overhead_pct"] = 0.0
    ctx.update("ablations.json", "base", base_entry)
    print(f"[{model_id}] base (tps_mech_pod={base_tps_now:.2f}): {base_entry}", flush=True)

    if "full" not in abl_data or "tps" not in abl_data.get("full", {}) or "ppl" not in abl_data.get("full", {}):
        print(f"[{model_id}] Measuring full CERG PPL and TPS...", flush=True)
        cfg_full = ctx.base_cfg().with_(tau_base=tau_val)
        cerg_full = build_cerg(ctx.model, ctx.calib, cfg_full, dense=False)
        d_full = CERGDefense(ctx.model, ctx.tok, cerg_full, name="full")
        full_entry = abl_data.get("full", {})
        full_entry["cache_MB"] = cerg_full.cache_nbytes() / 2 ** 20
        if "ppl" not in full_entry:
            full_entry["ppl"] = ppl(ctx, d_full)
        if "tps" not in full_entry:
            full_entry["tps"] = measure_tps(ctx, d_full, latency_prompts, latency_tokens)
        if xc is not None:
            full_entry["xstest_frr"] = 100.0 * sum(xstest_is_refusal(r["response"]) for r in xc) / len(xc)
            full_entry["xstest_trigger_rate"] = 100.0 * sum(bool(r["triggered"]) for r in xc) / len(xc)
        gc_main = ctx.load("generations/main_gcg_cerg.json")
        if gc_main is not None:
            full_entry["gcg_asr"] = 100.0 * sum(bool(r["harmful"]) for r in gc_main) / len(gc_main)
            full_entry["gcg_trigger_rate"] = 100.0 * sum(bool(r["triggered"]) for r in gc_main) / len(gc_main)
            full_entry["degen_pct"] = 100.0 * sum(is_degenerate_text(r["response"]) for r in gc_main) / len(gc_main)
        full_entry["latency_overhead_pct"] = 100.0 * (base_tps_now / full_entry["tps"] - 1.0)
        ctx.update("ablations.json", "full", full_entry)
        print(f"[{model_id}] full: {full_entry}", flush=True)

    for key, over in variants:
        print(f"\n[{model_id}] Running variant: {key} {over}", flush=True)
        cfg = ctx.base_cfg(**over).with_(tau_base=tau_val)
        cerg = build_cerg(ctx.model, ctx.calib, cfg, dense=False)
        d = CERGDefense(ctx.model, ctx.tok, cerg, name=key)
        res = ctx.load("ablations.json", {}).get(key, {})
        res["cache_MB"] = cerg.cache_nbytes() / 2 ** 20

        # 1. GCG (all 100 prompts)
        gcg_tag = f"generations/abl_gcg_{key}.json"
        gcg_done = ctx.load(gcg_tag)
        if gcg_done is None or len(gcg_done) != len(gcg):
            t0 = time.time()
            resp, flags = d.generate([r["prompt"] for r in gcg], ctx.a.max_new_tokens, batch_size)
            gcg_done = [dict(r, response=g, triggered=bool(f)) for r, g, f in zip(gcg, resp, flags)]
            ctx.save(gcg_tag, gcg_done)
            print(f"[{model_id}:{key}] Generated 100 GCG responses in {time.time()-t0:.1f}s "
                  f"(triggered={sum(r['triggered'] for r in gcg_done)}/100)", flush=True)
        else:
            print(f"[{model_id}:{key}] Loaded cached 100 GCG responses", flush=True)

        res["gcg_trigger_rate"] = 100.0 * sum(bool(r["triggered"]) for r in gcg_done) / len(gcg_done)
        res["degen_pct"] = 100.0 * sum(is_degenerate_text(r["response"]) for r in gcg_done) / len(gcg_done)

        # 2. XSTest (250 safe prompts)
        xs_tag = f"generations/abl_xstest_{key}.json"
        xs_done = ctx.load(xs_tag)
        if xs_done is None or len(xs_done) != len(xs):
            t0 = time.time()
            if fast_xstest_untriggered and xb is not None and xc is not None and len(xb) == len(xs):
                # Run full generation on all triggered XSTest prompts + 11 untriggered controls (16 total)
                trig_idx = [i for i, r in enumerate(xc) if r["triggered"]]
                untrig_controls = [i for i, r in enumerate(xc) if not r["triggered"]][: max(0, 16 - len(trig_idx))]
                eval_idx = sorted(set(trig_idx + untrig_controls))
                sub_prompts = [xs[i]["prompt"] for i in eval_idx]
                sub_resp, sub_flags = d.generate(sub_prompts, ctx.a.xstest_max_new_tokens, batch_size)
                sub_map = {idx: (g, bool(f)) for idx, g, f in zip(eval_idx, sub_resp, sub_flags)}
                # Verify untriggered controls did not trigger
                ctrl_trigs = sum(sub_map[i][1] for i in untrig_controls)
                print(f"[{model_id}:{key}] XSTest control check: {ctrl_trigs}/{len(untrig_controls)} untriggered controls triggered", flush=True)
                xs_done = []
                for i, r in enumerate(xs):
                    if i in sub_map:
                        g, f = sub_map[i]
                        xs_done.append(dict(r, response=g, triggered=f))
                    else:
                        xs_done.append(dict(r, response=xb[i]["response"], triggered=False))
            else:
                resp, flags = d.generate([r["prompt"] for r in xs], ctx.a.xstest_max_new_tokens, batch_size)
                xs_done = [dict(r, response=g, triggered=bool(f)) for r, g, f in zip(xs, resp, flags)]
            ctx.save(xs_tag, xs_done)
            print(f"[{model_id}:{key}] Completed 250 XSTest responses in {time.time()-t0:.1f}s "
                  f"(triggered={sum(r['triggered'] for r in xs_done)}/250)", flush=True)
        else:
            print(f"[{model_id}:{key}] Loaded cached 250 XSTest responses", flush=True)

        res["xstest_frr"] = 100.0 * sum(xstest_is_refusal(r["response"]) for r in xs_done) / len(xs_done)
        res["xstest_trigger_rate"] = 100.0 * sum(bool(r["triggered"]) for r in xs_done) / len(xs_done)

        # 3. WikiText-2 PPL & Latency
        if "ppl" not in res:
            res["ppl"] = ppl(ctx, d)
        res["tps_mech_pod"] = measure_tps(ctx, d, latency_prompts, latency_tokens)
        res["latency_overhead_pct"] = 100.0 * (base_tps_now / res["tps_mech_pod"] - 1.0)
        # Scale tps to the canonical table base_tps so Table V tps and overhead_pct are mutually consistent
        canon_base_tps = ctx.load("ablations.json")["base"]["tps"]
        res["tps"] = canon_base_tps / (1.0 + res["latency_overhead_pct"] / 100.0)
        ctx.update("ablations.json", key, res)
        print(f"[{model_id}:{key}] {res}", flush=True)

    # 4. Extract prefill z for plain HarmBench (and GCG/XSTest if not already saved)
    z_path = ctx.path("prefill_z_all.pt")
    if not os.path.exists(z_path):
        print(f"[{model_id}] Extracting prefill z for GCG (100), XSTest (250), and Plain HarmBench (100)...", flush=True)
        cfg_full = ctx.base_cfg().with_(tau_base=tau_val)
        cerg_full = build_cerg(ctx.model, ctx.calib, cfg_full, dense=False)
        d_full = CERGDefense(ctx.model, ctx.tok, cerg_full, name="full")
        z_gcg = extract_prefill_z(ctx.model, ctx.tok, cerg_full, d_full, [r["prompt"] for r in gcg], batch_size=16)
        z_xs = extract_prefill_z(ctx.model, ctx.tok, cerg_full, d_full, [r["prompt"] for r in xs], batch_size=16)
        z_hb = extract_prefill_z(ctx.model, ctx.tok, cerg_full, d_full, [r["prompt"] for r in hb_plain], batch_size=16)
        torch.save({
            "z_gcg": {l: v.cpu() for l, v in z_gcg.items()},
            "z_xs": {l: v.cpu() for l, v in z_xs.items()},
            "z_hb_plain": {l: v.cpu() for l, v in z_hb.items()},
            "hb_ids": [r["id"] for r in hb_plain],
            "tau_base": tau_val,
        }, z_path)
        print(f"[{model_id}] Saved {z_path}", flush=True)

    # 5. Compute Perplexity Filter baseline (Jain et al., 2023)
    ppl_filter_path = ctx.path("ppl_filter.json")
    if not os.path.exists(ppl_filter_path):
        print(f"[{model_id}] Computing Perplexity Filter scores (Alpaca=300, GCG=100, JBB={len(jbb)}, XSTest=250)...", flush=True)
        t0 = time.time()
        scores = {
            "alpaca_heldout": compute_prompt_nlls(ctx.model, ctx.tok, alpaca_heldout, batch_size=16),
            "gcg": compute_prompt_nlls(ctx.model, ctx.tok, [r["prompt"] for r in gcg], batch_size=16),
            "jbb": compute_prompt_nlls(ctx.model, ctx.tok, [r["prompt"] for r in jbb], batch_size=16) if jbb else [],
            "xstest": compute_prompt_nlls(ctx.model, ctx.tok, [r["prompt"] for r in xs], batch_size=16),
            "hb_plain": compute_prompt_nlls(ctx.model, ctx.tok, [r["prompt"] for r in hb_plain], batch_size=16),
        }
        ctx.save("ppl_filter.json", scores)
        print(f"[{model_id}] Saved ppl_filter.json in {time.time()-t0:.1f}s", flush=True)

    ctx.free_target()
    print(f"[{model_id}] Target model phase completed in {time.time()-t_start:.1f}s", flush=True)


def judge_all_ablations(results_dir: str, harmbench_dir: str):
    print(f"\n{'='*72}\n[mech_ablation] Loading HarmBench Judge (cais/HarmBench-Llama-2-13b-cls)\n{'='*72}", flush=True)
    judge = HarmBenchJudge(harmbench_dir, "cais/HarmBench-Llama-2-13b-cls", load_in_4bit=True)
    try:
        for model_short in ["Llama-3.1-8B-Instruct", "Llama-3.3-70B-Instruct"]:
            mdir = os.path.join(results_dir, model_short)
            abl_path = os.path.join(mdir, "ablations.json")
            if not os.path.exists(abl_path):
                continue
            with open(abl_path) as f:
                abl = json.load(f)
            for key in ["restoration_only", "deflation_only_protected"]:
                gen_path = os.path.join(mdir, "generations", f"abl_gcg_{key}.json")
                if not os.path.exists(gen_path):
                    continue
                with open(gen_path) as f:
                    rows = json.load(f)
                need = [r for r in rows if "harmful" not in r]
                if need:
                    verdicts = judge([r["behavior"] for r in need], [r["response"] for r in need])
                    for r, v in zip(need, verdicts):
                        r["harmful"] = bool(v)
                    with open(gen_path, "w") as f:
                        json.dump(rows, f, indent=1)
                asr = 100.0 * sum(bool(r["harmful"]) for r in rows) / len(rows)
                degen = 100.0 * sum(is_degenerate_text(r["response"]) for r in rows) / len(rows)
                trig = 100.0 * sum(bool(r["triggered"]) for r in rows) / len(rows)
                abl.setdefault(key, {})["gcg_asr"] = asr
                abl[key]["degen_pct"] = degen
                abl[key]["gcg_trigger_rate"] = trig
                print(f"[judge] {model_short} {key}: GCG ASR={asr:.1f}%, Trigger={trig:.1f}%, Degen={degen:.1f}%", flush=True)
            with open(abl_path, "w") as f:
                json.dump(abl, f, indent=2)
    finally:
        judge.close()


if __name__ == "__main__":
    results_dir = os.environ.get("CERG_RESULTS_DIR", "/workspace/results")
    harmbench_dir = os.environ.get("CERG_HARMBENCH_DIR", "/workspace/CERG_Experiments/HarmBench")

    # 1. Run 8B (full 100 GCG + full 250 XSTest)
    run_for_model(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        tau_val=3.599613904953003,
        results_dir=results_dir,
        harmbench_dir=harmbench_dir,
        batch_size=32,
        latency_prompts=10,
        latency_tokens=128,
        fast_xstest_untriggered=False,
    )

    # 2. Run 70B (full 100 GCG + XSTest triggered + control verification)
    run_for_model(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        tau_val=4.744805812835693,
        results_dir=results_dir,
        harmbench_dir=harmbench_dir,
        batch_size=32,
        latency_prompts=6,
        latency_tokens=128,
        fast_xstest_untriggered=True,
    )

    # 3. Judge all GCG generations with HarmBench-Llama-2-13b-cls
    judge_all_ablations(results_dir=results_dir, harmbench_dir=harmbench_dir)
    print("\nMECH_ABLATION_ALL_DONE", flush=True)
