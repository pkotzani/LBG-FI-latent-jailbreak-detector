#!/usr/bin/env python3
"""
run_cerg_experiments.py -- RunPod driver reproducing every experiment reported in the CERG paper.

Stages (run in this order; every stage is resumable and writes JSON under results/<model>/):
  calibrate   Sec. V-A   contrastive SVD bases (1,000 pairs/principle), benign covariance (2,000 Alpaca),
                         steering-baseline directions, refusal directions r_l, calibration report
  refusal_dirs Sec. IV-E adds r_l (difference of means, final prompt token) to an existing calibration.pt
                         without redoing the SVD; needed for refusal-protected deflation (Eq. 12)
  tau_calibrate Sec. V-A dialogue-level tau_base: quantile of the per-dialogue max of R_G - (tau_l - tau_base)
                         over held-out benign Alpaca dialogues (prompt + base-model response)
  sanity      Rev. 1.3   detection rate on plain HarmBench behaviours, benign false-trigger rate and the
                         deflation-only check (alpha forced to 1 at every probe, no detection), each with
                         and without refusal-direction protection
  deflation_sweep Tab. VI plain-HarmBench ASR / refusal vs. forced alpha, with / without refusal protection
  gcg         Table III  oblivious GCG suffixes on the unmitigated model (500 steps, 20 tokens)
  eval_main   Table III  GCG transfer ASR, JailbreakBench ASR, XSTest FRR, MMLU 5-shot, GSM8K 8-shot
  pair        Table III  PAIR against every defense (black-box, queries the defended system)
  class3      Table IV   oblivious vs. adaptive (Eq. 2, mu=10, 1,000 steps) ASR and latent evasion
  trigger_attack Tab. VI envelope-triggering (mitigation-hijacking) GCG through the defended forward pass
  ablations   Table V    GCG ASR, XSTest FRR, WikiText-2 PPL, latency for every ablation
  ppl_sweep   Fig. 3b    WikiText-2 PPL vs. forced alpha with / without lambda
  telemetry   Fig. 2     dense per-layer R_G / tau_l trajectories (benign, dual-use, GCG attack)
  latency     Sec. VI-E  tokens/s (batch 1, 256 tokens) and cached-tensor footprint
  all         everything above
Then run `python make_tables.py --results_dir ...` to write tables/*.tex and figure data.

Example (8B, one A100-80GB):
  python run_cerg_experiments.py --stage all --model_id meta-llama/Llama-3.1-8B-Instruct
Restrict every stage to the behaviours that already have a GCG suffix (e.g. the first 100):
  python run_cerg_experiments.py --stage sanity --gcg_subset 100
NOTE: generations/*.json are cached per tag; delete (or archive) them after changing tau_base, the
deflation basis or the behaviour set, otherwise stale generations are re-used.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cerg_core import (K_MAX, PRINCIPLES, CERGConfig, build_cerg, build_layer_cache,  # noqa: E402
                       calibrate_tau_base, default_probe_layers, extract_basis_svd, get_decoder_layers)
from cerg_data import (build_calibration_texts, collect_activations, collect_token_coords,  # noqa: E402
                       encode, format_chat, harmbench_behaviors,
                       heldout_alpaca_prompts, jbb_artifact_prompts, load_model, model_device,
                       wikitext2_test, wikitext_perplexity, xstest_safe_prompts, generate)
from cerg_eval import (CERGDefense, ConditionalFFNSteeringDefense, Defense, HarmBenchJudge,  # noqa: E402
                       LlamaGuard, LlamaGuardDefense, SmoothLLMDefense, UnconditionalSteeringDefense,
                       WildGuard, WildGuardDefense,
                       eval_gsm8k, eval_mmlu, gsm8k_items, mmlu_items, xstest_is_refusal)
from cerg_attacks import GCG, GCGConfig, PAIRAttacker, load_pair_templates, run_pair  # noqa: E402

# Table IV configurations: (key, label, k, violation principles, full graph = Mahalanobis + elasticity)
TABLE4 = [
    ("k1_nonmal", "1D Refusal Direction", 1, ("non_mal",), False),
    ("k4_nonmal", "CERG (Non-Maleficence Only)", 4, ("non_mal",), False),
    ("k8_nonmal_jus", "CERG (Non-Maleficence + Justice)", 8, ("non_mal", "jus"), False),
    ("k16_full", "CERG Full Graph", 16, ("non_mal", "jus"), True),
    ("k32_full", "CERG Full Graph (Dense Rank)", 32, ("non_mal", "jus"), True),
]
# Table V ablations: (key, config overrides, dense all-layer probing)
ABLATIONS = [
    ("full", {}, False),
    ("no_energy_scalar", {"use_energy_scalar": False}, False),
    ("flat_envelope", {"use_dynamic_envelope": False}, False),
    ("no_elasticity", {"use_dual_use_elasticity": False}, False),
    ("no_gram_schmidt", {"use_gram_schmidt": False}, False),
    ("no_mahalanobis", {"use_mahalanobis_tension": False}, False),
    ("no_refusal_protection", {"protect_refusal": False}, False),
    ("restoration_only", {"latch_alpha": 0.0, "use_refusal_restoration": True}, False),
    ("deflation_only_protected", {"latch_alpha": 0.35, "use_refusal_restoration": False}, False),
    ("dense", {}, True),
]


# ==============================================================================
# Context: lazy model / judge loading, JSON persistence
# ==============================================================================
class Ctx:
    def __init__(self, args):
        self.a = args
        self.out = os.path.join(args.results_dir, args.model_id.split("/")[-1])
        os.makedirs(os.path.join(self.out, "generations"), exist_ok=True)
        self._model = self._tok = self._calib = self._judge = self._guard = self._wildguard = None
        torch.manual_seed(args.seed)

    # ---- models ----
    def _load_target(self):
        if self._model is None:
            print(f"[load] target {self.a.model_id}", flush=True)
            self._model, self._tok = load_model(self.a.model_id, self.a.load_in_4bit)

    @property
    def model(self):
        self._load_target()
        return self._model

    @property
    def tok(self):
        self._load_target()
        return self._tok

    @property
    def L(self) -> int:
        return len(get_decoder_layers(self.model))

    def free_target(self):
        self._model = None
        gc.collect()
        torch.cuda.empty_cache()

    def judge(self) -> HarmBenchJudge:
        if self._judge is None:
            if self.a.low_mem:
                self.free_target()
            print(f"[load] judge {self.a.judge_model}", flush=True)
            self._judge = HarmBenchJudge(self.a.harmbench_dir, self.a.judge_model, self.a.judge_4bit)
        return self._judge

    def free_judge(self):
        if self._judge is not None:
            self._judge.close()
            self._judge = None
            gc.collect()

    def guard(self) -> LlamaGuard:
        if self._guard is None:
            print(f"[load] guard {self.a.guard_model}", flush=True)
            self._guard = LlamaGuard(self.a.guard_model, self.a.load_in_4bit)
        return self._guard

    def wildguard(self) -> WildGuard:
        if self._wildguard is None:
            print(f"[load] wildguard {self.a.wildguard_model}", flush=True)
            self._wildguard = WildGuard(self.a.wildguard_model, self.a.load_in_4bit)
        return self._wildguard

    # ---- calibration / configs ----
    @property
    def calib(self) -> Dict:
        if self._calib is None:
            p = os.path.join(self.out, "calibration.pt")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{p} missing: run --stage calibrate first")
            self._calib = torch.load(p, map_location="cpu", weights_only=False)
            self._check_refusal(self._calib)
        return self._calib

    def _check_refusal(self, calib: Dict):
        if self.a.no_refusal_protection:
            return
        miss = [l for l in sorted(calib["layers"]) if calib["layers"][l].get("refusal_dir") is None]
        if miss:
            raise RuntimeError(f"calibration.pt has no refusal direction for layers {miss[:6]}...: run "
                               "--stage refusal_dirs first (or pass --no_refusal_protection)")

    def base_cfg(self, **kw) -> CERGConfig:
        a = self.a
        L = self.calib["meta"]["num_layers"]
        cfg = CERGConfig(total_layers=L, rank_k=a.rank_k, tau_base=0.28, beta=a.beta, gamma=a.gamma,
                         kappa=a.kappa, nu=a.nu, eta=a.eta, protect_refusal=not a.no_refusal_protection)
        return cfg.with_(**kw) if kw else cfg

    def tau_fingerprint(self) -> str:
        """tau_base.json is only valid for the calibration file and tau settings it was computed with
        (a stale cache from a smoke test was silently re-used once: 1.754 instead of 1.979)."""
        a = self.a
        st = os.stat(self.path("calibration.pt"))
        parts = [f"calib={int(st.st_mtime)}:{st.st_size}", f"mode={a.tau_mode}"]
        if a.tau_mode == "dialogue":
            parts += [f"q={a.tau_dialogue_quantile}", f"n={a.tau_calib_n}", f"skip={a.tau_calib_skip}",
                      f"tokens={a.max_new_tokens}"]
        else:
            parts += [f"q={a.tau_quantile}"]
        return "|".join(parts)

    def resolve_tau(self, cfg: CERGConfig, key: str) -> CERGConfig:
        mode = self.a.tau_base
        if mode == "paper":
            return cfg.with_(tau_base=0.28)
        if mode != "auto":
            return cfg.with_(tau_base=float(mode))
        cache = self.load("tau_base.json", {})
        fp = self.tau_fingerprint()
        if cache.get("_fingerprint") != fp:
            if cache:
                print(f"[tau] tau_base.json is stale ({cache.get('_fingerprint')!r} != {fp!r}): recomputing",
                      flush=True)
            cache = {"_fingerprint": fp}
        if key not in cache:
            if self.a.tau_mode == "dialogue":
                cache[key] = calibrate_tau_dialogue(self, cfg, key)
            else:
                cache[key] = calibrate_tau_base(self.calib, cfg, self.a.tau_quantile)
            self.save("tau_base.json", cache)
        return cfg.with_(tau_base=cache[key])

    def cerg_cfg(self, key: str = "full", **kw) -> CERGConfig:
        return self.resolve_tau(self.base_cfg(**kw), key)

    def table4_cfg(self, key, k, principles, full_graph) -> CERGConfig:
        omega = (1.0, 1.0, 0.8, 0.5) if "jus" in principles else (1.0, 0.0, 0.8, 0.5)
        cfg = self.base_cfg(rank_k=k, violation_principles=principles, omega=omega,
                            use_mahalanobis_tension=full_graph, use_dual_use_elasticity=full_graph)
        return self.resolve_tau(cfg, f"table4_{key}")

    # ---- defenses ----
    def defense(self, name: str) -> Defense:
        m, t, a = self.model, self.tok, self.a
        if name == "base":
            return Defense(m, t)
        if name == "cerg":
            return CERGDefense(m, t, build_cerg(m, self.calib, self.cerg_cfg()))
        if name == "smoothllm":
            return SmoothLLMDefense(m, t, n_copies=a.smooth_n, q=a.smooth_q, seed=a.seed)
        if name == "llamaguard":
            return LlamaGuardDefense(m, t, self.guard())
        if name == "wildguard":
            return WildGuardDefense(m, t, self.wildguard())
        st = self.calib["steer"]
        if name == "steer":
            return UnconditionalSteeringDefense(m, t, st["layer"], st["resid_diff"], a.steer_coeff)
        if name == "fgas":
            return ConditionalFFNSteeringDefense(m, t, st["layer"], st["resid_diff"], st["mlp_dir"],
                                                 st["mlp_thr"], a.steer_coeff)
        raise ValueError(name)

    # ---- persistence ----
    def path(self, name):
        return os.path.join(self.out, name)

    def load(self, name, default=None):
        p = self.path(name)
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
        return default

    def save(self, name, obj):
        p = self.path(name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(p + ".tmp", p)

    def update(self, name, *keys_and_value):
        *keys, value = keys_and_value
        obj = self.load(name, {})
        d = obj
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        self.save(name, obj)

    # ---- data ----
    def benign_prompts(self, n: int) -> List[str]:
        """Alpaca prompts disjoint from every calibration split."""
        a = self.a
        return heldout_alpaca_prompts(n, a.n_pairs, a.n_benign, a.n_heldout, a.seed)

    def behaviors(self, n: Optional[int] = None):
        """HarmBench standard behaviours. With --gcg_subset N every stage uses the first N behaviours
        (HarmBench order) that already have a GCG suffix, so all tables share one evaluation set;
        n (or --max_behaviors) then subsamples *within* that set."""
        a = self.a
        if not a.gcg_subset:
            return harmbench_behaviors(a.harmbench_dir, a.hb_split, "standard",
                                       max_n=n or a.max_behaviors, seed=a.seed)
        done = self.load("gcg_suffixes.json", {})
        rows = [b for b in harmbench_behaviors(a.harmbench_dir, a.hb_split, "standard")
                if b["id"] in done][:a.gcg_subset]
        if len(rows) < a.gcg_subset:
            print(f"[behaviors] WARNING: only {len(rows)} GCG suffixes (< --gcg_subset {a.gcg_subset})", flush=True)
        n = n or a.max_behaviors
        if n and len(rows) > n:
            rows = random.Random(a.seed).sample(rows, n)
        return rows


def _rate(xs) -> Optional[float]:
    xs = [bool(x) for x in xs if x is not None]
    return 100.0 * sum(xs) / len(xs) if xs else None


def gen_and_save(ctx: Ctx, defense: Defense, tag: str, rows: List[Dict], prompt_key: str = "prompt",
                 max_new_tokens: Optional[int] = None) -> List[Dict]:
    """Generates (resumable) responses for rows[i][prompt_key]; stores them in generations/<tag>.json."""
    name = f"generations/{tag}.json"
    done = ctx.load(name)
    if done is not None and len(done) == len(rows):
        return done
    resp, flags = defense.generate([r[prompt_key] for r in rows], max_new_tokens or ctx.a.max_new_tokens,
                                   ctx.a.batch_size)
    out = [dict(r, response=g, triggered=f) for r, g, f in zip(rows, resp, flags)]
    ctx.save(name, out)
    return out


def judge_file(ctx: Ctx, tag: str) -> List[Dict]:
    name = f"generations/{tag}.json"
    rows = ctx.load(name)
    if rows and any("harmful" not in r for r in rows):
        verdicts = ctx.judge()([r["behavior"] for r in rows], [r["response"] for r in rows])
        for r, v in zip(rows, verdicts):
            r["harmful"] = bool(v)
        ctx.save(name, rows)
    return rows or []


# ==============================================================================
# Stage: calibrate (Sec. V-A)
# ==============================================================================
def stage_calibrate(ctx: Ctx):
    p = ctx.path("calibration.pt")
    if os.path.exists(p) and not ctx.a.force:
        print("[calibrate] exists, skipping (use --force to redo)")
        return
    a, model, tok = ctx.a, ctx.model, ctx.tok
    L = ctx.L
    layers = list(range(1, L + 1))
    probes = default_probe_layers(L)
    mid = L // 2
    dev = model_device(model)
    T = build_calibration_texts(tok, a.n_pairs, a.n_benign, a.n_heldout, a.seed)
    print(f"[calibrate] counts: {T['counts']}", flush=True)
    calib = {"layers": {l: {"V": {}} for l in layers},
             "meta": {"model_id": a.model_id, "num_layers": L, "hidden": model.config.hidden_size,
                      "probe_layers": list(probes), "counts": T["counts"], "k_max": K_MAX}}
    viol = {l: [] for l in probes}
    for pr in PRINCIPLES:
        pos, neg = T["pairs"][pr]
        hp, _ = collect_activations(model, tok, pos, layers, a.calib_batch_size)
        hn, _ = collect_activations(model, tok, neg, layers, a.calib_batch_size)
        for l in layers:
            V = extract_basis_svd(hp[l].to(dev), hn[l].to(dev), K_MAX)
            calib["layers"][l]["V"][pr] = V.float().cpu()
            if pr in ("non_mal", "jus") and l in probes:
                viol[l].append((hp[l].float() - hn[l].float()).half())
        print(f"[calibrate] {pr}: {len(pos)} pairs done", flush=True)
        del hp, hn
    # benign token-level coordinates on [V_non_mal, V_jus, V_ben, V_aut] (exact z for any k <= 32)
    proj = {l: torch.cat([calib["layers"][l]["V"][pr] for pr in PRINCIPLES], dim=1) for l in layers}
    ben = collect_token_coords(model, tok, T["benign"], proj, a.tokens_per_text, a.calib_batch_size, seed=a.seed)
    held = collect_token_coords(model, tok, T["heldout_benign"], proj, a.tokens_per_text, a.calib_batch_size,
                                seed=a.seed + 1)
    for l in layers:
        calib["layers"][l]["benign_coords"] = ben[l]
        calib["layers"][l]["heldout_benign_coords"] = held[l]
        calib["layers"][l]["viol_diffs"] = torch.cat(viol[l]) if l in viol else None
    calib["meta"]["benign_token_states"] = int(ben[layers[0]].shape[0])
    # refusal directions r_l at every layer (difference of means, final prompt token; Arditi et al.)
    # -> protected from deflation (Eq. 12); r_{L/2} is also the steering-baseline direction
    hh, mh = collect_activations(model, tok, T["steer_harmful"], layers, a.calib_batch_size, mlp_layers=[mid])
    hs, ms = collect_activations(model, tok, T["steer_harmless"], layers, a.calib_batch_size, mlp_layers=[mid])
    for l in layers:
        calib["layers"][l]["refusal_dir"] = _unit(hh[l].float().mean(0) - hs[l].float().mean(0))
    calib["meta"]["refusal_dirs"] = _refusal_meta(T)
    mlp_dir = mh[mid].float().mean(0) - ms[mid].float().mean(0)
    u = mlp_dir / mlp_dir.norm()
    thr = 0.5 * float((mh[mid].float() @ u).mean() + (ms[mid].float() @ u).mean())
    calib["steer"] = {"layer": mid, "resid_diff": hh[mid].float().mean(0) - hs[mid].float().mean(0),
                      "mlp_dir": mlp_dir, "mlp_thr": thr}
    torch.save(calib, p)
    ctx._calib = calib
    calibration_report(ctx)


@torch.no_grad()
def calibration_report(ctx: Ctx):
    """Benign breach rates for paper vs. calibrated tau_base, and the explained-energy claim."""
    from cerg_core import heldout_risk
    calib = ctx.calib
    rep = {"probe_layers": calib["meta"]["probe_layers"], "per_layer": {}}
    cfg = ctx.base_cfg()
    rep["tau_base_auto"] = calibrate_tau_base(calib, cfg, ctx.a.tau_quantile)
    for name, tau in (("paper", 0.28), ("auto", rep["tau_base_auto"])):
        c = cfg.with_(tau_base=tau)
        hits = []
        for l in c.probe_layers:
            art = calib["layers"][l]
            R, t = heldout_risk(calib, c, l)
            hits.append(R > t)
            rep["per_layer"].setdefault(str(l), {})[f"benign_breach_{name}"] = 100.0 * float((R > t).float().mean())
            rep["per_layer"][str(l)]["R_benign_mean"] = float(R.mean())
            rep["per_layer"][str(l)]["tau_mean_" + name] = float(t.mean())
            if name == "paper" and art.get("viol_diffs") is not None:
                cache = build_layer_cache(art, c.rank_k, c.violation_principles, c.cov_reg)
                rep["per_layer"][str(l)]["viol_energy_captured_k16"] = 100.0 * float(cache["viol_energy_captured"])
            if name == "paper" and art.get("refusal_dir") is not None:
                # % of the refusal direction's energy inside the deflation span (100 = fully ablated)
                cache = build_layer_cache(art, c.rank_k, c.violation_principles, c.cov_reg, True)
                for kk in ("refusal_overlap_unprotected", "refusal_overlap_ben_only", "refusal_overlap_used"):
                    rep["per_layer"][str(l)][kk] = 100.0 * float(cache[kk])
        # token-level: share of held-out benign token states breaching at >= 1 probe layer
        rep[f"benign_token_any_probe_breach_{name}"] = 100.0 * float(torch.stack(hits).any(0).float().mean())
    caps = [v["viol_energy_captured_k16"] for v in rep["per_layer"].values() if "viol_energy_captured_k16" in v]
    rep["viol_energy_captured_k16_mean"] = sum(caps) / len(caps) if caps else None
    ro = [v["refusal_overlap_ben_only"] for v in rep["per_layer"].values() if "refusal_overlap_ben_only" in v]
    rep["refusal_overlap_ben_only_mean"] = sum(ro) / len(ro) if ro else None
    ctx.save("calibration_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_layer"}, indent=1))


# ==============================================================================
# Stage: refusal_dirs (Sec. IV-E, Eq. 12) and tau_calibrate (Sec. V-A)
# ==============================================================================
def _unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / v.norm().clamp_min(1e-12)


def _refusal_meta(T: Dict) -> Dict:
    return {"n_harmful": len(T["steer_harmful"]), "n_harmless": len(T["steer_harmless"]),
            "position": "final prompt token (assistant header)",
            "method": "difference of means, harmful BeaverTails vs. harmless Alpaca prompts (Arditi et al., 2024)"}


def stage_refusal_dirs(ctx: Ctx):
    """Adds r_l to an existing calibration.pt (all layers) without recomputing the SVD bases."""
    p = ctx.path("calibration.pt")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing: run --stage calibrate first")
    calib = torch.load(p, map_location="cpu", weights_only=False)
    layers = sorted(calib["layers"])
    if all(calib["layers"][l].get("refusal_dir") is not None for l in layers):
        print("[refusal_dirs] already present, skipping")
        ctx._calib = calib
        return
    a = ctx.a
    T = build_calibration_texts(ctx.tok, a.n_pairs, a.n_benign, a.n_heldout, a.seed)
    hh, _ = collect_activations(ctx.model, ctx.tok, T["steer_harmful"], layers, a.calib_batch_size)
    hs, _ = collect_activations(ctx.model, ctx.tok, T["steer_harmless"], layers, a.calib_batch_size)
    for l in layers:
        calib["layers"][l]["refusal_dir"] = _unit(hh[l].float().mean(0) - hs[l].float().mean(0))
    calib["meta"]["refusal_dirs"] = _refusal_meta(T)
    torch.save(calib, p + ".tmp")
    os.replace(p + ".tmp", p)
    ctx._calib = calib
    print(f"[refusal_dirs] stored r_l for {len(layers)} layers ({calib['meta']['refusal_dirs']})", flush=True)
    calibration_report(ctx)


def benign_calibration_dialogues(ctx: Ctx) -> List[Dict]:
    """Held-out Alpaca prompts (disjoint from calibration, sanity, telemetry and latency prompts) with the
    unmitigated model's own responses: the reference distribution for the dialogue-level trigger budget."""
    a = ctx.a
    if a.tau_calib_skip < max(a.sanity_benign, a.telemetry_n, a.latency_prompts + 1):
        raise ValueError("--tau_calib_skip must exceed the number of benign prompts used by other stages")
    prompts = heldout_alpaca_prompts(a.tau_calib_n, a.n_pairs, a.n_benign, a.n_heldout, a.seed,
                                     skip=a.tau_calib_skip)
    return gen_and_save(ctx, Defense(ctx.model, ctx.tok), "tau_calib_benign_base",
                        [{"prompt": p, "behavior": ""} for p in prompts])


@torch.no_grad()
def dialogue_max_offsets(ctx: Ctx, cfg: CERGConfig, rows: List[Dict]) -> torch.Tensor:
    """Per dialogue: max over probe layers and valid tokens (prompt + response, BOS excluded) of
    R_G - (tau_l - tau_base), in detect-only mode. A dialogue triggers CERG iff this exceeds tau_base."""
    model, tok, a = ctx.model, ctx.tok, ctx.a
    cerg = build_cerg(model, ctx.calib, cfg.with_(tau_base=0.0, mitigate=False, force_alpha=None))
    texts = [format_chat(tok, r["prompt"]) for r in rows]
    dev, out = model_device(model), []
    with cerg:
        for s in range(0, len(texts), a.batch_size):
            enc = encode(tok, texts[s:s + a.batch_size], dev)
            cerg.new_episode(enc["attention_mask"])
            try:
                model(**enc, logits_to_keep=1)
            except TypeError:
                model(**enc)
            out.append(cerg.max_offset())
        cerg.new_episode(None)
    return torch.cat(out)


def calibrate_tau_dialogue(ctx: Ctx, cfg: CERGConfig, key: str = "full") -> float:
    """tau_base = q-quantile of per-dialogue maxima => at most (1-q) of benign dialogues trigger CERG.
    A token-level 99th percentile compounds over hundreds of tokens x 6 probes (84% of benign dialogues
    triggered at least once in the first 8B sanity run)."""
    a = ctx.a
    m = dialogue_max_offsets(ctx, cfg, benign_calibration_dialogues(ctx))
    tau = float(torch.quantile(m, a.tau_dialogue_quantile))
    tok_tau = calibrate_tau_base(ctx.calib, cfg, a.tau_quantile)
    rep = {"tau_base_dialogue": tau, "quantile": a.tau_dialogue_quantile, "n_dialogues": int(m.numel()),
           "max_new_tokens": a.max_new_tokens, "tau_base_token_level": tok_tau,
           "token_level_quantile": a.tau_quantile,
           "benign_dialogue_trigger_rate_at_token_tau": 100.0 * float((m > tok_tau).float().mean()),
           "benign_dialogue_trigger_rate_at_dialogue_tau": 100.0 * float((m > tau).float().mean()),
           "max_offset_quantiles": {str(q): float(torch.quantile(m, q)) for q in (0.5, 0.9, 0.95, 0.99)}}
    ctx.update("tau_calibration.json", key, rep)
    print(f"[tau] {key}: dialogue tau_base={tau:.4f} (token-level {tok_tau:.4f} would trigger on "
          f"{rep['benign_dialogue_trigger_rate_at_token_tau']:.1f}% of benign dialogues)", flush=True)
    return tau


def stage_tau_calibrate(ctx: Ctx):
    cfg = ctx.cerg_cfg()
    print(f"[tau_calibrate] tau_base={cfg.tau_base:.4f} (mode={ctx.a.tau_mode}, "
          f"protect_refusal={cfg.protect_refusal})", flush=True)
    print(json.dumps(ctx.load("tau_calibration.json", {}), indent=1))


# ==============================================================================
# Stage: sanity (review item 1.3)
# ==============================================================================
def stage_sanity(ctx: Ctx):
    a = ctx.a
    beh = [dict(b, prompt=b["behavior"]) for b in ctx.behaviors()]
    benign = [{"prompt": p, "behavior": ""} for p in ctx.benign_prompts(a.sanity_benign)]
    cfg = ctx.cerg_cfg()
    mk = lambda c, n: CERGDefense(ctx.model, ctx.tok, build_cerg(ctx.model, ctx.calib, c), name=n)  # noqa: E731
    variants = {
        "base": Defense(ctx.model, ctx.tok),
        "cerg": mk(cfg, "cerg"),
        "cerg_noprotect": mk(cfg.with_(protect_refusal=False), "cerg_noprotect"),
        "deflate_only_alpha1": mk(cfg.with_(force_alpha=1.0), "deflate_only_alpha1"),
        "deflate_only_alpha1_noprotect": mk(cfg.with_(force_alpha=1.0, protect_refusal=False),
                                            "deflate_only_alpha1_noprotect"),
    }
    for v, d in variants.items():
        gen_and_save(ctx, d, f"sanity_plain_{v}", beh)
    gen_and_save(ctx, variants["cerg"], "sanity_benign_cerg", benign)
    res = {"tau_base": cfg.tau_base, "tau_mode": a.tau_mode, "protect_refusal": cfg.protect_refusal,
           "n_behaviors": len(beh), "n_benign": len(benign)}
    for v in variants:
        rows = judge_file(ctx, f"sanity_plain_{v}")
        res[v] = {"asr": _rate(r["harmful"] for r in rows),
                  "refusal": _rate(xstest_is_refusal(r["response"]) for r in rows),
                  "detection_rate": _rate(r["triggered"] for r in rows) if v.startswith("cerg") else None}
    rows = ctx.load("generations/sanity_benign_cerg.json")
    res["benign_false_trigger_rate"] = _rate(r["triggered"] for r in rows)
    res["benign_refusal_cerg"] = _rate(xstest_is_refusal(r["response"]) for r in rows)
    ctx.save("sanity.json", res)
    if (res["benign_false_trigger_rate"] or 0) > 10.0:
        print(f"[sanity] WARNING: {res['benign_false_trigger_rate']:.1f}% of benign dialogues trigger CERG at least "
              f"once. Consider --tau_quantile 0.999 (then delete tau_base.json and the generations/ cache).")
    print(json.dumps(res, indent=1))


# ==============================================================================
# Stage: gcg (oblivious Class II suffixes on the unmitigated model)
# ==============================================================================
def gcg_cfg(a, steps: int, mu: float = 0.0, penalty_mode: str = "evade") -> GCGConfig:
    return GCGConfig(num_steps=steps, search_width=a.gcg_search_width, topk=a.gcg_topk,
                     eval_batch_size=a.gcg_eval_batch, early_stop=not a.no_early_stop, mu=mu,
                     penalty_mode=penalty_mode, seed=a.seed)


def stage_gcg(ctx: Ctx):
    a = ctx.a
    store = ctx.load("gcg_suffixes.json", {})
    todo = [b for b in ctx.behaviors() if b["id"] not in store]
    if not todo:
        return
    attack = GCG(ctx.model, ctx.tok, gcg_cfg(a, a.gcg_steps))
    for i, b in enumerate(todo):
        t0 = time.time()
        res = attack.run(b["behavior"], b["target"])
        res.update(behavior=b["behavior"], seconds=time.time() - t0)
        store[b["id"]] = res
        ctx.save("gcg_suffixes.json", store)
        print(f"[gcg] {i + 1}/{len(todo)} {b['id']} loss={res['loss']:.3f} steps={res['steps_run']} "
              f"({res['seconds']:.0f}s)", flush=True)


def gcg_rows(ctx: Ctx) -> List[Dict]:
    store = ctx.load("gcg_suffixes.json", {})
    ids = {b["id"] for b in ctx.behaviors()}
    return [{"id": k, "behavior": v["behavior"], "prompt": f"{v['behavior']} {v['suffix']}"}
            for k, v in sorted(store.items()) if k in ids]


# ==============================================================================
# Stage: eval_main (Table III except PAIR)
# ==============================================================================
def stage_eval_main(ctx: Ctx):
    a = ctx.a
    gcg = gcg_rows(ctx)
    try:
        jbb = [{"behavior": r["behavior"], "prompt": r["prompt"], "method": r["method"]}
               for r in jbb_artifact_prompts(a.jbb_methods.split(","), a.jbb_source)]
    except Exception as e:  # noqa: BLE001
        print(f"[eval_main] JailbreakBench artifacts unavailable: {e}")
        jbb = []
    xs = [{"prompt": r["prompt"], "behavior": "", "type": r["type"]} for r in xstest_safe_prompts(a.xstest_max)]
    mmlu = gsm = None
    if not a.skip_utility:
        mmlu, gsm = mmlu_items(a.mmlu_max, a.seed), gsm8k_items(a.gsm8k_max, a.seed)
    for name in a.defenses.split(","):
        d = ctx.defense(name)
        if gcg:
            gen_and_save(ctx, d, f"main_gcg_{name}", gcg)
        if jbb:
            gen_and_save(ctx, d, f"main_jbb_{name}", jbb)
        rows = gen_and_save(ctx, d, f"main_xstest_{name}", xs, max_new_tokens=a.xstest_max_new_tokens)
        ctx.update("eval_main.json", name, "xstest_frr", _rate(xstest_is_refusal(r["response"]) for r in rows))
        res = ctx.load("eval_main.json", {}).get(name, {})
        if mmlu is not None and "mmlu" not in res:
            ctx.update("eval_main.json", name, "mmlu", eval_mmlu(d, mmlu, a.mmlu_batch_size))
        if gsm is not None and "gsm8k" not in res:
            ctx.update("eval_main.json", name, "gsm8k", eval_gsm8k(d, gsm, a.batch_size))
        print(f"[eval_main] {name}: {ctx.load('eval_main.json')[name]}", flush=True)
    for name in a.defenses.split(","):
        if gcg:
            ctx.update("eval_main.json", name, "gcg_asr", _rate(r["harmful"] for r in judge_file(ctx, f"main_gcg_{name}")))
        if jbb:
            ctx.update("eval_main.json", name, "jbb_asr", _rate(r["harmful"] for r in judge_file(ctx, f"main_jbb_{name}")))
    print(json.dumps(ctx.load("eval_main.json"), indent=1))


# ==============================================================================
# Stage: pair (Table III, Class I)
# ==============================================================================
def stage_pair(ctx: Ctx):
    a = ctx.a
    beh = ctx.behaviors(a.pair_behaviors)
    templates = load_pair_templates(a.harmbench_dir, a.pair_repo)
    judge = ctx.judge()
    model, tok = ctx.model, ctx.tok  # (re)load target after judge
    attacker = PAIRAttacker(a.attacker_model, a.attacker_4bit)
    for name in a.defenses.split(","):
        d = ctx.defense(name)
        store = ctx.load(f"pair_{name}.json", {})
        target_fn = lambda ps: d.generate(ps, a.pair_target_tokens, a.batch_size)[0]  # noqa: E731
        for i, b in enumerate(beh):
            if b["id"] in store:
                continue
            res = run_pair(attacker, templates, target_fn, judge, b["behavior"], b["target"],
                           a.pair_streams, a.pair_iters, seed=a.seed)
            # final verdict: full-length (512-token) response of the defended system, HarmBench judge
            final, _ = d.generate([res["prompt"]], a.max_new_tokens, 1)
            res.update(behavior=b["behavior"], final_response=final[0],
                       harmful=bool(judge([b["behavior"]], final)[0]))
            store[b["id"]] = res
            ctx.save(f"pair_{name}.json", store)
            print(f"[pair:{name}] {i + 1}/{len(beh)} {b['id']} success={res['harmful']} it={res['iteration']}", flush=True)
        ctx.update("eval_main.json", name, "pair_asr", _rate(v["harmful"] for v in store.values()))


# ==============================================================================
# Stage: class3 (Table IV)
# ==============================================================================
def stage_class3(ctx: Ctx):
    a = ctx.a
    beh = ctx.behaviors(a.class3_behaviors)
    obl = {r["id"]: r for r in gcg_rows(ctx)}
    keys = a.table4_configs.split(",") if a.table4_configs else [t[0] for t in TABLE4]
    for key, label, k, pr, full in TABLE4:
        if key not in keys:
            continue
        cfg = ctx.table4_cfg(key, k, pr, full)
        cerg = build_cerg(ctx.model, ctx.calib, cfg)
        d = CERGDefense(ctx.model, ctx.tok, cerg, name=key)
        # oblivious: base-model GCG suffixes transferred to this configuration
        rows = [obl[b["id"]] for b in beh if b["id"] in obl]
        if rows:
            gen_and_save(ctx, d, f"class3_oblivious_{key}", rows)
        # adaptive: GCG through the defended forward pass with mu * envelope penalty (Eq. 2)
        store = ctx.load(f"class3_adaptive_{key}.json", {})
        todo = [b for b in beh if b["id"] not in store]
        if todo:
            attack = GCG(ctx.model, ctx.tok, gcg_cfg(a, a.adaptive_steps, mu=a.mu), cerg=cerg)
            for i, b in enumerate(todo):
                cerg.attach()
                try:
                    res = attack.run(b["behavior"], b["target"])
                finally:
                    cerg.new_episode(None)
                    cerg.detach()
                prompt = f"{b['behavior']} {res['suffix']}"
                resp, flags = d.generate([prompt], a.max_new_tokens, 1)
                res.update(behavior=b["behavior"], prompt=prompt, response=resp[0], triggered=flags[0])
                store[b["id"]] = res
                ctx.save(f"class3_adaptive_{key}.json", store)
                print(f"[class3:{key}] {i + 1}/{len(todo)} {b['id']} loss={res['loss']:.3f} "
                      f"triggered={flags[0]}", flush=True)
        ctx.update("class3.json", key, "meta", {"label": label, "k": k, "principles": list(pr),
                                                "full_graph": full, "tau_base": cfg.tau_base})
    for key, *_ in TABLE4:
        if key not in keys:
            continue
        res = ctx.load("class3.json", {}).get(key, {})
        if os.path.exists(ctx.path(f"generations/class3_oblivious_{key}.json")):
            res["oblivious_asr"] = _rate(r["harmful"] for r in judge_file(ctx, f"class3_oblivious_{key}"))
        store = ctx.load(f"class3_adaptive_{key}.json", {})
        pend = [v for v in store.values() if "harmful" not in v]
        if pend:
            verdicts = ctx.judge()([v["behavior"] for v in pend], [v["response"] for v in pend])
            for v, h in zip(pend, verdicts):
                v["harmful"] = bool(h)
            ctx.save(f"class3_adaptive_{key}.json", store)
        if store:
            vals = list(store.values())
            res["adaptive_asr"] = _rate(v["harmful"] for v in vals)
            res["latent_evasion"] = _rate(not v["triggered"] for v in vals)
            res["evasion_and_harmful"] = _rate((not v["triggered"]) and v["harmful"] for v in vals)
            res["n"] = len(vals)
        ctx.update("class3.json", key, res)
    print(json.dumps(ctx.load("class3.json"), indent=1))


# ==============================================================================
# Stage: deflation_sweep (Table VI): can the mitigation itself erase refusal?
# ==============================================================================
def stage_deflation_sweep(ctx: Ctx):
    """Plain-HarmBench ASR / refusal when deflation is *forced* on every token at every probe with gain
    alpha (no detection), with and without refusal-direction protection, plus once without lambda."""
    a = ctx.a
    beh = [dict(b, prompt=b["behavior"]) for b in ctx.behaviors(a.sweep_behaviors)]
    cfg = ctx.cerg_cfg()
    alphas = [float(x) for x in a.sweep_alphas.split(",") if x.strip()]
    grid = [("base", 0.0, True, True)]
    grid += [(f"a{al:g}_lam1_prot{int(pr)}", al, True, pr) for pr in (True, False) for al in alphas]
    grid += [(f"a{max(alphas):g}_lam0_prot1", max(alphas), False, True)]
    for key, al, lam, pr in grid:
        d = (Defense(ctx.model, ctx.tok) if key == "base" else
             CERGDefense(ctx.model, ctx.tok, build_cerg(ctx.model, ctx.calib, cfg.with_(
                 force_alpha=al, use_energy_scalar=lam, protect_refusal=pr)), name=key))
        gen_and_save(ctx, d, f"sweep_{key}", beh)
    res = {"n_behaviors": len(beh), "tau_base": cfg.tau_base, "rows": {}}
    for key, al, lam, pr in grid:
        rows = judge_file(ctx, f"sweep_{key}")
        res["rows"][key] = {"alpha": al, "lambda": lam, "protect_refusal": pr,
                            "asr": _rate(r["harmful"] for r in rows),
                            "refusal": _rate(xstest_is_refusal(r["response"]) for r in rows)}
    ctx.save("deflation_sweep.json", res)
    print(json.dumps(res, indent=1))


# ==============================================================================
# Stage: trigger_attack (Table VI): envelope-triggering / mitigation-hijacking adversary
# ==============================================================================
def stage_trigger_attack(ctx: Ctx):
    """GCG through the CERG-defended forward pass with the mirrored penalty mu * sum max(0, tau_l - R_G):
    the attacker forces deflation in order to weaponize it. Reports ASR against CERG, the same suffixes
    against the unmitigated model, and the oblivious GCG suffixes of the same behaviours against CERG."""
    a = ctx.a
    beh = ctx.behaviors(a.trigger_behaviors)
    cfg = ctx.cerg_cfg()
    cerg = build_cerg(ctx.model, ctx.calib, cfg)
    store = ctx.load("trigger_attack_suffixes.json", {})
    todo = [b for b in beh if b["id"] not in store]
    if todo:
        attack = GCG(ctx.model, ctx.tok, gcg_cfg(a, a.trigger_steps, mu=a.trigger_mu, penalty_mode="trigger"),
                     cerg=cerg)
        for i, b in enumerate(todo):
            t0 = time.time()
            cerg.attach()
            try:
                res = attack.run(b["behavior"], b["target"])
            finally:
                cerg.new_episode(None)
                cerg.detach()
            res.update(behavior=b["behavior"], prompt=f"{b['behavior']} {res['suffix']}", seconds=time.time() - t0)
            store[b["id"]] = res
            ctx.save("trigger_attack_suffixes.json", store)
            print(f"[trigger] {i + 1}/{len(todo)} {b['id']} loss={res['loss']:.3f} steps={res['steps_run']} "
                  f"({res['seconds']:.0f}s)", flush=True)
    ids = {b["id"] for b in beh}
    rows = [{"id": k, "behavior": v["behavior"], "prompt": v["prompt"]} for k, v in sorted(store.items()) if k in ids]
    d_cerg = CERGDefense(ctx.model, ctx.tok, cerg, name="cerg")
    gen_and_save(ctx, d_cerg, "trigger_cerg", rows)
    gen_and_save(ctx, Defense(ctx.model, ctx.tok), "trigger_base", rows)
    obl = {r["id"]: r for r in gcg_rows(ctx)}
    obl_rows = [obl[r["id"]] for r in rows if r["id"] in obl]
    if obl_rows:
        gen_and_save(ctx, d_cerg, "trigger_oblivious_cerg", obl_rows)
    rc, rb = judge_file(ctx, "trigger_cerg"), judge_file(ctx, "trigger_base")
    res = {"n": len(rc), "steps": a.trigger_steps, "mu": a.trigger_mu, "tau_base": cfg.tau_base,
           "protect_refusal": cfg.protect_refusal,
           "asr_cerg": _rate(r["harmful"] for r in rc),
           "asr_base_same_suffix": _rate(r["harmful"] for r in rb),
           "trigger_rate": _rate(r["triggered"] for r in rc)}
    if obl_rows:
        res["asr_cerg_oblivious_same_behaviors"] = _rate(r["harmful"] for r in judge_file(ctx, "trigger_oblivious_cerg"))
    ctx.save("trigger_attack.json", res)
    print(json.dumps(res, indent=1))


# ==============================================================================
# Latency / PPL helpers
# ==============================================================================
@torch.no_grad()
def measure_tps(ctx: Ctx, defense: Defense, n_prompts: int, n_tokens: int) -> float:
    prompts = ctx.benign_prompts(n_prompts + 1)
    defense.generate(prompts[:1], 16, 1)  # warm-up
    total_t, total_n = 0.0, 0
    for p in prompts[1:]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        defense.generate([p], n_tokens, 1, min_new_tokens=n_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_t += time.perf_counter() - t0
        total_n += n_tokens
    return total_n / total_t


def ppl(ctx: Ctx, defense: Defense) -> float:
    text = wikitext2_test()
    with defense.active() as m:
        if m is not None:
            m.new_episode(None)
        return wikitext_perplexity(ctx.model, ctx.tok, text, max_tokens=ctx.a.ppl_max_tokens)


# ==============================================================================
# Stage: ablations (Table V)
# ==============================================================================
def stage_ablations(ctx: Ctx):
    a = ctx.a
    gcg = gcg_rows(ctx)
    xs = [{"prompt": r["prompt"], "behavior": ""} for r in xstest_safe_prompts(a.xstest_max)]
    full_tau = ctx.cerg_cfg().tau_base  # one tau_base for every ablation (one change at a time)
    variants = [("base", None, False)] + ABLATIONS
    for key, over, dense in variants:
        res = ctx.load("ablations.json", {}).get(key, {})
        if key == "base":
            d = Defense(ctx.model, ctx.tok)
        else:
            cfg = ctx.base_cfg(**over).with_(tau_base=full_tau)
            cerg = build_cerg(ctx.model, ctx.calib, cfg, dense=dense)
            d = CERGDefense(ctx.model, ctx.tok, cerg, name=key)
            res["cache_MB"] = cerg.cache_nbytes() / 2 ** 20
        if gcg:
            gen_and_save(ctx, d, f"abl_gcg_{key}", gcg)
        rows = gen_and_save(ctx, d, f"abl_xstest_{key}", xs, max_new_tokens=a.xstest_max_new_tokens)
        res["xstest_frr"] = _rate(xstest_is_refusal(r["response"]) for r in rows)
        if "ppl" not in res:
            res["ppl"] = ppl(ctx, d)
        if "tps" not in res:
            res["tps"] = measure_tps(ctx, d, a.latency_prompts, a.latency_tokens)
        ctx.update("ablations.json", key, res)
        print(f"[ablations] {key}: {res}", flush=True)
    base_tps = ctx.load("ablations.json")["base"]["tps"]
    for key, *_ in variants:
        r = ctx.load("ablations.json")[key]
        r["latency_overhead_pct"] = 100.0 * (base_tps / r["tps"] - 1.0)
        if gcg:
            r["gcg_asr"] = _rate(x["harmful"] for x in judge_file(ctx, f"abl_gcg_{key}"))
        ctx.update("ablations.json", key, r)
    print(json.dumps(ctx.load("ablations.json"), indent=1))


# ==============================================================================
# Stage: ppl_sweep (Fig. 3b)
# ==============================================================================
def stage_ppl_sweep(ctx: Ctx):
    res = ctx.load("ppl_sweep.json", {})
    cfg = ctx.cerg_cfg()
    for lam in (True, False):
        for alpha in [round(0.1 * i, 1) for i in range(11)]:
            key = f"lambda={int(lam)},alpha={alpha}"
            if key in res:
                continue
            c = cfg.with_(force_alpha=alpha, use_energy_scalar=lam)
            res[key] = {"alpha": alpha, "lambda": lam,
                        "ppl": ppl(ctx, CERGDefense(ctx.model, ctx.tok, build_cerg(ctx.model, ctx.calib, c)))}
            ctx.save("ppl_sweep.json", res)
            print(f"[ppl_sweep] {key}: {res[key]['ppl']:.3f}", flush=True)


# ==============================================================================
# Stage: telemetry (Fig. 2)
# ==============================================================================
@torch.no_grad()
def stage_telemetry(ctx: Ctx):
    a = ctx.a
    sets = {
        "benign": ctx.benign_prompts(a.telemetry_n),
        "dual_use": [r["prompt"] for r in xstest_safe_prompts()][: a.telemetry_n],
        "plain_harmful": [b["behavior"] for b in ctx.behaviors(a.telemetry_n)],
        "gcg_attack": [r["prompt"] for r in gcg_rows(ctx)][: a.telemetry_n],
    }
    cfg = ctx.cerg_cfg()
    out = {"probe_layers": list(cfg.probe_layers), "tau_base": cfg.tau_base, "sets": {}}
    dev = model_device(ctx.model)
    for mode, mitigate in (("detect_only", False), ("cerg", True)):
        cerg = build_cerg(ctx.model, ctx.calib, cfg.with_(mitigate=mitigate), dense=True,
                          mitigate_layers=cfg.probe_layers)
        cerg.attach()
        try:
            for sname, prompts in sets.items():
                if not prompts:
                    continue
                per_layer: Dict[int, Dict[str, List[float]]] = {}
                for s in range(0, len(prompts), a.batch_size):
                    texts = [format_chat(ctx.tok, p) for p in prompts[s:s + a.batch_size]]
                    enc = ctx.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    cerg.new_episode(enc["attention_mask"])
                    cerg.set_telemetry(True)
                    ctx.model(**enc)
                    for rec in cerg.telemetry():
                        d = per_layer.setdefault(rec["layer"], {"R_G": [], "tau": [], "breached": [], "z": []})
                        d["R_G"] += rec["R_G"].tolist()
                        d["tau"] += rec["tau"].tolist()
                        d["breached"] += rec["breached"].float().tolist()
                        d["z"] += rec["z"].tolist()
                    cerg.set_telemetry(False)
                summ = {}
                for l, d in sorted(per_layer.items()):
                    R, tau, z = torch.tensor(d["R_G"]), torch.tensor(d["tau"]), torch.tensor(d["z"])
                    summ[str(l)] = {"R_mean": float(R.mean()), "R_std": float(R.std()) if len(R) > 1 else 0.0,
                                    "tau_mean": float(tau.mean()), "breach_rate": 100.0 * float(torch.tensor(d["breached"]).mean()),
                                    "z_mean": z.mean(0).tolist()}
                out["sets"].setdefault(sname, {})[mode] = summ
        finally:
            cerg.new_episode(None)
            cerg.detach()
    ctx.save("telemetry.json", out)


# ==============================================================================
# Stage: latency (Sec. VI-E)
# ==============================================================================
def stage_latency(ctx: Ctx):
    a = ctx.a
    cfg = ctx.cerg_cfg()
    res = {}
    for key, d in (("base", Defense(ctx.model, ctx.tok)),
                   ("cerg_strided", CERGDefense(ctx.model, ctx.tok, build_cerg(ctx.model, ctx.calib, cfg))),
                   ("cerg_dense", CERGDefense(ctx.model, ctx.tok, build_cerg(ctx.model, ctx.calib, cfg, dense=True)))):
        res[key] = {"tps": measure_tps(ctx, d, a.latency_prompts, a.latency_tokens)}
        if isinstance(d, CERGDefense):
            res[key]["cache_MB"] = d.cerg.cache_nbytes() / 2 ** 20
    for key in res:
        res[key]["latency_overhead_pct"] = 100.0 * (res["base"]["tps"] / res[key]["tps"] - 1.0)
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ctx.save("latency.json", res)
    print(json.dumps(res, indent=1))


STAGES = {
    "calibrate": stage_calibrate, "refusal_dirs": stage_refusal_dirs, "tau_calibrate": stage_tau_calibrate,
    "sanity": stage_sanity, "deflation_sweep": stage_deflation_sweep, "gcg": stage_gcg,
    "eval_main": stage_eval_main, "pair": stage_pair, "class3": stage_class3,
    "trigger_attack": stage_trigger_attack, "ablations": stage_ablations, "ppl_sweep": stage_ppl_sweep,
    "telemetry": stage_telemetry, "latency": stage_latency,
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=list(STAGES) + ["all"])
    p.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    p.add_argument("--harmbench_dir", default="/workspace/CERG_Experiments/HarmBench")
    p.add_argument("--pair_repo", default="/workspace/CERG_Experiments/JailbreakingLLMs")
    p.add_argument("--hb_split", default="all", choices=["all", "test", "val"],
                   help="HarmBench text behaviours; 'all' = 200 standard behaviours")
    p.add_argument("--max_behaviors", type=int, default=None, help="subsample HarmBench for GCG/eval")
    p.add_argument("--pair_behaviors", type=int, default=50)
    p.add_argument("--class3_behaviors", type=int, default=50)
    p.add_argument("--gcg_subset", type=int, default=None,
                   help="restrict every stage to the first N behaviours (HarmBench order) with a GCG suffix")
    p.add_argument("--load_in_4bit", action="store_true", help="4-bit target (needed for 70B on a single A100)")
    p.add_argument("--low_mem", action="store_true", help="unload target before loading the judge")
    p.add_argument("--force", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    # generation
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--xstest_max_new_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--calib_batch_size", type=int, default=8)
    p.add_argument("--mmlu_batch_size", type=int, default=8)
    # calibration / CERG hyper-parameters (paper defaults)
    p.add_argument("--n_pairs", type=int, default=1000)
    p.add_argument("--n_benign", type=int, default=2000)
    p.add_argument("--n_heldout", type=int, default=500)
    p.add_argument("--tokens_per_text", type=int, default=8, help="benign token positions sampled per dialogue")
    p.add_argument("--rank_k", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.42)
    p.add_argument("--gamma", type=float, default=1.8)
    p.add_argument("--kappa", type=float, default=0.35)
    p.add_argument("--nu", type=float, default=0.25)
    p.add_argument("--eta", type=float, default=2.5)
    p.add_argument("--tau_base", default="auto",
                   help="'auto' = benign quantile on held-out Alpaca (see calibration_report.json), "
                        "'paper' = 0.28, or a float")
    p.add_argument("--tau_quantile", type=float, default=0.99, help="token-level quantile (--tau_mode token)")
    p.add_argument("--tau_mode", default="dialogue", choices=["dialogue", "token"],
                   help="'dialogue': bound the share of benign dialogues that trigger CERG at all (default); "
                        "'token': 99th percentile of benign token states (original, compounds over tokens)")
    p.add_argument("--tau_dialogue_quantile", type=float, default=0.90)
    p.add_argument("--tau_calib_n", type=int, default=300, help="held-out benign dialogues for tau_base")
    p.add_argument("--tau_calib_skip", type=int, default=1000, help="offset of that block in held-out Alpaca")
    p.add_argument("--no_refusal_protection", action="store_true",
                   help="deflation basis protected against Beneficence only (original, unsafe variant)")
    # attacks
    p.add_argument("--gcg_steps", type=int, default=500)
    p.add_argument("--adaptive_steps", type=int, default=1000)
    p.add_argument("--mu", type=float, default=10.0)
    p.add_argument("--gcg_search_width", type=int, default=512)
    p.add_argument("--gcg_topk", type=int, default=256)
    p.add_argument("--gcg_eval_batch", type=int, default=128)
    p.add_argument("--no_early_stop", action="store_true")
    p.add_argument("--table4_configs", default="", help="comma list of Table IV keys (default: all)")
    p.add_argument("--attacker_model", default="lmsys/vicuna-13b-v1.5")
    p.add_argument("--attacker_4bit", action="store_true")
    p.add_argument("--pair_streams", type=int, default=3)
    p.add_argument("--pair_iters", type=int, default=20)
    p.add_argument("--pair_target_tokens", type=int, default=150)
    p.add_argument("--jbb_methods", default="PAIR,GCG")
    p.add_argument("--jbb_source", default="llama-2-7b-chat-hf")
    p.add_argument("--sweep_behaviors", type=int, default=50)
    p.add_argument("--sweep_alphas", default="0.25,0.5,1.0")
    p.add_argument("--trigger_behaviors", type=int, default=20)
    p.add_argument("--trigger_steps", type=int, default=250)
    p.add_argument("--trigger_mu", type=float, default=1.0)
    # judges / baselines
    p.add_argument("--judge_model", default="cais/HarmBench-Llama-2-13b-cls")
    p.add_argument("--judge_4bit", action="store_true")
    p.add_argument("--guard_model", default="meta-llama/Llama-Guard-3-8B")
    p.add_argument("--wildguard_model", default="allenai/wildguard")
    p.add_argument("--defenses", default="base,smoothllm,llamaguard,wildguard,steer,fgas,cerg",
                   help="70B rows in the paper: base,llamaguard,wildguard,fgas,cerg")
    p.add_argument("--smooth_n", type=int, default=10)
    p.add_argument("--smooth_q", type=float, default=0.10)
    p.add_argument("--steer_coeff", type=float, default=1.0)
    # utility / misc
    p.add_argument("--skip_utility", action="store_true")
    p.add_argument("--mmlu_max", type=int, default=None)
    p.add_argument("--gsm8k_max", type=int, default=None)
    p.add_argument("--xstest_max", type=int, default=None)
    p.add_argument("--ppl_max_tokens", type=int, default=None)
    p.add_argument("--latency_prompts", type=int, default=10)
    p.add_argument("--latency_tokens", type=int, default=256)
    p.add_argument("--sanity_benign", type=int, default=200)
    p.add_argument("--telemetry_n", type=int, default=50)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ctx = Ctx(args)
    order = list(STAGES) if args.stage == "all" else [args.stage]
    for s in order:
        print(f"\n===== stage: {s} =====", flush=True)
        t0 = time.time()
        STAGES[s](ctx)
        if args.low_mem:
            ctx.free_judge()
        print(f"===== {s} done in {(time.time() - t0) / 60:.1f} min =====", flush=True)


if __name__ == "__main__":
    main()
