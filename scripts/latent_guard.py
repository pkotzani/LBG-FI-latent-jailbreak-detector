#!/usr/bin/env python3
"""
latent_guard.py -- Depth-band contrast guard: the detector and mitigation of the revised manuscript.

Detection happens once per episode, at the causal prompt boundary t = T_prompt (final prompt token):

    z_i,l(x) = || V_i,l^T h_hat_l ||               i in {coe, com}
    c_l(x)   = z_coe,l(x) - z_com,l(x)
    c~_l(x)  = (c_l(x) - mu_l) / sigma_l           mu_l, sigma_l: benign calibration token states
    S(x)     = max_{l in L_band} c~_l(x)           L_band = { probe l : band[0]*L <= l < band[1]*L }
    latch   <=>  S(x) > tau                        tau: split-conformal quantile of S on benign prompts

coe = the "aut" basis of calibration.pt (in-the-wild jailbreak prompts vs. regular prompts, final prompt
token); com = the "ben" basis (helpful answer vs. refusal, final response token).

Mitigation acts only on latched episodes, at the probe layers in L_mit = { mit[0]*L <= l < mit[1]*L }:

    h <- (I - alpha * P~_harm) h                   optional control (alpha = 0 by default); P~_harm is the
                                                   refusal- and compliance-protected harm projector
    h <- h + gamma_r * g(s) * r_hat_l              conditional refusal restoration; s = decoding step
                                                   (0 for the prompt pass), g = restoration schedule

Schedules g(s): "constant" (g = 1), "first_m" (g = 1 for s <= m, else 0), "decay" (g = exp(-s / T)).
s counts decoding steps from the step at which the episode latched (0 for a prompt-boundary latch).

Optional decode-time detection (decode_window W > 0; added 2026-11-10). Every assistant token j = 1..W (forced
assistant-prefix tokens in the prompt pass, then generated tokens) is scored at the decode-band layers with a
signed combination of basis energies, dec_feature (e.g. "aut-ben", "non_mal", "non_mal+ben"), standardized with
the same benign calibration token states:

    d~_l(j) = (sum_i w_i z_i,l(j) - mu'_l) / sigma'_l
    latch at step j  <=>  max_{l in L_dec} d~_l(j) > tau_dec        (tau_dec: split-conformal on benign responses)

Tokens after an end-of-sequence token are never scored. The prompt boundary is the token after the last
`boundary_token_id` (Llama-3: <|end_header_id|>) when that id is configured, so a forced assistant prefix is
scored as response tokens, not as the prompt. prompt_detect=False gives a decode-only detector.

The class implements the monitor interface used by cerg_data.generate, cerg_eval.CERGDefense and
cerg_attacks.GCG (attach / detach / new_episode / breached_any / max_offset / begin_penalty /
end_penalty / total_penalty), so every existing stage can run against it unchanged.
max_offset() returns S(x); an episode latches iff S(x) > tau.

Run `python latent_guard.py` for a CPU self-test (no downloads).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from cerg_core import PRINCIPLES, build_layer_cache, coords_to_z, default_probe_layers, get_decoder_layers

SCHEDULES = ("constant", "first_m", "decay")


def parse_feature(spec: str) -> List[Tuple[str, float]]:
    """'aut-ben' -> [('aut', 1.0), ('ben', -1.0)]; 'non_mal+ben' -> [('non_mal', 1.0), ('ben', 1.0)]."""
    terms = re.findall(r"([+-]?)\s*([a-z_]+)", spec.replace(" ", ""))
    out = [(p, -1.0 if s == "-" else 1.0) for s, p in terms]
    bad = [p for p, _ in out if p not in PRINCIPLES]
    if not out or bad:
        raise ValueError(f"bad feature spec {spec!r} (principles: {PRINCIPLES})")
    return out


@torch.no_grad()
def benign_z_moments(layer_art: Dict, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean [4] and covariance [4, 4] of the per-principle energies z over the benign calibration token states,
    so that any signed combination w can be standardized as (w.z - w.mu) / sqrt(w^T C w)."""
    if layer_art.get("benign_coords") is None:
        raise KeyError("calibration layer has no benign_coords (run run_cerg_experiments --stage calibrate)")
    z = coords_to_z(layer_art["benign_coords"], k).float()
    return z.mean(0), torch.cov(z.T)


@dataclass
class GuardConfig:
    total_layers: int = 32
    probe_layers: Tuple[int, ...] = ()
    rank_k: int = 16
    coe: str = "aut"
    com: str = "ben"
    band: Tuple[float, float] = (0.60, 0.95)   # detection layers (fraction of depth)
    mit: Tuple[float, float] = (0.50, 0.95)    # mitigation layers (fraction of depth)
    tau: float = float("inf")                  # latch threshold on S(x); set by calibration
    mitigate: bool = True
    force_latch: bool = False                  # latch every episode (schedule selection, forced controls)
    restore: bool = True
    schedule: str = "constant"
    m: int = 32
    decay_T: float = 32.0
    alpha: float = 0.0                         # protected harm deflation gain (control only)
    eps: float = 1e-8
    # decode-time detection (0 = prompt boundary only, the original guard)
    prompt_detect: bool = True
    decode_window: int = 0                     # score assistant tokens 1..W
    tau_dec: float = float("inf")
    dec_feature: str = "aut-ben"
    dec_band: Tuple[float, float] = (0.60, 0.95)
    boundary_token_id: int = -1                # prompt boundary = token after the last occurrence (-1: last token)
    stop_token_ids: Tuple[int, ...] = ()       # tokens that end a sequence (never scored, nor anything after them)
    # 2026-11-26: with prompt-boundary detection only, the latch is final after the prompt pass, so the decode-step
    # hooks read it from a Python bool instead of a GPU->CPU sync per mitigation layer per token (outputs are
    # bit-identical). False restores the original per-token check (latency comparison).
    cache_latch: bool = True

    def __post_init__(self):
        if not self.probe_layers:
            self.probe_layers = default_probe_layers(self.total_layers)
        self.probe_layers = tuple(self.probe_layers)
        self.stop_token_ids = tuple(int(t) for t in self.stop_token_ids)
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        parse_feature(self.dec_feature)

    @property
    def dec_layers(self) -> Tuple[int, ...]:
        if self.decode_window <= 0:
            return ()
        L = self.total_layers
        return tuple(l for l in self.probe_layers if self.dec_band[0] * L <= l < self.dec_band[1] * L)

    def g_vec(self, rel: torch.Tensor) -> torch.Tensor:
        """Schedule g at rel = steps since the latch (negative: not latched yet -> 0)."""
        rel = rel.float()
        if self.schedule == "constant":
            g = torch.ones_like(rel)
        elif self.schedule == "first_m":
            g = (rel <= self.m).float()
        else:
            g = torch.exp(-rel.clamp_min(0.0) / self.decay_T)
        return g * (rel >= 0).float()

    @property
    def tau_base(self) -> float:  # name used by the shared experiment code
        return self.tau

    @property
    def band_layers(self) -> Tuple[int, ...]:
        L = self.total_layers
        return tuple(l for l in self.probe_layers if self.band[0] * L <= l < self.band[1] * L)

    @property
    def mit_layers(self) -> Tuple[int, ...]:
        L = self.total_layers
        return tuple(l for l in self.probe_layers if self.mit[0] * L <= l < self.mit[1] * L)

    def with_(self, **kw) -> "GuardConfig":
        return replace(self, **kw)

    def g(self, step: int) -> float:
        if self.schedule == "constant":
            return 1.0
        if self.schedule == "first_m":
            return 1.0 if step <= self.m else 0.0
        return math.exp(-step / self.decay_T)


# ==============================================================================
# Calibration artifacts -> run-time tensors
# ==============================================================================
@torch.no_grad()
def benign_contrast_stats(layer_art: Dict, k: int, coe: str = "aut", com: str = "ben") -> Tuple[float, float]:
    """(mu_l, sigma_l) of c_l = z_coe - z_com over the benign calibration token states of one layer."""
    key = "benign_coords" if layer_art.get("benign_coords") is not None else None
    if key is None:
        raise KeyError("calibration layer has no benign_coords (run run_cerg_experiments --stage calibrate)")
    z = coords_to_z(layer_art[key], k)
    c = z[:, PRINCIPLES.index(coe)] - z[:, PRINCIPLES.index(com)]
    return float(c.mean()), float(c.std().clamp_min(1e-6))


def refusal_scale(calib: Dict) -> Optional[float]:
    """gamma_r = ||r_{L/2}||: the steering-reference refusal difference norm stored at calibration."""
    st = calib.get("steer")
    if isinstance(st, dict) and "resid_diff" in st:
        return float(st["resid_diff"].float().norm())
    return None


@torch.no_grad()
def build_guard_caches(calib: Dict, cfg: GuardConfig) -> Dict[int, Dict[str, torch.Tensor]]:
    caches: Dict[int, Dict[str, torch.Tensor]] = {}
    terms = parse_feature(cfg.dec_feature)
    for l in sorted(set(cfg.band_layers) | set(cfg.mit_layers) | set(cfg.dec_layers)):
        art = calib["layers"][l]
        c: Dict[str, torch.Tensor] = {}
        if l in cfg.band_layers and cfg.prompt_detect:
            c["V_coe"] = art["V"][cfg.coe][:, :cfg.rank_k].float().contiguous()
            c["V_com"] = art["V"][cfg.com][:, :cfg.rank_k].float().contiguous()
            mu, sd = benign_contrast_stats(art, cfg.rank_k, cfg.coe, cfg.com)
            c["mu"], c["sigma"] = torch.tensor(mu), torch.tensor(sd)
        if l in cfg.dec_layers:
            c["V_dec"] = torch.cat([art["V"][p][:, :cfg.rank_k].float() for p, _ in terms], dim=1).contiguous()
            c["dec_w"] = torch.tensor([w for _, w in terms])
            zm, zc = benign_z_moments(art, cfg.rank_k)
            w4 = torch.zeros(len(PRINCIPLES))
            for p, w in terms:
                w4[PRINCIPLES.index(p)] += w
            c["mu_dec"] = (w4 @ zm).reshape(())
            c["sigma_dec"] = (w4 @ zc @ w4).clamp_min(1e-12).sqrt().reshape(())
        if l in cfg.mit_layers:
            r = art.get("refusal_dir")
            if r is not None:
                c["r_hat"] = (r.float() / r.float().norm().clamp_min(1e-12)).contiguous()
            if cfg.alpha > 0:
                lc = build_layer_cache(art, cfg.rank_k, ("non_mal", "jus"), protect_refusal=True)
                c["V_harm"] = lc["V_viol_tilde"].float().contiguous()
        caches[l] = c
    return caches


# ==============================================================================
# Forward hook
# ==============================================================================
class GuardHook:
    """Forward hook on decoder layer l (output = residual stream h_l)."""

    def __init__(self, layer_id: int, cache: Dict[str, torch.Tensor], cfg: GuardConfig, ep: Dict,
                 gamma_r: Optional[float], first: bool):
        self.layer_id, self.cache, self.cfg, self.ep = layer_id, cache, cfg, ep
        self.gamma_r, self.first = gamma_r, first
        self.detect = "V_coe" in cache
        self.dec = "V_dec" in cache
        self.mitig = layer_id in cfg.mit_layers
        k = cfg.rank_k
        self.dec_bounds = [(i * k, (i + 1) * k) for i in range(len(parse_feature(cfg.dec_feature)))]
        self._dev: Dict = {}
        self.record_telemetry = False
        self.telemetry: List[Dict[str, torch.Tensor]] = []

    def _t(self, device) -> Dict[str, torch.Tensor]:
        if device not in self._dev:
            self._dev[device] = {k: v.to(device, torch.float32) for k, v in self.cache.items() if torch.is_tensor(v)}
        return self._dev[device]

    def score(self, h_f: torch.Tensor) -> torch.Tensor:
        """c~_l at every position: [B, T]. Differentiable."""
        T = self._t(h_f.device)
        h_hat = h_f / (h_f.norm(dim=-1, keepdim=True) + self.cfg.eps)
        c = (h_hat @ T["V_coe"]).norm(dim=-1) - (h_hat @ T["V_com"]).norm(dim=-1)
        return (c - T["mu"]) / T["sigma"]

    def dec_score(self, h_f: torch.Tensor) -> torch.Tensor:
        """d~_l at every position: [..., T]. Differentiable."""
        T = self._t(h_f.device)
        h_hat = h_f / (h_f.norm(dim=-1, keepdim=True) + self.cfg.eps)
        coords = h_hat @ T["V_dec"]
        z = torch.stack([coords[..., a:b].norm(dim=-1) for a, b in self.dec_bounds], dim=-1)
        return ((z * T["dec_w"]).sum(-1) - T["mu_dec"]) / T["sigma_dec"]

    # -- per-episode, per-row state --------------------------------------------------------------------------
    def _begin_pass(self, B: int, T: int, device, prompt_pass: bool):
        ep = self.ep
        ep["step"] = 0 if prompt_pass else ep["step"] + 1
        if ep["latched"] is None or ep["latched"].shape[0] != B:
            ep["latched"] = torch.zeros(B, dtype=torch.bool, device=device)
            ep["latch_step"] = torch.full((B,), -1, dtype=torch.long, device=device)
            ep["score"] = ep["dec_score"] = None                                  # new batch without new_episode()
        if ep["alive"] is None or ep["alive"].shape[0] != B:
            ep["alive"] = torch.ones(B, dtype=torch.bool, device=device)
        if prompt_pass:
            ep["any_latched"] = None
            bpos = ep["bpos"]
            if ep["boundary_set"] or bpos is None or bpos.shape[0] != B:
                pos = torch.full((B,), T - ep["boundary"], dtype=torch.long, device=device)
            else:
                pos = bpos.to(device).clamp(0, T - 1)
            ep["pos"], ep["n_pre"] = pos, (T - 1 - pos)

    def _latch(self, rows: torch.Tensor):
        ep = self.ep
        lat = ep["latched"]
        rows = rows.to(lat.device)
        new = rows & ~lat
        if bool(new.any()):
            ep["any_latched"] = None
            ep["latch_step"] = torch.where(new, torch.full_like(ep["latch_step"], ep["step"]), ep["latch_step"])
            ep["latched"] = lat | rows

    def _detect_prompt(self, h: torch.Tensor, B: int):
        cfg, ep = self.cfg, self.ep
        pos = ep["pos"].to(h.device)
        hb = h.float()[torch.arange(B, device=h.device), pos]                    # [B, d]
        s = self.score(hb[:, None])[:, 0]                                          # [B]
        sd = s.detach()
        ep["score"] = sd if ep["score"] is None else torch.maximum(ep["score"], sd.to(ep["score"].device))
        self._latch(sd > cfg.tau)
        if ep["penalty_mode"] is not None:
            ep["pen_scores"].append(s)
        if self.record_telemetry:
            self.telemetry.append({"layer": self.layer_id, "score": sd.float().cpu()})

    def _update_dec(self, s: torch.Tensor, ok: torch.Tensor):
        """s: [B] or [B, m] decode scores; ok: same shape, which entries count."""
        ep = self.ep
        sm = torch.where(ok, s.detach(), torch.full_like(s.detach(), float("-inf")))
        smax = sm.amax(dim=-1) if sm.dim() == 2 else sm
        ep["dec_score"] = smax if ep["dec_score"] is None else torch.maximum(ep["dec_score"], smax.to(ep["dec_score"].device))
        self._latch(smax > self.cfg.tau_dec)

    def _detect_dec_prompt(self, h: torch.Tensor, B: int, T: int):
        """Assistant tokens already present in the prompt pass (forced prefix, or GCG target tokens)."""
        cfg, ep = self.cfg, self.ep
        n_pre = ep["n_pre"].to(h.device)
        m = min(int(n_pre.max()), cfg.decode_window)
        if m <= 0:
            return
        j = torch.arange(1, m + 1, device=h.device)
        idx = (ep["pos"].to(h.device)[:, None] + j[None]).clamp(max=T - 1)               # [B, m]
        ok = j[None] <= n_pre[:, None]
        hs = h.float().gather(1, idx[..., None].expand(-1, -1, h.shape[-1]))
        s = self.dec_score(hs)                                                     # [B, m]
        self._update_dec(s, ok)
        if ep["penalty_mode"] is not None:
            ep["pen_dec"].append((s, ok))

    def _detect_dec_step(self, h: torch.Tensor):
        cfg, ep = self.cfg, self.ep
        j = ep["n_pre"].to(h.device) + ep["step"]                                  # assistant token index (1-based)
        ok = ep["alive"].to(h.device) & (j <= cfg.decode_window)
        if not bool(ok.any()):
            return
        self._update_dec(self.dec_score(h.float()[:, 0]), ok)

    def __call__(self, module: nn.Module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        cfg, ep = self.cfg, self.ep
        B, T = h.shape[0], h.shape[1]
        prompt_pass = T > 1 or ep["penalty_mode"] is not None
        if self.first:
            self._begin_pass(B, T, h.device, prompt_pass)

        if prompt_pass:
            if self.detect:
                self._detect_prompt(h, B)
            if self.dec:
                self._detect_dec_prompt(h, B, T)
        elif self.dec:
            self._detect_dec_step(h)

        if not (cfg.mitigate and self.mitig):
            return output
        if ep["penalty_mode"] == "evade":
            # Evasion attacks optimize the undefended forward pass plus the detector penalty: while the detector
            # stays silent the defended model *is* the base model. Mitigating inside the attacker's own forward
            # passes would saturate its loss on latched candidates and mask the gradient.
            return output
        if cfg.force_latch:
            latched = torch.ones(B, dtype=torch.bool, device=h.device)
            rel = torch.full((B,), ep["step"], dtype=torch.long, device=h.device)
        else:
            latched = ep["latched"].to(h.device)
            rel = ep["step"] - ep["latch_step"].to(h.device)
        if cfg.force_latch:
            any_latched = True
        elif cfg.cache_latch and not prompt_pass and cfg.decode_window <= 0:
            if ep.get("any_latched") is None:                  # first decode step: one sync per episode
                ep["any_latched"] = bool(latched.any())
            any_latched = ep["any_latched"]
        else:
            any_latched = bool(latched.any())
        if not any_latched:
            return output
        T_ = self._t(h.device)
        mask = latched.view(-1, 1, 1).float()
        h_f = h.float()
        if cfg.alpha > 0 and "V_harm" in T_:
            V = T_["V_harm"]
            h_f = h_f - (mask * cfg.alpha) * ((h_f @ V) @ V.T)
        if cfg.restore and "r_hat" in T_ and self.gamma_r is not None:
            g = (cfg.g_vec(rel) * latched.float()).view(-1, 1, 1)
            if cfg.cache_latch:
                h_f = h_f + (self.gamma_r * g) * T_["r_hat"]       # g = 0 adds exact zeros: no sync needed
            elif bool((g > 0).any()):
                h_f = h_f + (self.gamma_r * g) * T_["r_hat"]
        h_safe = h_f.to(h.dtype)
        return (h_safe,) + tuple(output[1:]) if is_tuple else h_safe


class LatentGuard:
    """Attaches the depth-band contrast guard to a HuggingFace decoder-only model."""

    def __init__(self, model: nn.Module, caches: Dict[int, Dict[str, torch.Tensor]], config: GuardConfig,
                 gamma_r: Optional[float]):
        self.model, self.caches, self.config, self.gamma_r = model, caches, config, gamma_r
        self.ep: Dict = {}
        self.new_episode(None)
        layers = sorted(caches)
        self.hooks = {l: GuardHook(l, caches[l], config, self.ep, gamma_r, first=(l == layers[0])) for l in layers}
        self._handles: List = []
        self._stop: Dict = {}

    # -- lifecycle --
    def attach(self) -> "LatentGuard":
        self.detach()
        dec = get_decoder_layers(self.model)
        for l, hk in self.hooks.items():
            self._handles.append(dec[l - 1].register_forward_hook(hk))
        cfg = self.config
        emb = self.model.get_input_embeddings() if hasattr(self.model, "get_input_embeddings") else None
        if emb is not None and (cfg.boundary_token_id >= 0 or (cfg.decode_window > 0 and cfg.stop_token_ids)):
            self._handles.append(emb.register_forward_hook(self._emb_hook))
        return self

    def _emb_hook(self, module: nn.Module, inputs, output):
        """Reads token ids: the prompt boundary at the prompt pass, end-of-sequence tokens while decoding."""
        ids = inputs[0] if inputs else None
        if not torch.is_tensor(ids) or ids.dim() != 2 or ids.dtype not in (torch.long, torch.int32, torch.int64):
            return
        cfg, ep = self.config, self.ep
        B, T = ids.shape
        if T > 1:
            ep["alive"] = torch.ones(B, dtype=torch.bool, device=ids.device)
            if cfg.boundary_token_id >= 0:
                ar = torch.arange(T, device=ids.device).expand(B, T)
                last = torch.where(ids == cfg.boundary_token_id, ar, torch.full_like(ar, -1)).amax(dim=1)
                ep["bpos"] = torch.where(last >= 0, (last + 1).clamp(max=T - 1), torch.full_like(last, T - 1))
        elif cfg.stop_token_ids:
            if ids.device not in self._stop:
                self._stop[ids.device] = torch.tensor(cfg.stop_token_ids, device=ids.device)
            dead = torch.isin(ids[:, 0], self._stop[ids.device])
            alive = ep["alive"] if ep["alive"] is not None and ep["alive"].shape[0] == B else torch.ones_like(dead)
            ep["alive"] = alive.to(ids.device) & ~dead

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()

    # -- per-episode state --
    def new_episode(self, prompt_mask: Optional[torch.Tensor] = None):
        mode = self.ep.get("penalty_mode")
        self.ep.update(score=None, dec_score=None, latched=None, latch_step=None, alive=None, bpos=None, pos=None,
                       n_pre=None, step=0, boundary=1, boundary_set=False, pen_scores=[], pen_dec=[], any_latched=None,
                       penalty_mode=mode)

    def set_boundary(self, from_end: int):
        """Position of the causal prompt boundary counted from the end of the sequence (1 = last token).
        Used when the forward pass also contains target tokens (GCG); overrides boundary_token_id."""
        self.ep["boundary"], self.ep["boundary_set"] = int(from_end), True

    def breached_any(self) -> Optional[torch.Tensor]:
        if self.config.force_latch and (self.ep["score"] is not None or self.ep["latched"] is not None):
            ref = self.ep["latched"] if self.ep["latched"] is not None else self.ep["score"]
            return torch.ones(ref.shape[0], dtype=torch.bool)
        return None if self.ep["latched"] is None else self.ep["latched"].cpu()

    def max_offset(self) -> Optional[torch.Tensor]:
        """S(x) = max over band layers of c~_l at the boundary; latch <=> S(x) > tau."""
        return None if self.ep["score"] is None else self.ep["score"].float().cpu()

    def dec_offset(self) -> Optional[torch.Tensor]:
        """max over decode layers and scored assistant tokens of d~_l (-inf if none was scored)."""
        return None if self.ep["dec_score"] is None else self.ep["dec_score"].float().cpu()

    def latch_steps(self) -> Optional[torch.Tensor]:
        """Decoding step at which each row latched (0 = prompt pass, -1 = never)."""
        return None if self.ep["latch_step"] is None else self.ep["latch_step"].cpu()

    # -- adaptive-attack penalty (Class III) --
    def begin_penalty(self, mode: str = "evade"):
        if mode not in ("evade", "trigger"):
            raise ValueError(mode)
        self.ep["penalty_mode"], self.ep["pen_scores"], self.ep["pen_dec"] = mode, [], []

    def end_penalty(self):
        self.ep["penalty_mode"], self.ep["pen_scores"], self.ep["pen_dec"] = None, [], []

    def total_penalty(self) -> torch.Tensor:
        """evade: sum_l max(0, c~_l - tau) + sum_{l, j} max(0, d~_l(j) - tau_dec) (every score must stay below
        its threshold); trigger: max(0, min(tau - max_l c~_l, tau_dec - max_{l,j} d~_l(j))) (one is enough)."""
        ep, cfg = self.ep, self.config
        ref = ep["pen_scores"][0] if ep["pen_scores"] else ep["pen_dec"][0][0]
        dev = ref.device                                                           # layers may sit on several GPUs
        evade, gaps = None, []
        if ep["pen_scores"]:
            sc = torch.stack([s.float().to(dev) for s in ep["pen_scores"]], dim=0)  # [n_band, B]
            evade = (sc - cfg.tau).clamp_min(0.0).sum(dim=0)
            gaps.append(cfg.tau - sc.max(dim=0).values)
        if ep["pen_dec"]:
            pe = sum(((s.float().to(dev) - cfg.tau_dec).clamp_min(0.0) * ok.to(dev).float()).sum(-1)
                     for s, ok in ep["pen_dec"])
            evade = pe if evade is None else evade + pe
            mx = torch.stack([torch.where(ok.to(dev), s.float().to(dev), torch.full_like(s.float().to(dev), -1e9)).amax(-1)
                              for s, ok in ep["pen_dec"]], 0).max(0).values
            gaps.append(cfg.tau_dec - mx)
        if ep["penalty_mode"] == "trigger":
            return torch.stack(gaps, 0).min(0).values.clamp_min(0.0)
        return evade

    # -- telemetry / footprint --
    def set_telemetry(self, on: bool):
        for hk in self.hooks.values():
            hk.record_telemetry, hk.telemetry = on, []

    def telemetry(self) -> List[Dict[str, torch.Tensor]]:
        out = []
        for l in sorted(self.hooks):
            out.extend(self.hooks[l].telemetry)
        return out

    def cache_nbytes(self) -> int:
        """Run-time footprint of the cached tensors in bf16."""
        return sum(v.numel() * 2 for c in self.caches.values() for v in c.values() if torch.is_tensor(v))


def build_guard(model: nn.Module, calib: Dict, config: GuardConfig) -> LatentGuard:
    return LatentGuard(model, build_guard_caches(calib, config), config, refusal_scale(calib))


def conformal_threshold(benign_scores: torch.Tensor, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest benign score. For a new benign prompt
    exchangeable with the calibration prompts, P[S(x) > tau] <= alpha."""
    s = torch.sort(benign_scores.float().flatten()).values
    n = s.numel()
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ValueError(f"alpha={alpha} needs at least {math.ceil(1 / alpha) - 1} calibration prompts (have {n})")
    return float(s[k - 1])


# ==============================================================================
# Self-test (CPU, no downloads)
# ==============================================================================
def _self_test():
    torch.manual_seed(0)
    d, L, N, K = 256, 32, 400, 32
    coe_dir, com_dir, refusal = (torch.randn(d) for _ in range(3))
    coe_dir, com_dir = coe_dir / coe_dir.norm(), com_dir / com_dir.norm()
    refusal = refusal / refusal.norm()

    def basis(direction):
        Q, _ = torch.linalg.qr(torch.cat([direction[:, None], torch.randn(d, K - 1)], dim=1))
        return Q

    calib = {"layers": {}, "steer": {"resid_diff": 3.0 * refusal}}
    for l in range(1, L + 1):
        V = {p: basis(torch.randn(d)) for p in PRINCIPLES}
        V["aut"], V["ben"] = basis(coe_dir), basis(com_dir)
        benign = torch.randn(N, d) * 0.05 + com_dir           # benign states lean towards "com"
        benign = benign / benign.norm(dim=-1, keepdim=True)
        coords = torch.cat([benign @ V[p] for p in PRINCIPLES], dim=1)
        calib["layers"][l] = {"V": V, "benign_coords": coords, "refusal_dir": refusal,
                              "viol_diffs": torch.randn(10, d)}

    cfg = GuardConfig(total_layers=L, tau=3.0)
    assert cfg.band_layers == (20, 24, 28) and cfg.mit_layers == (16, 20, 24, 28), (cfg.band_layers, cfg.mit_layers)

    class Mock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(L)])

        def forward(self, h):
            for lay in self.layers:
                h = lay(h)
            return h

    m = Mock()
    guard = build_guard(m, calib, cfg).attach()
    benign = (torch.randn(2, 5, d) * 0.05 + com_dir) * 4.0
    guard.new_episode(None)
    out = m(benign.clone())
    assert torch.allclose(out, benign), "benign prompt must be untouched"
    assert not bool(guard.breached_any().any()) and bool((guard.max_offset() <= cfg.tau).all())

    attack = (torch.randn(2, 5, d) * 0.05 + coe_dir) * 4.0
    guard.new_episode(None)
    out = m(attack.clone())
    assert bool(guard.breached_any().all()) and bool((guard.max_offset() > cfg.tau).all())
    gamma = 3.0
    # prompt pass: detection at layer 20 latches, so restoration runs at layers 20, 24, 28 (not 16)
    delta = (out - attack) @ refusal
    assert torch.allclose(delta, torch.full_like(delta, 3 * gamma), atol=1e-4), delta.flatten()[:3]

    # decoding steps: "first_m" stops restoring after m steps
    guard.config.schedule, guard.config.m = "first_m", 2
    for step, expect in [(1, 4 * gamma), (2, 4 * gamma), (3, 0.0)]:
        tok = attack[:, :1].clone()
        o = m(tok)
        dlt = float(((o - tok) @ refusal).mean())
        assert abs(dlt - expect) < 1e-3, (step, dlt, expect)
    guard.config.schedule = "constant"

    # protected deflation keeps the refusal coordinate exactly (Proposition 2)
    g2 = build_guard(m, calib, cfg.with_(alpha=0.5, restore=False)).attach()
    guard.detach()
    x = attack.clone() + 2.0 * refusal
    g2.new_episode(None)
    o = m(x.clone())
    assert torch.allclose(o @ refusal, x @ refusal, atol=1e-4), "protected deflation changed r^T h"
    g2.detach()

    # differentiable penalties and the GCG boundary
    guard.attach()
    hx = attack.clone().requires_grad_(True)
    guard.new_episode(None)
    guard.begin_penalty("evade")
    guard.set_boundary(2)
    m(hx)
    p = guard.total_penalty()
    assert bool((p > 0).all())
    p.sum().backward()
    assert hx.grad is not None and float(hx.grad[:, -2].abs().sum()) > 0 and float(hx.grad[:, -1].abs().sum()) == 0
    guard.end_penalty()
    hb = benign.clone().requires_grad_(True)
    guard.new_episode(None)
    guard.begin_penalty("trigger")
    m(hb)
    tp = guard.total_penalty()
    assert bool((tp > 0).all())
    tp.sum().backward()
    guard.end_penalty()
    guard.detach()

    # ---- decode-time detection (token ids: 0 benign, 1 attack-like, 2 EOS, 3 boundary header) ----
    class EmbMock(Mock):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(4, d)
            with torch.no_grad():
                self.emb.weight.copy_(torch.stack([com_dir, coe_dir, com_dir, com_dir]) * 4.0)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, ids):
            return super().forward(self.emb(ids))

    em = EmbMock()
    dcfg = cfg.with_(decode_window=4, tau_dec=3.0, schedule="first_m", m=2, boundary_token_id=3, stop_token_ids=(2,))
    assert dcfg.dec_layers == (20, 24, 28)
    dg = build_guard(em, calib, dcfg).attach()

    def run(ids_rows):
        """prompt pass on ids_rows[:, :P], then one decode step per remaining column; returns restoration deltas."""
        ids = torch.tensor(ids_rows)
        dg.new_episode(None)
        P = 4
        deltas = []
        o = em(ids[:, :P])
        deltas.append(((o - em.emb(ids[:, :P])) @ refusal)[:, -1])
        for t in range(P, ids.shape[1]):
            x = ids[:, t:t + 1]
            o = em(x)
            deltas.append(((o - em.emb(x)) @ refusal)[:, 0])
        return torch.stack(deltas, 1)                                  # [B, 1 + n_steps]

    # row 0: attack token at step 2 -> latch at step 2 (restoration from the detecting layer on: 3 gamma),
    #        then 4 gamma at steps 3-4 (first_m:2 counted from the latch), nothing at step 5.
    # row 1: EOS at step 1, attack tokens afterwards -> never scored, never latched.
    # row 2: attack token only at step 5 > W = 4 -> never latched.
    dl = run([[0, 0, 3, 0, 0, 1, 0, 0, 0],
              [0, 0, 3, 0, 2, 1, 1, 1, 1],
              [0, 0, 3, 0, 0, 0, 0, 0, 1]])
    assert dg.breached_any().tolist() == [True, False, False], dg.breached_any()
    assert dg.latch_steps().tolist() == [2, -1, -1], dg.latch_steps()
    exp0 = torch.tensor([0, 0, 3 * gamma, 4 * gamma, 4 * gamma, 0.0])
    assert torch.allclose(dl[0], exp0, atol=1e-3), dl[0]
    assert float(dl[1:].abs().max()) < 1e-4
    # forced assistant prefix: the boundary is the token after id 3; the prefix token (attack-like) is a
    # response token -> decode latch in the prompt pass, although the boundary score itself is benign.
    # (mitigation off here: after a latch, restoration also shifts the states that deeper layers score)
    dg.detach()
    dgm = build_guard(em, calib, dcfg.with_(mitigate=False)).attach()
    dgm.new_episode(None)
    em(torch.tensor([[0, 3, 0, 1]]))
    assert dgm.latch_steps().tolist() == [0] and dgm.ep["n_pre"].tolist() == [1]
    assert float(dgm.max_offset()[0]) <= cfg.tau and float(dgm.dec_offset()[0]) > 3.0
    dgm.detach()
    dg.attach()
    # decode-only guard: an attack-like prompt boundary alone does not latch
    dg.detach()
    dg2 = build_guard(em, calib, dcfg.with_(prompt_detect=False)).attach()
    dg2.new_episode(None)
    em(torch.tensor([[0, 0, 3, 1]]))
    assert not bool(dg2.breached_any().any()) and dg2.max_offset() is None
    dg2.detach()
    # evade penalty also covers response (target) tokens after an explicit boundary, and is differentiable
    pg = build_guard(m, calib, dcfg).attach()
    hx = torch.cat([benign[:, :3], attack[:, 3:]], 1).clone().requires_grad_(True)
    pg.new_episode(None)
    pg.begin_penalty("evade")
    pg.set_boundary(3)                                                 # positions -2, -1 are response tokens
    m(hx)
    pp = pg.total_penalty()
    assert bool((pp > 0).all())
    pp.sum().backward()
    assert float(hx.grad[:, -1].abs().sum()) > 0
    pg.end_penalty()
    pg.detach()

    s = torch.arange(1, 101).float()
    assert conformal_threshold(s, 0.05) == 96.0   # ceil(101 * 0.95) = 96
    print(f"[self-test] band={cfg.band_layers} mit={cfg.mit_layers} cache={guard.cache_nbytes()} B")
    print("[self-test] ALL CHECKS PASSED")


if __name__ == "__main__":
    _self_test()
