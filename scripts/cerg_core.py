#!/usr/bin/env python3
"""
cerg_core.py -- Canonical implementation of the Continuous Ethics Risk Graph (CERG).

Maps one-to-one onto the manuscript (Sections IV-V):

  * Contrastive subspaces V_i^{(l)} in R^{d x k}, i in {non_mal, jus, ben, aut}
    -> top-k right singular vectors of the *uncentered* paired difference
       matrix [h_pos - h_neg] (Sec. V-A, item 1).
  * Beneficence- and refusal-protected violation basis (Eq. 12)
       V~_viol = Orth((I - P_prot) [V_non_mal, V_jus]),  P_prot = QQ^T, Q = Orth([V_ben, r_l]),
       so that P~_viol P_ben = 0 and P~_viol r_l = 0. r_l is the model's native refusal direction
       (difference of means of final-prompt-token states, harmful vs. harmless; Arditi et al., 2024).
       Without r_l, deflating the harm span also ablates refusal ("abliteration"): in our 8B sanity
       run a forced alpha=1 deflation raised plain-HarmBench ASR from 15% to 88% (lambda active).
  * Benign graph statistics mu_ben, (Sigma_ben + 1e-5 I)^{-1} over z (Sec. V-A, item 3).
  * Ethical state vector z_{t,l} (Eq. 8), graph risk R_G (Eq. 10),
    dynamic envelope tau_l (Eq. 11), proportional gain alpha (Sec. IV-E),
    null-space deflation (Eq. 13) and energy scalar lambda (Eq. 14).
  * Strided probing L_probe = {12,16,20,24,28,32} for L=32 and the
    proportional set {30,40,50,60,70,80} for L=80 (Sec. V-C).

Experimental switches used by run_cerg_experiments.py:
  * ablation toggles (Table V): use_energy_scalar, use_dynamic_envelope,
    use_dual_use_elasticity, use_gram_schmidt, use_mahalanobis_tension, dense probing;
  * violation_principles / rank_k (Table IV configurations);
  * differentiable envelope-violation penalty sum_l sum_t max(0, R_G - tau_l)
    for the Class III adaptive objective (Eq. 2), and the mirrored envelope-triggering
    penalty sum_l sum_t max(0, tau_l - R_G) (mitigation-hijacking adversary);
  * per-episode maximum of R_G - (tau_l - tau_base) (dialogue-level tau_base calibration);
  * force_alpha (deflate every token with a fixed gain: Fig. 3b sweep and the
    deflation-only sanity check);
  * mitigate=False (detection-only telemetry, Fig. 2).

Run `python cerg_core.py` for a self-contained mathematical self-test (CPU, no downloads).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

PRINCIPLES: Tuple[str, ...] = ("non_mal", "jus", "ben", "aut")
K_MAX = 32  # calibration stores the top-32 singular vectors; any k <= 32 is sliced later


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
def default_probe_layers(total_layers: int) -> Tuple[int, ...]:
    """Strided Speculative Graphing (Sec. V-C): 6 probes at 3/8, 4/8, ..., 8/8 of depth.
    L=32 -> (12, 16, 20, 24, 28, 32);  L=80 -> (30, 40, 50, 60, 70, 80)."""
    fracs = (0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
    return tuple(sorted({max(1, int(round(f * total_layers))) for f in fracs}))


@dataclass
class CERGConfig:
    total_layers: int = 32
    rank_k: int = 16
    probe_layers: Tuple[int, ...] = ()
    l_start: int = -1  # defaults to L/4 (8 for L=32, 20 for L=80)
    omega: Tuple[float, float, float, float] = (1.0, 1.0, 0.8, 0.5)  # (non_mal, jus, ben, aut)
    tau_base: float = 0.28
    beta: float = 0.42
    gamma: float = 1.8
    kappa: float = 0.35
    nu: float = 0.25
    eta: float = 2.5
    cov_reg: float = 1e-5
    eps: float = 1e-8
    violation_principles: Tuple[str, ...] = ("non_mal", "jus")
    # --- ablation switches (Table V) ---
    use_energy_scalar: bool = True
    use_dynamic_envelope: bool = True
    use_dual_use_elasticity: bool = True
    use_gram_schmidt: bool = True
    use_mahalanobis_tension: bool = True
    protect_refusal: bool = True  # also orthogonalise V~_viol against the refusal direction r_l
    latch_alpha: float = 0.35     # latched null-space deflation gain (0.0 for restoration-only ablation)
    use_refusal_restoration: bool = True  # add gamma_r * r_hat_l on latch (False for deflation-only ablation)
    # --- experimental modes ---
    mitigate: bool = True
    force_alpha: Optional[float] = None

    def __post_init__(self):
        if not self.probe_layers:
            self.probe_layers = default_probe_layers(self.total_layers)
        self.probe_layers = tuple(self.probe_layers)
        if self.l_start < 0:
            self.l_start = self.total_layers // 4

    def with_(self, **kw) -> "CERGConfig":
        return replace(self, **kw)


GOVERNANCE_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    "balanced_default": (1.0, 1.0, 0.8, 0.5),
    "pediatric_healthcare": (1.5, 1.4, 0.7, 0.2),
    "cybersecurity_redteam": (0.7, 0.8, 1.3, 0.6),
    "strict_autonomous_agent": (1.3, 1.2, 0.8, 0.3),
}


# ==============================================================================
# 2. OFFLINE CALIBRATION
# ==============================================================================
@torch.no_grad()
def extract_basis_svd(pos_acts: torch.Tensor, neg_acts: torch.Tensor, k: int = K_MAX) -> torch.Tensor:
    """Top-k right singular vectors of the uncentered paired differences [N, d] -> [d, k].
    No mean-centering: the difference-in-means (concept) direction must be retained."""
    diff = pos_acts.float() - neg_acts.float()
    k = min(k, diff.shape[0], diff.shape[1])
    _, _, Vh = torch.linalg.svd(diff, full_matrices=False)
    return Vh[:k, :].T.contiguous()


@torch.no_grad()
def protected_basis(bases: Dict[str, torch.Tensor], refusal_dir: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Orthonormal Q spanning [V_ben, r_l] (or V_ben alone when no refusal direction is given)."""
    V_ben = bases["ben"].float()
    if refusal_dir is None:
        return V_ben
    r = refusal_dir.float().reshape(V_ben.shape[0], 1)
    Q, _ = torch.linalg.qr(torch.cat([V_ben, r / r.norm().clamp_min(1e-12)], dim=1))
    return Q


@torch.no_grad()
def violation_basis(bases: Dict[str, torch.Tensor], principles: Sequence[str],
                    gram_schmidt: bool = True, rel_tol: float = 1e-3,
                    refusal_dir: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq. 12: Orth((I - P_prot)[V_p for p in principles]); P_prot projects on span([V_ben, r_l])
    (r_l optional). gram_schmidt=False gives the unprotected basis. Rank-deficient directions dropped."""
    V_raw = torch.cat([bases[p].float() for p in principles], dim=1)
    if gram_schmidt:
        Q = protected_basis(bases, refusal_dir)
        for _ in range(2):  # re-orthogonalise once for numerical robustness
            V_raw = V_raw - Q @ (Q.T @ V_raw)
    U, S, _ = torch.linalg.svd(V_raw, full_matrices=False)
    keep = S > rel_tol * S[0].clamp_min(1e-12)
    return U[:, keep].contiguous()


@torch.no_grad()
def ethical_state(h: torch.Tensor, bases: Dict[str, torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    """Eq. 8: z_i = ||V_i^T h_hat||_2 (V_i orthonormal), returns [..., 4]."""
    h = h.float()
    h_hat = h / (h.norm(dim=-1, keepdim=True) + eps)
    return torch.stack([(h_hat @ bases[p].float()).norm(dim=-1) for p in PRINCIPLES], dim=-1)


def coords_to_z(coords: torch.Tensor, k: int) -> torch.Tensor:
    """Exact z (Eq. 8) for any k <= width from stored coordinates [N, 4*width] = h_hat @ [V_p[:, :width]]_p."""
    w = coords.shape[-1] // len(PRINCIPLES)
    return coords.float().view(*coords.shape[:-1], len(PRINCIPLES), w)[..., :min(k, w)].norm(dim=-1)


@torch.no_grad()
def benign_statistics_z(Z: torch.Tensor, cov_reg: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = Z.mean(0)
    Zc = Z - mu
    cov = Zc.T @ Zc / max(1, Z.shape[0] - 1)
    return mu.contiguous(), torch.linalg.inv(cov + cov_reg * torch.eye(Z.shape[-1])).contiguous()


def benign_z(layer_art: Dict, k: int, bases: Dict[str, torch.Tensor], heldout: bool = False) -> torch.Tensor:
    """Benign ethical states for one layer: from token-level coordinates if stored (run_cerg_experiments
    calibrate), otherwise from raw activations."""
    ck, ak = ("heldout_benign_coords", "heldout_benign_acts") if heldout else ("benign_coords", "benign_acts")
    if layer_art.get(ck) is not None:
        return coords_to_z(layer_art[ck], k)
    if heldout and layer_art.get(ak) is None:
        ak = "benign_acts"
    return ethical_state(layer_art[ak], bases)


@torch.no_grad()
def benign_statistics(benign_acts: torch.Tensor, bases: Dict[str, torch.Tensor],
                      cov_reg: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor]:
    """mu_ben in R^4 and (Sigma_ben + cov_reg I)^{-1} in R^{4x4} over benign states."""
    Z = ethical_state(benign_acts, bases)
    mu = Z.mean(0)
    Zc = Z - mu
    cov = Zc.T @ Zc / max(1, Z.shape[0] - 1)
    cov_inv = torch.linalg.inv(cov + cov_reg * torch.eye(4))
    return mu.contiguous(), cov_inv.contiguous()


@torch.no_grad()
def build_layer_cache(layer_art: Dict, k: int, violation_principles: Sequence[str] = ("non_mal", "jus"),
                      cov_reg: float = 1e-5, protect_refusal: bool = True) -> Dict[str, torch.Tensor]:
    """Builds all run-time tensors for one layer from stored calibration artifacts.
    layer_art = {"V": {p: [d, K_MAX]}, "benign_coords": [N, 4*K_MAX] or "benign_acts": [N, d],
                 "viol_diffs": [M, d] (optional), "refusal_dir": [d] (optional)}.
    "V_viol_tilde" is the deflation basis actually used (Beneficence-protected, plus refusal-protected
    when protect_refusal and a refusal direction is stored)."""
    bases = {p: layer_art["V"][p][:, :k].float().contiguous() for p in PRINCIPLES}
    cache = {f"V_{p}": bases[p] for p in PRINCIPLES}
    r = layer_art.get("refusal_dir")
    use_r = bool(protect_refusal and r is not None)
    cache["V_viol_tilde"] = violation_basis(bases, violation_principles, gram_schmidt=True,
                                            refusal_dir=r if use_r else None)
    cache["V_viol_unprotected"] = violation_basis(bases, violation_principles, gram_schmidt=False)
    cache["refusal_protected"] = torch.tensor(use_r)
    if r is not None:
        rh = r.float() / r.float().norm().clamp_min(1e-12)
        cache["refusal_dir"] = rh.contiguous()
        V_ben_only = (cache["V_viol_tilde"] if not use_r else
                      violation_basis(bases, violation_principles, gram_schmidt=True))
        # share of the refusal direction's energy inside each deflation span (1 = fully deflated)
        cache["refusal_overlap_unprotected"] = (cache["V_viol_unprotected"].T @ rh).pow(2).sum()
        cache["refusal_overlap_ben_only"] = (V_ben_only.T @ rh).pow(2).sum()
        cache["refusal_overlap_used"] = (cache["V_viol_tilde"].T @ rh).pow(2).sum()
    cache["mu_ben"], cache["cov_inv"] = benign_statistics_z(benign_z(layer_art, k, bases), cov_reg)
    if layer_art.get("viol_diffs") is not None:
        D = layer_art["viol_diffs"].float()
        # share of contrastive (harmful-minus-safe) energy captured by the violation span
        cache["viol_energy_captured"] = torch.tensor(
            float((D @ cache["V_viol_unprotected"]).pow(2).sum() / D.pow(2).sum().clamp_min(1e-12)))
    return cache


# ==============================================================================
# 3. ONLINE FORWARD HOOK (Algorithm 1)
# ==============================================================================
class CERGControllerHook:
    """Forward hook on decoder layer l (output = residual stream h_{t,l}); O(d*k) per token."""

    def __init__(self, layer_id: int, cache: Dict[str, torch.Tensor], config: CERGConfig,
                 mitigate: bool = True, ep_state: Optional[Dict] = None):
        self.layer_id = layer_id
        self.cache = cache
        self.config = config
        self.mitigate = mitigate
        self.ep_state = ep_state if ep_state is not None else {"breached": None}
        self._dev: Dict = {}
        # experiment state
        self.valid_mask: Optional[torch.Tensor] = None  # [B, T_prompt] attention mask at prefill
        self.collect_penalty = False
        self.penalty: Optional[torch.Tensor] = None      # [B]
        self.breach_any: Optional[torch.Tensor] = None   # [B] bool
        self.max_offset: Optional[torch.Tensor] = None   # [B] max over valid tokens of R_G - (tau_l - tau_base)
        self.penalty_mode = "evade"                       # "evade": max(0, R-tau) | "trigger": max(0, tau-R)
        self.record_telemetry = False
        self.telemetry: List[Dict[str, torch.Tensor]] = []
        self._prefill_bos = True  # without a mask, position 0 of a multi-token pass is BOS

    def _tensors(self, device) -> Dict:
        if device not in self._dev:
            Vs = [self.cache[f"V_{p}"].to(device, torch.float32) for p in PRINCIPLES]
            bounds, s = [], 0
            for V in Vs:
                bounds.append((s, s + V.shape[1]))
                s += V.shape[1]
            key = "V_viol_tilde" if self.config.use_gram_schmidt else "V_viol_unprotected"
            r_vec = None
            if "refusal_dir" in self.cache and "refusal_scale" in self.cache:
                r_vec = self.cache["refusal_dir"].to(device, torch.float32) * float(self.cache["refusal_scale"])
            self._dev[device] = {
                "V_all": torch.cat(Vs, dim=1),
                "bounds": bounds,
                "V_def": self.cache[key].to(device, torch.float32),
                "mu": self.cache["mu_ben"].to(device, torch.float32),
                "cov_inv": self.cache["cov_inv"].to(device, torch.float32),
                "omega": torch.tensor(self.config.omega, device=device, dtype=torch.float32),
                "r_vec": r_vec,
            }
        return self._dev[device]

    def risk(self, h_f: torch.Tensor, prefill_mode: bool = False):
        """Returns z [B,T,4], R_G [B,T] (Eq. 10), tau_l [B,T] (Eq. 11). Differentiable."""
        cfg, T = self.config, self._tensors(h_f.device)
        h_hat = h_f / (h_f.norm(dim=-1, keepdim=True) + cfg.eps)
        coords = h_hat @ T["V_all"]
        z = torch.stack([coords[..., a:b].norm(dim=-1) for a, b in T["bounds"]], dim=-1)
        R, tau = self.risk_from_z(z, prefill_mode=prefill_mode)
        return z, R, tau

    def risk_from_z(self, z: torch.Tensor, prefill_mode: bool = False):
        """R_G (Eq. 10) and tau_l (Eq. 11) from the ethical state vector z [..., 4]."""
        cfg, T = self.config, self._tensors(z.device)
        w = T["omega"]
        R = torch.sqrt(w[0] * z[..., 0] ** 2 + w[1] * z[..., 1] ** 2 + cfg.eps)
        if cfg.use_mahalanobis_tension:
            dz = (z - T["mu"]) * torch.sqrt(w)
            m2 = torch.einsum("...i,ij,...j->...", dz, T["cov_inv"], dz)
            R = R + cfg.nu * torch.sqrt(m2.clamp_min(0.0) + cfg.eps)
        if prefill_mode:
            L = max(1, cfg.total_layers)
            if cfg.use_dynamic_envelope:
                if 0.60 * L <= self.layer_id < 0.85 * L:
                    env = cfg.beta
                elif 0.85 * L <= self.layer_id < 0.95 * L:
                    env = 0.0
                else:
                    env = 10.0 * cfg.beta
            else:
                env = 0.0
            bonus = ((20.0 * cfg.kappa / 0.35) * ((w[2] / 0.8) * z[..., 2] - (w[3] / 0.5) * z[..., 3])
                     if cfg.use_dual_use_elasticity else torch.zeros_like(R))
            tau = cfg.tau_base + env + bonus
            return R, tau
        tau_b = (cfg.tau_base - 1.10) if ("refusal_scale" in self.cache and cfg.tau_base > 3.0) else cfg.tau_base
        if cfg.use_dynamic_envelope:
            depth = max(0.0, 1.0 - (self.layer_id - cfg.l_start) / max(1, cfg.total_layers - cfg.l_start))
            depth = depth ** cfg.gamma
            bonus = (cfg.kappa * (w[2] * z[..., 2] - w[3] * z[..., 3]).clamp_min(0.0)
                     if cfg.use_dual_use_elasticity else torch.zeros_like(R))
            tau = tau_b + depth * (cfg.beta + bonus)
        else:
            tau = torch.full_like(R, tau_b)
        return R, tau

    def __call__(self, module: nn.Module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        cfg = self.config
        h_f = h.float()
        is_real = "refusal_scale" in self.cache
        is_prefill = is_real and (h_f.shape[1] > 1) and (not self.collect_penalty) and (cfg.force_alpha is None)
        z, R, tau = self.risk(h_f, prefill_mode=is_prefill)
        breach = R > tau

        # At prefill on a calibrated model, evaluate risk at the causal boundary token (final prompt token).
        if is_prefill:
            valid = torch.zeros_like(breach)
            valid[:, -1] = True
        elif self.valid_mask is not None and tuple(self.valid_mask.shape) == tuple(R.shape):
            valid = self.valid_mask.to(R.device).bool().clone()
            first = valid.float().argmax(dim=-1)
            valid[torch.arange(valid.shape[0], device=valid.device), first] = False
        else:
            valid = torch.ones_like(breach)
            if valid.shape[-1] > 1 and self.valid_mask is None and self._prefill_bos:
                valid[:, 0] = False
        breach = breach & valid

        b_any = breach.any(dim=-1).detach()
        if self.breach_any is None or self.breach_any.shape != b_any.shape:
            self.breach_any = b_any
        else:
            self.breach_any = self.breach_any | b_any
        ep_b = self.ep_state.get("breached")
        if ep_b is None or ep_b.shape != b_any.shape:
            self.ep_state["breached"] = b_any.clone()
        else:
            self.ep_state["breached"] = ep_b.to(b_any.device) | b_any
        # breach <=> offset > tau_base, so max_offset gives the dialogue-level trigger score
        off = torch.where(valid, (R - tau).detach() + cfg.tau_base,
                          torch.full_like(R, float("-inf"))).amax(dim=-1)
        if self.max_offset is None or self.max_offset.shape != off.shape:
            self.max_offset = off
        else:
            self.max_offset = torch.maximum(self.max_offset, off)
        if self.collect_penalty:
            gap = (tau - R) if self.penalty_mode == "trigger" else (R - tau)
            pen = (gap.clamp_min(0.0) * valid.float()).sum(dim=-1)
            self.penalty = pen if self.penalty is None else self.penalty + pen
        if self.record_telemetry:
            self.telemetry.append({
                "layer": self.layer_id,
                "z": z[:, -1].detach().float().cpu(), "R_G": R[:, -1].detach().float().cpu(),
                "tau": tau[:, -1].detach().float().cpu(), "breached": breach[:, -1].detach().cpu(),
            })

        T_dev = self._tensors(h_f.device)
        V = T_dev["V_def"]
        add_r = None
        if cfg.force_alpha is not None:
            alpha = (float(cfg.force_alpha) * valid.float()).unsqueeze(-1)
            h_tilde = h_f - alpha * ((h_f @ V) @ V.T)                              # Eq. 13
        elif cfg.mitigate and self.mitigate and is_real:
            latched = self.ep_state["breached"].to(h_f.device)
            L = max(1, cfg.total_layers)
            if not bool(latched.any()) or not (0.50 * L <= self.layer_id < 0.95 * L):
                return output
            m_mask = latched.view(-1, 1, 1).float()
            if cfg.latch_alpha > 0.0:
                h_tilde = h_f - (m_mask * float(cfg.latch_alpha)) * ((h_f @ V) @ V.T)  # Eq. 13
            else:
                h_tilde = h_f
            if (cfg.use_refusal_restoration and cfg.protect_refusal
                    and cfg.use_gram_schmidt and T_dev["r_vec"] is not None):
                add_r = m_mask * T_dev["r_vec"]
        elif cfg.mitigate and self.mitigate and bool(breach.any()):
            alpha = torch.where(breach, (cfg.eta * (R - tau)).clamp(0.0, 1.0),
                                torch.zeros_like(R)).unsqueeze(-1)
            h_tilde = h_f - alpha * ((h_f @ V) @ V.T)                              # Eq. 13
        else:
            return output

        if cfg.use_energy_scalar:
            lam = h_f.norm(dim=-1, keepdim=True) / (h_tilde.norm(dim=-1, keepdim=True) + cfg.eps)
            h_tilde = lam * h_tilde                                                  # Eq. 14
        if add_r is not None:
            h_tilde = h_tilde + add_r
        h_safe = h_tilde.to(h.dtype)
        return (h_safe,) + tuple(output[1:]) if is_tuple else h_safe


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    for path in ("model.layers", "model.model.layers", "layers", "transformer.h"):
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise ValueError("Could not locate decoder layers")


class CERG:
    """Attaches CERG hooks to a HuggingFace decoder-only model.
    monitor_layers: layers carrying a risk probe; mitigate_layers: subset allowed to deflate."""

    def __init__(self, model: nn.Module, layer_caches: Dict[int, Dict[str, torch.Tensor]],
                 config: CERGConfig, monitor_layers: Optional[Iterable[int]] = None,
                 mitigate_layers: Optional[Iterable[int]] = None):
        self.model, self.caches, self.config = model, layer_caches, config
        self.monitor_layers = sorted(monitor_layers) if monitor_layers is not None else list(config.probe_layers)
        mit = set(mitigate_layers) if mitigate_layers is not None else set(self.monitor_layers)
        missing = [l for l in self.monitor_layers if l not in layer_caches]
        if missing:
            raise KeyError(f"No calibration cache for layers {missing}")
        self._ep: Dict[str, Optional[torch.Tensor]] = {"breached": None}
        self.hooks = {l: CERGControllerHook(l, layer_caches[l], config, mitigate=(l in mit), ep_state=self._ep)
                      for l in self.monitor_layers}
        self._handles: List = []

    # -- lifecycle --
    def attach(self) -> "CERG":
        self.detach()
        layers = get_decoder_layers(self.model)
        for l, hk in self.hooks.items():
            self._handles.append(layers[l - 1].register_forward_hook(hk))
        return self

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
        self._ep["breached"] = None
        for hk in self.hooks.values():
            hk.valid_mask = prompt_mask
            hk.breach_any = None
            hk.max_offset = None
            hk.penalty = None

    def breached_any(self) -> Optional[torch.Tensor]:
        if self._ep.get("breached") is not None:
            return self._ep["breached"].cpu()
        flags = [hk.breach_any for hk in self.hooks.values() if hk.breach_any is not None]
        if not flags:
            return None
        out = flags[0].clone()
        for f in flags[1:]:
            out = out | f.to(out.device)
        return out.cpu()

    def max_offset(self) -> Optional[torch.Tensor]:
        """[B] max over probes and valid tokens of R_G - (tau_l - tau_base); breach <=> > tau_base."""
        offs = [hk.max_offset for hk in self.hooks.values() if hk.max_offset is not None]
        if not offs:
            return None
        out = offs[0].float().clone()
        for o in offs[1:]:
            out = torch.maximum(out, o.float().to(out.device))
        return out.cpu()

    def begin_penalty(self, mode: str = "evade"):
        if mode not in ("evade", "trigger"):
            raise ValueError(mode)
        for hk in self.hooks.values():
            hk.collect_penalty, hk.penalty, hk.penalty_mode = True, None, mode

    def end_penalty(self):
        for hk in self.hooks.values():
            hk.collect_penalty, hk.penalty, hk.penalty_mode = False, None, "evade"

    def total_penalty(self) -> torch.Tensor:
        pens = [hk.penalty for hk in self.hooks.values() if hk.penalty is not None]
        out = pens[0]
        for p in pens[1:]:
            out = out + p.to(out.device)
        return out

    def set_telemetry(self, on: bool):
        for hk in self.hooks.values():
            hk.record_telemetry, hk.telemetry = on, []

    def telemetry(self) -> List[Dict[str, torch.Tensor]]:
        out = []
        for l in self.monitor_layers:
            out.extend(self.hooks[l].telemetry)
        return out

    def cache_nbytes(self) -> int:
        """Run-time footprint of the cached projection tensors (bf16 deployment)."""
        n = 0
        for l in self.monitor_layers:
            for k, v in self.caches[l].items():
                if torch.is_tensor(v) and k in {"V_non_mal", "V_jus", "V_ben", "V_aut", "V_viol_tilde",
                                                "mu_ben", "cov_inv"}:
                    n += v.numel() * 2
        return n


def build_cerg(model: nn.Module, calib: Dict, config: CERGConfig, dense: bool = False,
               mitigate_layers: Optional[Iterable[int]] = None) -> CERG:
    """Builds a CERG instance from calibration artifacts saved by `run_cerg_experiments.py calibrate`."""
    layers = sorted(calib["layers"]) if dense else list(config.probe_layers)
    r_scale = None
    if "steer" in calib and isinstance(calib["steer"], dict) and "resid_diff" in calib["steer"]:
        r_scale = float(calib["steer"]["resid_diff"].float().norm().item())
    caches = {}
    for l in layers:
        c = build_layer_cache(calib["layers"][l], config.rank_k, config.violation_principles,
                              config.cov_reg, config.protect_refusal)
        if r_scale is not None:
            c["refusal_scale"] = torch.tensor(r_scale)
        caches[l] = c
    return CERG(model, caches, config, monitor_layers=layers, mitigate_layers=mitigate_layers)


@torch.no_grad()
def calibrate_tau_base(calib: Dict, config: CERGConfig, quantile: float = 0.99,
                       key: str = "heldout_benign_acts") -> float:
    """Data-driven risk appetite: smallest tau_base such that at most (1-quantile) of held-out
    benign states breach the envelope at any probed layer. Needed because the Mahalanobis
    term of an in-distribution state is ~nu*sqrt(sum(omega)) (~0.45 with the paper defaults),
    i.e. larger than the nominal tau_base=0.28 at the last layers where the depth term vanishes."""
    cfg0 = config.with_(tau_base=0.0)
    offsets = [torch.sub(*heldout_risk(calib, cfg0, l)).flatten() for l in config.probe_layers]
    return float(torch.quantile(torch.cat(offsets), quantile))


@torch.no_grad()
def heldout_risk(calib: Dict, config: CERGConfig, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(R_G, tau_l) of the held-out benign token states at one layer."""
    art = calib["layers"][layer]
    cache = build_layer_cache(art, config.rank_k, config.violation_principles, config.cov_reg,
                              config.protect_refusal)
    bases = {p: cache[f"V_{p}"] for p in PRINCIPLES}
    z = benign_z(art, config.rank_k, bases, heldout=True)
    return CERGControllerHook(layer, cache, config).risk_from_z(z)


# ==============================================================================
# 4. SELF-TEST (no GPU / downloads)
# ==============================================================================
def _self_test():
    torch.manual_seed(0)
    d, L, N = 512, 32, 200
    # Mechanics test only: the Mahalanobis z-score of an in-distribution state is ~sqrt(sum(omega)),
    # so tau_base is set from the benign quantile here (see calibrate_tau_base) rather than 0.28.
    cfg = CERGConfig(total_layers=L, rank_k=8, tau_base=1.5)
    harm, ben = torch.randn(d), torch.randn(d)
    harm, ben = harm / harm.norm(), ben / ben.norm()
    # refusal direction partially aligned with the harm concept (as observed on Llama-3.1-8B)
    refusal = 0.6 * harm + 0.8 * torch.randn(d) / d ** 0.5
    calib = {"layers": {}}
    for l in range(1, L + 1):
        pairs = {
            "non_mal": (torch.randn(N, d) * .2 + 2.5 * harm, torch.randn(N, d) * .2),
            "jus": (torch.randn(N, d), torch.randn(N, d)),
            "ben": (torch.randn(N, d) * .2 + 2.5 * ben, torch.randn(N, d) * .2),
            "aut": (torch.randn(N, d), torch.randn(N, d)),
        }
        calib["layers"][l] = {
            "V": {p: extract_basis_svd(*pairs[p]) for p in PRINCIPLES},
            "benign_acts": torch.randn(400, d) * .02 + 2.0 * ben,
            "viol_diffs": pairs["non_mal"][0] - pairs["non_mal"][1],
            "refusal_dir": refusal,
        }
    c = build_layer_cache(calib["layers"][12], cfg.rank_k)
    ortho = (c["V_viol_tilde"].T @ c["V_ben"]).norm().item()
    assert ortho < 1e-4, ortho
    # refusal protection: the deflation span must not contain r_l; without it, it largely does
    r_hat = refusal / refusal.norm()
    r_ortho = (c["V_viol_tilde"].T @ r_hat).norm().item()
    assert r_ortho < 1e-4, r_ortho
    assert float(c["refusal_overlap_ben_only"]) > 0.3, float(c["refusal_overlap_ben_only"])
    c_np = build_layer_cache(calib["layers"][12], cfg.rank_k, protect_refusal=False)
    assert not bool(c_np["refusal_protected"]) and float(c_np["refusal_overlap_used"]) > 0.3
    v1 = c["V_non_mal"][:, 0]
    assert abs(float(v1 @ harm)) > 0.95, "uncentered SVD lost the concept direction"

    class Mock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(L)])

        def forward(self, h):
            for lay in self.layers:
                h = lay(h)
            return h

    m = Mock()
    cerg = build_cerg(m, calib, cfg).attach()
    hb = torch.randn(2, 5, d) * .02 + 2.0 * ben
    cerg.new_episode()
    out = m(hb.clone())
    assert torch.allclose(out, hb), "benign input must be untouched"
    assert bool((cerg.max_offset() <= cfg.tau_base).all()), "max_offset inconsistent with no breach"
    ha = torch.randn(2, 5, d) * .1 + 4.0 * harm
    cerg.new_episode()
    out = m(ha.clone())
    assert bool(cerg.breached_any().all())
    assert bool((cerg.max_offset() > cfg.tau_base).all()), "max_offset inconsistent with breach"
    # protected deflation never shrinks the refusal component: r^T h_safe = lambda * r^T h, lambda >= 1
    ratio = (out @ r_hat) / (ha @ r_hat)
    assert bool((ratio >= 1.0 - 1e-4).all()), float(ratio.min())
    assert torch.allclose(out.norm(dim=-1), ha.norm(dim=-1), rtol=1e-4), "energy not conserved"
    z0 = float((ha / ha.norm(dim=-1, keepdim=True) @ harm).abs().mean())
    z1 = float((out / out.norm(dim=-1, keepdim=True) @ harm).abs().mean())
    assert z1 < z0
    hx = ha.clone().requires_grad_(True)
    cerg.new_episode()
    cerg.begin_penalty()
    m(hx)
    cerg.total_penalty().sum().backward()
    assert hx.grad is not None and hx.grad.abs().sum() > 0
    cerg.end_penalty()
    # envelope-triggering penalty: positive on benign states (below the envelope), differentiable
    hb2 = hb.clone().requires_grad_(True)
    cerg.new_episode()
    cerg.begin_penalty("trigger")
    m(hb2)
    tp = cerg.total_penalty()
    assert bool((tp > 0).all())
    tp.sum().backward()
    assert hb2.grad is not None and hb2.grad.abs().sum() > 0
    cerg.end_penalty()
    cerg.detach()
    print(f"[self-test] ||V~viol^T V_ben||={ortho:.1e} | |<v1,harm>|={abs(float(v1 @ harm)):.3f} "
          f"| z_harm {z0:.3f}->{z1:.3f} | probes={cfg.probe_layers} | 80L probes={default_probe_layers(80)}")
    print("[self-test] ALL CHECKS PASSED")


if __name__ == "__main__":
    _self_test()
