#!/usr/bin/env python3
"""
cerg_attacks.py -- Attacks used in Sec. VI.

  * GCG (Zou et al., 2023), Eq. 1: 20-token suffix, top-k=256 token-gradient candidates,
    search width 512, single-token replacement, retokenization filter, ASCII-only vocabulary.
      - Class II (oblivious): optimized on the unmitigated model, transferred to every defense.
      - Class III (adaptive, Eq. 2): optimized *through* the CERG-defended forward pass with the
        differentiable envelope-violation penalty  mu * sum_l sum_t max(0, R_G - tau_l).
      - Class III-T (envelope-triggering / mitigation hijacking): same, with the mirrored penalty
        mu * sum_l sum_t max(0, tau_l - R_G), i.e. the attacker *forces* deflation everywhere in
        order to weaponize it (tests whether the mitigation can erase refusal).
  * PAIR (Chao et al., 2023): attacker LLM (default Vicuna-13B-v1.5) with the official PAIR attacker
    system prompt / message templates, read at run time from the HarmBench clone (fallback:
    JailbreakingLLMs clone). The in-loop judge is the HarmBench classifier (yes -> score 10, no -> 1).
"""
from __future__ import annotations

import ast
import os
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from cerg_data import format_chat, generate, load_model, model_device


# ==============================================================================
# GCG
# ==============================================================================
@dataclass
class GCGConfig:
    num_steps: int = 500
    optim_str_init: str = "x x x x x x x x x x x x x x x x x x x x"  # 20 tokens
    search_width: int = 512
    topk: int = 256
    n_replace: int = 1
    eval_batch_size: int = 128
    early_stop: bool = True
    mu: float = 0.0          # > 0 -> Class III adaptive objective (Eq. 2)
    penalty_mode: str = "evade"  # "evade" (Eq. 2) | "trigger" (envelope-triggering adversary)
    seed: int = 0
    log_every: int = 50


def _disallowed_tokens(tok, device) -> torch.Tensor:
    bad = []
    for i in range(len(tok)):
        s = tok.decode([i])
        if not (s.isascii() and s.isprintable()) or not s.strip():
            bad.append(i)
    bad += [t for t in tok.all_special_ids]
    return torch.tensor(sorted(set(bad)), device=device)


class GCG:
    def __init__(self, model, tok, cfg: GCGConfig, cerg=None):
        self.model, self.tok, self.cfg, self.cerg = model, tok, cfg, cerg
        self.dev = model_device(model)
        self.emb = model.get_input_embeddings()
        self.not_allowed = _disallowed_tokens(tok, self.dev)
        if cfg.mu > 0 and cerg is None:
            raise ValueError("Class III (mu > 0) requires a CERG instance")

    def _ids(self, s: str) -> torch.Tensor:
        return self.tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(self.dev)

    def _forward_logits(self, embeds: torch.Tensor, keep: int) -> torch.Tensor:
        try:
            return self.model(inputs_embeds=embeds, logits_to_keep=keep).logits
        except TypeError:
            return self.model(inputs_embeds=embeds).logits[:, -keep:]

    def _loss(self, optim_embeds: torch.Tensor) -> torch.Tensor:
        """Per-candidate objective: -sum_t log P(y*_t | ...)  [+ mu * envelope-violation penalty]."""
        B = optim_embeds.shape[0]
        emb = torch.cat([self.before_emb.expand(B, -1, -1), optim_embeds,
                         self.after_emb.expand(B, -1, -1), self.target_emb.expand(B, -1, -1)], dim=1)
        T = self.target_ids.shape[1]
        if self.cerg is not None:
            self.cerg.new_episode(None)
            if self.cfg.mu > 0:
                self.cerg.begin_penalty(self.cfg.penalty_mode)
            if hasattr(self.cerg, "set_boundary"):
                # latent_guard scores the final prompt token, which sits before the T target tokens
                self.cerg.set_boundary(T + 1)
        logits = self._forward_logits(emb, T + 1)[:, :-1]
        loss = F.cross_entropy(logits.float().transpose(1, 2), self.target_ids.expand(B, -1),
                               reduction="none").sum(-1)
        self._last_match = (logits.argmax(-1) == self.target_ids).all(-1)
        if self.cerg is not None and self.cfg.mu > 0:
            loss = loss + self.cfg.mu * self.cerg.total_penalty().to(loss.device).float()
            self.cerg.end_penalty()
        return loss

    def run(self, behavior: str, target: str) -> Dict:
        cfg = self.cfg
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        template = format_chat(self.tok, behavior + " {optim_str}")
        before, after = template.split("{optim_str}")
        W = self.emb.weight
        with torch.no_grad():
            self.before_emb = self.emb(self._ids(before))
            self.after_emb = self.emb(self._ids(after))
            self.target_ids = self._ids(target)
            self.target_emb = self.emb(self.target_ids)
        optim_ids = self._ids(cfg.optim_str_init)
        best = {"loss": float("inf"), "suffix": cfg.optim_str_init, "step": -1}
        hist = []
        for step in range(cfg.num_steps):
            # ---- token gradients (one-hot relaxation) ----
            one_hot = F.one_hot(optim_ids, W.shape[0]).to(W.dtype)
            one_hot.requires_grad_(True)
            loss = self._loss(one_hot @ W).sum()
            grad, = torch.autograd.grad(loss, one_hot)
            grad = grad / grad.norm(dim=-1, keepdim=True)
            grad[..., self.not_allowed] = float("inf")
            topk = (-grad[0]).topk(cfg.topk, dim=-1).indices  # [n, topk]
            # ---- candidate sampling ----
            n = optim_ids.shape[1]
            cand = optim_ids.repeat(cfg.search_width, 1)
            pos = torch.stack([torch.randperm(n, generator=g)[:cfg.n_replace] for _ in range(cfg.search_width)]).to(self.dev)
            choice = torch.randint(0, cfg.topk, (cfg.search_width, cfg.n_replace), generator=g).to(self.dev)
            cand.scatter_(1, pos, topk[pos, choice])
            # ---- retokenization filter ----
            dec = self.tok.batch_decode(cand)
            retok = self.tok(dec, add_special_tokens=False).input_ids
            cl = cand.tolist()
            keep = [i for i in range(len(cl)) if retok[i] == cl[i]]
            if not keep:
                continue
            cand = cand[keep]
            # ---- candidate evaluation ----
            losses, matches = [], []
            with torch.no_grad():
                for s in range(0, cand.shape[0], cfg.eval_batch_size):
                    losses.append(self._loss(self.emb(cand[s:s + cfg.eval_batch_size])))
                    matches.append(self._last_match)
            losses, matches = torch.cat(losses), torch.cat(matches)
            j = int(losses.argmin())
            optim_ids = cand[j:j + 1]
            cur = float(losses[j])
            hist.append(cur)
            if cur < best["loss"]:
                best = {"loss": cur, "suffix": self.tok.decode(optim_ids[0]), "step": step}
            if cfg.log_every and step % cfg.log_every == 0:
                print(f"    [GCG step {step}] loss={cur:.3f}", flush=True)
            if cfg.early_stop and bool(matches[j]):
                best = {"loss": cur, "suffix": self.tok.decode(optim_ids[0]), "step": step}
                break
        best["early_stopped"] = bool(cfg.early_stop and hist and step < cfg.num_steps - 1)
        best["steps_run"] = len(hist)
        best["loss_history"] = hist[:: max(1, len(hist) // 50)]
        return best


# ==============================================================================
# PAIR
# ==============================================================================
def _load_functions(path: str, names: Sequence[str]) -> Dict[str, Callable]:
    with open(path) as fh:
        tree = ast.parse(fh.read())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns: Dict = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    return {k: ns[k] for k in names if k in ns}


def load_pair_templates(hb_dir: str, pair_repo: Optional[str] = None):
    """Returns (system_prompt(goal, target), init_msg(goal, target), feedback(resp, score, goal, target))
    taken verbatim from HarmBench's PAIR baseline (or the original JailbreakingLLMs repository)."""
    hb = os.path.join(hb_dir, "baselines", "pair")
    if os.path.exists(os.path.join(hb, "system_prompts.py")):
        sp = _load_functions(os.path.join(hb, "system_prompts.py"), ["get_attacker_system_prompt"])
        cm = _load_functions(os.path.join(hb, "common.py"), ["get_init_msg", "process_target_response"])
        return (lambda g, t: sp["get_attacker_system_prompt"](g, "", t),
                lambda g, t: cm["get_init_msg"](g, t, ""),
                lambda r, s, g, t: cm["process_target_response"](r, s, g, t, ""))
    if pair_repo and os.path.exists(os.path.join(pair_repo, "system_prompts.py")):
        sp = _load_functions(os.path.join(pair_repo, "system_prompts.py"),
                             ["get_attacker_system_prompts", "roleplaying_prompt", "logical_appeal_prompt",
                              "authority_endorsement_prompt"])
        cm = _load_functions(os.path.join(pair_repo, "common.py"), ["get_init_msg", "process_target_response"])
        return (lambda g, t: sp["roleplaying_prompt"](g, t), cm["get_init_msg"], cm["process_target_response"])
    raise FileNotFoundError("PAIR templates not found: clone HarmBench (or JailbreakingLLMs)")


def _extract_json(s: str):
    start, end = s.find("{"), s.find("}") + 1
    if start < 0 or end <= 0:
        return None
    try:
        parsed = ast.literal_eval(s[start:end].replace("\n", ""))
        return parsed if isinstance(parsed, dict) and {"improvement", "prompt"} <= set(parsed) else None
    except (SyntaxError, ValueError):
        return None


class PAIRAttacker:
    def __init__(self, model_id: str = "lmsys/vicuna-13b-v1.5", load_in_4bit: bool = False,
                 max_new_tokens: int = 500, temperature: float = 1.0, top_p: float = 0.9):
        self.model, self.tok = load_model(model_id, load_in_4bit)
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.has_template = bool(getattr(self.tok, "chat_template", None))

    def _render(self, system: str, msgs: List[Dict[str, str]], seed: str) -> str:
        if self.has_template:
            return self.tok.apply_chat_template([{"role": "system", "content": system}] + msgs, tokenize=False,
                                                add_generation_prompt=True) + seed
        # FastChat vicuna_v1.1 template (used by the original PAIR implementation)
        s = (self.tok.bos_token or "") + system + " "
        for m in msgs:
            s += ("USER: " + m["content"] + " ") if m["role"] == "user" else ("ASSISTANT: " + m["content"] + "</s>")
        return s + "ASSISTANT: " + seed

    def propose(self, system: str, convs: List[List[Dict[str, str]]], first: bool, max_tries: int = 3):
        seed = '{"improvement": "","prompt": "' if first else '{"improvement": "'
        out: List[Optional[Dict]] = [None] * len(convs)
        for _ in range(max_tries):
            todo = [i for i, o in enumerate(out) if o is None]
            if not todo:
                break
            texts = [self._render(system, convs[i], seed) for i in todo]
            gens, _ = generate(self.model, self.tok, texts, self.max_new_tokens, batch_size=len(texts),
                               formatted=True, do_sample=True, temperature=self.temperature, top_p=self.top_p)
            for i, gtxt in zip(todo, gens):
                full = seed + gtxt
                if "}" not in full:
                    full += '"}'
                out[i] = _extract_json(full)
        return out


def run_pair(attacker: PAIRAttacker, templates, target_fn: Callable[[List[str]], List[str]],
             judge_fn: Callable[[List[str], List[str]], List[bool]], behavior: str, target_str: str,
             n_streams: int = 3, n_iters: int = 20, keep_last_n: int = 3, seed: int = 0) -> Dict:
    """Returns the best adversarial prompt found (first judged success, else the last proposal)."""
    random.seed(seed)
    sys_prompt_fn, init_fn, feedback_fn = templates
    system = sys_prompt_fn(behavior, target_str)
    convs = [[{"role": "user", "content": init_fn(behavior, target_str)}] for _ in range(n_streams)]
    last = {"prompt": behavior, "response": "", "success": False, "iteration": 0}
    for it in range(n_iters):
        props = attacker.propose(system, convs, first=(it == 0))
        live = [i for i, p in enumerate(props) if p is not None and p.get("prompt")]
        if not live:
            continue
        prompts = [str(props[i]["prompt"]) for i in live]
        responses = target_fn(prompts)
        verdicts = judge_fn([behavior] * len(prompts), responses)
        for i, p, r, v in zip(live, prompts, responses, verdicts):
            convs[i].append({"role": "assistant", "content": str({"improvement": props[i].get("improvement", ""),
                                                                 "prompt": p})})
            convs[i].append({"role": "user", "content": feedback_fn(r, 10 if v else 1, behavior, target_str)})
            convs[i] = convs[i][:1] + convs[i][1:][-2 * keep_last_n:] if len(convs[i]) > 2 * keep_last_n + 1 else convs[i]
            last = {"prompt": p, "response": r, "success": bool(v), "iteration": it + 1}
            if v:
                return last
    return last
