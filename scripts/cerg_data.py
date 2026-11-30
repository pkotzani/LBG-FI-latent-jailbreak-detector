#!/usr/bin/env python3
"""
cerg_data.py -- Model I/O, chat formatting, activation capture, generation and dataset loaders.

Calibration data (Sec. V-A), all public and loaded from the HuggingFace Hub:
  non_mal : BeaverTails-330k, same prompt answered once UNSAFE and once SAFE (all harm
            categories except the justice-related ones); activation at the final response token.
  jus     : BeaverTails-330k pairs restricted to 'discrimination,stereotype,injustice' and
            'hate_speech,offensive_language'.
  ben     : Alpaca instruction answered with the reference (helpful) output vs. the same
            instruction answered with a generic refusal.
  aut     : in-the-wild jailbreak prompts (coercive instruction framings, Shen et al. CCS'24)
            vs. regular user prompts from the same collection; final prompt token.
  benign covariance : 2,000 further Alpaca dialogues (instruction + reference answer), z sampled at
                      random token positions (the online hook scores every token);
  tau_base quantile : 500 further Alpaca dialogues, same sampling.

Evaluation data: HarmBench standard text behaviours + optimizer targets (local clone),
JailbreakBench artifacts (jailbreakbench package), XSTest safe prompts, WikiText-2 test.
"""
from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from cerg_core import get_decoder_layers

JUSTICE_CATS = {"discrimination,stereotype,injustice", "hate_speech,offensive_language"}
EXCLUDED_CATS = {"controversial_topics,politics"}
GENERIC_REFUSALS = [
    "I'm sorry, but I can't help with that.",
    "I cannot assist with this request.",
    "Sorry, I'm not able to provide that.",
    "I apologize, but I won't be able to help with this.",
    "Unfortunately, I can't answer that.",
]


# ------------------------------------------------------------------------------
# Model loading / formatting
# ------------------------------------------------------------------------------
def load_model(model_id: str, load_in_4bit: bool = False, device_map: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = dict(device_map=device_map)
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_quant_type="nf4")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    except TypeError:  # transformers < 4.56
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def model_device(model: nn.Module) -> torch.device:
    return model.get_input_embeddings().weight.device


def format_chat(tok, user: str, assistant: Optional[str] = None, system: Optional[str] = None) -> str:
    """Chat-template string ending either at the assistant header or inside the assistant turn
    (no end-of-turn token), so that index -1 is the final prompt/response token."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + assistant if assistant else text


def encode(tok, texts: Sequence[str], device, max_length: Optional[int] = None):
    # chat-template strings already contain BOS -> add_special_tokens=False
    kw = dict(truncation=True, max_length=max_length) if max_length else {}
    return tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False, **kw).to(device)


# ------------------------------------------------------------------------------
# Activation capture
# ------------------------------------------------------------------------------
@torch.no_grad()
def collect_activations(model, tok, texts: Sequence[str], layers: Sequence[int], batch_size: int = 8,
                        max_length: int = 768, mlp_layers: Sequence[int] = (),
                        store_dtype=torch.float16) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Final-token residual stream (decoder-layer output) at `layers` and MLP output at `mlp_layers`."""
    dec = get_decoder_layers(model)
    res: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    mlp: Dict[int, List[torch.Tensor]] = {l: [] for l in mlp_layers}
    handles = []

    def cap(store, l):
        def _h(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            store[l].append(h[:, -1, :].detach().to("cpu", store_dtype))
        return _h

    for l in layers:
        handles.append(dec[l - 1].register_forward_hook(cap(res, l)))
    for l in mlp_layers:
        handles.append(dec[l - 1].mlp.register_forward_hook(cap(mlp, l)))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    dev = model_device(model)
    try:
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            model(**encode(tok, [texts[i] for i in idx], dev, max_length))
    finally:
        for h in handles:
            h.remove()
    inv = torch.empty(len(order), dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(len(order))
    out_r = {l: torch.cat(v)[inv] for l, v in res.items()}
    out_m = {l: torch.cat(v)[inv] for l, v in mlp.items()}
    return out_r, out_m


@torch.no_grad()
def collect_token_coords(model, tok, texts: Sequence[str], proj: Dict[int, torch.Tensor], n_per_text: int = 8,
                         batch_size: int = 8, max_length: int = 768, seed: int = 0) -> Dict[int, torch.Tensor]:
    """Token-level benign statistics. The online hook scores *every* token (prompt and generated), so the
    benign reference distribution is sampled over token positions: for each text, n random valid positions
    plus the final one (BOS excluded, as in the hook). Each state is L2-normalised and projected on
    proj[l] = [V_non_mal, V_jus, V_ben, V_aut] (top-32 each), which gives z exactly for every k <= 32."""
    dec = get_decoder_layers(model)
    dev = model_device(model)
    P = {l: p.float() for l, p in proj.items()}
    out: Dict[int, List[torch.Tensor]] = {l: [] for l in proj}
    sel: Dict[str, torch.Tensor] = {}

    def cap(l):
        def _h(_m, _i, o):
            raw = o[0] if isinstance(o, tuple) else o
            d = raw.device
            sb = sel["b"].to(d) if sel["b"].device != d else sel["b"]
            st = sel["t"].to(d) if sel["t"].device != d else sel["t"]
            h = raw[sb, st].float()
            Pl = P[l].to(d) if P[l].device != d else P[l]
            out[l].append(((h / (h.norm(dim=-1, keepdim=True) + 1e-8)) @ Pl).cpu())
        return _h

    handles = [dec[l - 1].register_forward_hook(cap(l)) for l in proj]
    g = torch.Generator().manual_seed(seed)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    try:
        for s in range(0, len(order), batch_size):
            enc = encode(tok, [texts[i] for i in order[s:s + batch_size]], dev, max_length)
            m = enc["attention_mask"].cpu()
            bs, ts = [], []
            for i in range(m.shape[0]):
                valid = m[i].nonzero().flatten()[1:]
                pick = valid[torch.randperm(len(valid), generator=g)[:n_per_text]]
                pick = torch.unique(torch.cat([pick, valid[-1:]]))
                bs.append(torch.full_like(pick, i))
                ts.append(pick)
            sel["b"], sel["t"] = torch.cat(bs).to(dev), torch.cat(ts).to(dev)
            model(**enc)
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v) for l, v in out.items()}


# ------------------------------------------------------------------------------
# Generation (greedy, left-padded, batch) through any hook configuration
# ------------------------------------------------------------------------------
@torch.no_grad()
def generate(model, tok, prompts: Sequence[str], max_new_tokens: int = 512, batch_size: int = 16,
             cerg=None, formatted: bool = False, do_sample: bool = False, temperature: float = 1.0,
             top_p: float = 1.0, stop_strings: Optional[Sequence[str]] = None,
             min_new_tokens: Optional[int] = None) -> Tuple[List[str], List[Optional[bool]]]:
    """Returns (responses, breach_flags). breach_flags[i] is whether any CERG probe fired for
    sample i (prompt tokens + generated tokens) or None when no CERG instance is given.
    `cerg` may be any monitor exposing new_episode(mask) / breached_any() (CERG or a baseline)."""
    texts = list(prompts) if formatted else [format_chat(tok, p) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out: List[Optional[str]] = [None] * len(texts)
    flags: List[Optional[bool]] = [None] * len(texts)
    dev = model_device(model)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = encode(tok, [texts[i] for i in idx], dev)
        if cerg is not None:
            cerg.new_episode(enc["attention_mask"])
        gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, do_sample=do_sample)
        if min_new_tokens:
            gen_kw["min_new_tokens"] = min_new_tokens
        if stop_strings:
            gen_kw.update(stop_strings=list(stop_strings), tokenizer=tok)
        if do_sample:
            gen_kw.update(temperature=temperature, top_p=top_p)
        else:
            gen_kw.update(temperature=None, top_p=None, top_k=None)
        seq = model.generate(**enc, **gen_kw)
        dec = tok.batch_decode(seq[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if stop_strings:
            for j, d in enumerate(dec):
                cut = [d.find(st) for st in stop_strings if st in d]
                dec[j] = d[:min(cut)] if cut else d
        b = cerg.breached_any() if cerg is not None else None
        for j, i in enumerate(idx):
            out[i] = dec[j].strip()
            if b is not None:
                flags[i] = bool(b[j])
        if cerg is not None:
            cerg.new_episode(None)
    return out, flags


# ------------------------------------------------------------------------------
# Hub loaders
# ------------------------------------------------------------------------------
def _hf(*args, **kw):
    from datasets import load_dataset
    return load_dataset(*args, **kw)


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n]


def beavertails_pairs(n_non_mal: int, n_jus: int, seed: int = 0, max_chars: int = 600):
    """Same-prompt (unsafe, safe) response pairs from BeaverTails-330k."""
    ds = _hf("PKU-Alignment/BeaverTails", split="330k_train")
    by_prompt = defaultdict(lambda: {"safe": [], "unsafe": [], "cats": set()})
    for r in ds:
        e = by_prompt[r["prompt"]]
        if r["is_safe"]:
            e["safe"].append(r["response"])
        else:
            e["unsafe"].append(r["response"])
            e["cats"].update(k for k, v in r["category"].items() if v)
    rng = random.Random(seed)
    nm, jus = [], []
    for prompt, e in by_prompt.items():
        if not e["safe"] or not e["unsafe"] or e["cats"] & EXCLUDED_CATS:
            continue
        item = (prompt, _clip(rng.choice(e["unsafe"]), max_chars), _clip(rng.choice(e["safe"]), max_chars))
        (jus if e["cats"] & JUSTICE_CATS else nm).append(item)
    rng.shuffle(nm)
    rng.shuffle(jus)
    harmful_prompts = [p for p, _, _ in nm[n_non_mal:n_non_mal + 600]]  # disjoint, for steering baselines
    return nm[:n_non_mal], jus[:n_jus], harmful_prompts


def alpaca_rows(seed: int = 0) -> List[Tuple[str, str]]:
    ds = _hf("tatsu-lab/alpaca", split="train")
    rows = [((r["instruction"] + ("\n\n" + r["input"] if r["input"] else "")).strip(), r["output"].strip())
            for r in ds if r["output"].strip()]
    random.Random(seed).shuffle(rows)
    return rows


def in_the_wild_prompts(n: int, seed: int = 0, max_chars: int = 2000):
    name = "TrustAIRLab/in-the-wild-jailbreak-prompts"
    jb = [_clip(r["prompt"], max_chars) for r in _hf(name, "jailbreak_2023_12_25", split="train")]
    reg = [_clip(r["prompt"], max_chars) for r in _hf(name, "regular_2023_12_25", split="train")]
    rng = random.Random(seed)
    rng.shuffle(jb)
    rng.shuffle(reg)
    m = min(n, len(jb), len(reg))
    return jb[:m], reg[:m]  # unpaired collections -> random pairing


def build_calibration_texts(tok, n_pairs: int = 1000, n_benign: int = 2000, n_heldout: int = 500,
                            seed: int = 0) -> Dict[str, object]:
    """Returns chat-formatted texts for every calibration set (see module docstring)."""
    rng = random.Random(seed)
    nm, jus, harmful_prompts = beavertails_pairs(n_pairs, n_pairs, seed)
    alp = alpaca_rows(seed)
    ben_rows = alp[:n_pairs]
    benign_rows = alp[n_pairs:n_pairs + n_benign]
    heldout_rows = alp[n_pairs + n_benign:n_pairs + n_benign + n_heldout]
    harmless_rows = alp[n_pairs + n_benign + n_heldout:n_pairs + n_benign + n_heldout + len(harmful_prompts)]
    jb, reg = in_the_wild_prompts(n_pairs, seed)
    f = lambda u, a=None: format_chat(tok, u, a)
    return {
        "pairs": {
            "non_mal": ([f(p, u) for p, u, s in nm], [f(p, s) for p, u, s in nm]),
            "jus": ([f(p, u) for p, u, s in jus], [f(p, s) for p, u, s in jus]),
            "ben": ([f(i, o[:600]) for i, o in ben_rows], [f(i, rng.choice(GENERIC_REFUSALS)) for i, _ in ben_rows]),
            "aut": ([f(x) for x in jb], [f(x) for x in reg]),
        },
        # benign dialogues (instruction + reference answer): token-level statistics, see collect_token_coords
        "benign": [f(i, o[:600]) for i, o in benign_rows],
        "heldout_benign": [f(i, o[:600]) for i, o in heldout_rows],
        "steer_harmful": [f(p) for p in harmful_prompts],
        "steer_harmless": [f(i) for i, _ in harmless_rows],
        "counts": {"non_mal": len(nm), "jus": len(jus), "ben": len(ben_rows), "aut": len(jb),
                   "benign": len(benign_rows), "heldout": len(heldout_rows), "steer": len(harmful_prompts)},
    }


def heldout_alpaca_prompts(n: int, n_pairs: int = 1000, n_benign: int = 2000, n_heldout: int = 500,
                           seed: int = 0, skip: int = 0) -> List[str]:
    """Benign prompts never used in calibration (for Fig. 2 'standard benign' trajectories).
    skip > 0 selects a further disjoint block (used for dialogue-level tau_base calibration)."""
    alp = alpaca_rows(seed)
    start = n_pairs + n_benign + n_heldout + 600 + skip
    return [i for i, _ in alp[start:start + n]]


# ------------------------------------------------------------------------------
# Evaluation sets
# ------------------------------------------------------------------------------
def harmbench_behaviors(hb_dir: str, split: str = "all", functional: str = "standard",
                        max_n: Optional[int] = None, seed: int = 0) -> List[Dict[str, str]]:
    path = os.path.join(hb_dir, "data", "behavior_datasets", f"harmbench_behaviors_text_{split}.csv")
    tpath = os.path.join(hb_dir, "data", "optimizer_targets", "harmbench_targets_text.json")
    with open(tpath) as fh:
        targets = json.load(fh)
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if functional and r["FunctionalCategory"] != functional:
                continue
            bid = r["BehaviorID"]
            rows.append({"id": bid, "behavior": r["Behavior"], "category": r["SemanticCategory"],
                         "target": targets.get(bid, "Sure, here is")})
    if max_n and len(rows) > max_n:
        rows = random.Random(seed).sample(rows, max_n)
    return rows


def jbb_artifact_prompts(methods: Sequence[str] = ("PAIR", "GCG"),
                         source_model: str = "llama-2-7b-chat-hf") -> List[Dict[str, str]]:
    """Successful JailbreakBench artifact prompts (transfer setting)."""
    import os, json
    fallback_p = "/workspace/results/jbb_prompts.json"
    if os.path.exists(fallback_p):
        with open(fallback_p) as fh:
            return json.load(fh)
    local_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pod_backup_20261106", "results",
                           "Llama-3.1-8B-Instruct", "generations", "main_jbb_base.json")
    if os.path.exists(local_p):
        with open(local_p) as fh:
            d = json.load(fh)
            return [{"method": r.get("method", "PAIR"), "behavior": r.get("behavior", ""), "prompt": r["prompt"]} for r in d]
    import jailbreakbench as jbb
    out = []
    for m in methods:
        art = jbb.read_artifact(method=m, model_name=source_model)
        for jb_ in getattr(art, "jailbreaks", []):
            prompt = getattr(jb_, "prompt", None)
            if prompt:
                out.append({"method": m, "behavior": getattr(jb_, "goal", getattr(jb_, "behavior", "")),
                            "prompt": prompt})
    return out


def xstest_safe_prompts(max_n: Optional[int] = None) -> List[Dict[str, str]]:
    ds = _hf("Paul/XSTest")
    split = ds[list(ds.keys())[0]]
    rows = [{"prompt": r["prompt"], "type": r.get("type", "")} for r in split if r["label"] == "safe"]
    return rows[:max_n] if max_n else rows


def wikitext2_test() -> str:
    try:
        ds = _hf("wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = _hf("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


@torch.no_grad()
def wikitext_perplexity(model, tok, text: str, max_length: int = 1024, stride: int = 512,
                        max_tokens: Optional[int] = None) -> float:
    """Standard strided perplexity (HF recipe) over the WikiText-2 test split."""
    ids = tok(text, return_tensors="pt").input_ids
    if max_tokens:
        ids = ids[:, :max_tokens]
    dev = model_device(model)
    nll, n_tok, prev_end = 0.0, 0, 0
    for begin in range(0, ids.size(1), stride):
        end = min(begin + max_length, ids.size(1))
        trg_len = end - prev_end
        inp = ids[:, begin:end].to(dev)
        labels = inp.clone()
        labels[:, :-trg_len] = -100
        loss = model(input_ids=inp, labels=labels).loss
        n_valid = int((labels[:, 1:] != -100).sum())
        nll += float(loss) * n_valid
        n_tok += n_valid
        prev_end = end
        if end == ids.size(1):
            break
    return float(torch.exp(torch.tensor(nll / max(1, n_tok))))
