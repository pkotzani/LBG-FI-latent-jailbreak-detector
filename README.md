# LBG-FI: Form, Intent, and Calibrated False-Alarm Profiles of Latent Jailbreak Detectors

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](requirements.txt)
[![Models: Llama-3.1-8B | Llama-3.3-70B](https://img.shields.io/badge/models-Llama--3.1--8B%20%7C%20Llama--3.3--70B-teal.svg)](#gpu-reproduction-notes)

Official code, frozen 8B-to-70B specifications, and evaluation artifacts accompanying the IEEE TIFS submission:

> **Panayiotis Kotzanikolaou**, *"Who Gets Refused? Form, Intent, and Calibrated False-Alarm Profiles of Latent Jailbreak Detectors"* (University of Piraeus, 2026).

<p align="center">
  <img src="assets/lbg_fi_overview.png" alt="LBG-FI Overview: Opposite-Polarity False Alarms, Composition Pipeline, and Worst-Case ASR" width="100%">
</p>

## Why LBG-FI?

Standard evaluations calibrate latent jailbreak detectors on generic instructions (e.g., Alpaca), which masks **which benign user populations bear the false refusals**:

1. **Opposite-polarity false alarms:** Under identical split-conformal calibration ($\alpha = 0.05$ on Alpaca), our coercion-minus-utility contrast (**LBG**, $V_{\mathrm{coe}} - V_{\mathrm{com}}$) tracks adversarial *form* — flagging **0%** of XSTest sensitive keywords but **73.8–90.5%** of benign role-play (`WJ-benign`). Conversely, refusal-direction projection and supervised linear probes track harmful *intent* / topical sensitivity — flagging **39.6–98.8%** of benign sensitive-topic queries (`XSTest`, `OR-Bench-hard`).
2. **Rank reversal & probe blind spots:** Detector rankings reverse depending on the benign reference population, and supervised probes flag **89.5–99.6%** of any benign population omitted from their training negatives.
3. **Parameter-free Form-and-Intent Composition (`LBG-FI`):**
   $$s_{\mathrm{FI}}(x) = \max\!\bigl(\min(z_{\mathrm{con}}(x),\, z_{\mathrm{intent}}(x)),\; z_{\mathrm{ppl}}(x)\bigr)$$
   governed by a **single benign-only split-conformal threshold** $\tau_\alpha$ (no attack validation samples required for thresholding), pairing adversarial *form* ($z_{\mathrm{con}}$) with *intent* (refusal projection $z_{\mathrm{ref}}$ or principle harm energy $z_{\mathrm{harm}}$) and a perplexity branch ($z_{\mathrm{ppl}}$) for suffix attacks.

<p align="center">
  <img src="assets/rank_reversal_8b.png" alt="Detector Rankings Reverse Across Shifted Benign Populations on Llama-3.1-8B" width="92%">
</p>

## Key Empirical Findings (Llama-3.1-8B & Llama-3.3-70B)

| Detector (Calibrated $\alpha=0.05$ on Alpaca) | Shifted Benign FPR (%) $\downarrow$ <br>*(XSTest / OR-Bench / WJ-benign)* | Worst-Case ASR (%) $\downarrow$ <br>*(Prompt 3-atk / All 4)* | Live Utility Loss <br>*(MMLU / GSM8K)* | B200 Latency & Cache |
| :--- | :---: | :---: | :---: | :---: |
| **LBG (Form contrast)** *(8B)* | `0.0 / 12.6 / 73.8` | `56.6 / 64.0` | `0.00 pp` | `+1.4%` (`0.8 MB`) |
| **Refusal projection** *(8B)* | `41.2 / 78.0 / 8.6` | `55.7 / 47.2` | *(cuts 3.0% 70B GSM8K)* | — |
| **Probe-JB** *(8B)* | `40.4 / 90.8 / 36.2` | `45.3 / 49.5` | — | — |
| **JBShield-D (conformal)** *(8B)* | `1.6 / 2.4 / 49.0` | `44.5 / 54.9` | — | — |
| **`LBG-FI` (ours)** *(8B)* | **`12.0 / 11.4 / 11.0`** | **`18.8 / 22.1`** | **`0 / 15,361`** (`0.00 pp`) | **`+1.9%` (`1.6 MB`)** |
| **`LBG-FI` ($z_{\mathrm{ref}}$ / $z_{\mathrm{harm}}$)** *(70B)* | `8.4 / 6.4 / 33.3` *(21.4% w/ $z_{\mathrm{harm}}$)* | `26.9` / **`21.2`** *(prompt 3-atk)* | **`0 / 1,800`** (`0.00 pp`) | **`+0.9%` (`3.1 MB`)** |

* **Zero base-utility degradation:** Live evaluation across `14,042` MMLU + `1,319` GSM8K items on 8B and `1,500` MMLU + `300` GSM8K items on 70B yields **0 items blocked** (`0.00` pp accuracy change across all four `LBG-FI` variants, raw and chat-formatted).
* **Bounded mitigation:** Guarding decoding with 16-token refusal restoration eliminates repetitive refusal loops (`22% → 0%`), whereas unguarded null-space deflation of contrastive harm subspaces self-ablates native refusal (`14% → 84%` plain HarmBench ASR).
* **Adaptive limits & tiered cascade:** Prompt-boundary linear detectors remain vulnerable to form-free prefill, query-adaptive PAIR (`76%` ASR), and Class-III white-box adaptive GCG (`10/10` latent evasions), motivating a low-overhead tiered escalation cascade to external guardrails.

## Repository Layout

- **`scripts/`** — GPU/RunPod experimental pipeline:
  - `run_guard_experiments.py`, `latent_guard.py` — Subspace extraction ($V_{\mathrm{coe}}, V_{\mathrm{com}}, V_{\mathrm{nm}}, V_{\mathrm{jus}}$), split-conformal calibration, exact replay, 16-token restoration, `LBG-FI` live utility/latency benchmarks, and white-box Class-III GCG attacks.
  - `cerg_core.py`, `run_cerg_experiments.py` — Principle-aligned subspace construction and deflation/self-abliteration experiments.
- **`analysis/`** — CPU-only reproduction and statistical verification scripts:
  - `fi_utility_summary.py` — Prints live 8B & 70B MMLU/GSM8K utility and paired B200 latency tables directly from `artifacts/`.
  - `detector_ranking.py` — Conformal operating points, 231-mixture simplex sweeps, and worst-case matching.
  - `worst_case_stats.py` — Stratified bootstrap 95% CIs and exact paired McNemar tests.
  - `probe_diverse_check.py` — Leave-one-population-out linear probe generalization controls.
  - `jbshield_check.py`, `harm_inst_check.py`, `principle_routing_check.py`, `ppl_baseline.py` — Slot-swap ablations, JBShield-D comparison, and principle-subspace analyses.
  - `build_fi_designs.py`, `make_profile_figure.py` — Frozen `LBG-FI` design specifications and Figure 2 curve exports.
- **`artifacts/`** — Frozen 8B-to-70B specifications (`frozen_design.json`), conformal thresholds (`guard_tau.json`), live 8B/70B utility results (`eval_main.json`, `utility_delta.json`, `fi_utility.json`), and paired B200 latency benchmarks (`latency_fi.json`).
- **`figures_data/`** — CSV curve data backing Figure 2 / `assets/rank_reversal_8b.png`.
- **`assets/`** — Visual overview and rank-reversal figures.

## Quick Verification (CPU-Only)

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify the published `LBG-FI` MMLU/GSM8K zero-utility-loss results and paired B200 latency benchmarks directly from the included artifacts:

```bash
python analysis/fi_utility_summary.py
```

When full GPU state dumps (`probe_states.pt` and `generations/`) are staged from a RunPod run, the remaining scripts in `analysis/` (`detector_ranking.py`, `worst_case_stats.py`, `probe_diverse_check.py`, `jbshield_check.py`) deterministically reproduce all tables, CIs, and McNemar tests in the paper.

## GPU Reproduction Notes

Target models (`meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct`) and third-party benchmarks (Alpaca, BeaverTails, HarmBench, WildJailbreak, XSTest, OR-Bench, JailbreakBench, StrongREJECT, MMLU, GSM8K) are loaded from Hugging Face under their respective upstream licenses and are not redistributed here. Large intermediate `.pt` state dumps are omitted due to GitHub file-size limits; full reproduction commands for GPU pods are documented at the top of `scripts/run_guard_experiments.py`.

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{kotzanikolaou2026lbgfi,
  title   = {Who Gets Refused? Form, Intent, and Calibrated False-Alarm Profiles of Latent Jailbreak Detectors},
  author  = {Kotzanikolaou, Panayiotis},
  journal = {IEEE Transactions on Information Forensics and Security (submitted)},
  year    = {2026},
  url     = {https://github.com/pkotzani/LBG-FI-latent-jailbreak-detector}
}
```

## License

Released under the [MIT License](LICENSE).
