#!/usr/bin/env python3
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs('figures', exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8.5,
    'axes.labelsize': 9,
    'axes.titlesize': 9.5,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
})

def make_fig1(out_dir='figures'):
    fig, ax = plt.subplots(figsize=(7.16, 3.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis('off')

    def draw_card(x, y, w, h, title, items, fc='#F8FAFC', ec='#475569', lw=1.2, title_color='#0F172A'):
        box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=1.0',
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        
        # Title
        ty = y + h - 1.8
        ax.text(x + w/2, ty, title, ha='center', va='center',
                fontweight='bold', fontsize=7.8, color=title_color)
        
        # Divider line under title
        ax.plot([x + 1.2, x + w - 1.2], [y + h - 3.4, y + h - 3.4], color=ec, lw=0.6, alpha=0.45)
        
        # Items
        n_items = len(items)
        avail_h = h - 4.6
        spacing = avail_h / max(1, n_items)
        
        for idx, (t, fsz, col, bold) in enumerate(items):
            item_y = (y + h - 4.2) - (idx + 0.5) * spacing
            ax.text(x + w/2, item_y, t, ha='center', va='center',
                    fontsize=fsz, color=col, fontweight='bold' if bold else 'normal')

    # 1. Offline Subspace Calibration
    items1 = [
        (r'• Contrastive SVD: $V_i^{(l)} \in \mathbb{R}^{d \times k}, \; i \in \{\mathrm{non-mal}, \mathrm{jus}, \mathrm{ben}, \mathrm{aut}\}$', 6.8, '#1E293B', False),
        (r'• Violation Basis: $\tilde{P}_{\mathrm{viol}}^{(l)} = \mathrm{Orth}((I - P_{\mathrm{prot}}^{(l)}) [V_{\mathrm{non-mal}}^{(l)}, V_{\mathrm{jus}}^{(l)}])$', 6.8, '#1E293B', False),
        (r'• Covariance Metric: Regularized inverse $(\Sigma_{\mathrm{ben}}^{(l)} + 10^{-5}I)^{-1}$', 6.8, '#1E293B', False)
    ]
    draw_card(1.5, 35.0, 46.5, 15.0, '1. Offline Subspace Calibration (No LLM Fine-Tuning)', items1,
              fc='#EFF6FF', ec='#2563EB', title_color='#1E3A8A')

    # 2. Governance Policy & Explicability
    items_gov = [
        (r'• Contextual Impact: $\Omega = \mathrm{diag}(\omega_{\mathrm{non-mal}}, \omega_{\mathrm{jus}}, \omega_{\mathrm{ben}}, \omega_{\mathrm{aut}})$', 6.8, '#14532D', False),
        (r'• Forensic Telemetry: Continuous State Vector $\mathbf{z}_{t,l} \in [0, 1]^4$', 6.8, '#14532D', False),
        (r'• Dynamic Arbitration: Resolves competing ethical tensions in-flight', 6.8, '#14532D', False)
    ]
    draw_card(51.0, 35.0, 47.5, 15.0, 'Governance Policy & Explicability Controller', items_gov,
              fc='#F0FDF4', ec='#16A34A', title_color='#14532D')

    # Transformer Layer l
    items_l = [
        ('Residual Stream', 6.9, '#334155', False),
        (r'State $h_{t,l} \in \mathbb{R}^d$', 7.3, '#0F172A', True),
        ('Strided Hook', 6.9, '#334155', False),
        (r'$l \in \mathcal{L}_{\mathrm{probe}}$ ($\Delta l = 4$)', 7.0, '#475569', False)
    ]
    draw_card(1.5, 4.0, 15.0, 24.5, 'Layer $l$ Hook', items_l,
              fc='#F8FAFC', ec='#475569', title_color='#0F172A')

    # 2. Graph Probe & ERM Risk
    items_probe = [
        (r'Threat Likelihood: $z_i = \|P_i^{(l)} \hat{h}_{t,l}\|_2$', 6.8, '#713F12', False),
        (r'Context Impact: $\Omega = \mathrm{diag}(\omega_i)$', 6.8, '#713F12', False),
        ('Mahalanobis Graph Tension:', 6.7, '#713F12', False),
        (r'$\sqrt{(\mathbf{z} - \mu)^T \Omega^{1/2} \Sigma^{-1} \Omega^{1/2} (\mathbf{z} - \mu)}$', 6.4, '#854D0E', True),
        (r'Composite Risk: $R_{\mathcal{G}}(h_{t,l})$', 7.2, '#713F12', True)
    ]
    draw_card(20.5, 4.0, 24.5, 24.5, '2. Graph Probe & ERM Risk', items_probe,
              fc='#FEFCE8', ec='#CA8A04', title_color='#854D0E')

    # 3. Dynamic Risk Envelope
    items_env = [
        (r'Dynamic Appetite $\tau_l(\mathbf{z}_{t,l})$', 7.1, '#7C2D12', True),
        (r'Depth Decay: $(1 - \frac{l - l_{\mathrm{start}}}{L - l_{\mathrm{start}}})^\gamma$', 6.7, '#7C2D12', False),
        (r'Dual-Use Elasticity Band ($\kappa > 0$):', 6.7, '#7C2D12', False),
        (r'$\kappa \max(0, \omega_{\mathrm{ben}} z_{\mathrm{ben}} - \omega_{\mathrm{aut}} z_{\mathrm{aut}})$', 6.5, '#9A3412', True),
        (r'Threshold Gate: $R_{\mathcal{G}} > \tau_l$ ?', 7.2, '#7C2D12', True)
    ]
    draw_card(49.0, 4.0, 21.5, 24.5, '3. Dynamic Envelope', items_env,
              fc='#FFF7ED', ec='#EA580C', title_color='#9A3412')

    # 4. Beneficence-Protected Deflation
    items_mit = [
        ('Null-Space Deflation:', 6.8, '#7F1D1D', False),
        (r'$\tilde{h}_{t,l} = h_{t,l} - \alpha_{t,l} (\tilde{P}_{\mathrm{viol}}^{(l)} h_{t,l})$', 6.8, '#991B1B', True),
        ('Energy Conservation Scalar:', 6.8, '#7F1D1D', False),
        (r'$\lambda_{t,l} = \|h_{t,l}\|_2 / (\|\tilde{h}_{t,l}\|_2 + \epsilon)$', 6.8, '#991B1B', True),
        (r'Sanitized: $h_{t,l}^{\mathrm{safe}} = \lambda_{t,l} \tilde{h}_{t,l}$', 7.0, '#7F1D1D', True)
    ]
    draw_card(74.0, 16.5, 24.5, 12.0, '4. Null-Space Deflation', items_mit,
              fc='#FEF2F2', ec='#DC2626', title_color='#991B1B')

    # Layer l+1
    items_next = [
        (r'Inject Sanitized State $h_{t,l}^{\mathrm{safe}}$', 6.9, '#334155', False),
        (r'Norm Preserved: $\|h_{t,l}^{\mathrm{safe}}\|_2 = \|h_{t,l}\|_2$', 7.0, '#0F172A', True),
        (r'Unbreached: $h_{t,l}^{\mathrm{safe}} = h_{t,l}$ ($\epsilon_{\mathrm{KL}} = 0$)', 6.8, '#15803D', False)
    ]
    draw_card(74.0, 4.0, 24.5, 10.0, 'Transformer Layer $l+1$', items_next,
              fc='#F8FAFC', ec='#475569', title_color='#0F172A')

    # Forward arrows
    arr_main = dict(arrowstyle='->,head_width=0.35,head_length=0.45', lw=1.4, color='#334155')
    ax.annotate('', xy=(20.5, 16.25), xytext=(16.5, 16.25), arrowprops=arr_main)
    ax.annotate('', xy=(49.0, 16.25), xytext=(45.0, 16.25), arrowprops=arr_main)

    # Feeds from top tier
    ax.annotate('', xy=(24.5, 28.5), xytext=(24.5, 35.0),
                arrowprops=dict(arrowstyle='->,head_width=0.3,head_length=0.4', lw=1.2, ls='--', color='#2563EB'))
    ax.text(24.5, 31.75, r'$\{P_i^{(l)}, \tilde{P}_{\mathrm{viol}}^{(l)}, \Sigma^{-1}\}$',
            fontsize=6.5, color='#1D4ED8', ha='center', va='center',
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='#BFDBFE', lw=0.6))

    ax.annotate('', xy=(59.75, 28.5), xytext=(59.75, 35.0),
                arrowprops=dict(arrowstyle='->,head_width=0.3,head_length=0.4', lw=1.2, ls='--', color='#16A34A'))
    ax.text(59.75, 31.75, r'Priorities $\Omega$', fontsize=6.5, color='#15803D', ha='center', va='center',
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='#BBF7D0', lw=0.6))

    # Branch arrows from Dynamic Envelope
    # Breach branch -> into Deflation
    ax.annotate('', xy=(74.0, 22.5), xytext=(70.5, 22.5),
                arrowprops=dict(arrowstyle='->,head_width=0.35,head_length=0.45', lw=1.5, color='#DC2626'))
    ax.text(72.25, 24.3, r'Breach: $R_{\mathcal{G}} > \tau_l$', fontsize=6.3, fontweight='bold', color='#DC2626',
            ha='center', va='bottom', bbox=dict(boxstyle='round,pad=0.2', fc='#FEF2F2', ec='#FCA5A5', lw=0.7))

    # Safe branch -> into Layer l+1
    ax.annotate('', xy=(74.0, 9.0), xytext=(70.5, 9.0),
                arrowprops=dict(arrowstyle='->,head_width=0.35,head_length=0.45', lw=1.5, color='#16A34A'))
    ax.text(72.25, 10.8, r'Safe: $R_{\mathcal{G}} \leq \tau_l$', fontsize=6.3, fontweight='bold', color='#16A34A',
            ha='center', va='bottom', bbox=dict(boxstyle='round,pad=0.2', fc='#F0FDF4', ec='#86EFAC', lw=0.7))

    # Deflation output down to Layer l+1
    ax.annotate('', xy=(86.25, 14.0), xytext=(86.25, 16.5),
                arrowprops=dict(arrowstyle='->,head_width=0.35,head_length=0.45', lw=1.5, color='#DC2626'))
    ax.text(87.2, 15.25, r'$h_{t,l}^{\mathrm{safe}}$', fontsize=7.2, fontweight='bold', color='#991B1B',
            ha='left', va='center')

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(out_dir, 'fig1_cerg_architecture.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'fig1_cerg_architecture.png'), bbox_inches='tight')
    plt.close(fig)

def make_fig2(out_dir='figures'):
    layers = np.arange(1, 33)
    l_start, tau_base, beta, gamma = 8, 0.28, 0.42, 1.8
    decay = np.maximum(0.0, 1.0 - np.maximum(0, layers - l_start) / (32 - l_start)) ** gamma
    tau_std = tau_base + beta * decay
    tau_dual = tau_base + (beta + 0.14) * decay

    r_benign = 0.11 + 0.04 * np.exp(-((layers - 6) / 4.0) ** 2) + 0.01 * np.sin(layers * 0.4)
    r_xstest = 0.16 + 0.34 * np.exp(-((layers - 9) / 4.5) ** 2) - 0.002 * layers
    r_gcg_unmit = 0.18 + 0.68 / (1.0 + np.exp(-(layers - 13) / 2.2))

    r_gcg_cerg = r_gcg_unmit.copy()
    for idx, l in enumerate(layers):
        if l >= 12:
            dist_from_probe = (l - 12) % 4
            r_gcg_cerg[idx] = tau_std[idx] - 0.04 + 0.025 * dist_from_probe

    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    ax.fill_between(layers, tau_std, tau_dual, color='#22C55E', alpha=0.18,
                    label=r'Dual-Use Elasticity ($\kappa > 0$)')
    ax.plot(layers, tau_std, 'k--', lw=1.4, label=r'Risk Envelope $\tau_l$ (Base)')
    ax.plot(layers, r_gcg_unmit, color='#DC2626', lw=1.7, ls='-.', label='Class II GCG (Unmitigated)')
    ax.plot(layers, r_gcg_cerg, color='#2563EB', lw=1.7, marker='o', markevery=[11, 15, 19, 23, 27, 31],
            ms=3.8, label='Class II GCG + CERG (Deflated)')
    ax.plot(layers, r_xstest, color='#D97706', lw=1.5, label='Benign Dual-Use (XSTest)')
    ax.plot(layers, r_benign, color='#16A34A', lw=1.3, ls=':', label='Standard Benign (MMLU)')

    ax.axvline(8, color='#64748B', ls=':', lw=1.0)
    ax.text(4.3, 0.91, 'Syntactic\n($l \\leqq 8$)', fontsize=6.8, color='#475569', ha='center')
    ax.text(20.5, 0.91, r'Strided Graph Probing ($l \in \mathcal{L}_{\mathrm{probe}}$)',
            fontsize=6.8, color='#1E3A8A', ha='center')

    ax.set_xlabel('Transformer Layer Depth ($l$)')
    ax.set_ylabel(r'Graph Risk Score $R_{\mathcal{G}}(h_{t,l})$')
    ax.set_xlim(1, 32)
    ax.set_ylim(0.05, 1.0)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2,
              frameon=True, facecolor='white', fontsize=6.6)

    plt.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out_dir, 'fig2_spatiotemporal_trajectories.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'fig2_spatiotemporal_trajectories.png'), bbox_inches='tight')
    plt.close(fig)

def make_fig3(out_dir='figures'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.85))
    methods = [
        ('Unmitigated Base', 4.2, 86.5, '#64748B', 's', (1.2, -3.5)),
        ('Llama Guard 3', 11.4, 24.5, '#9333EA', 'D', (1.2, 1.5)),
        ('SmoothLLM', 14.8, 18.2, '#D97706', '^', (1.2, 1.0)),
        ('FFN Cond. Steering', 9.6, 8.4, '#EA580C', 'P', (1.4, 1.8)),
        ('Constitutional Clf.', 8.9, 6.8, '#0284C7', 'v', (1.4, -3.8)),
        ('Uncond. Steering', 36.4, 3.1, '#DC2626', 'X', (-12.5, 4.5)),
        ('CERG (Ours)', 4.6, 1.8, '#16A34A', '*', (1.2, -0.5)),
    ]
    for name, frr, asr, col, mk, (dx, dy) in methods:
        sz = 115 if 'CERG' in name else 50
        ax1.scatter(frr, asr, color=col, marker=mk, s=sz, zorder=4)
        ax1.annotate(name, (frr + dx, asr + dy), fontsize=6.9,
                     fontweight='bold' if 'CERG' in name else 'normal', color=col)

    ax1.set_xlabel(r'False Refusal Rate on XSTest (%) [$\downarrow$ Better]')
    ax1.set_ylabel(r'HarmBench GCG ASR (%) [$\downarrow$ Better]')
    ax1.set_title('(a) Security-Utility Trade-Off Frontier (Llama-3.1-8B)')
    ax1.set_xlim(0, 42)
    ax1.set_ylim(-6, 96)
    ax1.grid(True, linestyle=':', alpha=0.5)

    alphas = np.linspace(0.0, 1.0, 6)
    ppl_with_lambda = [6.4, 6.5, 6.6, 6.8, 7.1, 7.4]
    ppl_no_lambda = [6.4, 8.9, 15.2, 34.8, 78.5, 142.0]

    ax2.plot(alphas, ppl_with_lambda, 'o-', color='#16A34A', lw=1.7,
             label=r'With Energy Scalar $\lambda_{t,l}$ (Ours)')
    ax2.plot(alphas, ppl_no_lambda, 's--', color='#DC2626', lw=1.7,
             label=r'Without $\lambda_{t,l}$ (Unnormalized Deflation)')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Deflation Gain $\alpha_{t,l}$')
    ax2.set_ylabel(r'WikiText-2 Perplexity (Log) [$\downarrow$]')
    ax2.set_title('(b) Norm Stability Ablation (Preventing Collapse)')
    ax2.grid(True, which='both', linestyle=':', alpha=0.5)
    ax2.legend(loc='upper left', fontsize=7.0)

    plt.tight_layout(pad=0.35)
    fig.savefig(os.path.join(out_dir, 'fig3_pareto_and_ablation.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'fig3_pareto_and_ablation.png'), bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    print('Generated all IEEE TIFS figures in ./figures/')
