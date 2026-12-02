"""Slot profile, position-normalised attention vs Banzhaf (MME-VLA teacher, full 32-frame memories).
Position-normalised attention = (attention - slot mean) / slot std over calls, so its per-slot mean is 0 by construction;
top panel shows where its top-4 frames sit instead (share per slot x 32; attn_calls.npz = attention per call, x uniform,
as A in analyze_residual.py). Bottom panel: Banzhaf value by slot (banzhaf.npz, analyze_banzhaf.py).
Dims: C full-memory checked calls, F memory slots (32).
Usage: python plot_slot_attnnorm.py <frame-importance results dir>."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1])
attn_CF = np.load(out / "attn_calls.npz")["attn_CF"]
z_CF = (attn_CF - attn_CF.mean(0)) / attn_CF.std(0)
top_C4 = np.argsort(-z_CF, 1)[:, :4]
share_F = np.bincount(top_C4.ravel(), minlength=32) / top_C4.size * 32
b = np.load(out / "banzhaf.npz")
value_F, q25_F, q75_F = (b[k] * 1e3 for k in ("slot_value", "slot_q25", "slot_q75"))
slot_F = np.arange(1, 33)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, (a, c) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, gridspec_kw=dict(hspace=0.35))
fig.suptitle("Position-normalised attention spreads across memory; causal effect only at the newest", x=0.06, ha="left",
             fontsize=14, fontweight="bold")
fig.text(0.06, 0.925, "MME-VLA on RoboMME, by memory slot, averaged over decisions with a full 32-frame memory",
         color="#555", fontsize=10.5)

a.bar(slot_F, share_F, width=0.6, color="#8a4fc4")
a.axhline(1, color="#555", ls="--", lw=1), a.text(2.2, 1.04, "equal share", ha="center", color="#555", fontsize=9.5)
a.annotate(f"oldest: {share_F[0]:.1f}×", (1.5, share_F[0] + 0.05), fontsize=10)
a.annotate(f"slot 31: {share_F[30]:.1f}×", (30.7, share_F[30] + 0.05), ha="right", fontsize=10)
a.set_title("Top-4 position-normalised attention picks per slot (z-score within slot)", loc="left", fontsize=11.5, fontweight="bold")
a.set_ylabel("Share of top-4 picks\n(1 = equal share)", color="#555")

c.bar(slot_F, value_F, width=0.6, color="#3f6fd8")
c.vlines(slot_F, q25_F, q75_F, color="#9aa3b2", lw=1.2, label="Middle 50% of decisions")
c.axhline(0, color="#555", lw=0.8)
c.annotate(f"oldest: {value_F[0]:.1f}", (1.5, value_F[0] + 1.2), fontsize=10)
c.annotate(f"slot 31: {value_F[30]:.1f}", (30.6, value_F[30]), ha="right", fontsize=10)
c.set_title("Causal effect of each slot (Banzhaf value)", loc="left", fontsize=11.5, fontweight="bold")
c.set_ylabel("Banzhaf value\n(action change, ×10⁻³)", color="#555")
c.set_xlabel("Memory slot (1 = oldest frame, 32 = newest)", color="#555")
c.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32]), c.set_xlim(0.2, 32.8)
c.legend(frameon=False, loc="upper center", fontsize=9.5, labelcolor="#555")
for ax in (a, c):
    ax.grid(axis="y", color="#e6e6e6"), ax.set_axisbelow(True), ax.tick_params(colors="#555", length=0)
fig.savefig(out / "slot_attnnorm.png", dpi=160, bbox_inches="tight")
