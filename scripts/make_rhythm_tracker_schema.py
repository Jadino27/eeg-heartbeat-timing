"""Design figure (Italian), rhythm tracker section 1: the hidden state (d, r) and how the rhythm propagates evidence.

A: state over time — d (time since the last beat) rises and resets at each beat; r (last RR interval) is updated
   at each beat.
B: rhythm rule — given r, where the next beat is expected (Gaussian in d centred on r, width s·r).
C: why it helps — a weak beat in ŷ, a stray peak of similar height, and the expectations coming from the
   neighbouring beats (before and after) that single out the right candidate. Conceptual, synthetic signal.

Usage: python3 scripts/make_rhythm_tracker_schema.py
"""

import os

import numpy as np


def sps_smooth(x):
    return np.convolve(x, np.ones(3) / np.sqrt(3), mode="same")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_D, C_R, C_B, C_Y, C_G, C_X = "#0072B2", "#E69F00", "#D55E00", "#555555", "#009E73", "#CC79A7"


def main():
    rng = np.random.default_rng(3)
    beats = np.cumsum([0.35, 0.82, 0.80, 0.84, 0.81, 0.79, 0.83])          # s
    t = np.arange(0, 5.8, 0.01)

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.6, 1], hspace=0.42, wspace=0.18)
    plt.rcParams.update({"font.size": 9})

    a = fig.add_subplot(gs[0, 0])
    d = np.array([tt - beats[beats <= tt].max() if (beats <= tt).any() else tt + 0.45 for tt in t])
    r = np.array([np.diff(beats[beats <= tt])[-1] if (beats <= tt).sum() >= 2 else 0.80 for tt in t])
    a.plot(t, d, color=C_D, lw=2, label="d = tempo dall'ultimo battito")
    a.plot(t, r, color=C_R, lw=2, ls="--", label="r = durata dell'ultimo intervallo RR")
    for b in beats:
        a.axvline(b, color=C_B, lw=0.8, ls=":")
    a.text(beats[2] + 0.02, 1.07, "battito: d → 0,\nr ← d appena concluso", fontsize=8, color=C_B, va="top")
    a.set_ylim(0, 1.15); a.set_xlim(0, 5.8)
    a.set_xlabel("tempo (s)"); a.set_ylabel("s")
    a.legend(frameon=False, loc="upper right", fontsize=8.5)
    a.set_title("A · Lo stato nascosto (d, r): cosa «ricorda» il modello\n     a ogni istante (passi di 10 ms)",
                loc="left", fontweight="bold")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    b = fig.add_subplot(gs[0, 1])
    dd = np.linspace(0.3, 1.4, 400)
    for rr, s_, col, lab in [(0.80, 0.06, C_G, "r = 0,80 s, s = 6 %"), (0.80, 0.12, "#88CCAA", "r = 0,80 s, s = 12 %"),
                             (1.05, 0.06, C_X, "r = 1,05 s, s = 6 %")]:
        g = np.exp(-0.5 * ((dd - rr) / (s_ * rr)) ** 2)
        b.plot(dd, g / g.max(), color=col, lw=2, label=lab)
    b.set_xlabel("d = tempo dall'ultimo battito (s)")
    b.set_yticks([]); b.set_ylabel("probabilità del prossimo battito")
    b.legend(frameon=False, fontsize=8)
    b.set_title("B · La regola del ritmo: il prossimo battito\narriva dopo circa lo stesso intervallo (σ = s·r)",
                loc="left", fontweight="bold")
    for s in ("top", "right"):
        b.spines[s].set_visible(False)

    c = fig.add_subplot(gs[1, :])
    y = sps_smooth(rng.normal(0, 1, t.size)) * 0.45
    for i, bt in enumerate(beats):
        amp = 2.4 if i != 3 else 1.5                                  # beat 3: weak
        y += amp * np.exp(-0.5 * ((t - bt) / 0.015) ** 2)
    stray = beats[3] - 0.27
    y += 1.6 * np.exp(-0.5 * ((t - stray) / 0.015) ** 2)                # stray peak, similar height
    c.plot(t, y, color=C_Y, lw=1)
    for i, bt in enumerate(beats):
        c.axvline(bt, color=C_B, lw=0.6, ls=":", alpha=0.6)
    lo, hi = beats[2], beats[4]
    for src, sign, lab in [(beats[2], 1, "attesa dal battito prima\n(r ≈ 0,80 s)"),
                           (beats[4], -1, "attesa dal battito dopo\n(all'indietro)")]:
        mu = src + sign * 0.81
        g = np.exp(-0.5 * ((t - mu) / (0.06 * 0.81)) ** 2)
        c.fill_between(t, -2.6, -2.6 + 1.1 * g, color=C_G, alpha=0.35 if sign > 0 else 0.2, lw=0)
        c.annotate("", xy=(mu, -1.35), xytext=(src, -1.35), arrowprops=dict(arrowstyle="-|>", color=C_G, lw=1.3))
        c.text((src + mu) / 2, -2.05, lab, ha="center", fontsize=7.5, color=C_G)
    c.annotate("battito vero, debole\n(da solo non si distingue)", xy=(beats[3], 1.5), xytext=(beats[3] + 0.25, 2.9),
               arrowprops=dict(arrowstyle="->", color=C_B), fontsize=8.5, color=C_B)
    c.annotate("picco spurio, alto uguale\n(fuori ritmo → attenuato)", xy=(stray, 1.6), xytext=(stray - 1.25, 2.9),
               arrowprops=dict(arrowstyle="->", color=C_X), fontsize=8.5, color=C_X)
    c.text(lo + 0.05, -3.05, "le due attese si sovrappongono sul battito vero, non sul picco spurio → γ(t) alta lì",
           fontsize=8.5, color=C_G, fontweight="bold")
    c.set_xlim(0, 5.8); c.set_ylim(-3.3, 3.6)
    c.set_yticks([]); c.set_xlabel("tempo (s)")
    c.set_ylabel("ŷ (schematica)")
    c.set_title("C · Perché aiuta: i battiti vicini (prima E dopo, entro ±10 s) dicono dove aspettarsi quello debole",
                loc="left", fontweight="bold")
    for s in ("top", "right"):
        c.spines[s].set_visible(False)

    out = os.path.join(ROOT, "docs/figures_rhythm_tracker/s1_stato.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
