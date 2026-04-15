# ─── evaluation/reporter.py ───────────────────────────────────────────────────
# Generate all charts and final report.

import os, sys, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from config import OUTPUT_DIR, MSG_LEN


def _out(filename): return os.path.join(OUTPUT_DIR, filename)
def _ensure(): os.makedirs(OUTPUT_DIR, exist_ok=True)

DARK   = "#0f172a"
PANEL  = "#1e293b"
GRID   = "#334155"
TEXT   = "#94a3b8"
WHITE  = "#f8fafc"
EVE    = "#6366f1"   # purple — Eve
SHAP   = "#ef4444"   # red    — SHAP
LIME   = "#f97316"   # orange — LIME
DETECT = "#10b981"   # green  — detector (ground truth)
RAND   = "#64748b"   # grey   — random baseline


# ── Chart 1: Main result — recovery rate over epochs ─────────────────────────

def plot_recovery_over_time(table: list):
    _ensure()
    epochs   = [r["epoch"]           for r in table]
    eve      = [r["eve_accuracy"]    for r in table]
    shap     = [r["shap_recovery"]   for r in table]
    lime     = [r["lime_recovery"]   for r in table]
    detector = [r["detector_accuracy"] for r in table]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(PANEL)

    ax.plot(epochs, detector, "o-", color=DETECT, lw=2.5, ms=7,
            label="Leak Detector (ground truth)", zorder=5)
    ax.plot(epochs, shap,     "^-", color=SHAP,   lw=2.5, ms=7,
            label="SHAP Attack (XAI)", zorder=4)
    ax.plot(epochs, lime,     "s-", color=LIME,   lw=2.5, ms=7,
            label="LIME Attack (XAI)", zorder=4)
    ax.plot(epochs, eve,      "D-", color=EVE,    lw=2,   ms=6,
            label="Neural Eve (baseline)", zorder=3)
    ax.axhline(0.5, color=RAND, ls="--", lw=1.2, label="50% = random guessing")

    ax.fill_between(epochs, 0.5, shap, alpha=0.08, color=SHAP)
    ax.fill_between(epochs, 0.5, lime, alpha=0.08, color=LIME)

    ax.set_xlabel("Training Epoch", color=TEXT, fontsize=12)
    ax.set_ylabel("Bit Recovery Rate", color=TEXT, fontsize=12)
    ax.set_ylim(0.35, 1.05)
    ax.set_title("Attacker Success Rate Over Training\n"
                 "SHAP and LIME vs Neural Eve — does XAI outperform a learning attacker?",
                 color=WHITE, fontsize=13, pad=14)
    ax.tick_params(colors=TEXT)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=10)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.grid(color=GRID, lw=0.4, ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(_out("recovery_over_time.png"), dpi=150,
                bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("  Saved → outputs/recovery_over_time.png")


# ── Chart 2: Bar chart — all methods at each checkpoint ──────────────────────

def plot_bar_comparison(table: list):
    _ensure()
    epochs  = [str(r["epoch"]) for r in table]
    x       = np.arange(len(epochs))
    w       = 0.22

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(PANEL)

    ax.bar(x - 1.5*w, [r["eve_accuracy"]      for r in table], w, color=EVE,    label="Neural Eve",        edgecolor="none")
    ax.bar(x - 0.5*w, [r["shap_recovery"]     for r in table], w, color=SHAP,   label="SHAP Attack",       edgecolor="none")
    ax.bar(x + 0.5*w, [r["lime_recovery"]     for r in table], w, color=LIME,   label="LIME Attack",       edgecolor="none")
    ax.bar(x + 1.5*w, [r["detector_accuracy"] for r in table], w, color=DETECT, label="Leak Detector (GT)",edgecolor="none")
    ax.axhline(0.5, color=RAND, ls="--", lw=1.2, label="Random baseline")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Epoch {e}" for e in epochs], color=TEXT, fontsize=10)
    ax.set_ylabel("Bit Recovery Rate", color=TEXT, fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("Eve vs SHAP vs LIME — Bit Recovery per Checkpoint",
                 color=WHITE, fontsize=13, pad=14)
    ax.tick_params(colors=TEXT)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=10)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)

    plt.tight_layout()
    plt.savefig(_out("bar_comparison.png"), dpi=150,
                bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("  Saved → outputs/bar_comparison.png")


# ── Chart 3: Sensitivity heatmap ─────────────────────────────────────────────

def plot_sensitivity_heatmap(xai_results: list):
    _ensure()
    if not xai_results:
        return

    epochs    = [r["epoch"] for r in xai_results]
    shap_maps = np.array([r.get("shap_sensitivity_map", [0]*MSG_LEN) for r in xai_results])
    lime_maps = np.array([r.get("lime_sensitivity_map", [0]*MSG_LEN) for r in xai_results])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK)

    for ax, data, title, color in [
        (ax1, shap_maps, "SHAP Sensitivity", "Reds"),
        (ax2, lime_maps, "LIME Sensitivity", "Oranges"),
    ]:
        ax.set_facecolor(PANEL)
        im = ax.imshow(data, cmap=color, aspect="auto", vmin=0)
        ax.set_yticks(range(len(epochs)))
        ax.set_yticklabels([f"Epoch {e}" for e in epochs], color=TEXT, fontsize=9)
        ax.set_xlabel("Bit Position (0–15)", color=TEXT, fontsize=11)
        ax.set_title(f"{title}\nBrighter = bit more exposed to attack",
                     color=WHITE, fontsize=11, pad=10)
        ax.tick_params(colors=TEXT)
        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.yaxis.set_tick_params(color=TEXT)
        cbar.set_label("Sensitivity", color=TEXT)

    plt.suptitle("Which Plaintext Bits Are Most Vulnerable to XAI Attack?",
                 color=WHITE, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(_out("sensitivity_heatmap.png"), dpi=150,
                bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("  Saved → outputs/sensitivity_heatmap.png")


# ── Chart 4: Leakage over time — dual axis ───────────────────────────────────

def plot_leakage_over_time(xai_results: list):
    _ensure()
    if not xai_results:
        return

    epochs      = [r["epoch"]        for r in xai_results]
    shap_leak   = [r["shap_leakage"] for r in xai_results]
    lime_leak   = [r["lime_leakage"] for r in xai_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK)

    for ax, data, color, label in [
        (ax1, shap_leak, SHAP, "SHAP"),
        (ax2, lime_leak, LIME, "LIME"),
    ]:
        ax.set_facecolor(PANEL)
        ax.fill_between(epochs, data, alpha=0.2, color=color)
        ax.plot(epochs, data, "o-", color=color, lw=2.5, ms=7)
        ax.set_xlabel("Training Epoch", color=TEXT, fontsize=11)
        ax.set_ylabel(f"{label} Leakage Score\n(range: {min(data):.4f}–{max(data):.4f})",
                      color=TEXT, fontsize=10)
        ax.set_title(f"{label} Information Leakage Over Training\n"
                     f"⚠ {label}-specific scale — do not compare axes directly",
                     color=WHITE, fontsize=11, pad=12)
        ax.tick_params(colors=TEXT)
        ax.annotate(f"{data[0]:.4f}",  (epochs[0],  data[0]),  xytext=(6,4),  textcoords="offset points", color=TEXT, fontsize=9)
        ax.annotate(f"{data[-1]:.4f}", (epochs[-1], data[-1]), xytext=(-32,4), textcoords="offset points", color=TEXT, fontsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.grid(color=GRID, lw=0.4, ls="--", alpha=0.5)

    fig.suptitle("Information Leakage Over Training  (SHAP and LIME on separate scales)",
                 color=WHITE, fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(_out("leakage_over_time.png"), dpi=150,
                bbox_inches="tight", facecolor=DARK)
    plt.close()
    print("  Saved → outputs/leakage_over_time.png")


# ── Final report ──────────────────────────────────────────────────────────────

def save_final_report(table: list, xai_results: list):
    _ensure()
    path = _out("final_report.txt")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 68 + "\n")
        f.write("  XAI AS EVE: SHAP & LIME vs NEURAL EVE vs ALICE'S ENCRYPTION\n")
        f.write(f"  Generated: {ts}\n")
        f.write("=" * 68 + "\n\n")

        f.write("RESEARCH QUESTION\n")
        f.write("─" * 68 + "\n")
        f.write("Can XAI methods (SHAP/LIME) outperform a trained neural Eve\n")
        f.write("attacker at cracking neural encryption — and how does attack\n")
        f.write("success evolve as Alice's encryption improves over training?\n\n")

        f.write("RESULTS TABLE\n")
        f.write("─" * 68 + "\n")
        f.write(f"  {'EPOCH':<8} {'EVE':>8} {'SHAP':>8} {'LIME':>8} "
                f"{'DETECTOR':>10}\n")
        f.write("  " + "─" * 46 + "\n")
        for r in table:
            f.write(
                f"  {r['epoch']:<8} "
                f"{r['eve_accuracy']:>8.4f} "
                f"{r['shap_recovery']:>8.4f} "
                f"{r['lime_recovery']:>8.4f} "
                f"{r['detector_accuracy']:>10.4f}\n"
            )

        f.write("\nKEY FINDINGS\n")
        f.write("─" * 68 + "\n")
        if table:
            shap_wins = sum(1 for r in table if r["shap_beats_eve"])
            lime_wins = sum(1 for r in table if r["lime_beats_eve"])
            early, late = table[0], table[-1]
            f.write(f"1. SHAP outperformed neural Eve in {shap_wins}/{len(table)} checkpoints\n")
            f.write(f"2. LIME outperformed neural Eve in {lime_wins}/{len(table)} checkpoints\n")
            f.write(f"3. SHAP early recovery: {early['shap_recovery']*100:.1f}%  "
                    f"→  late: {late['shap_recovery']*100:.1f}%\n")
            f.write(f"4. Eve early accuracy:  {early['eve_accuracy']*100:.1f}%  "
                    f"→  late: {late['eve_accuracy']*100:.1f}%\n")

        f.write("\nOUTPUT CHARTS\n")
        f.write("─" * 68 + "\n")
        f.write("  recovery_over_time.png   — main result\n")
        f.write("  bar_comparison.png       — per-checkpoint bar chart\n")
        f.write("  sensitivity_heatmap.png  — which bits are most vulnerable\n")
        f.write("  leakage_over_time.png    — leakage score over training\n")
        f.write("=" * 68 + "\n")

    print(f"  Saved → outputs/final_report.txt")
