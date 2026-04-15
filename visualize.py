# ─── visualize.py ─────────────────────────────────────────────────────────────
# Generates a rich static visualization of the Alice → Bob communication
# with Eve (SHAP + LIME) intercepting in the middle.
#
# Layout:
#   Top row  — Communication flow: Alice | Cipher | Bob | Eve's guess
#   Bot row  — XAI analysis: SHAP bars | LIME bars | Recovery comparison
#
# Output: outputs/communication_visualization.png
# Run:    python visualize.py

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


from simulate import train_demo, load_from_checkpoint, build_leak_detectors, shap_intercept, lime_intercept
from config import MSG_LEN, KEY_LEN, OUTPUT_DIR

# ── Palette (matches existing outputs) ────────────────────────────────────────
DARK    = "#0f172a"
PANEL   = "#1e293b"
GRID    = "#334155"
TEXT    = "#94a3b8"
WHITE   = "#f8fafc"
ALICE_C = "#3b82f6"   # blue
BOB_C   = "#10b981"   # green
EVE_C   = "#ef4444"   # red
SHAP_C  = "#ef4444"
LIME_C  = "#f97316"   # orange
KEY_C   = "#a855f7"   # purple
CORRECT = "#10b981"
WRONG   = "#ef4444"
BIT1    = "#f97316"
BIT0    = "#1d4ed8"


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _style_ax(ax, title="", title_color=WHITE):
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
        sp.set_linewidth(1.5)
    if title:
        ax.set_title(title, color=title_color, fontsize=10,
                     fontweight="bold", pad=6)


def draw_bit_grid(ax, bits, ground_truth=None, title="", title_color=WHITE):
    """
    4×4 grid of coloured squares.
    If ground_truth given: green = correct bit, red = wrong bit.
    Otherwise: orange = 1, blue = 0.
    """
    _style_ax(ax, title, title_color)
    arr = np.array(bits, dtype=int).reshape(4, 4)

    for i in range(4):
        for j in range(4):
            v = arr[i, j]
            if ground_truth is not None:
                gt = np.array(ground_truth, dtype=int).reshape(4, 4)
                face = CORRECT if v == gt[i, j] else WRONG
            else:
                face = BIT1 if v == 1 else BIT0

            ax.add_patch(plt.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=face, alpha=0.80, zorder=1,
                linewidth=0.5, edgecolor=DARK,
            ))
            ax.text(j, i, str(v), ha="center", va="center",
                    color=WHITE, fontsize=11, fontweight="bold", zorder=2)

    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(3.5, -0.5)


def draw_cipher_heatmap(ax, cipher, title="", title_color=WHITE):
    """Ciphertext as a 4×4 heatmap of float values in [-1, 1]."""
    _style_ax(ax, title, title_color)
    c = np.array(cipher).reshape(4, 4)
    ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", zorder=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{c[i,j]:+.2f}", ha="center", va="center",
                    color=WHITE, fontsize=8, fontweight="bold", zorder=2)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(3.5, -0.5)



# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def visualize(checkpoint_epoch: int = None):
    print("\n" + "=" * 56)
    print("  BUILDING COMMUNICATION VISUALIZATION")
    print("=" * 56)
    print()

    # ── Phase 1: Train or load ────────────────────────────────────────────────
    if checkpoint_epoch:
        print(f"  Loading checkpoint — epoch {checkpoint_epoch}")
        alice, bob, eve = load_from_checkpoint(checkpoint_epoch)
    else:
        alice, bob, eve = train_demo()

    # Shared key (Alice & Bob only — Eve does not know this)
    torch.manual_seed(42)
    key_t  = torch.randint(0, 2, (1, KEY_LEN)).float()
    key_np = key_t.numpy().flatten().astype(int)

    # Pick one test message
    rng   = np.random.default_rng(seed=7)
    pt_np = rng.integers(0, 2, MSG_LEN)
    pt_t  = torch.tensor(pt_np, dtype=torch.float32).unsqueeze(0)

    # Forward pass
    with torch.no_grad():
        cipher_t  = alice(pt_t, key_t)
        bob_out   = bob(cipher_t, key_t)

    cipher_np = cipher_t.numpy().flatten()
    bob_bits  = (bob_out.numpy().flatten() > 0.5).astype(int)
    bob_rate  = float((bob_bits == pt_np).mean())

    # ── Phase 2: Eve's XAI attacks ───────────────────────────────────────────
    print("\nBuilding Eve's leak detectors ...")
    detectors = build_leak_detectors(alice, key_t)

    print("Running SHAP attack ...")
    shap_guess, shap_sens = shap_intercept(cipher_np, alice, key_t, detectors)
    shap_rate = float((shap_guess.astype(int) == pt_np).mean())

    print("Running LIME attack ...")
    lime_guess, lime_sens = lime_intercept(cipher_np, alice, key_t, detectors)
    lime_rate = float((lime_guess.astype(int) == pt_np).mean())

    # Ensemble: trust whichever XAI method is more confident per bit
    ens_guess = np.where(shap_sens >= lime_sens, shap_guess, lime_guess)
    ens_rate  = float((ens_guess.astype(int) == pt_np).mean())

    # ── Phase 3: Build figure ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor(DARK)

    # Two-row GridSpec
    gs = GridSpec(
        2, 4,
        figure=fig,
        height_ratios=[5, 4],
        left=0.04, right=0.97,
        top=0.90, bottom=0.07,
        hspace=0.52, wspace=0.28,
    )

    # ── Top row: communication flow ───────────────────────────────────────────
    ax_alice  = fig.add_subplot(gs[0, 0])
    ax_cipher = fig.add_subplot(gs[0, 1])
    ax_bob    = fig.add_subplot(gs[0, 2])
    ax_eve    = fig.add_subplot(gs[0, 3])

    draw_bit_grid(
        ax_alice, pt_np,
        title="ALICE\nPlaintext message",
        title_color=ALICE_C,
    )

    draw_cipher_heatmap(
        ax_cipher, cipher_np,
        title="ENCRYPTED CHANNEL\n(ciphertext — intercepted by Eve)",
        title_color="#facc15",
    )

    draw_bit_grid(
        ax_bob, bob_bits,
        ground_truth=pt_np,
        title=f"BOB  ({bob_rate*100:.0f}% accuracy)\nDecrypted with shared key",
        title_color=BOB_C,
    )

    draw_bit_grid(
        ax_eve, ens_guess.astype(int),
        ground_truth=pt_np,
        title=f"EVE  ({ens_rate*100:.0f}% recovery)\nXAI ensemble (no key)",
        title_color=EVE_C,
    )

    # ── Bottom row: XAI analysis ──────────────────────────────────────────────
    ax_shap = fig.add_subplot(gs[1, 0])
    ax_lime = fig.add_subplot(gs[1, 1])
    ax_comp = fig.add_subplot(gs[1, 2:4])

    # -- SHAP sensitivity bars
    x = np.arange(MSG_LEN)
    ax_shap.set_facecolor(PANEL)
    bars = ax_shap.bar(x, shap_sens, color=SHAP_C, alpha=0.70, edgecolor="none")
    top5 = np.argsort(shap_sens)[::-1][:5]
    for i in top5:
        bars[i].set_alpha(1.0)
        bars[i].set_edgecolor(WHITE)
        bars[i].set_linewidth(1.2)
    ax_shap.axhline(np.median(shap_sens), color=WHITE, ls="--", lw=1.2,
                    label="Median (attack threshold)")
    ax_shap.set_xticks(x)
    ax_shap.set_xticklabels([f"b{i}" for i in range(MSG_LEN)],
                             color=TEXT, fontsize=8)
    ax_shap.set_ylabel("|SHAP value|", color=TEXT, fontsize=9)
    ax_shap.set_title("SHAP Sensitivity  — which bits does Eve exploit?",
                      color=WHITE, fontsize=10, fontweight="bold")
    ax_shap.tick_params(colors=TEXT)
    ax_shap.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8)
    ax_shap.grid(axis="y", color=GRID, lw=0.4, ls="--", alpha=0.5)
    for sp in ax_shap.spines.values():
        sp.set_edgecolor(GRID)

    # Annotate top 5 with bit index
    for i in top5:
        ax_shap.text(i, shap_sens[i] + max(shap_sens) * 0.02,
                     f"b{i}", ha="center", va="bottom",
                     color=WHITE, fontsize=7, fontweight="bold")

    # -- LIME sensitivity bars
    ax_lime.set_facecolor(PANEL)
    bars2 = ax_lime.bar(x, lime_sens, color=LIME_C, alpha=0.70, edgecolor="none")
    top5l = np.argsort(lime_sens)[::-1][:5]
    for i in top5l:
        bars2[i].set_alpha(1.0)
        bars2[i].set_edgecolor(WHITE)
        bars2[i].set_linewidth(1.2)
    ax_lime.axhline(np.median(lime_sens), color=WHITE, ls="--", lw=1.2)
    ax_lime.set_xticks(x)
    ax_lime.set_xticklabels([f"b{i}" for i in range(MSG_LEN)],
                             color=TEXT, fontsize=8)
    ax_lime.set_ylabel("|LIME weight|", color=TEXT, fontsize=9)
    ax_lime.set_title("LIME Sensitivity",
                      color=WHITE, fontsize=10, fontweight="bold")
    ax_lime.tick_params(colors=TEXT)
    ax_lime.grid(axis="y", color=GRID, lw=0.4, ls="--", alpha=0.5)
    for sp in ax_lime.spines.values():
        sp.set_edgecolor(GRID)

    # -- Recovery comparison
    ax_comp.set_facecolor(PANEL)
    parties = ["Bob\n(key)", "SHAP", "LIME", "Ensemble", "Random"]
    rates   = [bob_rate, shap_rate, lime_rate, ens_rate, 0.5]
    colors  = [BOB_C, SHAP_C, LIME_C, KEY_C, "#64748b"]

    b = ax_comp.bar(range(5), rates, color=colors, alpha=0.85,
                    edgecolor="none", width=0.6)
    ax_comp.axhline(0.5, color="#64748b", ls="--", lw=1.5)

    for bar, rate in zip(b, rates):
        ax_comp.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{rate*100:.0f}%",
            ha="center", va="bottom",
            color=WHITE, fontsize=10, fontweight="bold",
        )

    ax_comp.set_xticks(range(5))
    ax_comp.set_xticklabels(parties, color=TEXT, fontsize=9)
    ax_comp.set_ylim(0, 1.18)
    ax_comp.set_ylabel("Bit Recovery Rate", color=TEXT, fontsize=9)
    ax_comp.set_title("Recovery Comparison\n(higher = better)", color=WHITE, fontsize=10,
                      fontweight="bold")
    ax_comp.tick_params(colors=TEXT)
    ax_comp.grid(axis="y", color=GRID, lw=0.4, ls="--", alpha=0.5)
    for sp in ax_comp.spines.values():
        sp.set_edgecolor(GRID)

    # ── Figure-level labels & legend ──────────────────────────────────────────
    fig.suptitle(
        "Neural Cryptography: Alice & Bob Communication  vs  Eve (XAI Eavesdropper)",
        color=WHITE, fontsize=14, fontweight="bold", y=0.97,
    )

    # Bit legend (top right)
    legend_items = [
        mpatches.Patch(facecolor=BIT1,   label="Bit = 1"),
        mpatches.Patch(facecolor=BIT0,   label="Bit = 0"),
        mpatches.Patch(facecolor=CORRECT, label="Correct bit"),
        mpatches.Patch(facecolor=WRONG,  label="Wrong bit"),
    ]
    fig.legend(handles=legend_items, loc="upper right", bbox_to_anchor=(0.97, 0.96),
               facecolor=PANEL, labelcolor=TEXT, fontsize=8, framealpha=0.9,
               ncol=2)

    # Key label between Alice and cipher
    p_a = ax_alice.get_position()
    p_c = ax_cipher.get_position()
    mid_x = (p_a.x1 + p_c.x0) / 2
    mid_y = (p_a.y0 + p_a.y1) / 2
    fig.text(mid_x, mid_y + 0.04, "shared\nkey", ha="center",
             color=KEY_C, fontsize=7, fontstyle="italic",
             transform=fig.transFigure)
    fig.text(mid_x, mid_y - 0.05, "Eve has\nno key", ha="center",
             color=EVE_C, fontsize=7, fontstyle="italic",
             transform=fig.transFigure)


    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, "communication_visualization.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()

    print(f"\n  Saved \u2192 {out}")
    print(f"\n  Message     : {pt_np.tolist()}")
    print(f"  Bob         : {bob_bits.tolist()}  ({bob_rate*100:.0f}% accuracy)")
    print(f"  Eve (SHAP)  : {shap_guess.astype(int).tolist()}  ({shap_rate*100:.0f}% recovery)")
    print(f"  Eve (LIME)  : {lime_guess.astype(int).tolist()}  ({lime_rate*100:.0f}% recovery)")
    print(f"  Eve (ensem) : {ens_guess.astype(int).tolist()}  ({ens_rate*100:.0f}% recovery)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=int, default=None, metavar="EPOCH",
        help="Load from saved checkpoint (e.g. --checkpoint 100) instead of training"
    )
    args = parser.parse_args()
    visualize(checkpoint_epoch=args.checkpoint)
