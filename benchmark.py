# ─── evaluation/benchmark.py ──────────────────────────────────────────────────
# Build the comparison table: Eve vs SHAP vs LIME vs Leak Detector.

import os, sys, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import CHECKPOINTS_DIR, RESULTS_DIR, CHECKPOINT_EPOCHS, MSG_LEN


def load_training_history() -> dict:
    path = os.path.join(CHECKPOINTS_DIR, "training_history.json")
    if not os.path.exists(path):
        print(f"  Training history not found — run crypto/train.py first.")
        return {}
    with open(path) as f:
        return json.load(f)


def load_xai_results() -> list:
    path = os.path.join(RESULTS_DIR, "xai_results.json")
    if not os.path.exists(path):
        print(f"  XAI results not found — run xai/run_xai.py first.")
        return []
    with open(path) as f:
        return json.load(f)


def get_at_epoch(history: dict, epoch: int, key: str) -> float:
    if not history or key not in history:
        return 0.5
    epochs = history["epoch"]
    vals   = history[key]
    idx    = min(range(len(epochs)), key=lambda i: abs(epochs[i] - epoch))
    return vals[idx]


def build_comparison_table(history: dict, xai_results: list) -> list:
    xai_map = {r["epoch"]: r for r in xai_results}
    table   = []

    for epoch in CHECKPOINT_EPOCHS:
        eve_acc   = get_at_epoch(history, epoch, "eve_accuracy")
        xai       = xai_map.get(epoch, {})

        shap_rec  = xai.get("shap_recovery",     0.5)
        lime_rec  = xai.get("lime_recovery",      0.5)
        det_acc   = xai.get("detector_accuracy",  0.5)
        leak_bits = xai.get("leaking_bits",       0)

        table.append({
            "epoch":             epoch,
            "eve_accuracy":      round(eve_acc,  4),
            "shap_recovery":     round(shap_rec, 4),
            "lime_recovery":     round(lime_rec, 4),
            "detector_accuracy": round(det_acc,  4),
            "leaking_bits":      leak_bits,
            "shap_beats_eve":    shap_rec > eve_acc,
            "lime_beats_eve":    lime_rec > eve_acc,
        })

    return table


def print_comparison_table(table: list):
    w = 64
    print("\n" + "═" * w)
    print("  COMPARISON: Eve (neural) vs SHAP (XAI) vs LIME (XAI)")
    print("═" * w)
    print(f"  {'EPOCH':<8} {'EVE':>8} {'SHAP':>8} {'LIME':>8} {'DETECTOR':>10}")
    print("  " + "─" * 44)

    for r in table:
        s_flag = " ✓" if r["shap_beats_eve"] else "  "
        l_flag = " ✓" if r["lime_beats_eve"] else "  "
        print(
            f"  {r['epoch']:<8} "
            f"{r['eve_accuracy']:>8.4f} "
            f"{r['shap_recovery']:>7.4f}{s_flag} "
            f"{r['lime_recovery']:>7.4f}{l_flag} "
            f"{r['detector_accuracy']:>10.4f}"
        )

    print("═" * w)
    print("  EVE      = neural Eve bit recovery (baseline)")
    print("  SHAP ✓   = SHAP outperformed Eve at this checkpoint")
    print("  LIME ✓   = LIME outperformed Eve at this checkpoint")
    print("  DETECTOR = leak detector accuracy (ground truth leakage)")
    print("  0.5 = random guessing, 1.0 = perfect crack")
    print("═" * w)

    if table:
        shap_wins = sum(1 for r in table if r["shap_beats_eve"])
        lime_wins = sum(1 for r in table if r["lime_beats_eve"])
        print(f"\n  SHAP beat Eve in {shap_wins}/{len(table)} checkpoints")
        print(f"  LIME beat Eve in {lime_wins}/{len(table)} checkpoints")
