# ─── xai/metrics.py ───────────────────────────────────────────────────────────
# PERSON 2 — Compute XAI attack metrics across all checkpoints.
#
# Three metrics per checkpoint:
#   1. Bit Recovery Rate  — how many plaintext bits did XAI correctly identify?
#   2. Leakage Score      — how much total information is Alice leaking?
#   3. XAI vs Detector    — do SHAP/LIME agree with the leak detector?

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from xai.shap_attack import shap_attack, shap_bit_recovery
from xai.lime_attack  import lime_attack, lime_bit_recovery
from xai.blackbox     import get_leak_detector_accuracies
from config import MSG_LEN, CHECKPOINT_EPOCHS, NUM_TEST_MESSAGES


def run_xai_attack_on_epoch(epoch: int, test_messages: np.ndarray) -> dict:
    """
    Run both SHAP and LIME attacks on test messages for a given epoch.
    Also runs the leak detector as ground truth comparison.
    """
    print(f"\n  [Metrics] Attacking epoch {epoch} ({len(test_messages)} messages)...")

    # ── Ground truth from leak detector ──────────────────────────────────
    # This tells us which bits are ACTUALLY leaking — XAI should agree
    detector_accs = get_leak_detector_accuracies(epoch)
    avg_leakage   = float(np.mean(detector_accs - 0.5).clip(0))
    leaking_bits  = int(np.sum(detector_accs > 0.55))  # bits above 55% = leaking

    shap_recoveries = []
    lime_recoveries = []
    shap_leakages   = []
    lime_leakages   = []
    shap_maps       = []
    lime_maps       = []
    shap_agreements = []
    lime_agreements = []

    for i, plaintext in enumerate(test_messages):
        print(f"    Message {i+1}/{len(test_messages)}", end="\r")

        # SHAP attack
        try:
            s_result   = shap_attack(plaintext, epoch)
            s_recovery = shap_bit_recovery(plaintext, s_result)
            shap_recoveries.append(s_recovery["recovery_rate"])
            shap_leakages.append(s_result["leakage_score"])
            shap_maps.append(np.abs(s_result["shap_values"]))

            # Agreement: do SHAP's top leaking bits match the detector's?
            shap_top    = set(np.argsort(np.abs(s_result["shap_values"]))[-5:])
            detect_top  = set(np.argsort(detector_accs)[-5:])
            agreement   = len(shap_top & detect_top) / 5
            shap_agreements.append(agreement)
        except Exception as e:
            print(f"\n    [SHAP] Failed on message {i}: {e}")

        # LIME attack
        try:
            l_result   = lime_attack(plaintext, epoch)
            l_recovery = lime_bit_recovery(plaintext, l_result)
            lime_recoveries.append(l_recovery["recovery_rate"])
            lime_leakages.append(l_result["leakage_score"])
            lime_maps.append(l_result["sensitivity_map"])

            lime_top   = set(np.argsort(np.abs(l_result["lime_weights"]))[-5:])
            agreement  = len(lime_top & detect_top) / 5
            lime_agreements.append(agreement)
        except Exception as e:
            print(f"\n    [LIME] Failed on message {i}: {e}")

    result = {
        "epoch":               epoch,
        "shap_bit_recovery":   float(np.mean(shap_recoveries))   if shap_recoveries else 0.5,
        "lime_bit_recovery":   float(np.mean(lime_recoveries))   if lime_recoveries else 0.5,
        "shap_leakage":        float(np.mean(shap_leakages))     if shap_leakages   else 0.0,
        "lime_leakage":        float(np.mean(lime_leakages))     if lime_leakages   else 0.0,
        "shap_sensitivity_map":np.mean(shap_maps, axis=0).tolist() if shap_maps    else [0]*MSG_LEN,
        "lime_sensitivity_map":np.mean(lime_maps, axis=0).tolist() if lime_maps    else [0]*MSG_LEN,
        "detector_accuracy":   float(np.mean(detector_accs)),
        #"leaking_bits":        leaking_bits,
        "shap_detector_agreement": float(np.mean(shap_agreements)) if shap_agreements else 0.0,
        "lime_detector_agreement": float(np.mean(lime_agreements))  if lime_agreements  else 0.0,
        "n_messages":          len(test_messages),
    }

    print(f"\n  ✓ Epoch {epoch}: "
          f"SHAP={result['shap_bit_recovery']:.3f}  "
          f"LIME={result['lime_bit_recovery']:.3f}  "
          f"Detector={result['detector_accuracy']:.3f}  "
          #f"Leaking bits={leaking_bits}/{MSG_LEN}"
          )
    return result


def generate_test_messages(n: int = NUM_TEST_MESSAGES) -> np.ndarray:
    """Generate reproducible random binary test messages."""
    np.random.seed(123)
    return np.random.randint(0, 2, (n, MSG_LEN)).astype(float)
