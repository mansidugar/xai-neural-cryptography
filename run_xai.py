# ─── xai/run_xai.py ───────────────────────────────────────────────────────────
# Run SHAP and LIME attacks across all Alice checkpoints.
# Run: python xai/run_xai.py

import os, sys, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from xai.shap_attack   import shap_attack
from xai.lime_attack   import lime_attack
from xai.blackbox      import get_detector_accuracies
from config import CHECKPOINT_EPOCHS, RESULTS_DIR, MSG_LEN, NUM_TEST_MESSAGES

NUM_MESSAGES = NUM_TEST_MESSAGES   # adjust in config.py


def run_attacks_on_epoch(epoch: int, test_messages: np.ndarray) -> dict:
    print(f"\n{'─'*56}")
    print(f"  Attacking checkpoint: epoch {epoch} "
          f"({len(test_messages)} messages)")
    print(f"{'─'*56}")

    # Ground truth from leak detector
    det_accs  = get_detector_accuracies(epoch)
    avg_det   = float(np.mean(det_accs))
    leak_bits = int(np.sum(det_accs > 0.60))

    shap_rates, lime_rates = [], []
    shap_leak,  lime_leak  = [], []
    shap_maps,  lime_maps  = [], []

    for i, pt in enumerate(test_messages):
        print(f"  Message {i+1}/{len(test_messages)}...", end="\r")

        try:
            sr = shap_attack(pt, epoch)
            shap_rates.append(sr["recovery_rate"])
            shap_leak.append(sr["leakage_score"])
            shap_maps.append(np.abs(sr["shap_values"]))
        except Exception as e:
            print(f"\n  [SHAP error] {e}")

        try:
            lr = lime_attack(pt, epoch)
            lime_rates.append(lr["recovery_rate"])
            lime_leak.append(lr["leakage_score"])
            lime_maps.append(lr["sensitivity_map"])
        except Exception as e:
            print(f"\n  [LIME error] {e}")

    result = {
        "epoch":                epoch,
        "shap_recovery":        round(float(np.mean(shap_rates)), 4) if shap_rates else 0.5,
        "lime_recovery":        round(float(np.mean(lime_rates)), 4) if lime_rates else 0.5,
        "shap_leakage":         round(float(np.mean(shap_leak)),  4) if shap_leak  else 0.0,
        "lime_leakage":         round(float(np.mean(lime_leak)),  4) if lime_leak  else 0.0,
        "detector_accuracy":    round(avg_det,                    4),
        "leaking_bits":         leak_bits,
        "shap_sensitivity_map": np.mean(shap_maps, axis=0).tolist() if shap_maps else [0]*MSG_LEN,
        "lime_sensitivity_map": np.mean(lime_maps, axis=0).tolist() if lime_maps else [0]*MSG_LEN,
    }

    print(f"\n  Epoch {epoch} results:")
    print(f"    SHAP recovery : {result['shap_recovery']*100:.1f}%")
    print(f"    LIME recovery : {result['lime_recovery']*100:.1f}%")
    print(f"    Detector acc  : {result['detector_accuracy']*100:.1f}%")
    print(f"    Leaking bits  : {leak_bits}/{MSG_LEN}")
    return result


def main():
    print("=" * 56)
    print("  XAI CRYPTANALYSIS — SHAP vs LIME vs Eve")
    print("=" * 56)

    np.random.seed(123)
    test_messages = np.random.randint(0, 2, (NUM_MESSAGES, MSG_LEN)).astype(float)

    all_results = []
    for epoch in CHECKPOINT_EPOCHS:
        try:
            result = run_attacks_on_epoch(epoch, test_messages)
            all_results.append(result)
        except FileNotFoundError as e:
            print(f"\n  [Skip] {e}")
        except Exception as e:
            print(f"\n  [Error] Epoch {epoch}: {e}")

    if not all_results:
        print("\n  No results — run crypto/train.py first.")
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "xai_results.json")
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*56}")
    print(f"  XAI attack complete — {len(all_results)} checkpoints analysed")
    print(f"  Results saved to {out}")
    print("=" * 56)


if __name__ == "__main__":
    main()
