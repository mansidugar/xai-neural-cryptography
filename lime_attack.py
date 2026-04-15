# ─── xai/lime_attack.py ───────────────────────────────────────────────────────
# LIME cryptanalysis attack — same two-stage approach as SHAP.
#
# Stage 1 — LIME maps which bits are most sensitive
# Stage 2 — Leak detector predicts actual bit values for sensitive bits

import os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from xai.blackbox import make_batch_scorer, build_leak_detector, load_alice, get_fixed_key
from config import MSG_LEN, LIME_NUM_SAMPLES
import torch


def lime_attack(plaintext: np.ndarray, epoch: int) -> dict:
    """
    LIME cryptanalysis attack on a single plaintext.

    Stage 1 - LIME sensitivity mapping:
        Perturb plaintext bits, measure ciphertext changes.
        High |weight| = this bit position is sensitive = exploitable.

    Stage 2 - Leak detector prediction:
        For sensitive bits, use detector to guess actual value from ciphertext.

    Recovery rate = fraction of bits correctly guessed.
    """
    # Stage 1: LIME sensitivity mapping
    batch_scorer = make_batch_scorer(epoch, reference_plaintext=plaintext)

    def classifier_fn(plaintexts: np.ndarray) -> np.ndarray:
        scores = batch_scorer(plaintexts)
        min_s, max_s = scores.min(), scores.max()
        norm = (scores - min_s) / (max_s - min_s) if max_s > min_s else np.full_like(scores, 0.5)
        return np.column_stack([1 - norm, norm])

    np.random.seed(13)
    training_data = np.random.randint(0, 2, (600, MSG_LEN)).astype(float)
    feature_names = [f"bit_{i}" for i in range(MSG_LEN)]

    explainer = LimeTabularExplainer(
        training_data         = training_data,
        feature_names         = feature_names,
        class_names           = ["stable", "sensitive"],
        mode                  = "classification",
        discretize_continuous = False,
        random_state          = 42,
    )
    explanation = explainer.explain_instance(
        data_row     = plaintext.astype(float),
        predict_fn   = classifier_fn,
        num_features = MSG_LEN,
        num_samples  = LIME_NUM_SAMPLES,
        labels       = (1,),
    )

    weight_array = np.zeros(MSG_LEN)
    for feat_str, weight in explanation.as_list(label=1):
        try:
            bit_idx = int(feat_str.split("_")[1].split(" ")[0].split("<")[0].split(">")[0])
            if 0 <= bit_idx < MSG_LEN:
                weight_array[bit_idx] = weight
        except (IndexError, ValueError):
            pass

    # Stage 2: get ciphertext and run leak detector
    alice     = load_alice(epoch)
    fixed_key = get_fixed_key(epoch)
    pt_tensor = torch.tensor(plaintext, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        ciphertext = alice(pt_tensor, fixed_key).numpy()

    detector  = build_leak_detector(epoch)
    det_preds = np.array([
        detector["detectors"][b].predict(ciphertext)[0]
        for b in range(MSG_LEN)
    ])

    # LIME-guided recovery:
    abs_weights = np.abs(weight_array)
    threshold   = np.median(abs_weights)

    guesses = np.zeros(MSG_LEN)
    for i in range(MSG_LEN):
        if abs_weights[i] >= threshold:
            guesses[i] = det_preds[i]
        else:
            guesses[i] = np.random.randint(0, 2)

    correct = float((guesses == plaintext).mean())

    return {
        "lime_weights":    weight_array,
        "sensitivity_map": np.abs(weight_array),
        "leakage_score":   float(np.mean(np.abs(weight_array))),
        "recovery_guess":  guesses,
        "recovery_rate":   correct,
        "epoch":           epoch,
    }


def print_lime_results(result: dict):
    w = 60
    ranked = sorted(enumerate(result["lime_weights"]),
                    key=lambda x: abs(x[1]), reverse=True)
    print("\n" + "═" * w)
    print(f"  LIME ATTACK — Epoch {result['epoch']}")
    print(f"  Leakage score : {result['leakage_score']:.4f}")
    print(f"  Recovery rate : {result['recovery_rate']*100:.1f}%")
    print("─" * w)
    for bit_idx, val in ranked[:10]:
        bar = ("█" * int(abs(val) * 200)).ljust(25)
        print(f"  bit {bit_idx:<2}  {val:>+10.4f}  {bar}")
    print("═" * w)
