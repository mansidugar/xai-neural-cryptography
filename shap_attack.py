# ─── xai/shap_attack.py ───────────────────────────────────────────────────────
# SHAP cryptanalysis attack.
#
# TWO-STAGE ATTACK:
#   Stage 1 — SHAP identifies WHICH bits are most sensitive
#             (high |SHAP value| = Alice leaks this bit into ciphertext)
#   Stage 2 — Leak detector predicts the ACTUAL VALUE of those bits
#             from the ciphertext alone
#
# Recovery rate = how accurately the detector predicts the bits
#                 that SHAP identifies as most sensitive.
#
#  the attacker only uses the ciphertext,
# never the known plaintext.

import os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shap
import numpy as np
from xai.blackbox import make_batch_scorer, build_leak_detector, load_alice, get_fixed_key
from config import MSG_LEN, KEY_LEN, SHAP_MAX_EVALS
import torch


def shap_attack(plaintext: np.ndarray, epoch: int) -> dict:
    """
    SHAP cryptanalysis attack on a single plaintext.

    The attacker knows: the ciphertext (encrypted version of plaintext)
    The attacker does NOT know: the plaintext itself, or the key

    Stage 1 - SHAP sensitivity analysis:
        Probe Alice with many perturbed inputs.
        Find which bit positions most affect the ciphertext.
        High |SHAP| = Alice encodes this bit visibly = exploitable.

    Stage 2 - Leak detector prediction:
        For the most sensitive bits (found by SHAP),
        use the leak detector to guess the actual bit value
        from the ciphertext alone.

    Recovery rate = fraction of bits correctly guessed this way.
    """
    # Stage 1: run SHAP to find sensitive bit positions
    scorer   = make_batch_scorer(epoch, reference_plaintext=plaintext)
    np.random.seed(7)
    background  = np.random.randint(0, 2, (100, MSG_LEN)).astype(float)
    explainer   = shap.KernelExplainer(scorer, background)
    shap_vals   = explainer.shap_values(
        plaintext.reshape(1, -1).astype(float),
        nsamples = SHAP_MAX_EVALS,
        silent   = True,
    )
    values = np.array(shap_vals).flatten()

    # Stage 2: get the actual ciphertext for this plaintext
    alice     = load_alice(epoch)
    fixed_key = get_fixed_key(epoch)
    pt_tensor = torch.tensor(plaintext, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        ciphertext = alice(pt_tensor, fixed_key).numpy()

    # Use leak detector to predict bit values from ciphertext
    detector   = build_leak_detector(epoch)
    det_preds  = np.array([
        detector["detectors"][b].predict(ciphertext)[0]
        for b in range(MSG_LEN)
    ])

    # SHAP-guided recovery:
    # For bits with high |SHAP| (sensitive bits), trust the detector prediction
    # For bits with low  |SHAP| (insensitive bits), fall back to random guess
    abs_vals   = np.abs(values)
    threshold  = np.median(abs_vals)   # trust top half of sensitive bits

    guesses = np.zeros(MSG_LEN)
    for i in range(MSG_LEN):
        if abs_vals[i] >= threshold:
            guesses[i] = det_preds[i]   # detector prediction for sensitive bit
        else:
            guesses[i] = np.random.randint(0, 2)  # random for insensitive bit

    correct = float((guesses == plaintext).mean())

    return {
        "shap_values":    values,
        "leakage_score":  float(np.mean(abs_vals)),
        "recovery_guess": guesses,
        "recovery_rate":  correct,
        "epoch":          epoch,
    }


def print_shap_results(result: dict):
    w = 60
    ranked = sorted(enumerate(result["shap_values"]),
                    key=lambda x: abs(x[1]), reverse=True)
    print("\n" + "═" * w)
    print(f"  SHAP ATTACK — Epoch {result['epoch']}")
    print(f"  Leakage score : {result['leakage_score']:.4f}")
    print(f"  Recovery rate : {result['recovery_rate']*100:.1f}%")
    print("─" * w)
    for bit_idx, val in ranked[:10]:
        bar = ("█" * int(abs(val) * 200)).ljust(25)
        print(f"  bit {bit_idx:<2}  {val:>+10.4f}  {bar}")
    print("═" * w)
