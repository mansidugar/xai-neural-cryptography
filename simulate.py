# ─── simulate.py ──────────────────────────────────────────────────────────────
# Communication simulation: Alice → Bob (encrypted) | Eve (XAI eavesdropper)
#
# This script is self-contained — it trains Alice, Bob, and Eve from scratch
# in a fast demo run, then replays a series of encrypted messages showing:
#
#   Alice encrypts a message with a shared key
#   Bob  decrypts it with the same key              ← legitimate receiver
#   Eve  intercepts the ciphertext and attacks       ← XAI-based eavesdropper
#        using SHAP (sensitivity analysis + leak detector)
#        using LIME (local linear explanation + leak detector)
#
# Run: python simulate.py

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Force UTF-8 output on Windows so box-drawing characters render correctly
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.linear_model import LogisticRegression

import shap
from lime.lime_tabular import LimeTabularExplainer

from crypto.networks import Alice, Bob, Eve, bit_accuracy
from config import MSG_LEN, KEY_LEN, HIDDEN_SIZE, checkpoint_path

# ── Simulation hyperparameters ─────────────────────────────────────────────────
DEMO_EPOCHS      = 80     # fast training — enough for Bob to learn well
DEMO_BATCH       = 256
DEMO_LR          = 0.001
DEMO_EVE_LR      = 0.002
N_MESSAGES       = 5      # messages to simulate per run
DETECTOR_SAMPLES = 2000   # samples to train Eve's leak detector


# ─────────────────────────────────────────────────────────────────────────────
# Load from checkpoint (instead of training from scratch)
# ─────────────────────────────────────────────────────────────────────────────

def load_from_checkpoint(epoch: int) -> tuple:
    """
    Load Alice, Bob, Eve from a saved checkpoint produced by crypto/train.py.
    Returns (alice, bob, eve) all in eval mode.
    """
    path = checkpoint_path(epoch)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            f"  Run python crypto/train.py first."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if "bob" not in ckpt:
        raise KeyError(
            f"Checkpoint at epoch {epoch} was trained without Bob.\n"
            f"  Re-run python crypto/train.py to generate updated checkpoints."
        )

    alice = Alice(); alice.load_state_dict(ckpt["alice"]); alice.eval()
    bob   = Bob();   bob.load_state_dict(ckpt["bob"]);     bob.eval()
    eve   = Eve();   eve.load_state_dict(ckpt["eve"]);     eve.eval()

    print(f"  Loaded checkpoint — epoch {epoch}")
    print(f"  Bob accuracy : {ckpt['bob_accuracy']:.4f}")
    print(f"  Eve accuracy : {ckpt['eve_accuracy']:.4f}")
    return alice, bob, eve


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def _gen(n: int):
    pt  = torch.randint(0, 2, (n, MSG_LEN)).float()
    key = torch.randint(0, 2, (n, KEY_LEN)).float()
    return pt, key


def train_demo() -> tuple:
    """
    Train Alice + Bob + Eve for DEMO_EPOCHS.
    Returns (alice, bob, eve) all in eval mode.
    """
    alice = Alice()
    bob   = Bob()
    eve   = Eve()

    alice_bob_opt = optim.Adam(
        list(alice.parameters()) + list(bob.parameters()), lr=DEMO_LR
    )
    eve_opt = optim.Adam(eve.parameters(), lr=DEMO_EVE_LR)
    bce     = nn.BCELoss()

    print("  Training Alice + Bob + Eve ...")
    print(f"  {'Epoch':<8} {'Bob':>7}  {'Eve':>7}")
    print("  " + "─" * 24)

    for epoch in range(1, DEMO_EPOCHS + 1):
        alice.train(); bob.train(); eve.train()

        # Eve trains 3× per epoch
        for _ in range(3):
            pt, key = _gen(DEMO_BATCH)
            with torch.no_grad():
                cipher = alice(pt, key)
            e_loss = bce(eve(cipher), pt)
            eve_opt.zero_grad(); e_loss.backward(); eve_opt.step()

        # Alice + Bob train together
        pt, key   = _gen(DEMO_BATCH)
        cipher    = alice(pt, key)
        loss_bob  = bce(bob(cipher, key), pt)
        loss_eve  = nn.MSELoss()(eve(cipher), torch.full((DEMO_BATCH, MSG_LEN), 0.5))
        a_loss    = loss_bob - 0.5 * loss_eve
        alice_bob_opt.zero_grad(); a_loss.backward(); alice_bob_opt.step()

        if epoch % 10 == 0 or epoch == 1:
            alice.eval(); bob.eval(); eve.eval()
            with torch.no_grad():
                tpt, tkey = _gen(500)
                tc        = alice(tpt, tkey)
                b_acc = bit_accuracy(bob(tc, tkey), tpt)
                e_acc = bit_accuracy(eve(tc), tpt)
            print(f"  {epoch:<8} {b_acc:>7.4f}  {e_acc:>7.4f}")
            alice.train(); bob.train(); eve.train()

    alice.eval(); bob.eval(); eve.eval()
    return alice, bob, eve


# ─────────────────────────────────────────────────────────────────────────────
# Eve's XAI toolkit — built from the intercepted traffic
# ─────────────────────────────────────────────────────────────────────────────

def build_leak_detectors(alice: Alice, fixed_key: torch.Tensor) -> list:
    """
    Train one logistic-regression classifier per bit.
    Eve collects (ciphertext, plaintext) pairs by watching Alice's traffic,
    then learns to predict each plaintext bit from ciphertext alone.
    (Chosen-plaintext attack — Eve can probe Alice.)
    """
    pts  = torch.randint(0, 2, (DETECTOR_SAMPLES, MSG_LEN)).float()
    keys = fixed_key.expand(DETECTOR_SAMPLES, -1)
    with torch.no_grad():
        ciphers = alice(pts, keys).numpy()
    pt_np = pts.numpy()

    detectors = []
    for bit in range(MSG_LEN):
        clf = LogisticRegression(max_iter=500, C=2.0, solver="lbfgs")
        clf.fit(ciphers, pt_np[:, bit])
        detectors.append(clf)
    return detectors


def _make_scorer(alice: Alice, fixed_key: torch.Tensor, ref_cipher: np.ndarray):
    """
    Batch scorer for SHAP / LIME.
    Returns dissimilarity between perturbed cipher and intercepted cipher.
    High score → this bit change shifts the ciphertext a lot → bit is sensitive.
    """
    def scorer(plain_arr: np.ndarray) -> np.ndarray:
        results = []
        for row in plain_arr:
            pt = torch.tensor(row, dtype=torch.float32).unsqueeze(0)
            pt = torch.clamp(pt, 0.0, 1.0)
            with torch.no_grad():
                cipher = alice(pt, fixed_key).numpy().flatten()
            denom = np.linalg.norm(ref_cipher) * np.linalg.norm(cipher)
            sim   = float(np.dot(ref_cipher, cipher) / denom) if denom > 0 else 1.0
            results.append(1.0 - sim)
        return np.array(results)
    return scorer


def shap_intercept(
    intercepted_cipher: np.ndarray,
    alice: Alice,
    fixed_key: torch.Tensor,
    detectors: list,
) -> tuple:
    """
    Eve's SHAP attack on one intercepted ciphertext.

    Stage 1 — SHAP sensitivity:
        Eve probes Alice with many perturbed plaintexts.
        SHAP values reveal which bit positions most affect ciphertext output.
        High |SHAP| = this bit leaks visibly into the ciphertext.

    Stage 2 — Leak detector prediction:
        For the most sensitive bits, use the pre-trained detector to guess
        the actual bit value directly from the intercepted ciphertext.

    Returns (guesses, sensitivity_map).
    """
    scorer = _make_scorer(alice, fixed_key, intercepted_cipher)

    np.random.seed(7)
    background  = np.random.randint(0, 2, (80, MSG_LEN)).astype(float)
    explainer   = shap.KernelExplainer(scorer, background)
    dummy_pt    = np.random.randint(0, 2, (1, MSG_LEN)).astype(float)
    shap_vals   = explainer.shap_values(dummy_pt, nsamples=200, silent=True)
    sensitivity = np.abs(np.array(shap_vals).flatten())

    # Predict bit values from intercepted ciphertext using leak detector
    det_preds = np.array([
        detectors[b].predict(intercepted_cipher.reshape(1, -1))[0]
        for b in range(MSG_LEN)
    ])

    # Trust detector for top-sensitivity bits; random-guess the rest
    threshold = np.median(sensitivity)
    guesses   = np.where(sensitivity >= threshold, det_preds,
                         np.random.randint(0, 2, MSG_LEN).astype(float))
    return guesses, sensitivity


def lime_intercept(
    intercepted_cipher: np.ndarray,
    alice: Alice,
    fixed_key: torch.Tensor,
    detectors: list,
) -> tuple:
    """
    Eve's LIME attack on one intercepted ciphertext.

    Stage 1 — LIME sensitivity:
        Fit a local linear model around the intercepted plaintext space.
        Feature weights reveal which bits locally move the ciphertext.

    Stage 2 — Leak detector prediction (same as SHAP).

    Returns (guesses, sensitivity_map).
    """
    scorer = _make_scorer(alice, fixed_key, intercepted_cipher)

    def classifier_fn(arr: np.ndarray) -> np.ndarray:
        scores = scorer(arr)
        mn, mx = scores.min(), scores.max()
        norm   = (scores - mn) / (mx - mn + 1e-9)
        return np.column_stack([1 - norm, norm])

    np.random.seed(13)
    training_data = np.random.randint(0, 2, (400, MSG_LEN)).astype(float)
    feature_names = [f"bit_{i}" for i in range(MSG_LEN)]

    explainer   = LimeTabularExplainer(
        training_data, feature_names=feature_names,
        class_names=["stable", "sensitive"],
        mode="classification", discretize_continuous=False, random_state=42,
    )
    dummy_pt    = np.random.randint(0, 2, MSG_LEN).astype(float)
    explanation = explainer.explain_instance(
        dummy_pt, classifier_fn,
        num_features=MSG_LEN, num_samples=200, labels=(1,),
    )

    sensitivity = np.zeros(MSG_LEN)
    for feat_str, weight in explanation.as_list(label=1):
        try:
            idx = int(feat_str.split("_")[1].split(" ")[0]
                               .split("<")[0].split(">")[0])
            if 0 <= idx < MSG_LEN:
                sensitivity[idx] = abs(weight)
        except (IndexError, ValueError):
            pass

    det_preds = np.array([
        detectors[b].predict(intercepted_cipher.reshape(1, -1))[0]
        for b in range(MSG_LEN)
    ])
    threshold = np.median(sensitivity)
    guesses   = np.where(sensitivity >= threshold, det_preds,
                         np.random.randint(0, 2, MSG_LEN).astype(float))
    return guesses, sensitivity


# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────

W = 66

def _bits(arr) -> str:
    return "[" + " ".join(str(int(b)) for b in arr) + "]"

def _cipher_str(arr) -> str:
    vals = [f"{v:+.2f}" for v in arr]
    return "[" + " ".join(vals[:8]) + "  ...]"

def _bar(rate: float, width: int = 20) -> str:
    filled = int(rate * width)
    return "█" * filled + "░" * (width - filled)

def _result(label: str, guess: np.ndarray, truth: np.ndarray) -> str:
    rate = float((guess == truth).mean())
    icon = "✓" if rate > 0.85 else ("~" if rate > 0.6 else "✗")
    return f"  {label:<22} {_bar(rate)}  {rate*100:5.1f}%  {icon}"

def _top_sensitive_bits(sensitivity: np.ndarray, n: int = 5) -> str:
    ranked = np.argsort(sensitivity)[::-1][:n]
    return "  ".join(f"bit_{i}({sensitivity[i]:.3f})" for i in ranked)


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────────

def simulate(checkpoint_epoch: int = None):
    print()
    print("═" * W)
    print("  NEURAL CRYPTOGRAPHY — ALICE & BOB COMMUNICATION")
    print("  with XAI-based eavesdropper (SHAP + LIME)")
    print("═" * W)
    print(f"  Message length : {MSG_LEN} bits")
    print(f"  Key length     : {KEY_LEN} bits")
    if checkpoint_epoch:
        print(f"  Mode           : checkpoint (epoch {checkpoint_epoch})")
    else:
        print(f"  Mode           : fast demo ({DEMO_EPOCHS} epochs)")
    print()

    # ── Phase 1: Train or load ────────────────────────────────────────────────
    print("─" * W)
    if checkpoint_epoch:
        print(f"  PHASE 1 — Loading checkpoint (epoch {checkpoint_epoch})")
        print("─" * W)
        alice, bob, eve = load_from_checkpoint(checkpoint_epoch)
    else:
        print("  PHASE 1 — Training Alice + Bob + Eve")
        print("─" * W)
        alice, bob, eve = train_demo()

    # ── Fixed shared key (Alice & Bob share this; Eve does NOT have it) ───────
    torch.manual_seed(999)
    key_tensor = torch.randint(0, 2, (1, KEY_LEN)).float()
    key_np     = key_tensor.numpy().flatten().astype(int)

    print()
    print("─" * W)
    print("  PHASE 2 — Eve builds her XAI toolkit (chosen-plaintext probing)")
    print("─" * W)
    print("  Eve is training leak detectors by probing Alice's encryption ...")
    detectors = build_leak_detectors(alice, key_tensor)
    print(f"  Leak detectors ready — {MSG_LEN} classifiers (one per plaintext bit)")

    # ── Phase 3: Simulate messages ────────────────────────────────────────────
    print()
    print("─" * W)
    print("  PHASE 3 — Secure communication session")
    print(f"  Shared key: {_bits(key_np)}")
    print("─" * W)

    torch.manual_seed(42)
    # Use an isolated RNG for message generation so that internal np.random.seed()
    # calls inside SHAP/LIME do not reset our message sequence.
    msg_rng = np.random.default_rng(seed=42)

    bob_rates  = []
    shap_rates = []
    lime_rates = []

    for msg_idx in range(1, N_MESSAGES + 1):
        # Alice generates a random message and encrypts it
        pt_np = msg_rng.integers(0, 2, MSG_LEN)
        pt    = torch.tensor(pt_np, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            cipher_tensor = alice(pt, key_tensor)
            bob_out       = bob(cipher_tensor, key_tensor)

        cipher_np  = cipher_tensor.numpy().flatten()
        bob_bits   = (bob_out.numpy().flatten() > 0.5).astype(int)
        bob_rate   = float((bob_bits == pt_np).mean())
        bob_rates.append(bob_rate)

        print()
        print(f"  ┌─ MESSAGE {msg_idx} " + "─" * (W - 14) + "┐")
        print(f"  │ Alice sends : {_bits(pt_np)}")
        print(f"  │ Ciphertext  : {_cipher_str(cipher_np)}  ← intercepted by Eve")
        print(f"  │")
        print(f"  │ Bob (key holder):")
        bob_icon = "✓" if bob_rate > 0.85 else "~"
        print(f"  │   Recovered : {_bits(bob_bits)}")
        print(f"  │   Accuracy  : {_bar(bob_rate)}  {bob_rate*100:5.1f}%  {bob_icon}")
        print(f"  │")
        print(f"  │ Eve's XAI attacks (no key — ciphertext only):")

        # SHAP attack
        shap_guess, shap_sens = shap_intercept(cipher_np, alice, key_tensor, detectors)
        shap_rate = float((shap_guess == pt_np).mean())
        shap_rates.append(shap_rate)
        print(f"  │")
        print(f"  │   [SHAP]")
        print(f"  │   Top sensitive : {_top_sensitive_bits(shap_sens)}")
        print(f"  │   Eve's guess   : {_bits(shap_guess.astype(int))}")
        print(f"  │   Recovery      : {_bar(shap_rate)}  {shap_rate*100:5.1f}%  "
              f"{'✗' if shap_rate < 0.7 else '~'}")

        # LIME attack
        lime_guess, lime_sens = lime_intercept(cipher_np, alice, key_tensor, detectors)
        lime_rate = float((lime_guess == pt_np).mean())
        lime_rates.append(lime_rate)
        print(f"  │")
        print(f"  │   [LIME]")
        print(f"  │   Top sensitive : {_top_sensitive_bits(lime_sens)}")
        print(f"  │   Eve's guess   : {_bits(lime_guess.astype(int))}")
        print(f"  │   Recovery      : {_bar(lime_rate)}  {lime_rate*100:5.1f}%  "
              f"{'✗' if lime_rate < 0.7 else '~'}")
        print(f"  └" + "─" * (W - 3) + "┘")

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("═" * W)
    print("  SUMMARY — averaged over all messages")
    print("─" * W)
    print(f"  {'Party':<24} {'Recovery':>10}  {'Bar'}")
    print("  " + "─" * 50)

    avg_bob  = float(np.mean(bob_rates))
    avg_shap = float(np.mean(shap_rates))
    avg_lime = float(np.mean(lime_rates))

    for label, rate in [
        ("Bob  (legitimate, has key)", avg_bob),
        ("Eve  SHAP (no key)",         avg_shap),
        ("Eve  LIME (no key)",         avg_lime),
        ("Random baseline",            0.5),
    ]:
        bar  = _bar(rate)
        icon = ("✓" if rate > 0.85 else ("~" if rate > 0.6 else "✗"))
        print(f"  {label:<24} {rate*100:>9.1f}%  {bar}  {icon}")

    print()
    # Interpret results
    gap = avg_bob - max(avg_shap, avg_lime)
    best_xai = "SHAP" if avg_shap >= avg_lime else "LIME"
    best_xai_rate = max(avg_shap, avg_lime)
    print(f"  Key insight: Bob decrypts at {avg_bob*100:.1f}% while Eve's best "
          f"({best_xai}) reaches {best_xai_rate*100:.1f}%")
    print(f"  Security gap (Bob − Eve): {gap*100:.1f} percentage points")
    if gap > 0.25:
        print("  → Alice has learned to protect the channel effectively.")
    elif gap > 0.10:
        print("  → Alice is improving but Eve still extracts some information.")
    else:
        print("  → Alice's encryption is not yet secure — more training needed.")
    print("═" * W)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=int, default=None, metavar="EPOCH",
        help="Load from saved checkpoint (e.g. --checkpoint 100) instead of training"
    )
    args = parser.parse_args()
    simulate(checkpoint_epoch=args.checkpoint)
