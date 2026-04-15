# ─── xai/blackbox.py ──────────────────────────────────────────────────────────
# Wraps Alice as a black-box scorer for SHAP and LIME.
#
# SCORER DESIGN — ciphertext sensitivity:
#
#   For each perturbed plaintext SHAP/LIME passes in:
#     1. Encrypt it with Alice → perturbed ciphertext
#     2. Score = cosine similarity between original and perturbed ciphertext
#
#   High score (near 1.0) = ciphertext barely changed = bit is well hidden
#   Low score  (near 0.0) = ciphertext changed a lot  = bit is LEAKING
#
#   When SHAP flips bit 3 and the score drops sharply → bit 3 matters
#   → SHAP assigns a large Shapley value to bit 3
#   → Recovery rate goes well above 50%
#
# The leak detector is still used as ground truth for the results table
# but NOT as the scorer — that was causing flat SHAP output.

import os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from crypto.networks import Alice
from config import MSG_LEN, KEY_LEN, LEAK_DETECTOR_SAMPLES, checkpoint_path

_alice_cache    = {}
_key_cache      = {}
_ref_cache      = {}      # reference ciphertexts per epoch
_detector_cache = {}


def load_alice(epoch: int) -> Alice:
    if epoch in _alice_cache:
        return _alice_cache[epoch]
    path = checkpoint_path(epoch)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            f"  Run crypto/train.py first."
        )
    ckpt  = torch.load(path, map_location="cpu")
    alice = Alice()
    alice.load_state_dict(ckpt["alice"])
    alice.eval()
    _alice_cache[epoch] = alice
    return alice


def get_fixed_key(epoch: int) -> torch.Tensor:
    """Same key for all XAI calls at this epoch."""
    if epoch not in _key_cache:
        torch.manual_seed(epoch * 17)
        _key_cache[epoch] = torch.randint(0, 2, (1, KEY_LEN)).float()
    return _key_cache[epoch]


def get_reference_ciphertext(plaintext: np.ndarray, epoch: int) -> np.ndarray:
    """Encrypt the original plaintext and cache the result."""
    key = (tuple(plaintext.tolist()), epoch)
    if key not in _ref_cache:
        alice   = load_alice(epoch)
        fixed_key = get_fixed_key(epoch)
        pt      = torch.tensor(plaintext, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            cipher = alice(pt, fixed_key).numpy().flatten()
        _ref_cache[key] = cipher
    return _ref_cache[key]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return float(np.dot(a, b) / denom)


def make_batch_scorer(epoch: int, reference_plaintext: np.ndarray = None):
    """
    Returns a batch scoring function for SHAP/LIME.

    Score = how DIFFERENT the perturbed ciphertext is from the reference.
    We invert similarity so that:
      - Bits that change the ciphertext a lot → HIGH score → SHAP notices them
      - Bits that change nothing              → LOW score  → SHAP ignores them

    This gives SHAP real variation to work with and pushes recovery above 50%.
    """
    alice     = load_alice(epoch)
    fixed_key = get_fixed_key(epoch)

    def batch_scorer(plaintext_array: np.ndarray) -> np.ndarray:
        results = []
        for row in plaintext_array:
            pt = torch.tensor(row, dtype=torch.float32).unsqueeze(0)
            pt = torch.clamp(pt, 0.0, 1.0)
            with torch.no_grad():
                cipher = alice(pt, fixed_key).numpy().flatten()

            if reference_plaintext is not None:
                ref_cipher = get_reference_ciphertext(reference_plaintext, epoch)
                # Score = dissimilarity (1 - cosine similarity)
                # High score = ciphertext changed a lot = bit is leaking
                score = 1.0 - cosine_similarity(cipher, ref_cipher)
            else:
                # Fallback: use variance of ciphertext as proxy
                score = float(np.var(cipher))

            results.append(score)
        return np.array(results)

    return batch_scorer


# ── Leak detector — ground truth only, not used as scorer ─────────────────────

def build_leak_detector(epoch: int) -> dict:
    """
    Train a logistic regression to predict each plaintext bit from ciphertext.
    Used ONLY for the results table as ground truth — not as the XAI scorer.

    accuracy[i] > 0.5 means bit i is leaking.
    """
    if epoch in _detector_cache:
        return _detector_cache[epoch]

    alice     = load_alice(epoch)
    fixed_key = get_fixed_key(epoch)

    print(f"  [Detector] Building for epoch {epoch}...")

    np.random.seed(42 + epoch)
    torch.manual_seed(42 + epoch)
    n    = LEAK_DETECTOR_SAMPLES
    pts  = torch.randint(0, 2, (n, MSG_LEN)).float()
    keys = fixed_key.expand(n, -1)

    with torch.no_grad():
        ciphers = alice(pts, keys).numpy()

    pt_np      = pts.numpy()
    detectors  = []
    accuracies = []

    for bit in range(MSG_LEN):
        clf = LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs")
        clf.fit(ciphers, pt_np[:, bit])
        acc = clf.score(ciphers, pt_np[:, bit])
        detectors.append(clf)
        accuracies.append(acc)

    result = {"detectors": detectors, "accuracies": np.array(accuracies)}
    _detector_cache[epoch] = result

    avg      = np.mean(accuracies)
    leaking  = int(np.sum(np.array(accuracies) > 0.60))
    print(f"  [Detector] Epoch {epoch}: avg={avg:.4f}  leaking={leaking}/{MSG_LEN}")
    return result


def get_detector_accuracies(epoch: int) -> np.ndarray:
    return build_leak_detector(epoch)["accuracies"]
