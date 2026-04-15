# ─── config.py ────────────────────────────────────────────────────────────────
import os

MSG_LEN           = 16       # plaintext bits
KEY_LEN           = 16       # key bits
HIDDEN_SIZE       = 128      # neurons per layer

EPOCHS            = 100      # total training epochs (~10 min on CPU)
BATCH_SIZE        = 512
LEARNING_RATE     = 0.001
EVE_LEARNING_RATE = 0.002    # Eve trains faster — she has the harder job

# Save snapshots at these epochs for attack comparison
CHECKPOINT_EPOCHS = [1, 5, 15, 30, 60, 100]

# XAI settings
LIME_NUM_SAMPLES  = 300      # perturbations per LIME call
SHAP_MAX_EVALS    = 400      # evaluations per SHAP call
LEAK_DETECTOR_SAMPLES = 3000 # samples to train the leak detector on

NUM_TEST_MESSAGES = 20       # messages to run attacks on per checkpoint

CHECKPOINTS_DIR   = "checkpoints"
RESULTS_DIR       = "results"
OUTPUT_DIR        = "outputs"

def checkpoint_path(epoch: int) -> str:
    return os.path.join(CHECKPOINTS_DIR, f"epoch_{epoch:03d}.pt")
