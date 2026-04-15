# ─── crypto/train.py ──────────────────────────────────────────────────────────
# Adversarial training: Alice + Bob vs Eve.
#
# Alice tries to produce ciphertext that:
#   (a) Bob can correctly decrypt    — cooperative goal
#   (b) Eve cannot crack             — adversarial goal
#
# Bob trains to decrypt Alice's ciphertexts.
# Eve trains to crack Alice's ciphertexts without the key.
#
# WHY THIS PRODUCES INTERESTING XAI RESULTS:
#   Early epochs: Alice is weak, ciphertext leaks plaintext patterns
#                 → SHAP/LIME can recover bits well above 50%
#   Late epochs:  Alice learned to fool Eve (and XAI) while helping Bob
#                 → Eve + XAI attackers drop toward 50%, Bob stays high
#
# Run: python crypto/train.py

import os, sys, json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
import torch.optim as optim
from config import (
    MSG_LEN, KEY_LEN, EPOCHS, BATCH_SIZE,
    LEARNING_RATE, EVE_LEARNING_RATE,
    CHECKPOINT_EPOCHS, CHECKPOINTS_DIR, checkpoint_path,
)
from crypto.networks import Alice, Bob, Eve, bit_accuracy


def generate_batch(batch_size: int = BATCH_SIZE):
    """Random binary messages and keys."""
    plaintext = torch.randint(0, 2, (batch_size, MSG_LEN)).float()
    key       = torch.randint(0, 2, (batch_size, KEY_LEN)).float()
    return plaintext, key


def train():
    print("=" * 62)
    print("  NEURAL CRYPTOGRAPHY — ALICE + BOB vs EVE TRAINING")
    print("=" * 62)
    print(f"\n  Message length : {MSG_LEN} bits")
    print(f"  Key length     : {KEY_LEN} bits")
    print(f"  Epochs         : {EPOCHS}")
    print(f"  Checkpoints at : {CHECKPOINT_EPOCHS}\n")

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    alice = Alice()
    bob   = Bob()
    eve   = Eve()

    # Alice and Bob share an optimizer — they cooperate
    alice_bob_opt = optim.Adam(
        list(alice.parameters()) + list(bob.parameters()),
        lr=LEARNING_RATE,
    )
    eve_opt           = optim.Adam(eve.parameters(), lr=EVE_LEARNING_RATE)
    reconstruction_loss = nn.BCELoss()

    history = {
        "epoch":        [],
        "bob_accuracy": [],
        "eve_accuracy": [],
        "alice_loss":   [],
        "eve_loss":     [],
    }

    print(f"  {'Epoch':<8} {'Bob Acc':>9}  {'Eve Acc':>9}  {'Alice Loss':>12}  {'Eve Loss':>10}")
    print("  " + "─" * 54)

    for epoch in range(1, EPOCHS + 1):

        alice.train()
        bob.train()
        eve.train()

        # ── Step 1: Train Eve to crack Alice ──────────────────────────────
        # Eve only sees the ciphertext — no key.
        # Train her 3x per epoch so she's a strong adversary for Alice.
        for _ in range(3):
            pt, key = generate_batch()
            with torch.no_grad():
                cipher = alice(pt, key)
            eve_guess = eve(cipher)
            e_loss    = reconstruction_loss(eve_guess, pt)
            eve_opt.zero_grad()
            e_loss.backward()
            eve_opt.step()

        # ── Step 2: Train Alice + Bob cooperatively ────────────────────────
        # Alice encrypts. Bob decrypts with the key. Eve tries without.
        #
        # Alice's dual objective:
        #   loss_bob = BCE(Bob(cipher, key), plaintext)   ← help Bob succeed
        #   loss_eve = MSE(Eve(cipher), 0.5)              ← confuse Eve
        #   total    = loss_bob - 0.5 * loss_eve
        #
        # Subtracting the confusion loss means: the more confused Eve is,
        # the lower Alice's total loss → Alice learns to encrypt securely.
        pt, key   = generate_batch()
        cipher    = alice(pt, key)
        bob_guess = bob(cipher, key)
        eve_guess = eve(cipher)

        loss_bob  = reconstruction_loss(bob_guess, pt)
        loss_eve  = nn.MSELoss()(eve_guess, torch.full_like(eve_guess, 0.5))
        a_loss    = loss_bob - 0.5 * loss_eve

        alice_bob_opt.zero_grad()
        a_loss.backward()
        alice_bob_opt.step()

        # ── Evaluate ──────────────────────────────────────────────────────
        alice.eval()
        bob.eval()
        eve.eval()
        with torch.no_grad():
            test_pt, test_key = generate_batch(1000)
            test_cipher       = alice(test_pt, test_key)
            test_bob_out      = bob(test_cipher, test_key)
            test_eve_out      = eve(test_cipher)
            bob_acc           = bit_accuracy(test_bob_out, test_pt)
            eve_acc           = bit_accuracy(test_eve_out, test_pt)

        history["epoch"].append(epoch)
        history["bob_accuracy"].append(round(bob_acc, 4))
        history["eve_accuracy"].append(round(eve_acc, 4))
        history["alice_loss"].append(round(a_loss.item(), 4))
        history["eve_loss"].append(round(e_loss.item(), 4))

        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:<8} {bob_acc:>9.4f}  {eve_acc:>9.4f}  "
                  f"{a_loss.item():>12.4f}  {e_loss.item():>10.4f}")

        # ── Save checkpoint ───────────────────────────────────────────────
        if epoch in CHECKPOINT_EPOCHS:
            path = checkpoint_path(epoch)
            torch.save({
                "epoch":        epoch,
                "alice":        alice.state_dict(),
                "bob":          bob.state_dict(),
                "eve":          eve.state_dict(),
                "bob_accuracy": bob_acc,
                "eve_accuracy": eve_acc,
            }, path)
            print(f"\n  ✓ Checkpoint saved → {path}  "
                  f"[Bob={bob_acc:.3f}  Eve={eve_acc:.3f}]\n")

    # Save history
    hist_path = os.path.join(CHECKPOINTS_DIR, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 62)
    print(f"  Training complete — {len(CHECKPOINT_EPOCHS)} checkpoints saved")
    print("=" * 62)


if __name__ == "__main__":
    train()
