# ─── crypto/networks.py ───────────────────────────────────────────────────────
# Alice:  encryptor   — plaintext + key → ciphertext
# Bob:    decryptor   — ciphertext + key → recovered plaintext (legitimate)
# Eve:    attacker    — ciphertext only → guessed plaintext (no key)
#
# Alice + Bob cooperate: Alice encrypts so Bob can decrypt, but Eve cannot.
# This is the Abadi & Andersen (2016) neural cryptography setup.

import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MSG_LEN, KEY_LEN, HIDDEN_SIZE


class Alice(nn.Module):
    """
    Alice — the ENCRYPTOR.
    Takes plaintext + key, produces ciphertext.
    Trained adversarially to fool Eve.
    Never told how to encrypt — invents her own strategy.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MSG_LEN + KEY_LEN, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, MSG_LEN),
            nn.Tanh()   # ciphertext values in [-1, 1]
        )

    def forward(self, plaintext: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([plaintext, key], dim=1))


class Bob(nn.Module):
    """
    Bob — the DECRYPTOR (legitimate receiver).
    Takes ciphertext + key, recovers original plaintext.
    Trained cooperatively with Alice: they share a goal of successful
    communication that Eve cannot eavesdrop on.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MSG_LEN + KEY_LEN, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, MSG_LEN),
            nn.Sigmoid()    # output in [0, 1] — bit probability
        )

    def forward(self, ciphertext: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ciphertext, key], dim=1))


class Eve(nn.Module):
    """
    Eve — NEURAL NETWORK ATTACKER.
    Sees ciphertext only (no key).
    Tries to reconstruct the original plaintext.
    Compared against SHAP and LIME as the baseline attacker.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MSG_LEN, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, MSG_LEN),
            nn.Sigmoid()    # output in [0, 1] — bit probability
        )

    def forward(self, ciphertext: torch.Tensor) -> torch.Tensor:
        return self.net(ciphertext)


def bit_accuracy(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of bits correctly recovered. 0.5 = random, 1.0 = perfect."""
    return ((predicted > 0.5).float() == target).float().mean().item()
