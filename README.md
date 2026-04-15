# XAI as Eve — Neural Cryptography + XAI Cryptanalysis

Compares three attackers against Alice's neural encryption:
- **Neural Eve** — learns to crack ciphertext through adversarial training
- **SHAP** — uses Shapley values to find which plaintext bits are leaking
- **LIME** — uses sensitivity analysis to map which bits are exposed

---

## Setup

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install torch==2.1.0 numpy==1.26.0 matplotlib==3.8.0 shap==0.44.0 lime==0.2.0.1 scikit-learn==1.4.0
```

## Running

```bash
# Step 1 — train Alice and Eve (~10 min)
python crypto/train.py

# Step 2 — run SHAP and LIME attacks
python xai/run_xai.py

# Step 3 — generate charts and report
python evaluation/run_evaluation.py
```

## Outputs

```
outputs/
  final_report.txt         written summary
  recovery_over_time.png   main result chart
  bar_comparison.png       per-checkpoint bars
  sensitivity_heatmap.png  which bits are most vulnerable
  leakage_over_time.png    leakage score curves (dual scale)
```

## Why SHAP/LIME get above 50%

The XAI methods use a **leak detector** as their scoring function.
A logistic regression is trained to predict each plaintext bit from
Alice's ciphertext. SHAP/LIME probe this scorer — if Alice is leaking
information early in training, the scorer gives strong signals and
recovery goes well above 50%.

## Adjusting speed

In `config.py`:
```python
EPOCHS            = 50     # reduce for faster testing
NUM_TEST_MESSAGES = 5      # reduce for faster XAI runs
LIME_NUM_SAMPLES  = 100    # reduce for faster LIME
SHAP_MAX_EVALS    = 150    # reduce for faster SHAP
```
