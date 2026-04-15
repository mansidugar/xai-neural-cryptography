# ─── main.py ──────────────────────────────────────────────────────────────────
# Run: python main.py
# Or run each step individually:
#   python crypto/train.py
#   python xai/run_xai.py
#   python evaluation/run_evaluation.py
#   python simulate.py

def main():
    print("\n" + "═" * 60)
    print("  XAI AS EVE — NEURAL CRYPTOGRAPHY + XAI")
    print("═" * 60)
    print("""
  [1] Train Alice, Bob & Eve   →  python crypto/train.py
  [2] Run XAI attacks          →  python xai/run_xai.py
  [3] Evaluate & charts        →  python evaluation/run_evaluation.py
  [4] Simulate communication   →  python simulate.py
""")
    choice = input("  Choice [1-4] or (f)ull pipeline: ").strip().lower()

    if choice in ("f", "full"):
        from crypto.train              import train
        from xai.run_xai               import main as xai_main
        from evaluation.run_evaluation import main as eval_main
        train()
        xai_main()
        eval_main()
        print("\n  Done — check outputs/")

    elif choice == "1":
        from crypto.train import train
        train()

    elif choice == "2":
        from xai.run_xai import main as xai_main
        xai_main()

    elif choice == "3":
        from evaluation.run_evaluation import main as eval_main
        eval_main()

    elif choice == "4":
        from simulate import simulate
        simulate()

    else:
        print("\n  Start with:  python crypto/train.py\n")


if __name__ == "__main__":
    main()
