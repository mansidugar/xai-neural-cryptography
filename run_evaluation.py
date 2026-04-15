# ─── evaluation/run_evaluation.py ─────────────────────────────────────────────
# Load results, build comparison table, generate charts + report.
# Run: python evaluation/run_evaluation.py

import os, sys, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.benchmark import (
    load_training_history, load_xai_results,
    build_comparison_table, print_comparison_table,
)
from evaluation.reporter import (
    plot_recovery_over_time, plot_bar_comparison,
    plot_sensitivity_heatmap, plot_leakage_over_time,
    save_final_report,
)
from config import OUTPUT_DIR


def main():
    print("=" * 56)
    print("  EVALUATION — GENERATING CHARTS & REPORT")
    print("=" * 56)

    history     = load_training_history()
    xai_results = load_xai_results()

    if not history:
        return
    if not xai_results:
        return

    table = build_comparison_table(history, xai_results)
    print_comparison_table(table)

    print("\n  Generating charts...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plot_recovery_over_time(table)
    plot_bar_comparison(table)
    plot_sensitivity_heatmap(xai_results)
    plot_leakage_over_time(xai_results)
    save_final_report(table, xai_results)

    raw = os.path.join(OUTPUT_DIR, "results.json")
    with open(raw, "w") as f:
        json.dump(table, f, indent=2)

    print(f"\n{'='*56}")
    print(f"  Done — check the outputs/ folder")
    print("=" * 56)


if __name__ == "__main__":
    main()
