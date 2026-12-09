"""End-to-end training, evaluation, and plotting pipeline for Dst forecasting."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import prepare_datasets
from src.evaluation import run_all_evaluations
from src.models import train_or_load_all_models
from src.plotting import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dst multi-horizon forecasting pipeline.")
    parser.add_argument(
        "--use-cached-rf",
        action="store_true",
        help="Reuse cached RF models and tuning/importance/ablation tables if already generated.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    print("[1/4] Preparing leak-free datasets & EDA summaries...", flush=True)
    t0 = time.perf_counter()
    prepared = prepare_datasets(save_tables=True)
    print(f"  Done in {time.perf_counter() - t0:.2f}s | Features: {len(prepared.feature_cols)} | "
          f"Train={len(prepared.X_scaled['train']):,}, Val={len(prepared.X_scaled['val']):,}, Test={len(prepared.X_scaled['test']):,}", flush=True)

    print("[2/4] Computing VIF, training LR, tuning & training RF, interpretability & ablation...", flush=True)
    t0 = time.perf_counter()
    models_bundle = train_or_load_all_models(prepared, use_cached_rf=args.use_cached_rf, save=True)
    print(f"  Done in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[3/4] Running Global, Storm-Only, Stratified, Block Bootstrap CI, and 2024 Case Study evaluations...", flush=True)
    t0 = time.perf_counter()
    eval_bundle = run_all_evaluations(prepared, models_bundle, save=True)
    print(f"  Done in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[4/4] Generating 8 300-DPI figures...", flush=True)
    t0 = time.perf_counter()
    fig_paths = generate_all_figures(prepared, models_bundle, eval_bundle)
    print(f"  Done in {time.perf_counter() - t0:.2f}s | Figures saved: {len(fig_paths)}", flush=True)

    total_sec = time.perf_counter() - t_start
    print(f"\n=== PIPELINE COMPLETE in {total_sec:.2f}s ===")
    print("\nGlobal Test Metrics (2024-2025):")
    print(eval_bundle.global_test.to_string(index=False))
    print("\nStorm-Only Test Metrics (2024-2025):")
    print(eval_bundle.storm_only_test.to_string(index=False))


if __name__ == "__main__":
    main()
