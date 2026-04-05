"""Run Optuna tuning on cached data."""

import sys
import argparse

from loguru import logger

from nsn.pipeline import _load_cached_data
from nsn.tuner import run_tuning


def main():
    parser = argparse.ArgumentParser(description="Optuna tuning for NSN")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    args = parser.parse_args()

    # Configure loguru to be quiet during loading
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}", level="INFO")

    data = _load_cached_data()
    if "ohlcv" not in data:
        logger.error("No cached OHLCV data. Run the pipeline first.")
        return

    results = run_tuning(data, n_trials=args.trials, train_ratio=args.train_ratio)

    # Print the config to copy-paste
    print("\n# Best StrategyConfig params:")
    bp = results["best_params"]
    print(f"tb_take_profit = {bp.get('tb_take_profit', 0.04):.4f}")
    print(f"tb_stop_loss = {bp.get('tb_stop_loss', 0.03):.4f}")
    print(f"tb_max_hold_periods = {bp.get('tb_max_hold_periods', 6)}")
    print(f"max_positions = {bp.get('max_positions', 5)}")
    print(f"trailing_stop_pct = {bp.get('trailing_stop_pct', 0.10):.4f}")


if __name__ == "__main__":
    main()
