"""ML model: LightGBM classifier for buy/sell/hold signals."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import TimeSeriesSplit

from nsn.config import PROCESSED_DIR
from nsn.validation import check_labels_sanity

# Columns to exclude from features
META_COLS = {
    "timestamp", "date", "token_address", "chain", "symbol",
    "label", "forward_return", "barrier_hit",
    "open", "high", "low", "close", "volume",  # raw OHLCV not features
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return columns suitable for ML training."""
    return [
        c for c in df.columns
        if c not in META_COLS and df[c].dtype in ("float64", "float32", "int64", "int32")
    ]


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.15,
    embargo_periods: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test by time with an embargo gap.

    The embargo drops rows between splits to prevent Triple Barrier
    label leakage (labels near the boundary look forward into the next split).

    Args:
        df: Feature DataFrame with 'timestamp', 'token_address', 'label'.
        train_ratio: Fraction for training (default 0.6).
        val_ratio: Fraction for validation / Optuna tuning (default 0.15).
        embargo_periods: Rows to drop between each split to prevent leakage.
            Should be >= tb_max_hold_periods from config (default auto-detected).

    Returns:
        (train_df, val_df, test_df)
    """
    train_parts, val_parts, test_parts = [], [], []

    for _, group in df.groupby("token_address"):
        group = group.sort_values("timestamp")
        labeled = group[group["label"].notna() & group["forward_return"].notna()]
        n = len(labeled)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        # Apply embargo: drop rows near split boundaries
        emb = embargo_periods
        train_parts.append(labeled.iloc[: train_end - emb])
        val_parts.append(labeled.iloc[train_end + emb : val_end - emb])
        test_parts.append(labeled.iloc[val_end + emb :])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    logger.info(
        f"Temporal split (with {embargo_periods}-row embargo): "
        f"train={len(train_df)} → {train_df['timestamp'].max()}, "
        f"val={len(val_df)} ({val_df['timestamp'].min()} → {val_df['timestamp'].max()}), "
        f"test={len(test_df)} ({test_df['timestamp'].min()} →)"
    )

    return train_df, val_df, test_df


# Keep backward-compatible 2-way split for simple usage
def temporal_train_test_split(
    df: pd.DataFrame, train_ratio: float = 0.7, embargo_periods: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test by time with optional embargo."""
    train_parts, test_parts = [], []

    for _, group in df.groupby("token_address"):
        group = group.sort_values("timestamp")
        labeled = group[group["label"].notna() & group["forward_return"].notna()]
        n = len(labeled)
        split_idx = int(n * train_ratio)
        emb = embargo_periods

        train_parts.append(labeled.iloc[: split_idx - emb])
        test_parts.append(labeled.iloc[split_idx + emb :])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    train_end = train_df["timestamp"].max()
    test_start = test_df["timestamp"].min()

    logger.info(
        f"Temporal split: train={len(train_df)} (→ {train_end}), "
        f"test={len(test_df)} ({test_start} →), embargo={emb}"
    )

    return train_df, test_df


class SmartMoneyModel:
    """LightGBM-based buy/sell/hold classifier."""

    def __init__(self, params: dict | None = None):
        self.params = params or {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.0193,
            "num_leaves": 52,
            "max_depth": 6,
            "min_child_samples": 64,
            "subsample": 0.784,
            "colsample_bytree": 0.7345,
            "reg_alpha": 0.0535,
            "reg_lambda": 0.0069,
            "verbose": -1,
            "n_jobs": -1,
            "seed": 42,
        }
        self.model: lgb.Booster | None = None
        self.feature_cols: list[str] = []
        self.label_map = {-1: 0, 0: 1, 1: 2}  # sell=0, hold=1, buy=2
        self.inv_label_map = {v: k for k, v in self.label_map.items()}

    def _prepare_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Extract features and mapped labels from DataFrame."""
        mask = df["label"].notna() & df["forward_return"].notna()
        clean = df[mask].copy()

        if not self.feature_cols:
            self.feature_cols = get_feature_columns(clean)
        X = clean[self.feature_cols].copy()
        y = clean["label"].map(self.label_map)

        X = X.fillna(X.median())
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        return X, y

    def train(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        num_boost_round: int = 300,
        early_stopping_rounds: int = 30,
    ) -> dict:
        """Train with walk-forward (TimeSeriesSplit) cross-validation.

        Pass only the training split here. Use evaluate() on val/test splits.
        """
        logger.info("=" * 60)
        logger.info("MODEL TRAINING")
        logger.info("=" * 60)

        X, y = self._prepare_data(df)
        logger.info(f"Training data: {X.shape[0]} rows, {X.shape[1]} features")

        check_labels_sanity(y.map(self.inv_label_map), label="training_labels")

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            train_ds = lgb.Dataset(X_train, label=y_train)
            val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)

            callbacks = [
                lgb.log_evaluation(period=0),
                lgb.early_stopping(stopping_rounds=early_stopping_rounds),
            ]

            booster = lgb.train(
                self.params,
                train_ds,
                num_boost_round=num_boost_round,
                valid_sets=[val_ds],
                callbacks=callbacks,
            )

            preds = booster.predict(X_val).argmax(axis=1)
            acc = accuracy_score(y_val, preds)
            fold_metrics.append({"fold": fold, "accuracy": acc, "val_size": len(y_val)})
            logger.info(f"  Fold {fold}: accuracy={acc:.3f} (val_size={len(y_val)})")

        # Train final model on all provided data
        logger.info("Training final model on full training set")
        full_ds = lgb.Dataset(X, label=y)
        self.model = lgb.train(
            self.params,
            full_ds,
            num_boost_round=num_boost_round,
        )

        importance = pd.DataFrame({
            "feature": self.feature_cols,
            "importance": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False)

        results = {
            "fold_metrics": fold_metrics,
            "mean_accuracy": np.mean([m["accuracy"] for m in fold_metrics]),
            "feature_importance": importance,
            "n_features": len(self.feature_cols),
            "n_samples": len(X),
        }

        logger.info(f"  Mean CV accuracy: {results['mean_accuracy']:.3f}")
        logger.info(f"  Top 10 features:")
        for _, row in importance.head(10).iterrows():
            logger.info(f"    {row['feature']}: {row['importance']:.1f}")

        model_path = PROCESSED_DIR / "model.txt"
        self.model.save_model(str(model_path))
        importance.to_parquet(PROCESSED_DIR / "feature_importance.parquet", index=False)
        logger.info(f"  Model saved to {model_path}")

        return results

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions on new data."""
        if self.model is None:
            raise RuntimeError("Model not trained — call train() first")

        X = df[self.feature_cols].copy()
        X = X.fillna(X.median()).replace([np.inf, -np.inf], np.nan).fillna(0)

        probs = self.model.predict(X)
        preds = probs.argmax(axis=1)

        result = df[["timestamp", "token_address", "chain", "symbol", "close"]].copy()
        result["pred_label"] = pd.Series(preds, index=df.index).map(self.inv_label_map)
        result["prob_sell"] = probs[:, 0]
        result["prob_hold"] = probs[:, 1]
        result["prob_buy"] = probs[:, 2]
        result["confidence"] = probs.max(axis=1)

        return result

    def load(self, path: str | Path | None = None):
        """Load a saved model."""
        path = path or PROCESSED_DIR / "model.txt"
        self.model = lgb.Booster(model_file=str(path))
        self.feature_cols = self.model.feature_name()
        logger.info(f"Loaded model from {path} ({len(self.feature_cols)} features)")

    def evaluate(self, df: pd.DataFrame) -> dict:
        """Evaluate model on labeled data and return full classification report."""
        if self.model is None:
            raise RuntimeError("Model not trained")

        X, y_true = self._prepare_data(df)
        probs = self.model.predict(X)
        y_pred = probs.argmax(axis=1)

        acc = accuracy_score(y_true, y_pred)

        all_names = {0: "sell", 1: "hold", 2: "buy"}
        present = sorted(y_true.unique())
        target_names = [all_names[c] for c in present]

        report = classification_report(
            y_true, y_pred,
            labels=present,
            target_names=target_names,
            output_dict=True,
        )
        report["accuracy"] = acc

        logger.info("Evaluation report:")
        logger.info(
            classification_report(
                y_true, y_pred, labels=present, target_names=target_names
            )
        )

        return report
