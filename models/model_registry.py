"""
Model Registry -- Persistent Training Memory
=============================================
Tracks which models have been trained, on which symbols, and for
which date ranges. This allows the system to:

    1. Remember that BTCUSD was trained on 2015-01-01 -> 2025-05-14
    2. On re-run, only fetch 2025-05-14 -> now (new unseen data)
    3. Retrain or predict on only the new data
    4. Never re-process data that was already used for training

Storage: JSON file at models/saved/model_registry.json

Registry entry structure:
    {
        "BTCUSD": {
            "symbol": "BTCUSD",
            "model_type": "ensemble",
            "train_start": "2015-01-01",
            "train_end": "2025-05-14",
            "last_prediction_end": "2025-06-01",
            "trained_at": "2025-05-14T09:00:00",
            "n_train_samples": 152340,
            "metrics": { "accuracy": 0.72, ... },
            "features_path": "data/features_BTCUSD.csv",
            "model_dir": "models/saved/BTCUSD",
            "retrain_count": 0
        }
    }
"""

import os
import json
from datetime import datetime
from typing import Optional


# Default registry path
_DEFAULT_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "saved", "model_registry.json"
)


def _load_registry(registry_path: str = None) -> dict:
    """Load the model registry from disk."""
    path = registry_path or _DEFAULT_REGISTRY_PATH
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def _save_registry(registry: dict, registry_path: str = None):
    """Save the model registry to disk."""
    path = registry_path or _DEFAULT_REGISTRY_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(registry, f, indent=2, default=str)


def get_entry(symbol: str, registry_path: str = None) -> Optional[dict]:
    """
    Get the registry entry for a symbol.

    Returns None if the symbol has never been trained.
    """
    registry = _load_registry(registry_path)
    return registry.get(symbol.upper())


def register_model(
    symbol: str,
    model_type: str,
    train_start: str,
    train_end: str,
    n_train_samples: int,
    metrics: dict,
    features_path: str,
    model_dir: str,
    registry_path: str = None,
):
    """
    Register a newly trained model in the registry.

    Parameters
    ----------
    symbol : str
        Instrument symbol (e.g., "BTCUSD")
    model_type : str
        Model type used (e.g., "ensemble", "lightgbm")
    train_start : str
        Start date of training data "YYYY-MM-DD"
    train_end : str
        End date of training data "YYYY-MM-DD"
    n_train_samples : int
        Number of samples used for training
    metrics : dict
        Evaluation metrics from test set
    features_path : str
        Path to saved features CSV
    model_dir : str
        Directory where model files are saved
    """
    registry = _load_registry(registry_path)
    key = symbol.upper()

    # Check if this is a retrain
    retrain_count = 0
    if key in registry:
        retrain_count = registry[key].get("retrain_count", 0) + 1

    registry[key] = {
        "symbol": key,
        "model_type": model_type,
        "train_start": train_start,
        "train_end": train_end,
        "last_prediction_end": train_end,
        "trained_at": datetime.now().isoformat(),
        "n_train_samples": n_train_samples,
        "metrics": metrics,
        "features_path": features_path,
        "model_dir": model_dir,
        "retrain_count": retrain_count,
    }

    _save_registry(registry, registry_path)
    print(f"[Registry] Saved model entry for {key}")
    print(f"  Train range: {train_start} -> {train_end}")
    print(f"  Samples: {n_train_samples}")
    print(f"  Retrain count: {retrain_count}")


def update_prediction_end(symbol: str, prediction_end: str, registry_path: str = None):
    """
    Update the last prediction date for a symbol.

    Called after running predictions on new data so we know
    where to start next time.
    """
    registry = _load_registry(registry_path)
    key = symbol.upper()
    if key in registry:
        registry[key]["last_prediction_end"] = prediction_end
        _save_registry(registry, registry_path)
        print(f"[Registry] Updated {key} prediction end -> {prediction_end}")


def update_train_range(
    symbol: str,
    new_train_end: str,
    n_new_samples: int,
    new_metrics: dict = None,
    registry_path: str = None,
):
    """
    Update the training range after incremental retraining.

    Called after retraining with new data to extend the known range.
    """
    registry = _load_registry(registry_path)
    key = symbol.upper()
    if key in registry:
        old_end = registry[key]["train_end"]
        old_samples = registry[key]["n_train_samples"]
        registry[key]["train_end"] = new_train_end
        registry[key]["last_prediction_end"] = new_train_end
        registry[key]["n_train_samples"] = old_samples + n_new_samples
        registry[key]["retrain_count"] = registry[key].get("retrain_count", 0) + 1
        registry[key]["trained_at"] = datetime.now().isoformat()
        if new_metrics:
            registry[key]["metrics"] = new_metrics
        _save_registry(registry, registry_path)
        print(f"[Registry] Retrained {key}: {old_end} -> {new_train_end} (+{n_new_samples} samples)")


def needs_training(symbol: str, registry_path: str = None) -> bool:
    """Check if a symbol needs initial training (not in registry)."""
    return get_entry(symbol, registry_path) is None


def get_new_data_start(symbol: str, registry_path: str = None) -> Optional[str]:
    """
    Get the date from which new data should be fetched.

    Returns the day after the last prediction end date.
    Returns None if the symbol hasn't been trained yet.
    """
    entry = get_entry(symbol, registry_path)
    if entry is None:
        return None
    return entry.get("last_prediction_end") or entry.get("train_end")


def list_registered_models(registry_path: str = None):
    """Print all registered models."""
    registry = _load_registry(registry_path)
    if not registry:
        print("[Registry] No models registered yet.")
        return

    print(f"\n{'Symbol':12s} {'Model':12s} {'Train Range':30s} {'Samples':>10s} {'Retrains':>10s}")
    print("-" * 80)
    for key, entry in sorted(registry.items()):
        date_range = f"{entry['train_start']} -> {entry['train_end']}"
        print(
            f"{entry['symbol']:12s} {entry['model_type']:12s} "
            f"{date_range:30s} {entry['n_train_samples']:>10,d} "
            f"{entry.get('retrain_count', 0):>10d}"
        )
    print()


# Quick test
if __name__ == "__main__":
    list_registered_models()
