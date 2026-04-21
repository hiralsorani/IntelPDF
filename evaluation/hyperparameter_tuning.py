"""
Phase 4 — Hyperparameter Tuning
=================================
Grid search and random search for optimal RAG + model config.
"""

import json
import itertools
import random
from typing import Dict, List, Any
from pathlib import Path


def grid_search(param_grid: Dict[str, List], eval_fn, save_path: str = None) -> Dict:
    """
    Exhaustive grid search over parameter combinations.

    Args:
        param_grid: {"param": [val1, val2, ...]}
        eval_fn:    function(config) -> float (higher = better)
        save_path:  optional JSON output path

    Returns:
        Best config dict with score
    """
    keys   = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))

    results = []
    print(f"Grid search: {len(combos)} combinations")

    for i, combo in enumerate(combos):
        config = dict(zip(keys, combo))
        try:
            score = eval_fn(config)
        except Exception as e:
            score = 0.0
            print(f"  [{i+1}] Error: {e}")

        results.append({"config": config, "score": score})
        print(f"  [{i+1}/{len(combos)}] score={score:.4f}  {config}")

    results.sort(key=lambda x: x["score"], reverse=True)
    best = results[0]
    print(f"\nBest config (score={best['score']:.4f}): {best['config']}")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)

    return best


def random_search(param_ranges: Dict[str, Any], eval_fn,
                  n_trials: int = 20, seed: int = 42) -> Dict:
    """
    Random search over continuous + discrete parameter ranges.

    param_ranges format:
        {"lr": ("log_uniform", 1e-5, 1e-2),
         "batch_size": ("choice", [8, 16, 32]),
         "dropout": ("uniform", 0.1, 0.5)}
    """
    random.seed(seed)
    results = []

    def sample(spec):
        kind = spec[0]
        if kind == "choice":
            return random.choice(spec[1])
        elif kind == "uniform":
            return random.uniform(spec[1], spec[2])
        elif kind == "log_uniform":
            import math
            lo, hi = math.log(spec[1]), math.log(spec[2])
            return math.exp(random.uniform(lo, hi))
        elif kind == "int":
            return random.randint(spec[1], spec[2])

    print(f"Random search: {n_trials} trials")
    for i in range(n_trials):
        config = {k: sample(v) for k, v in param_ranges.items()}
        try:
            score = eval_fn(config)
        except Exception as e:
            score = 0.0
        results.append({"config": config, "score": score})
        print(f"  [{i+1}/{n_trials}] score={score:.4f}  {config}")

    results.sort(key=lambda x: x["score"], reverse=True)
    best = results[0]
    print(f"\nBest (score={best['score']:.4f}): {best['config']}")
    return best


# ── RAG-specific hyperparameters ────────────────────────
RAG_PARAM_GRID = {
    "chunk_size":   [200, 300, 425],
    "overlap":      [30, 50, 70],
    "top_k":        [3, 5, 8],
    "temperature":  [0.1, 0.3, 0.5],
}

MODEL_PARAM_GRID = {
    "lr":           [1e-4, 2e-4, 5e-4],
    "batch_size":   [8, 16, 32],
    "dropout":      [0.1, 0.2, 0.3],
    "hidden_dim":   [128, 256, 512],
}


def dummy_eval(config: Dict) -> float:
    """Placeholder eval — replace with real validation loop."""
    import random as rng
    base = 0.7
    base += 0.02 if config.get("top_k", 5) == 5 else 0
    base += 0.02 if config.get("temperature", 0.3) == 0.3 else 0
    base += 0.01 if config.get("chunk_size", 300) == 300 else 0
    return base + rng.uniform(-0.02, 0.02)


if __name__ == "__main__":
    print("=" * 50)
    print("RAG Hyperparameter Grid Search")
    print("=" * 50)
    best = grid_search(RAG_PARAM_GRID, dummy_eval,
                       save_path="docs/hyperparameter_results.json")
    print(f"\nRecommended config: {best['config']}")
