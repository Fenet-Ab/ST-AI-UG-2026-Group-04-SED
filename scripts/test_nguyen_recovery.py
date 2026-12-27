import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import load_problem
from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.expression.evaluator import evaluate


PROBLEMS = ["Nguyen-1", "Nguyen-5", "Nguyen-8"]

for problem in PROBLEMS:
    print("\n" + "=" * 65)
    print(f"Testing {problem}")
    print("=" * 65)

    data = load_problem(
        problem,
        sigma=0.0,
        seed=42,
        benchmark="nguyen",
    )

    X_train, _ = data["train"]
    y_train = data["noisy_train_targets"]

    X_test, y_test = data["test"]

    best_tree, best_rmse, history, diagnostics = genetic_programming(
        X_train,
        y_train,
        population_size=60,
        generations=40,
        max_depth=5,
        random_seed=42,
        use_repair=True,
        complexity_weight=0.001,
        constant_optimization_rate=0.2,
        return_diagnostics=True,
    )

    predictions = evaluate(best_tree, X_test)
    test_rmse = np.sqrt(np.mean((predictions - y_test) ** 2))

    print("Discovered expression:", best_tree.to_string())
    print(f"Training RMSE: {best_rmse:.8f}")
    print(f"Test RMSE:     {test_rmse:.8f}")
    print("Expression size:", best_tree.size())
    print("Diagnostics:", diagnostics)
