"""Methods that run inside a container because their dependencies are old.

The image is built once from external/<tool>/Dockerfile. A search receives its
data and settings as files in a folder that is mounted at /work, writes
/work/result.json, and has no network access.
"""

import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from .base import SymbolicRegressionBaseline
from ..expression.evaluator import evaluate
from ..expression.parser import parse_expression


def is_image_available(image):
    """Return True if Docker runs and the image has been built."""
    try:
        return subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True,
            timeout=30,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class ContainerBaseline(SymbolicRegressionBaseline):
    """Runs one search in a container and evaluates the result here.

    Subclasses define image, method and write_input(). The expression returned
    by the tool is parsed by the shared parser, so it is evaluated and counted
    exactly like the expressions of all other methods.
    """

    image = None
    method = None
    memory_limit = "1500m"

    def __init__(self, random_seed, max_evaluations, timeout_seconds):
        super().__init__()
        self.random_seed = random_seed
        self.max_evaluations = max_evaluations
        self.timeout_seconds = timeout_seconds
        self.best_rmse = None
        self.function_evaluations = None
        self.gradient_evaluations = None
        self.total_evaluations = None
        self.budget_exhausted = None
        self.depth = None

    def write_input(self, folder, X, y):
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        with tempfile.TemporaryDirectory(prefix="vrcgp_") as name:
            folder = Path(name)
            self.write_input(folder, X, y)
            result = self._run(folder)

        self.model = parse_expression(result["expression"])
        # The tool's own text: to_string() puts every sum in brackets, and
        # Python cannot read back the hundreds of nested brackets of a long sum.
        self.expression = result["expression"]
        self.complexity = self.model.size()
        self.depth = self.model.depth()
        self.runtime = result["seconds"]
        evaluations = result.get("evaluations")
        if evaluations is not None:
            self.function_evaluations = evaluations
            self.gradient_evaluations = 0
            self.total_evaluations = evaluations
            self.budget_exhausted = evaluations >= self.max_evaluations
        self.best_rmse = float(np.sqrt(np.mean((self.predict(X) - y) ** 2)))
        return self

    def _run(self, folder):
        container = f"vrcgp_{uuid.uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--name", container,
            "--network", "none", "--cpus", "1", "--memory", self.memory_limit,
            "--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
            "--volume", f"{folder}:/work", self.image,
        ]
        start = time.perf_counter()
        try:
            process = subprocess.run(
                command, capture_output=True, text=True, errors="replace",
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            # Stopping the client does not stop the container.
            subprocess.run(["docker", "kill", container], capture_output=True)
            raise RuntimeError(
                f"{self.method} did not finish in {self.timeout_seconds} s."
            ) from None
        output = folder / "result.json"
        if not output.exists():
            raise RuntimeError(
                f"{self.method} returned no result (exit code "
                f"{process.returncode}): {process.stderr[-600:]}"
            )
        result = json.loads(output.read_text())
        result.setdefault("seconds", time.perf_counter() - start)
        return result

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        predictions = evaluate(self.model, np.asarray(X, dtype=float))
        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                "The discovered expression produced non-finite predictions."
            )
        return predictions

    def get_expression(self):
        return self.expression

    def get_complexity(self):
        return self.complexity

    def get_result(self):
        """Return the summary dictionary shared by all adapters."""
        return {
            "method": self.method,
            "expression": self.expression,
            "complexity": self.complexity,
            "depth": self.depth,
            "runtime_seconds": self.runtime,
            "mean_generation_time_seconds": None,
            "train_rmse": self.best_rmse,
            "function_evaluations": self.function_evaluations,
            "gradient_evaluations": self.gradient_evaluations,
            "total_evaluations": self.total_evaluations,
            "evaluation_budget": self.max_evaluations,
            "budget_exhausted": self.budget_exhausted,
            "invalid_rate_before_pct": None,
            "invalid_rate_after_pct": None,
            "repair_success_rate": None,
            "n_generations_logged": 0,
            "status": "success" if self.model is not None else "not_fitted",
            "error": "",
        }
