
from abc import ABC, abstractmethod
import time


class SymbolicRegressionBaseline(ABC):
    """Common interface for symbolic regression baseline algorithms."""

    def __init__(self):
        self.model = None
        self.expression = None
        self.complexity = None
        self.runtime = None

    @abstractmethod
    def fit(self, X, y):
        """Train the symbolic regression model."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predict target values for input samples."""
        pass

    @abstractmethod
    def get_expression(self):
        """Return the discovered mathematical expression."""
        pass

    @abstractmethod
    def get_complexity(self):
        """Return the expression's node count."""
        pass

    def get_runtime(self):
        """Return training time in seconds."""
        return self.runtime
