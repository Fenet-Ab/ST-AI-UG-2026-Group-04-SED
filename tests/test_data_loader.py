import numpy as np
import pytest

from src.vrc_gp.data_loader import load_problem


@pytest.mark.parametrize(
    "benchmark,name,expected_features",
    [
        ("feynman", "I.12.1", 2),
        ("nguyen", "Nguyen-1", 1),
        ("nguyen", "Nguyen-9", 2),
    ],
)
def test_load_problem_shapes(benchmark, name, expected_features):
    result = load_problem(
        name, sigma=0.05, seed=42, benchmark=benchmark
    )

    X_train, y_train = result["train"]
    X_val, y_val = result["validation"]
    X_test, y_test = result["test"]

    assert X_train.ndim == 2
    assert X_train.shape[1] == expected_features
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)

    assert result["noisy_train_targets"].shape == y_train.shape
    assert result["benchmark"] == benchmark


def test_same_seed_produces_identical_noise():
    first = load_problem("Nguyen-1", 0.05, 42, benchmark="nguyen")
    second = load_problem("Nguyen-1", 0.05, 42, benchmark="nguyen")

    assert np.array_equal(
        first["noisy_train_targets"],
        second["noisy_train_targets"],
    )


def test_different_seeds_produce_different_noise():
    first = load_problem("Nguyen-1", 0.05, 42, benchmark="nguyen")
    second = load_problem("Nguyen-1", 0.05, 21, benchmark="nguyen")

    assert not np.array_equal(
        first["noisy_train_targets"],
        second["noisy_train_targets"],
    )


def test_zero_noise_preserves_training_targets():
    result = load_problem("Nguyen-1", 0.0, 42, benchmark="nguyen")
    _, y_train = result["train"]

    assert np.array_equal(result["noisy_train_targets"], y_train)
    assert result["noise_std"] == 0.0


def test_validation_and_test_targets_remain_clean():
    result = load_problem("Nguyen-1", 0.05, 42, benchmark="nguyen")

    dataset_dir = (
        load_problem.__globals__["DATA_DIRS"]["nguyen"] / "Nguyen-1"
    )

    with np.load(dataset_dir / "validation.npz") as data:
        assert np.array_equal(result["validation"][1], data["y"])

    with np.load(dataset_dir / "test.npz") as data:
        assert np.array_equal(result["test"][1], data["y"])


def test_default_benchmark_remains_feynman():
    default = load_problem("I.12.1", 0.05, 42)
    explicit = load_problem("I.12.1", 0.05, 42, benchmark="feynman")

    assert np.array_equal(
        default["noisy_train_targets"],
        explicit["noisy_train_targets"],
    )


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        load_problem("Nguyen-1", 0.05, 42, benchmark="unknown")
