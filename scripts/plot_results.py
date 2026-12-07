import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

RESULTS = Path("results")
PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

ablation = pd.read_csv(
    RESULTS / "ablation_feynman_repeated.csv"
)

noise = pd.read_csv(
    RESULTS / "noise_feynman_repeated_v2.csv"
)

pi_data = pd.read_csv(
    RESULTS / "pi_feynman_II_3_24.csv"
)

# Keep only successful experiments.
ablation = ablation[ablation["status"] == "success"]
noise = noise[noise["status"] == "success"]
pi_data = pi_data[pi_data["status"] == "success"]


# --------------------------------------------------
# Plot 1: Overall ablation comparison
# --------------------------------------------------

summary = (
    ablation.groupby("method")["test_nrmse"]
    .agg(["mean", "std"])
    .sort_values("mean")
)

ax = summary["mean"].plot(
    kind="bar",
    yerr=summary["std"],
    capsize=4,
    figsize=(10, 6),
)

ax.set_title("Overall Ablation Comparison on Feynman Datasets")
ax.set_xlabel("Method")
ax.set_ylabel("Mean Test NRMSE")
ax.tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.savefig(PLOTS / "01_overall_ablation.png", dpi=300)
plt.close()


# --------------------------------------------------
# Plot 2: Dataset-level ablation comparison
# --------------------------------------------------

dataset_summary = (
    ablation.groupby(["dataset", "method"])["test_nrmse"]
    .mean()
    .unstack()
)

ax = dataset_summary.plot(
    kind="bar",
    figsize=(13, 7),
)

ax.set_title("Test NRMSE Across Feynman Datasets")
ax.set_xlabel("Feynman Dataset")
ax.set_ylabel("Mean Test NRMSE")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Method", bbox_to_anchor=(1.02, 1))

plt.tight_layout()
plt.savefig(PLOTS / "02_dataset_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# Plot 3: Noise robustness
# --------------------------------------------------

noise_summary = (
    noise.groupby(["method", "noise_level"])["test_nrmse_clean"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(9, 6))

for method, group in noise_summary.groupby("method"):
    group = group.sort_values("noise_level")

    ax.plot(
        group["noise_level"] * 100,
        group["test_nrmse_clean"],
        marker="o",
        label=method,
    )

ax.set_title("Noise Robustness on Feynman Datasets")
ax.set_xlabel("Training Noise Level (%)")
ax.set_ylabel("Mean Test NRMSE on Clean Data")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS / "03_noise_robustness.png", dpi=300)
plt.close()


# --------------------------------------------------
# Plot 4: Runtime comparison
# --------------------------------------------------

runtime_summary = (
    ablation.groupby("method")["runtime_seconds"]
    .mean()
    .sort_values()
)

ax = runtime_summary.plot(
    kind="bar",
    figsize=(10, 6),
)

ax.set_title("Average Runtime Across Feynman Experiments")
ax.set_xlabel("Method")
ax.set_ylabel("Average Runtime (seconds)")
ax.tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.savefig(PLOTS / "04_runtime_comparison.png", dpi=300)
plt.close()


# --------------------------------------------------
# Plot 5: Pi-enabled II.3.24 experiment
# --------------------------------------------------

pi_summary = (
    pi_data.groupby(["method", "noise_level"])["test_nrmse_clean"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(9, 6))

for method, group in pi_summary.groupby("method"):
    group = group.sort_values("noise_level")

    ax.plot(
        group["noise_level"] * 100,
        group["test_nrmse_clean"],
        marker="o",
        label=method,
    )

ax.set_title("Pi-Enabled Feynman II.3.24 Comparison")
ax.set_xlabel("Training Noise Level (%)")
ax.set_ylabel("Mean Test NRMSE on Clean Data")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS / "05_pi_experiment.png", dpi=300)
plt.close()


# --------------------------------------------------
# Finish
# --------------------------------------------------

print("\nAll plots generated successfully.")
print(f"Output directory: {PLOTS.resolve()}")

for path in sorted(PLOTS.glob("*.png")):
    print(f"{path.name}: {path.stat().st_size / 1024:.1f} KB")
