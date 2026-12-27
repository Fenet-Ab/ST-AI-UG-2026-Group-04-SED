import json
import shutil
from pathlib import Path
from datetime import datetime

REGISTRY_PATH = Path(
    "data/evaluation/feynman/ground_truth.json"
)

# Original registry IDs mapped to their PhySO source IDs.
SOURCE_MAPPINGS = {
    "I.15.10": {
        "source_equation_id": "I.15.1",
        "source_variable_order": ["m_0", "v", "c"],
        "source_output_variable": "p",
    },
    "I.48.20": {
        "source_equation_id": "I.48.2",
        "source_variable_order": ["m", "v", "c"],
        "source_output_variable": "E_n",
    },
    "II.11.7": {
        "source_equation_id": "II.11.17",
        "source_variable_order": [
            "n_0", "kb", "T", "theta", "p_d", "Ef"
        ],
        "source_output_variable": "n",
    },
}

with open(REGISTRY_PATH, encoding="utf-8") as f:
    registry = json.load(f)

# Ensure all target IDs exist before modifying anything.
for equation_id in SOURCE_MAPPINGS:
    if equation_id not in registry:
        raise KeyError(f"Missing registry entry: {equation_id}")

# Create a timestamped backup.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_path = REGISTRY_PATH.with_name(
    f"ground_truth_before_source_mapping_{timestamp}.json"
)

shutil.copy2(REGISTRY_PATH, backup_path)

# Add source metadata without changing original formulas or tokens.
for equation_id, mapping in SOURCE_MAPPINGS.items():
    registry[equation_id].update(mapping)

# Record the separate II.37.1 source inconsistency.
registry["II.37.1"]["source_metadata_warning"] = {
    "reported_variable_count": 6,
    "actual_named_input_count": 3,
    "named_input_variables": ["mom", "B", "chi"],
    "issue": (
        "Source CSV reports six variables, but the formula "
        "and named input fields contain only three."
    ),
    "resolution": (
        "Use the three named inputs for variable mapping; "
        "do not infer three additional variables."
    ),
}

with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
    json.dump(registry, f, indent=2, ensure_ascii=False)
    f.write("\n")

print("Source mappings updated successfully.")
print("Backup:", backup_path)

for equation_id, mapping in SOURCE_MAPPINGS.items():
    print(
        equation_id,
        "->",
        mapping["source_equation_id"]
    )

print("II.37.1 discrepancy recorded separately.")