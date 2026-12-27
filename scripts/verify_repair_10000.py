"""Experimental verification of dimensional and numerical validity repair.

Runs 10,000 random crossover and mutation operations across multiple
Feynman physics problems (with real 7D SI dimension metadata and stress-test
inputs containing negative, zero, near-zero, and large values), verifies
that 100% of repaired trees pass is_valid() with zero NaN/Inf evaluations,
and saves the summary and per-problem results under results/.
"""

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import load_units
from src.vrc_gp.expression.evaluator import evaluate
from src.vrc_gp.expression.repair import repair_expression
from src.vrc_gp.expression.unit_bridge import UnitBridge
from src.vrc_gp.expression.validation import validate_expression, is_valid
from src.vrc_gp.gp.initialization import initialize_population
from src.vrc_gp.gp.operators import crossover, mutate


OUTPUT_JSON = PROJECT_ROOT / "results" / "repair_verification_target_unit.json"
OUTPUT_CSV = PROJECT_ROOT / "results" / "repair_verification_target_unit.csv"

PROBLEMS = ["I.12.1", "I.14.3", "I.43.16", "II.38.14"]
TOTAL_OPERATIONS = 10_000
MAX_DEPTH = 4
POOL_SIZE = 120
RANDOM_SEED = 42


def make_stress_inputs(n_variables, rng):
    """Create inputs exercising negative, zero, near-zero, positive, and large values."""
    base = rng.uniform(-5.0, 5.0, size=(200, n_variables))
    special = np.zeros((5, n_variables), dtype=float)
    special[0, :] = 0.0
    special[1, :] = 1e-12
    special[2, :] = -1e-12
    special[3, :] = -3.0
    special[4, :] = 1000.0
    return np.vstack([base, special])


def run_verification():
    random.seed(RANDOM_SEED)
    np_rng = np.random.default_rng(RANDOM_SEED)

    ops_per_problem = TOTAL_OPERATIONS // len(PROBLEMS)
    remainder = TOTAL_OPERATIONS % len(PROBLEMS)

    per_problem_results = []
    global_before_reasons = {}
    global_after_reasons = {}
    global_repair_types = {}

    total_ops = 0
    total_crossover = 0
    total_mutation = 0
    total_invalid_before = 0
    total_repaired = 0
    total_invalid_after = 0
    total_is_valid_after = 0
    total_non_finite_unrepaired = 0
    total_non_finite_repaired = 0

    for idx, problem_id in enumerate(PROBLEMS):
        var_dims, target_dim = load_units(problem_id, "feynman")
        n_vars = len(var_dims)
        X = make_stress_inputs(n_vars, np_rng)
        # The stress inputs contain zeros. When the target unit can only be
        # formed by dividing by an input, no safe expression has that unit, and
        # only consistency inside the tree is required.
        target_reachable = UnitBridge(var_dims, X).can_reach(target_dim)
        if not target_reachable:
            target_dim = None
        n_ops = ops_per_problem + (1 if idx < remainder else 0)

        pool = initialize_population(
            population_size=POOL_SIZE,
            n_variables=n_vars,
            max_depth=MAX_DEPTH,
        )

        # Track stats for this problem.
        crossover_ops = 0
        mutation_ops = 0
        invalid_before = 0
        repaired_count = 0
        invalid_after = 0
        valid_after = 0
        non_finite_unrepaired = 0
        non_finite_repaired = 0
        before_reasons = {}
        after_reasons = {}
        repair_types = {}

        for op_idx in range(n_ops):
            if op_idx % 2 == 0:
                p1, p2 = random.sample(pool, 2)
                child, _ = crossover(p1, p2, max_depth=MAX_DEPTH)
                crossover_ops += 1
            else:
                parent = random.choice(pool)
                child = mutate(parent, n_variables=n_vars, max_depth=MAX_DEPTH)
                mutation_ops += 1

            # Evaluate unrepaired tree using safe evaluator.
            unrepaired_preds = evaluate(child, X)
            if not np.all(np.isfinite(unrepaired_preds)):
                non_finite_unrepaired += 1

            # Validate before repair.
            before = validate_expression(
                child,
                X,
                max_depth=MAX_DEPTH,
                variable_dimensions=var_dims,
                target_dimension=target_dim,
            )
            if not before["is_valid"]:
                invalid_before += 1
                for err in before["errors"]:
                    before_reasons[err] = before_reasons.get(err, 0) + 1
                    global_before_reasons[err] = (
                        global_before_reasons.get(err, 0) + 1
                    )

            # Repair tree (both dimensional and numerical).
            repaired_tree, repair_log = repair_expression(
                child,
                n_variables=n_vars,
                X=X,
                max_depth=MAX_DEPTH,
                variable_dimensions=var_dims,
                target_dimension=target_dim,
            )

            if repair_log:
                repaired_count += 1
                for msg in repair_log:
                    key = msg.split(".")[0]
                    repair_types[key] = repair_types.get(key, 0) + 1
                    global_repair_types[key] = (
                        global_repair_types.get(key, 0) + 1
                    )

            # Evaluate repaired tree.
            repaired_preds = evaluate(repaired_tree, X)
            if not np.all(np.isfinite(repaired_preds)):
                non_finite_repaired += 1

            # Validate after repair using both validate_expression and is_valid.
            after = validate_expression(
                repaired_tree,
                X,
                max_depth=MAX_DEPTH,
                variable_dimensions=var_dims,
                target_dimension=target_dim,
            )
            valid_flag = is_valid(
                repaired_tree,
                X=X,
                variable_dimensions=var_dims,
                target_dimension=target_dim,
                max_depth=MAX_DEPTH,
            )

            if after["is_valid"] and valid_flag:
                valid_after += 1
            else:
                invalid_after += 1
                for err in after["errors"]:
                    after_reasons[err] = after_reasons.get(err, 0) + 1
                    global_after_reasons[err] = (
                        global_after_reasons.get(err, 0) + 1
                    )

            # Keep pool evolving with repaired offspring.
            pool[op_idx % len(pool)] = repaired_tree

        invalid_rate_before = (invalid_before / n_ops) * 100.0
        repair_success_rate = (
            ((invalid_before - invalid_after) / invalid_before) * 100.0
            if invalid_before > 0
            else 100.0
        )
        valid_after_pct = (valid_after / n_ops) * 100.0

        per_problem_results.append({
            "problem": problem_id,
            "n_variables": n_vars,
            "target_unit_reachable": target_reachable,
            "total_operations": n_ops,
            "crossover_operations": crossover_ops,
            "mutation_operations": mutation_ops,
            "invalid_before_repair": invalid_before,
            "invalid_rate_before_pct": round(invalid_rate_before, 4),
            "repaired_trees": repaired_count,
            "invalid_after_repair": invalid_after,
            "valid_after_repair": valid_after,
            "valid_after_repair_pct": round(valid_after_pct, 4),
            "repair_success_rate_pct": round(repair_success_rate, 4),
            "non_finite_unrepaired_evals": non_finite_unrepaired,
            "non_finite_repaired_evals": non_finite_repaired,
            "invalid_before_reasons": before_reasons,
            "invalid_after_reasons": after_reasons,
            "repair_types": repair_types,
        })

        total_ops += n_ops
        total_crossover += crossover_ops
        total_mutation += mutation_ops
        total_invalid_before += invalid_before
        total_repaired += repaired_count
        total_invalid_after += invalid_after
        total_is_valid_after += valid_after
        total_non_finite_unrepaired += non_finite_unrepaired
        total_non_finite_repaired += non_finite_repaired

    overall_invalid_rate = (total_invalid_before / total_ops) * 100.0
    overall_repair_success = (
        ((total_invalid_before - total_invalid_after) / total_invalid_before)
        * 100.0
        if total_invalid_before > 0
        else 100.0
    )
    overall_valid_after_pct = (total_is_valid_after / total_ops) * 100.0

    summary = {
        "random_seed": RANDOM_SEED,
        "max_depth": MAX_DEPTH,
        "problems": PROBLEMS,
        "total_operations": total_ops,
        "crossover_operations": total_crossover,
        "mutation_operations": total_mutation,
        "invalid_before_repair": total_invalid_before,
        "invalid_rate_before_pct": round(overall_invalid_rate, 4),
        "repaired_trees": total_repaired,
        "invalid_after_repair": total_invalid_after,
        "valid_after_repair": total_is_valid_after,
        "valid_after_repair_pct": round(overall_valid_after_pct, 4),
        "repair_success_rate_pct": round(overall_repair_success, 4),
        "non_finite_unrepaired_evals": total_non_finite_unrepaired,
        "non_finite_repaired_evals": total_non_finite_repaired,
        "invalid_before_reasons": global_before_reasons,
        "invalid_after_reasons": global_after_reasons,
        "repair_types": global_repair_types,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "per_problem": per_problem_results},
            f,
            indent=2,
        )

    csv_fields = [
        "problem",
        "n_variables",
        "total_operations",
        "crossover_operations",
        "mutation_operations",
        "invalid_before_repair",
        "invalid_rate_before_pct",
        "repaired_trees",
        "invalid_after_repair",
        "valid_after_repair",
        "valid_after_repair_pct",
        "repair_success_rate_pct",
        "non_finite_unrepaired_evals",
        "non_finite_repaired_evals",
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in per_problem_results:
            writer.writerow({k: row[k] for k in csv_fields})
        writer.writerow({
            "problem": "TOTAL",
            "n_variables": "",
            "total_operations": total_ops,
            "crossover_operations": total_crossover,
            "mutation_operations": total_mutation,
            "invalid_before_repair": total_invalid_before,
            "invalid_rate_before_pct": round(overall_invalid_rate, 4),
            "repaired_trees": total_repaired,
            "invalid_after_repair": total_invalid_after,
            "valid_after_repair": total_is_valid_after,
            "valid_after_repair_pct": round(overall_valid_after_pct, 4),
            "repair_success_rate_pct": round(overall_repair_success, 4),
            "non_finite_unrepaired_evals": total_non_finite_unrepaired,
            "non_finite_repaired_evals": total_non_finite_repaired,
        })

    print("=" * 68)
    print("10,000-OPERATION REPAIR VERIFICATION SUMMARY")
    print("=" * 68)
    print(f"Total operations:              {total_ops}")
    print(f"  Crossover / Mutation:        {total_crossover} / {total_mutation}")
    print(f"Invalid before repair:         {total_invalid_before} ({overall_invalid_rate:.2f}%)")
    print(f"Repaired trees:                {total_repaired}")
    print(f"Invalid after repair:          {total_invalid_after}")
    print(f"Valid after repair (is_valid): {total_is_valid_after} / {total_ops} ({overall_valid_after_pct:.2f}%)")
    print(f"Repair success rate:           {overall_repair_success:.2f}%")
    print(f"Non-finite evals (unrepaired): {total_non_finite_unrepaired}")
    print(f"Non-finite evals (repaired):   {total_non_finite_repaired}")
    print("\nInvalid reasons BEFORE repair:")
    for k, v in sorted(global_before_reasons.items()):
        print(f"  {k}: {v}")
    print("\nRepair operations applied:")
    for k, v in sorted(global_repair_types.items()):
        print(f"  {k}: {v}")
    if global_after_reasons:
        print("\nInvalid reasons AFTER repair:")
        for k, v in sorted(global_after_reasons.items()):
            print(f"  {k}: {v}")
    print(f"\nSaved JSON: {OUTPUT_JSON}")
    print(f"Saved CSV:  {OUTPUT_CSV}")

    if total_invalid_after != 0 or total_non_finite_repaired != 0 or total_non_finite_unrepaired != 0:
        sys.exit(1)


if __name__ == "__main__":
    run_verification()
