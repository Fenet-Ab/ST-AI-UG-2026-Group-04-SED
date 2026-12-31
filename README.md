# VRC-GP: Validity-Repair and Complexity-Aware Genetic Programming

VRC-GP searches for an equation that fits data, using genetic programming over
expression trees. When the physical units of the inputs and the target are
known, every expression it returns has the target's unit, and no operator
leaves its numerical domain on the training data.

## How it works

1. **Initialize** random expression trees over
   `+ - * / ^ square sqrt exp ln sin cos`, the inputs, constants and `pi`.
2. **Repair** each tree from the leaves to the root. An operand with the wrong
   unit is multiplied by a product of input variables that converts it. An
   operand outside an operator's numerical domain is replaced by a safe
   constant. The root is converted to the target's unit.
3. **Score** valid trees by `(n/2) ln(MSE + 1e-12) + ((size + d)/2) ln(n)`,
   where `n` is the number of samples, `size` the number of nodes, and `d` the
   number of inputs. `d` is constant within a problem and does not affect the
   ranking.
4. **Select and vary** by tournament selection, subtree crossover and mutation.
5. **Fit constants** of 5% of candidates with at most five
   Levenberg-Marquardt steps. Exponents of quantities that carry a unit are left
   unchanged.
6. **Refuse copies.** A new population holds each expression once, and the error
   of an expression that returns later is not computed again.

Function and finite-difference gradient evaluations share one budget. See
`src/vrc_gp/baselines/BUDGET_RULE.md`.

---

Python 3.12. PySR installs its own Julia the first time it runs (about 2 GB).
uDSR and AI Feynman need older Python versions and run in Docker containers.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Only for uDSR and AI Feynman (about 1.7 GB each).
docker build -t vrcgp-udsr external/udsr
docker build -t vrcgp-aifeynman external/ai_feynman
```

## Quick start

```python
import numpy as np
from src.vrc_gp.gp.algorithm import genetic_programming

# Kinetic energy: mass, speed -> energy.
rng = np.random.default_rng(0)
X = rng.uniform(1.0, 5.0, size=(500, 2))
y = 0.5 * X[:, 0] * X[:, 1] ** 2

# Exponents of (length, mass, time, current, temperature, amount, luminosity).
MASS, SPEED = (0, 1, 0, 0, 0, 0, 0), (1, 0, -1, 0, 0, 0, 0)
ENERGY = (2, 1, -2, 0, 0, 0, 0)

tree, rmse, history = genetic_programming(
    X, y, variant="full", population_size=50, generations=30, max_depth=8,
    constant_optimization_method="levenberg-marquardt",
    constant_optimization_rate=0.05, unique_population=True,
    variable_dimensions=[MASS, SPEED], target_dimension=ENERGY, random_seed=0,
)
print(tree, rmse)
```

Without units, omit `variable_dimensions` and `target_dimension`. Repair then
only enforces numerical domains.

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Reproducing the paper

### 1. Run the Complete 5-Method Nguyen Benchmark (`5,400` runs)
```bash
# Test data outside the training range, and the SRBench black-box problems.
.venv/bin/python scripts/create_extrapolation_splits.py
.venv/bin/python scripts/create_srbench_splits.py

# Tuning on 20 Feynman equations. The chosen settings are already in
# configs/benchmark_methods.py.
.venv/bin/python scripts/tune_pysr.py
.venv/bin/python scripts/tune_operon.py
.venv/bin/python scripts/tune_container_method.py udsr
.venv/bin/python scripts/tune_container_method.py ai_feynman

# All methods. Resumable: rerun the same command to continue.
SEEDS="0" BUDGET=10000 WORKERS=4 bash scripts/run_revision_queue.sh

# Four methods with a ten times larger budget.
STEPS=feynman GROUP=strongest SEEDS="0" BUDGET=100000 WORKERS=4 \
    bash scripts/run_revision_queue.sh

# Statistics, LaTeX tables, figures and the numbers quoted in the text.
bash scripts/build_paper_results.sh
```

GROUP and COMPARISON select methods, for example `GROUP=udsr COMPARISON=udsr`,
and OUT sets the output folder. The reported runs were made in several parts,
so `scripts/build_paper_results.sh` lists the folder of each part.

`configs/benchmark_methods.py` defines every method and ablation variant.

## Data

| Benchmark | Problems | Units | True equation |
|---|---:|---|---|
| `feynman` | 100 | yes | yes |
| `nguyen` | 12 | dimensionless | yes |
| `srbench` | PMLB black-box sets | no | no |

Each problem in `data/splits/<benchmark>/<problem>/` has training (70%),
validation (15%) and test (15%) parts. Problems with a true equation also have
`extrapolation.npz`, whose inputs lie above the training range by up to half
its width.

## Repository layout

| Path | Content |
|---|---|
| `src/vrc_gp/expression/` | Trees, evaluation, units, domain rules, repair, parser |
| `src/vrc_gp/gp/` | Search, objective, constant fitting |
| `src/vrc_gp/baselines/` | Adapters for all methods and the shared runner |
| `scripts/` | Data preparation, experiments, analysis |
| `paper/` | Manuscript; tables are generated |
| `results/revision/` | Results of the revised study |
| `results/` (other) | Earlier experiments, kept for the record. They used older versions of the method and are not comparable. |

## Limitations

- Validity is checked on the training inputs. An expression can still leave a
  numerical domain on unseen inputs.
- If no product of inputs can carry the target's unit safely, the search stops
  with an error.
- Constants are treated as dimensionless, so equations that contain an unknown
  dimensional constant cannot be expressed unless that constant is an input.
