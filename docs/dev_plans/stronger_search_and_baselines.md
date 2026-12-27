# Stronger search for VRC-GP and stronger baselines

Goal: compare VRC-GP with well-tuned competitors, including uDSR and AI Feynman,
and remove avoidable weaknesses of its own search. All numbers below come from
one run per equation (seed 0). "Solved" means test R^2 > 0.999. "Recovered"
means that predictions match the true equation up to one constant, inside and
outside the training range.

## Outcome

| Feynman equations, 10,000 evaluations | Solved | Recovered | Solved, 10% noise | Recovered, 10% noise |
|---|---:|---:|---:|---:|
| VRC-GP | 64% | 50% | 62% | 47% |
| AI Feynman (time limit of 5 minutes) | 79% | 68% | 75% | 41% |
| uDSR | 77% | 37% | 50% | 0% |
| Operon | 46% | 31% | 44% | 1% |

- Without noise AI Feynman has a significantly lower error than VRC-GP. With
  noise the two do not differ significantly.
- VRC-GP and uDSR do not differ significantly without noise. With noise VRC-GP
  is significantly better.
- The paper therefore presents repair as a large improvement of genetic
  programming, not VRC-GP as the best method.

## Design decisions and alternatives

### Constant fitting
- **Chosen: Levenberg-Marquardt, at most five steps.** Uses the least-squares
  structure of the error, so each step gains more per evaluation.
- L-BFGS-B (previous version). Solves 58% instead of 64%. Kept as an ablation.
- Linear scaling of every expression. No gain in the tuning runs; removed.

### Copies in the population
- **Chosen: refuse copies and store errors.** Stored errors avoid paying twice
  for the same expression. Refusing copies was chosen in the tuning runs, but the
  ablation shows no benefit (64% with and without), so it could be removed.
- Store errors only. Simpler, with the same accuracy in the ablation.

### Tuning
- **Chosen: the same 20 random equations, validation data and separate seeds for
  every method**, and a second comparison on the other 80 equations.
- Tune each method on all equations. More precise, but the reported results would
  then be measured on the tuning data.
- Default settings. Cheapest, but the review asks for tuned competitors.

### Running uDSR and AI Feynman
- **Chosen: one container per search.** Keeps their old dependencies away from the
  project, and limits memory and time. Results pass through the shared parser, so
  size and units are measured as for every other method.
- Port them to Python 3.12. Risks changing the methods that we compare with.
- Quote published results. Different data, budgets and measures.

### Effort of AI Feynman
- **Chosen: a time limit of five minutes.** It tests millions of short expressions
  on a few samples, which cannot be expressed as evaluations on the training data.
- Count its evaluations. The number would not be comparable.

## Known failures
- AI Feynman stops with a singular matrix in its own unit analysis on II.36.38.
  This counts as unsolved.
- PySR returned non-finite predictions in a few runs. These count as unsolved.

## Open
1. More seeds. One run per equation does not measure variation between runs.
2. uDSR, noise and ablation runs with 100,000 evaluations.
3. A comparison at equal time.
