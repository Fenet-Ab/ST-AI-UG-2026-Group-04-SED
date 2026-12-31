# Review response and revision plan

Status legend: **done**, **running**, **open** (needs the authors or more compute).

## What the review pointed at, and what we found behind it

The review asks for new experiments. Checking the code first showed four
problems that new experiments alone would have repeated.

1. **Repair deleted structure.** It replaced an inconsistent operand with a
   single safe variable. In the archived Feynman runs, 38% of VRC-GP's results
   were a single node (Standard GP: 16%). Part of the "smaller expressions"
   result was the search collapsing.
2. **The target's unit was never enforced.** About 64% of archived VRC-GP
   results had the wrong output unit, although repair reported them as valid.
3. **PySR was restricted** to one population of six expressions.
4. **The statistics treated 1,080 runs of 12 equations as independent.** The
   equation is now the unit of replication.

This changes one piece of advice in the review. It suggests leading with
expression size. That result does not survive the fix, so the paper now leads
with unit-correct search.

## Point by point

### Must-fix

| # | Comment | Response | Status |
|---|---|---|---|
| 1 | Draft notes | New manuscript in `paper/`; none remain | done |
| 2 | Cover page, member table | Removed | done |
| 3 | PRISMA, Sections 2.5-2.6 | Replaced by about one page of related work | done |
| 4 | Overclaims | Removed. Closest prior repair work is cited, and we state that we are not first | done |
| 5 | Ablate the final method | Eight variants, one change each, 100 equations. Repair and the target unit matter most. The linear penalty, at the one weight tried, gives smaller but less accurate expressions | done, one seed |
| 6 | References | Cited DOIs checked against Crossref; Scopus links replaced by PMLR/ICLR/NeurIPS pages. Reference 7 had a wrong title and reference 5 a wrong author order. References that only served the PRISMA count were dropped | done |
| 7 | "anokad mutation" | Rewritten | done |

### Experiments

| # | Comment | Response | Status |
|---|---|---|---|
| 1 | Tuned PySR, Operon, uDSR at 10k-100k | PySR and Operon tuned with 32 settings each, uDSR with six, AI Feynman with three, all on the same 20 equations. 10k for all methods; 100k for VRC-GP, Operon, PySR and PySR (units) on the noise-free Feynman equations. See `stronger_search_and_baselines.md` | done, one seed; uDSR at 100k open |
| 2 | All 100 Feynman, SRBench black-box | 100 Feynman; 29 PMLB sets out of about 120 | done, one seed; remaining sets open |
| 3 | Final-method ablation, Pareto plot | See must-fix 5. The paper plots error against size for the method comparison | done, one seed |
| 4 | Task where validity matters | Test data outside the training range, target units, 10% noise | done, one seed |
| 5 | Symbolic recovery | Numerical recovery inside and outside the training range, for every method including PySR and AI Feynman | done, one seed |
| 6 | Zenodo DOI | Requires an author account | open |

### Writing

Title, contributions and the two quoted sentences follow the review. The
38.5% to 0% result is now a check of the implementation. Table 26's missing
cells were found in the archived runs (Full VRC-GP runtime 3.562 +/- 1.451 s,
peak memory 101.7 +/- 17.8 MB), but the table is superseded.

## Design decisions and alternatives

### How to repair a wrong unit
- **Chosen: multiply by a product of inputs.** Keeps the subtree. Adds nodes,
  so expressions grow.
- Replace by a safe variable (submitted version). Small trees, but deletes
  structure.
- Reject invalid trees. Simplest, but most offspring are lost. Kept as an
  ablation, because reviewers will ask for it.
- Grammar that only generates consistent trees. No repair needed, but changes
  crossover and mutation, and leaves nothing of the original contribution.

### How to use the target's unit
- **Chosen: convert the root during repair.** Guarantees the unit.
- Penalty in the objective. Allows invalid intermediate steps, but needs a
  weight and guarantees nothing.
- Ignore it (submitted version). Kept as an ablation.

Consequence: VRC-GP receives information that most baselines do not. The paper
says so and includes PySR with units.

### Unreachable target units
- **Chosen: stop with an error.** The previous behaviour would mark every tree
  invalid and return an arbitrary one.
- Drop the constraint silently. Rejected: the caller would believe the result
  is unit-correct.

### Statistics
- **Chosen: Wilcoxon across equations, medians, failures as unsolved.**
- Mixed-effects model with equation and seed. More powerful with 30 seeds, but
  harder to explain. Worth considering for the final runs.

## Still to do by the authors

1. Run more seeds and, if possible, 100k evaluations on a larger machine:
   `SEEDS="1 2 ... 29" bash scripts/run_revision_queue.sh`, and the same with
   `BUDGET=100000`.
2. Create the repository release and Zenodo DOI; fill in the bracketed fields
   in `paper/main.tex` and `paper/cover_letter.md`.
3. Move `paper/main.tex` into Springer Nature's template on Overleaf and share
   it with Beakal Gizachew Assefa.
4. Confirm author order, contributions and competing interests.
