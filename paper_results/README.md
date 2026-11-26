# paper_results/

The decision package of the run reported in the paper (16 March 2026,
seed tag `20260316_115428`, 12 candidates × 50 replications, 95% confidence
intervals, decision goal: lowest total cost). It was exported from the app
and has not been edited.

```
artifacts/execution_spec.json    all settings of the run; reproduce_paper.py reads this file
artifacts/seed_assignments.csv   seed of every candidate and replication
artifacts/pnml_models/           the SPN of each candidate as a PNML file
tables/final_policy_ranking.*    final ranking with means and confidence intervals (CSV and LaTeX)
tables/primary_objective_*.csv   cumulative mean and CI half-width of total cost per replication count
tables/policy_ranking_stability.csv   rank of each candidate after 1, 2, ..., 50 replications
figures/                         the three plots made from these tables
```

The run was made with an earlier version of the app, so two names differ
from the current code. Neither difference changes any number.

- The cost objective was called `total_cost`; it is now `min_total_cost`.
- The `FAIR` policy was labelled "Fair (oldest-down) dispatch"; it is now
  "Fair (random) dispatch". The policy itself has not changed: a free
  technician picks one of the waiting machines at random. It never served
  the machine that failed first, so the old label was misleading.
