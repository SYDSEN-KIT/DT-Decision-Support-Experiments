"""
Re-run the experiment reported in the WSC 2026 paper without the web interface.

All settings (model parameters, candidate set, cost model, number of
replications, confidence level and seed tag) are read from
paper_results/artifacts/execution_spec.json, which was written by the app
when the paper results were produced. The script then

  1. simulates every candidate R times with the same seeds,
  2. writes the same figures, tables and artifacts as the app's
     "Generate decision package" button, and
  3. compares the new ranking table with paper_results/tables/final_policy_ranking.csv.

Usage:
    python reproduce_paper.py                # full run (12 candidates x 50 replications)
    python reproduce_paper.py --reps 5       # quick check with fewer replications (no comparison)
    python reproduce_paper.py --out runs/my_run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dt_experiment import run_experiment
from paper_outputs import generate_paper_artifacts

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE / "paper_results"
SPEC_PATH = PAPER_DIR / "artifacts" / "execution_spec.json"
REFERENCE_TABLE = PAPER_DIR / "tables" / "final_policy_ranking.csv"

# The paper run used an earlier name for the cost objective ("total_cost").
# In the current code the same objective is called "min_total_cost".
OBJECTIVE_ALIASES = {"total_cost": "min_total_cost"}

COMPARED_COLUMNS = [
    "total_cost_mean", "total_cost_ci_lo", "total_cost_ci_hi",
    "score_mean", "finished_units_mean", "line_downtime_mean", "tech_busy_mean",
]


def load_spec() -> dict:
    with open(SPEC_PATH, encoding="utf-8") as f:
        return json.load(f)


def compare_with_paper(new_table: Path) -> bool:
    ref = pd.read_csv(REFERENCE_TABLE)
    new = pd.read_csv(new_table)

    same_order = ref["candidate"].tolist() == new["candidate"].tolist()
    print("\nRanking order identical to the paper:", "yes" if same_order else "NO")

    merged = ref.merge(new, on="candidate", suffixes=("_paper", "_new"))
    max_diff = 0.0
    for col in COMPARED_COLUMNS:
        if f"{col}_paper" in merged and f"{col}_new" in merged:
            d = np.nanmax(np.abs(merged[f"{col}_paper"] - merged[f"{col}_new"]))
            max_diff = max(max_diff, float(d))
    print(f"Largest absolute difference in KPI columns: {max_diff:.6g}")

    print("\n rank  candidate                 total cost (paper)   total cost (new)")
    for _, r in merged.sort_values("rank_new").iterrows():
        print(f" {int(r['rank_new']):>4}  {r['candidate']:<24}  {r['total_cost_mean_paper']:>18.2f}   {r['total_cost_mean_new']:>15.2f}")

    return same_order and max_diff < 1e-6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=None, help="replications per candidate (default: same as the paper, 50)")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "paper_reproduction", help="output folder")
    parser.add_argument("--force", action="store_true", help="re-simulate even if results already exist in --out")
    args = parser.parse_args()

    spec = load_spec()
    reps = int(args.reps or spec["replications_per_candidate"])
    objective = spec.get("objective_key") or spec["rank_primary"]
    objective = OBJECTIVE_ALIASES.get(objective, objective)

    print(f"Seed tag:      {spec['seed_tag']}")
    print(f"Candidates:    {len(spec['candidate_cfgs'])}")
    print(f"Replications:  {reps} per candidate")
    print(f"Objective:     {objective}, {spec['confidence_level']:.0%} confidence intervals")
    print(f"Output folder: {args.out}\n")

    t0 = time.time()

    def progress(frac: float, msg: str) -> None:
        print(f"\r  {frac:6.1%}  {msg:<45}", end="", flush=True)

    res = run_experiment(
        base_cfg=spec["base_cfg"],
        repair_policies=spec["repair_policies"],
        pm_options=spec["pm_options"],
        tech_options=spec["tech_options"],
        R=reps,
        run_root=args.out,
        force_rerun=args.force,
        save_event_log=True,
        seed_tag=spec["seed_tag"],
        progress_cb=progress,
        cost=spec["cost"],
        weights=spec["weights"],
        objective_key=objective,
        confidence_level=float(spec["confidence_level"]),
    )
    print(f"\nSimulation finished in {time.time() - t0:.0f} s")

    artifacts = generate_paper_artifacts(
        res,
        representative_candidates=[c["candidate"] for c in spec["representative_candidates"]],
        ranking_candidates=[c["candidate"] for c in spec["ranking_candidates"]],
        confidence_level=float(spec["confidence_level"]),
    )
    print(f"Figures, tables and artifacts written to {artifacts['output_dir']}")

    if reps != int(spec["replications_per_candidate"]):
        print("\nReplication count differs from the paper, so no comparison is made.")
        return 0

    ok = compare_with_paper(Path(artifacts["tables"]["final_ranking_csv"]))
    print("\nResult:", "reproduced the paper numbers exactly." if ok else "results DIFFER from the paper (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
