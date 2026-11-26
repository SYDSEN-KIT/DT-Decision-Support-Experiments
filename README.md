# DT Decision Support Experiments – From Decision-Maker Requirements to Executable Simulation Experiments

<img width="260" align="left" alt="SYDSEN logo" src="assets/logo.jpeg" />

<br>

>    **Short summary**  
>    This repository implements the methodology of the WSC 2026 paper *From Decision-Maker Requirements to Executable Simulation Experiments for Digital Twin Decision Support*.  
>    The methodology automates the decision-support component of a simulation-based digital twin (DT). It translates structured decision-maker requirements (KPIs and their priorities, decision variables, simulation horizon, number of replications, confidence level) into executable and reproducible simulation experiments, runs them, and returns a statistically grounded ranking of candidate policies. A stochastic Petri net DT of a small manufacturing line serves as the demonstration case.
<br><br>

---

## 1. Purpose and context

Simulation experiments let a DT compare alternative policies before they are
tried on the real system. Designing these experiments, however, usually needs
a simulation expert. A decision maker states a need in operational terms,
such as "reduce machine downtime". Someone then has to turn it into KPIs,
decision variables, a set of candidate policies, a simulation horizon, a
replication count and a confidence level. This makes DT-based decision support
slow and dependent on experts.

The methodology in this repository automates that step. The decision maker
gives structured input:

- the **KPIs** that matter, with cost coefficients or weights,
- the **decision variables** to test and their candidate values,
- the **experiment settings**: simulation horizon *T*, number of
  replications *n*, and confidence level.

From this input the decision-support component automatically

1. generates the **policy space** *D* (all combinations of the selected
   decision-variable values),
2. builds one **experiment tuple** *w = (M, d, T, n, R)* per candidate policy
   *d*, with deterministic seeds *R*,
3. runs the replications and extracts the KPIs of each one,
4. aggregates the results (means, confidence intervals), applies the
   evaluation rule, and returns the **ranked policy set** *D\**,
5. checks convergence, confidence-interval width and ranking stability over
   the number of replications, and
6. writes a complete experiment specification so the study can be repeated
   exactly.

The methodology extends the analysis layer of the data-driven DT framework of
Friederich et al. (2022). It works at the *post-model-extraction* stage: the
executable DT model already exists, and the task is to design and run
experiments on it.

**The case study.** To demonstrate the methodology we use a DT of a small
manufacturing line, modelled as a stochastic Petri net (SPN) and simulated
with [PySPN](https://github.com/jo-chr/pyspn). The decision maker wants to
compare maintenance and repair policies (section 7). The case study is a
proof of concept. The methodology itself is not tied to SPNs or to
maintenance decisions; for another application the decision variables, KPIs,
feasibility constraints and evaluation rules change. In this repository,
though, the model (`spn_model.py`) and the KPI extraction (`compute_kpis` in
`dt_experiment.py`) are written for the case study, so these parts would have
to be replaced for another model.

---

## 2. How the code implements the methodology

| Methodology element (paper)                           | Where in the code |
|-------------------------------------------------------|-------------------|
| Decision-maker input *I* (KPIs, weights or costs, decision variables, *T*, *n*, confidence level) | Sidebar of `app.py`; saved in `execution_spec.json` |
| Policy space *D*                                      | `generate_candidates` in `dt_experiment.py` |
| Experiment tuples *W*, seeds *R*                      | `run_experiment` in `dt_experiment.py` |
| Executable model *M*                                  | `build_spn` / `run_simulation` in `spn_model.py`; exported per candidate as PNML |
| KPI extraction per replication                        | `compute_kpis` in `dt_experiment.py` |
| Aggregation, confidence intervals, evaluation rule, ranked set *D\** | `add_objectives`, `aggregate_candidate_level`, `rank_candidates` in `dt_experiment.py` |
| Convergence, CI width and ranking robustness          | `paper_outputs.py` (figures and tables of the decision package) |
| Reproducibility and execution control                 | `execution_spec.json`, `seed_assignments.csv`, PNML files, `reproduce_paper.py` |

Algorithm 1 in the paper also removes candidates that violate feasibility
constraints. In this case study all 12 combinations are feasible, so the code
has no filtering step.

---

## 3. Project structure

```text
DT-Decision-Support-Experiments/
├─ app.py                 # Streamlit app: decision-maker input and results
├─ dt_experiment.py       # Policy space, experiment execution, KPIs, confidence intervals, ranking
├─ paper_outputs.py       # Decision package: convergence/robustness figures, tables, PNML files, seeds
├─ spn_model.py           # SPN model of the case-study manufacturing line
├─ reproduce_paper.py     # Re-runs the paper experiment from the command line and checks the numbers
├─ requirements.txt       # Python dependencies
├─ components/            # Bundled, modified copy of PySPN (see components/README.md)
├─ paper_results/         # Results reported in the paper (see paper_results/README.md)
│  ├─ artifacts/          #   experiment specification, seeds, PNML models
│  ├─ figures/            #   convergence, CI half-width and ranking stability plots
│  └─ tables/             #   final ranking (CSV, LaTeX) and the data behind the plots
├─ docs/                  # Images used in this README
├─ assets/logo.jpeg       # Logo shown in the app
└─ .streamlit/config.toml # App colours
```

Runs started from the app are saved in `ui_runs/`, runs of
`reproduce_paper.py` in `runs/`. Both folders are ignored by git.

---

## 4. Installation & running the app

### 4.1. Prerequisites

- Python ≥ 3.10 (tested with 3.11.9 on Windows 11)
- `pip`

The Petri net in the Overview tab is drawn in the browser, so no Graphviz
installation is needed.

### 4.2. Installation

```bash
git clone https://github.com/SYDSEN-KIT/DT-Decision-Support-Experiments.git
cd DT-Decision-Support-Experiments

python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
                                 # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.3. Run the application

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## 5. Usage

### 5.1. Sidebar: decision-maker input

The sidebar collects the decision-maker input. The defaults are the settings
used in the paper.

- **Model settings**, **Arrivals and service times**, **Reliability**: the
  system parameters of the DT model (in a data-driven DT these come from the
  extracted model; here they can be edited).
- **Candidate design space**: the decision variables and their values (repair
  dispatch policies, technician counts, PM on/off). Every combination is one
  candidate policy; the defaults give 3 × 2 × 2 = 12.
- **Simulation runs**: replications per candidate *n*, confidence level, and
  an optional seed tag (see section 6). The horizon *T* is set under Model
  settings.
- **Decision goal**: the KPI the ranking should optimise, with the cost
  coefficients and weights used by the cost and weighted-score goals.

Click **Run experiment** to generate and run the experiment.

<p align="center">
  <img width="720" alt="Sidebar of the app with the paper settings" src="docs/app_sidebar.png" />
  <br><em>The sidebar with the settings used in the paper (shown in three parts).</em>
</p>

### 5.2. Result tabs

- **Overview**: the recommended policy, its value on the chosen goal with
  confidence interval, and the full ranking. Optionally draws the Petri net of
  the recommended candidate.
- **Plots**: the chosen KPI with confidence intervals, finished units, cost
  vs. output, distributions over replications, downtime per machine, winner
  vs. runner-up, and KPI correlations.
- **Drill-down**: KPI summaries per candidate and the result of every replication.
- **Strategy guide**: plain-language explanations of the policies for
  stakeholders without a simulation background.
- **Export**: CSV downloads and the **decision package**: figures of
  convergence, confidence interval width and ranking stability over the
  number of replications, the ranking table as CSV and LaTeX, one PNML file
  per candidate, the full experiment specification (`execution_spec.json`)
  and the seed of every replication (`seed_assignments.csv`).

The screenshots below come from a run with the paper settings and seed tag,
but 10 instead of 50 replications per candidate, so the numbers differ from
the paper.

<p align="center">
  <img width="760" alt="Overview tab: recommendation and ranking" src="docs/app_overview.png" />
  <br><em>Overview tab: the recommended policy and the ranked candidates.</em>
</p>

<p align="center">
  <img width="760" alt="Plots tab: total cost with confidence intervals" src="docs/app_plots.png" />
  <br><em>Plots tab: expected total cost of every candidate with 95% confidence intervals.</em>
</p>

<p align="center">
  <img width="760" alt="Export tab: CSV downloads and decision package" src="docs/app_export.png" />
  <br><em>Export tab: CSV downloads and the decision package.</em>
</p>

---

## 6. Reproducing the paper results

The results in the paper come from a run on 16 March 2026 with 50 replications
per candidate (seed tag `20260316_115428`). Its decision package is stored,
unchanged, in `paper_results/`. To repeat the run:

```bash
python reproduce_paper.py
```

The script reads the experiment specification
`paper_results/artifacts/execution_spec.json`, simulates the 12 candidates ×
50 replications with the same seeds, writes a new decision package to
`runs/paper_reproduction/paper_outputs/`, and compares the ranking table with
the one in `paper_results/tables/`. This takes a bit over an hour on a laptop
(67 minutes in our test, which matched the paper numbers exactly).
`python reproduce_paper.py --reps 5` is a quick test of the setup; it runs
fewer replications and skips the comparison.

<p align="center">
  <img width="640" alt="Ranking stability over the number of replications" src="paper_results/figures/figure_policy_ranking_stability.png" />
  <br><em>Ranking stability over the number of replications, from the decision package of the paper run.</em>
</p>

The same run can be made in the app: keep the defaults, set *Replications per
candidate* to 50 and enter `20260316_115428` as *Seed tag*.

The seed of every replication is computed from the seed tag, the candidate
name and the replication number, so each candidate has its own random stream.
Identical numbers need the bundled `components/` and compatible NumPy/SciPy
random generators; much newer or older versions may give slightly different
numbers.

---

## 7. The case study: maintenance policies for a small manufacturing line

This section describes the DT model used to demonstrate the methodology.
Time is in hours; the values are the defaults of the app.

<p align="center">
  <img width="460" alt="Case-study manufacturing line" src="docs/production_line.png" />
</p>

<img width="300" align="right" alt="SPN of the production line" src="docs/spn_model.png" />

**Material flow.** Orders arrive with exponential interarrival times
(mean 3 h). Each order is split into a part A job for Machine 1 and a part B
job for Machine 2. Each machine processes one job at a time (mean 1 h,
exponential). When an A and a B part are both ready, the assembly machine
joins them (mean 1 h, exponential).

**Failures and repairs.** Each machine is either up or down. Times to failure
and repair times are exponential: MTTF 100 h for Machines 1 and 2 and 120 h
for assembly; MTTR 10 h for Machines 1 and 2 and 12 h for assembly. By
default a machine only fails while idle, not in the middle of a job. A down
machine waits for a free technician, who is busy for the whole repair.

**Decision variables.**

- *Repair dispatch*: which down machine a free technician takes next. It is
  set with weights on the dispatch transitions, so it is a strong preference
  rather than a strict priority.
  - `ASM_FIRST`: assembly 10, Machine 2 2, Machine 1 1
  - `M2_FIRST`: Machine 2 10, assembly 2, Machine 1 1
  - `FAIR`: equal weights, so the technician picks one of the waiting machines
    at random. It does not keep track of which machine failed first. The
    files in `paper_results/` were made with an earlier version of the app
    that called this policy "Fair (oldest-down) dispatch"; it is the same
    policy.
- *Preventive maintenance (PM) on the assembly machine*: off, or every 72 h
  for 1 h. PM needs a free technician and does not interrupt a running job.
- *Labour*: 1 or 2 technicians (3 is also available in the app).

An optional call-in technician (extra staff after a fixed delay) exists in the
model but is off in the paper.

**KPIs per replication** (horizon 168 h): finished units; backlog (orders that
arrived but were not finished); downtime of each machine (failure to end of
repair); line downtime (at least one machine down); technician busy time (at
least one technician working); time spent on PM.

**Evaluation rules.** Lowest total cost, lowest line downtime, lowest total
machine downtime, lowest backlog, most finished units, lowest technician
workload, or highest weighted score. Candidates are ranked by the mean of the
chosen KPI; ties are broken by supporting KPIs. Confidence intervals use the
t-distribution. The paper uses lowest total cost:

```
total cost = 200 · downtime M1 + 200 · downtime M2 + 300 · downtime assembly
           +  80 · technician busy hours + 150 · PM hours + 500 · backlog
```

<br clear="right">

---

## 8. Troubleshooting

- *Port 8501 already in use*: `streamlit run app.py --server.port 8502`
- *`reproduce_paper.py` finishes at once the second time*: it reuses the
  replications already in `runs/paper_reproduction/`. Add `--force` to
  simulate them again.
- *Exponential parameter convention*: leave it on `mean`. The bundled PySPN
  passes the value to `scipy.stats.expon` as the scale, which is the mean.

---

## 9. Citations

The code belongs to the paper "From Decision-Maker Requirements to Executable
Simulation Experiments for Digital Twin Decision Support" by Ohad Daniel and
Prof. Sanja Lazarova-Molnar. Please cite it as follows if you refer to or
extend this work:

> O. Daniel and S. Lazarova-Molnar, "From Decision-Maker Requirements to Executable Simulation Experiments for Digital Twin Decision Support," accepted for presentation at the Winter Simulation Conference (WSC), 2026. ([ResearchGate](https://www.researchgate.net/publication/413676900_From_Decision-Maker_Requirements_to_Executable_Simulation_Experiments_for_Digital_Twin_Decision_Support))

The methodology extends the DT framework of:

> J. Friederich, D. P. Francis, S. Lazarova-Molnar, and N. Mohamed, "A framework for data-driven digital twins of smart manufacturing systems," *Computers in Industry*, vol. 136, 103586, 2022.

The simulation engine is PySPN:

> J. Friederich, A. Khodadadi, and S. Lazarova-Molnar, "PySPN: A Python library for stochastic Petri net modeling, simulation, and event log generation," *SIMULATION*, vol. 102, no. 1, pp. 59–73, 2026. https://doi.org/10.1177/00375497251343625

---

## 10. License

GNU General Public License v3.0 (see `LICENSE`), the same license as PySPN,
which is bundled in `components/`. The SYDSEN logo in `assets/` is not covered
by this license.
