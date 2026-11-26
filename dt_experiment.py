"""
Experiment runner, KPI extraction, confidence intervals and ranking for the
case study.

The functions return pandas DataFrames or dicts, so the app (app.py) and
reproduce_paper.py can use them directly. Seeds are derived from the seed tag,
the candidate name and the replication number, so a run can be repeated.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from spn_model import run_simulation


OBJECTIVE_SPECS: dict[str, dict] = {
    "min_total_cost": {
        "metric": "total_cost",
        "direction": "min",
        "label": "Lower total financial cost",
        "short_label": "Total financial cost",
        "description": "Ranks policies by expected total financial cost.",
        "tie_breakers": [("finished_units_mean", False), ("line_downtime_h_mean", True), ("tech_busy_h_mean", True)],
    },
    "min_line_downtime": {
        "metric": "line_downtime_h",
        "direction": "min",
        "label": "Lower system downtime",
        "short_label": "System downtime",
        "description": "Ranks policies by expected line downtime.",
        "tie_breakers": [("finished_units_mean", False), ("total_cost_mean", True), ("tech_busy_h_mean", True)],
    },
    "min_total_machine_downtime": {
        "metric": "downtime_total_h",
        "direction": "min",
        "label": "Lower total machine downtime",
        "short_label": "Total machine downtime",
        "description": "Ranks policies by the sum of machine downtime across all assets.",
        "tie_breakers": [("finished_units_mean", False), ("line_downtime_h_mean", True), ("total_cost_mean", True)],
    },
    "min_backlog": {
        "metric": "backlog",
        "direction": "min",
        "label": "Lower backlog",
        "short_label": "Backlog",
        "description": "Ranks policies by the expected backlog remaining at the end of the horizon.",
        "tie_breakers": [("finished_units_mean", False), ("line_downtime_h_mean", True), ("total_cost_mean", True)],
    },
    "max_finished_units": {
        "metric": "finished_units",
        "direction": "max",
        "label": "Higher productivity",
        "short_label": "Finished units",
        "description": "Ranks policies by expected completed output over the simulation horizon.",
        "tie_breakers": [("line_downtime_h_mean", True), ("total_cost_mean", True), ("tech_busy_h_mean", True)],
    },
    "min_tech_busy": {
        "metric": "tech_busy_h",
        "direction": "min",
        "label": "Lower technician workload",
        "short_label": "Technician busy time",
        "description": "Ranks policies by technician busy hours, favouring lighter staffing pressure.",
        "tie_breakers": [("finished_units_mean", False), ("line_downtime_h_mean", True), ("total_cost_mean", True)],
    },
    "max_score": {
        "metric": "score",
        "direction": "max",
        "label": "Higher overall weighted performance",
        "short_label": "Weighted performance score",
        "description": "Ranks policies by the weighted multi-KPI score configured in the interface.",
        "tie_breakers": [("finished_units_mean", False), ("line_downtime_h_mean", True), ("total_cost_mean", True)],
    },
}


def list_objective_keys() -> list[str]:
    return list(OBJECTIVE_SPECS.keys())


def get_objective_spec(objective_key: str) -> dict:
    if objective_key not in OBJECTIVE_SPECS:
        raise KeyError(f"Unknown decision objective: {objective_key}")
    return dict(OBJECTIVE_SPECS[objective_key])


def objective_label(objective_key: str) -> str:
    return get_objective_spec(objective_key)["label"]


# Candidate design helpers
def describe_candidate(cfg: dict) -> str:
    policy = cfg.get("repair_policy", "UNKNOWN")
    n_tech = int(cfg.get("n_tech", -1))

    pm_enabled = bool(cfg.get("pm_enabled", False))
    pm_txt = "PM on" if pm_enabled else "PM off"

    pm_bits = []
    if pm_enabled:
        if "pm_interval_hours" in cfg:
            pm_bits.append(f"every {cfg['pm_interval_hours']}h")
        if "pm_duration_hours" in cfg:
            pm_bits.append(f"dur {cfg['pm_duration_hours']}h")
    pm_detail = f" ({', '.join(pm_bits)})" if pm_bits else ""

    callin_enabled = bool(cfg.get("callin_enabled", False))
    callin_detail = ""
    if callin_enabled:
        delay = cfg.get("callin_delay_hours", None)
        amt = cfg.get("callin_amount", None)
        parts = []
        if amt is not None:
            parts.append(f"+{amt} tech")
        if delay is not None:
            parts.append(f"after {delay}h")
        callin_detail = " | call-in " + " ".join(parts) if parts else " | call-in"

    policy_map = {
        "ASM_FIRST": "Assembly-first repair dispatch",
        "M2_FIRST": "M2-first repair dispatch",
        "FAIR": "Fair (random) dispatch",
    }
    policy_txt = policy_map.get(str(policy), str(policy).replace("_", " ").title())

    return f"{policy_txt}, {pm_txt}{pm_detail}, {n_tech} tech{callin_detail}"



# Policy texts for the Strategy guide tab
def strategy_explanations() -> dict:
    return {
        "ASM_FIRST": (
            "Assembly-first dispatch: when multiple machines are down, prioritize repairing the assembly machine. "
            "This often reduces line-level downtime because the assembly stage is the final synchronizing bottleneck."
        ),
        "M2_FIRST": (
            "M2-first dispatch: prioritize repairing Machine 2 when multiple machines are down. "
            "Useful if Machine 2 is critical or has higher failure impact in your line assumptions."
        ),
        "FAIR": (
            "Fair dispatch: all down machines have the same weight, so when several are waiting, "
            "the free technician picks one of them at random (not necessarily the one that failed first). "
            "A neutral baseline when no strong prioritization preference exists."
        ),
        "PM_ON": (
            "Preventive maintenance ON: assembly machine is periodically taken offline for planned maintenance. "
            "This may reduce unplanned failures but introduces planned downtime and maintenance resource usage."
        ),
        "PM_OFF": (
            "Preventive maintenance OFF: no planned maintenance is scheduled; maintenance occurs only after failures."
        ),
        "CALLIN": (
            "Call-in technicians: after a delay, temporarily increase available technicians. "
            "This can reduce backlog and downtime during peaks, at the cost of higher staffing expense."
        ),
        "FAIL_ONLY_WHEN_IDLE": (
            "If enabled, failures occur only when the machine is idle (no mid-job failures). "
            "This is a simplifying assumption that reduces model complexity and can be justified when failures are "
            "typically detected/registered between jobs or at job boundaries."
        ),
    }

def generate_candidates(
    base_cfg: dict,
    repair_policies: Iterable[str],
    pm_options: Iterable[bool],
    tech_options: Iterable[int],
) -> list[tuple[str, dict]]:
    cands: list[tuple[str, dict]] = []
    for repair_policy in repair_policies:
        for pm_enabled in pm_options:
            for n_tech in tech_options:
                c = dict(base_cfg)
                c["repair_policy"] = str(repair_policy)
                c["pm_enabled"] = bool(pm_enabled)
                c["n_tech"] = int(n_tech)

                name = f"{repair_policy}_PM{int(pm_enabled)}_TECH{int(n_tech)}"
                c["candidate_name"] = name
                c["candidate_label"] = describe_candidate(c)
                cands.append((name, c))
    return cands


# Where PySPN writes protocol and event log
def ensure_output_dirs(rep_dir: Path) -> None:
    (rep_dir / "output" / "protocols").mkdir(parents=True, exist_ok=True)
    (rep_dir / "output" / "event_logs").mkdir(parents=True, exist_ok=True)
    (rep_dir / "run" / "output" / "protocols").mkdir(parents=True, exist_ok=True)
    (rep_dir / "run" / "output" / "event_logs").mkdir(parents=True, exist_ok=True)


def find_protocol_path(rep_dir: Path) -> Path:
    candidates = [
        rep_dir / "output" / "protocols" / "protocol.csv",
        rep_dir / "run" / "output" / "protocols" / "protocol.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"protocol.csv not found under {rep_dir}")


def find_eventlog_path(rep_dir: Path) -> Path:
    candidates = [
        rep_dir / "output" / "event_logs" / "event_log.csv",
        rep_dir / "run" / "output" / "event_logs" / "event_log.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"event_log.csv not found under {rep_dir}")


# Marking over time from the protocol
def load_protocol_any(path: str) -> pd.DataFrame:
    prot = pd.read_csv(path, sep=None, engine="python")
    prot.columns = [str(c).strip().replace("\ufeff", "") for c in prot.columns]
    if "Place" not in prot.columns and "Event" in prot.columns:
        prot = prot.rename(columns={"Event": "Place"})
    prot["Place"] = prot["Place"].astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    prot["Time"] = pd.to_numeric(prot["Time"], errors="coerce")
    prot["Marking"] = pd.to_numeric(prot["Marking"], errors="coerce")
    prot = prot.dropna(subset=["Place", "Time", "Marking"])
    return prot[["Place", "Time", "Marking"]].copy()


def replay_marking(protocol_df: pd.DataFrame, H: float, init_marking: dict) -> pd.DataFrame:
    """Replay per-place updates in file order to obtain a piecewise-constant global marking table W(t)."""
    dfp = protocol_df.copy()
    dfp["_seq"] = np.arange(len(dfp), dtype=np.int64)
    dfp = dfp.sort_values(["Time", "_seq"], kind="mergesort")

    marking = dict(init_marking)
    times, snaps = [], []

    for t, g in dfp.groupby("Time", sort=True):
        t = float(t)
        if t > H:
            break
        for _, r in g.iterrows():
            marking[str(r["Place"])] = float(r["Marking"])
        times.append(t)
        snaps.append(marking.copy())

    if len(times) == 0 or times[0] != 0.0:
        times = [0.0] + times
        snaps = [dict(init_marking)] + snaps
    if times[-1] != H:
        times.append(H)
        snaps.append(snaps[-1].copy())

    W = pd.DataFrame(snaps, index=pd.Index(times, name="Time")).sort_index().ffill().fillna(0.0)
    return W


def integrate_indicator(index: pd.Index, indicator: pd.Series) -> float:
    """Left-Riemann integral of a boolean-ish indicator over a piecewise-constant grid."""
    t = index.to_numpy(dtype=float)
    if len(t) < 2:
        return 0.0
    dt = t[1:] - t[:-1]
    y = indicator.astype(float).to_numpy()
    return float((y[:-1] * dt).sum())


# Downtimes from the event log
def load_event_log(path: str) -> pd.DataFrame:
    """Read the PySPN event log (columns Time_Stamp, ID, Event)."""
    ev = pd.read_csv(path).rename(columns={"Time_Stamp": "Time"})
    ev["Time"] = pd.to_numeric(ev["Time"], errors="coerce")
    ev["Event"] = ev["Event"].astype(str).str.strip()
    ev = ev.dropna(subset=["Time", "Event"]).sort_values("Time")
    return ev[["Time", "ID", "Event"]].copy()


def downtime_from_events_stateful(ev: pd.DataFrame, H: float, fail_event: str, repair_event: str) -> float:
    """Total downtime as time from Fail->Repair (stateful; extra Repair events are ignored)."""
    down = False
    t_down = None
    total = 0.0

    for _, r in ev.sort_values("Time").iterrows():
        t = float(r["Time"])
        e = r["Event"]
        if t > H:
            break
        if e == fail_event and not down:
            down = True
            t_down = t
        elif e == repair_event and down:
            total += max(0.0, min(H, t) - float(t_down))
            down = False
            t_down = None

    if down and t_down is not None:
        total += max(0.0, H - float(t_down))
    return float(total)


def line_downtime_from_events(
    ev: pd.DataFrame,
    H: float,
    fail_events=("Fail M1", "Fail M2", "Fail Asm"),
    repair_events=("Repair M1", "Repair M2", "Repair Asm"),
) -> float:
    """Union downtime: time where any asset is down, reconstructed from the event log."""
    assets = ["M1", "M2", "Asm"]
    down = {a: False for a in assets}

    fail_map = {fail_events[0]: "M1", fail_events[1]: "M2", fail_events[2]: "Asm"}
    rep_map = {repair_events[0]: "M1", repair_events[1]: "M2", repair_events[2]: "Asm"}

    ev2 = ev.sort_values("Time")
    last_t = 0.0
    total = 0.0

    def any_down() -> bool:
        return down["M1"] or down["M2"] or down["Asm"]

    for _, r in ev2.iterrows():
        t = float(r["Time"])
        if t > H:
            break
        if t > last_t and any_down():
            total += (t - last_t)

        e = r["Event"]
        if e in fail_map:
            a = fail_map[e]
            if not down[a]:
                down[a] = True
        elif e in rep_map:
            a = rep_map[e]
            if down[a]:
                down[a] = False

        last_t = t

    if H > last_t and any_down():
        total += (H - last_t)

    return float(total)


# KPI computation
def compute_kpis(rep_dir: Path, horizon: float, n_tech: int) -> dict:
    """Compute KPIs for one replication directory (protocol + event log)."""
    protocol_path = find_protocol_path(rep_dir)
    prot = load_protocol_any(str(protocol_path))

    init = {
        "M1 Up": 1.0, "M1 Down": 0.0, "M1 Repairing": 0.0,
        "M2 Up": 1.0, "M2 Down": 0.0, "M2 Repairing": 0.0,
        "Asm Up": 1.0, "Asm Down": 0.0, "Asm Repairing": 0.0, "Asm PM": 0.0,
        "TECH": float(n_tech),
        "Finished": 0.0,
    }
    W = replay_marking(prot, horizon, init)

    finished_units = int(round(float(W.get("Finished", 0.0).iloc[-1])))

    tech_tokens = W.get("TECH", float(n_tech))
    tech_busy = integrate_indicator(W.index, tech_tokens < float(n_tech))
    asm_pm_time = integrate_indicator(W.index, (W.get("Asm PM", 0.0) > 0))

    # downtimes and arrivals come from the event log
    ev = load_event_log(str(find_eventlog_path(rep_dir)))
    arrivals = int((ev["Event"] == "Order arrival").sum())
    downtime_M1 = downtime_from_events_stateful(ev, horizon, "Fail M1", "Repair M1")
    downtime_M2 = downtime_from_events_stateful(ev, horizon, "Fail M2", "Repair M2")
    downtime_ASM = downtime_from_events_stateful(ev, horizon, "Fail Asm", "Repair Asm")
    line_down = line_downtime_from_events(ev, horizon)
    backlog = int(max(0, arrivals - finished_units))

    downtime_total = float(downtime_M1 + downtime_M2 + downtime_ASM)

    return dict(
        finished_units=finished_units,
        arrivals=arrivals,
        backlog=backlog,
        downtime_M1_h=float(downtime_M1),
        downtime_M2_h=float(downtime_M2),
        downtime_ASM_h=float(downtime_ASM),
        downtime_total_h=float(downtime_total),
        tech_busy_h=float(tech_busy),
        asm_pm_time_h=float(asm_pm_time),
        line_downtime_h=float(line_down),
    )


# Confidence intervals, objectives, ranking
def _validate_confidence_level(confidence_level: float) -> float:
    confidence_level = float(confidence_level)
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1.")
    return confidence_level


def _ci_critical_value(confidence_level: float, df: int) -> float:
    confidence_level = _validate_confidence_level(confidence_level)
    tail_prob = 0.5 + confidence_level / 2.0
    return float(student_t.ppf(tail_prob, df=max(1, int(df))))


def mean_ci(x: np.ndarray, confidence_level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t confidence interval. Returns (mu, lo, hi)."""
    confidence_level = _validate_confidence_level(confidence_level)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(x))
    if n == 1:
        return mu, mu, mu
    s = float(np.std(x, ddof=1))
    se = s / np.sqrt(n)
    crit = _ci_critical_value(confidence_level, df=n - 1)
    lo, hi = mu - crit * se, mu + crit * se
    return mu, lo, hi


def add_objectives(
    df_rep: pd.DataFrame,
    cost: dict,
    weights: dict,
) -> pd.DataFrame:
    df = df_rep.copy()

    if "backlog" in df.columns:
        df["backlog"] = pd.to_numeric(df["backlog"], errors="coerce").fillna(0.0)
    if "horizon_hours" in df.columns:
        horizon = pd.to_numeric(df["horizon_hours"], errors="coerce").replace(0.0, np.nan)
        df["throughput_per_h"] = df["finished_units"] / horizon
    else:
        df["throughput_per_h"] = np.nan

    df["total_cost"] = (
        df["downtime_M1_h"] * float(cost.get("downtime_M1_per_h", 0.0)) +
        df["downtime_M2_h"] * float(cost.get("downtime_M2_per_h", 0.0)) +
        df["downtime_ASM_h"] * float(cost.get("downtime_ASM_per_h", 0.0)) +
        df["tech_busy_h"] * float(cost.get("tech_busy_per_h", 0.0)) +
        df["asm_pm_time_h"] * float(cost.get("asm_pm_per_h", 0.0)) +
        df["backlog"].fillna(0.0) * float(cost.get("backlog_per_unit", 0.0))
    )

    df["score"] = (
        float(weights.get("finished_units", 0.0)) * df["finished_units"] +
        float(weights.get("line_downtime_h", 0.0)) * df["line_downtime_h"] +
        float(weights.get("tech_busy_h", 0.0)) * df["tech_busy_h"]
    )
    return df


def aggregate_candidate_level(
    df_rep_with_obj: pd.DataFrame,
    confidence_level: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (df_summary, df_rank)."""
    confidence_level = _validate_confidence_level(confidence_level)
    # mean and CI per candidate
    H = float(np.nanmax(df_rep_with_obj.get("horizon_hours", np.nan))) if "horizon_hours" in df_rep_with_obj.columns else np.nan

    metrics = [
        ("finished_units", (0.0, float("inf"))),
        ("throughput_per_h", (0.0, float("inf"))),
        ("backlog", (0.0, float("inf"))),
        ("line_downtime_h", (0.0, H) if np.isfinite(H) else None),
        ("tech_busy_h", (0.0, H) if np.isfinite(H) else None),
        ("asm_pm_time_h", (0.0, H) if np.isfinite(H) else None),
        ("downtime_M1_h", (0.0, H) if np.isfinite(H) else None),
        ("downtime_M2_h", (0.0, H) if np.isfinite(H) else None),
        ("downtime_ASM_h", (0.0, H) if np.isfinite(H) else None),
        ("downtime_total_h", (0.0, 3.0 * H) if np.isfinite(H) else None),
        ("total_cost", (0.0, float("inf"))),
        ("score", None),
    ]

    summary_rows = []
    for cand, g in df_rep_with_obj.groupby("candidate"):
        label = g.get("candidate_label", pd.Series([cand])).iloc[0] if "candidate_label" in g.columns else cand
        row = {"candidate": cand, "candidate_label": label, "n_rep": int(len(g))}
        for m, bounds in metrics:
            mu, lo, hi = mean_ci(g[m].values, confidence_level=confidence_level)
            if bounds is not None and np.isfinite(bounds[0]):
                lo = max(bounds[0], lo)
            if bounds is not None and np.isfinite(bounds[1]):
                hi = min(bounds[1], hi)
            row[f"{m}_mean"] = mu
            row[f"{m}_ci_lo"] = lo
            row[f"{m}_ci_hi"] = hi
        if np.isfinite(H) and H > 0:
            row["throughput_per_h_mean"] = row["finished_units_mean"] / H
            row["tech_util_mean"] = row["tech_busy_h_mean"] / H
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)

    # ranking table
    rank_rows = []
    for cand, g in df_rep_with_obj.groupby("candidate"):
        label = g.get("candidate_label", pd.Series([cand])).iloc[0] if "candidate_label" in g.columns else cand
        row = dict(candidate=cand, candidate_label=label, n_rep=int(len(g)))
        for metric in [
            "total_cost", "score", "finished_units", "throughput_per_h", "backlog",
            "line_downtime_h", "tech_busy_h", "asm_pm_time_h", "downtime_total_h",
        ]:
            mu, lo, hi = mean_ci(g[metric].values, confidence_level=confidence_level)
            row[f"{metric}_mean"] = mu
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
        row["line_downtime_mean"] = row["line_downtime_h_mean"]
        row["tech_busy_mean"] = row["tech_busy_h_mean"]
        rank_rows.append(row)
    df_rank = pd.DataFrame(rank_rows)
    return df_summary, df_rank


def rank_candidates(
    df_rank: pd.DataFrame,
    objective_key: str = "min_total_cost",
) -> pd.DataFrame:
    spec = get_objective_spec(objective_key)
    metric = spec["metric"]
    primary_col = f"{metric}_mean"
    primary_lo_col = f"{metric}_ci_lo"
    primary_hi_col = f"{metric}_ci_hi"

    if primary_col not in df_rank.columns:
        raise KeyError(f"Column {primary_col} required for ranking objective {objective_key} was not found.")

    df = df_rank.copy()
    sort_cols = [primary_col]
    ascending = [spec["direction"] == "min"]
    for col, asc in spec.get("tie_breakers", []):
        if col in df.columns and col not in sort_cols:
            sort_cols.append(col)
            ascending.append(bool(asc))

    df = df.sort_values(sort_cols, ascending=ascending)
    df = df.reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["primary_objective_key"] = objective_key
    df["primary_objective_metric"] = metric
    df["primary_objective_direction"] = spec["direction"]
    df["primary_objective_label"] = spec["label"]
    df["primary_objective_short_label"] = spec.get("short_label", spec["label"])
    df["primary_objective_mean"] = df[primary_col]
    df["primary_objective_ci_lo"] = df[primary_lo_col]
    df["primary_objective_ci_hi"] = df[primary_hi_col]
    return df


# Run all candidates and replications
def _stable_seed(*parts: str) -> int:
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)  # fits in 32-bit range


def run_experiment(
    base_cfg: dict,
    repair_policies: Iterable[str],
    pm_options: Iterable[bool],
    tech_options: Iterable[int],
    R: int,
    run_root: Path,
    *,
    force_rerun: bool = False,
    save_event_log: bool = True,
    seed_tag: str = "default",
    progress_cb: Callable[[float, str], None] | None = None,
    cost: dict | None = None,
    weights: dict | None = None,
    objective_key: str = "min_total_cost",
    confidence_level: float = 0.95,
) -> dict:
    """
    Runs the full candidate set with R replications each.

    Returns dict with:
      - df_rep: replication-level KPIs + objectives
      - df_summary: candidate-level KPIs + CI
      - df_rank: candidate ranking (candidate-level objectives + CI + rank)
      - best: dict for top-ranked candidate
      - run_root: Path to results folder
    """
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    candidates = generate_candidates(base_cfg, repair_policies, pm_options, tech_options)
    candidate_cfgs = {name: cfg for (name, cfg) in candidates}

    total_runs = max(1, len(candidates) * int(R))
    done = 0

    rows: list[dict] = []

    for cand_name, cfg in candidates:
        for rep in range(int(R)):
            rep_dir = run_root / "results" / cand_name / f"rep_{rep:03d}"
            run_dir = rep_dir / "run"
            ensure_output_dirs(rep_dir)

            # skip if already done
            already_done = False
            if not force_rerun:
                try:
                    _ = find_protocol_path(rep_dir)
                    already_done = True
                except FileNotFoundError:
                    already_done = False

            if not already_done:
                seed = _stable_seed(seed_tag, cand_name, str(rep))
                run_simulation(
                    cfg,
                    out_dir=str(run_dir),
                    seed=seed,
                    verbosity=0,
                    protocol=True,
                    event_log=bool(save_event_log),
                )

            k = compute_kpis(
                rep_dir=rep_dir,
                horizon=float(cfg["horizon_hours"]),
                n_tech=int(cfg["n_tech"]),
            )
            k.update({
                "candidate": cand_name,
                "candidate_label": cfg.get("candidate_label", cand_name),
                "rep": rep,
                "horizon_hours": float(cfg["horizon_hours"]),
                "n_tech": int(cfg["n_tech"]),
                "repair_policy": cfg.get("repair_policy", ""),
                "pm_enabled": bool(cfg.get("pm_enabled", False)),
            })
            rows.append(k)

            done += 1
            if progress_cb is not None:
                progress_cb(done / total_runs, f"{cand_name} (rep {rep+1}/{R})")

    df_rep = pd.DataFrame(rows)

    # objectives
    if cost is None:
        cost = dict(
            downtime_M1_per_h=200.0,
            downtime_M2_per_h=200.0,
            downtime_ASM_per_h=300.0,
            tech_busy_per_h=80.0,
            asm_pm_per_h=150.0,
            backlog_per_unit=500.0,
        )
    if weights is None:
        weights = dict(
            finished_units=1.0,
            line_downtime_h=-1.0,
            tech_busy_h=-0.5,
        )

    df_rep = add_objectives(df_rep, cost=cost, weights=weights)

    confidence_level = _validate_confidence_level(confidence_level)
    df_summary, df_rank = aggregate_candidate_level(df_rep, confidence_level=confidence_level)
    df_rank = rank_candidates(df_rank, objective_key=objective_key)

    best = df_rank.iloc[0].to_dict() if len(df_rank) else {}

    return dict(
        df_rep=df_rep,
        df_summary=df_summary.sort_values(
            ["finished_units_mean", "line_downtime_h_mean"],
            ascending=[False, True],
        ).reset_index(drop=True),
        df_rank=df_rank,
        best=best,
        run_root=run_root,
        candidates=[(n, c.get("candidate_label", n)) for (n, c) in candidates],
        candidate_cfgs=candidate_cfgs,
        base_cfg=dict(base_cfg),
        cost=cost,
        weights=weights,
        objective_key=objective_key,
        rank_primary=objective_key,
        objective_spec=get_objective_spec(objective_key),
        R=int(R),
        seed_tag=str(seed_tag),
        repair_policies=list(repair_policies),
        pm_options=[bool(x) for x in pm_options],
        tech_options=[int(x) for x in tech_options],
        save_event_log=bool(save_event_log),
        confidence_level=float(confidence_level),
    )
