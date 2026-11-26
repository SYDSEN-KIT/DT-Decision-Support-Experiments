from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from components.spn_io import export_spn_pnml
from spn_model import build_spn
from dt_experiment import get_objective_spec, mean_ci as _mean_ci, _stable_seed, _validate_confidence_level


def default_representative_candidates(df_rank: pd.DataFrame, n: int = 3) -> list[str]:
    if df_rank is None or df_rank.empty:
        return []
    n = max(1, int(n))
    ordered = df_rank.sort_values("rank").reset_index(drop=True)
    if len(ordered) <= n:
        return ordered["candidate"].tolist()

    if n == 1:
        idxs = [0]
    else:
        idxs = np.linspace(0, len(ordered) - 1, num=n)
        idxs = [int(round(v)) for v in idxs]

    seen = []
    for i in idxs:
        cand = ordered.iloc[max(0, min(len(ordered) - 1, i))]["candidate"]
        if cand not in seen:
            seen.append(cand)
    return seen


def default_ranking_candidates(df_rank: pd.DataFrame, top_n: int = 5) -> list[str]:
    if df_rank is None or df_rank.empty:
        return []
    top_n = max(1, int(top_n))
    return df_rank.sort_values("rank").head(top_n)["candidate"].tolist()


def _candidate_label_map(df_rank: pd.DataFrame) -> dict[str, str]:
    if df_rank is None or df_rank.empty:
        return {}
    return dict(zip(df_rank["candidate"], df_rank["candidate_label"]))


def _ordered_candidate_frame(df_rep: pd.DataFrame, candidate: str) -> pd.DataFrame:
    g = df_rep[df_rep["candidate"] == candidate].copy()
    if "rep" in g.columns:
        g = g.sort_values("rep")
    return g.reset_index(drop=True)


def build_convergence_dataframe(
    df_rep: pd.DataFrame,
    objective_key: str,
    candidates: list[str],
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    confidence_level = _validate_confidence_level(confidence_level)
    rows: list[dict] = []
    spec = get_objective_spec(objective_key)
    primary = spec["metric"]
    if primary not in df_rep.columns:
        raise KeyError(f"Primary objective column '{primary}' not found in df_rep.")

    for cand in candidates:
        g = _ordered_candidate_frame(df_rep, cand)
        vals = g[primary].to_numpy(dtype=float)
        reps = g["rep"].to_numpy(dtype=int) if "rep" in g.columns else np.arange(len(g), dtype=int)
        label = g["candidate_label"].iloc[0] if len(g) else cand
        for i in range(1, len(vals) + 1):
            mu, lo, hi = _mean_ci(vals[:i], confidence_level=confidence_level)
            rows.append(
                {
                    "candidate": cand,
                    "candidate_label": label,
                    "rep_count": i,
                    "rep_max_index": int(reps[i - 1]),
                    "objective_mean": mu,
                    "objective_ci_lo": lo,
                    "objective_ci_hi": hi,
                    "objective_ci_width": hi - lo,
                    "objective_ci_half_width": (hi - lo) / 2.0,
                    "primary_objective": objective_key,
                    "primary_metric": primary,
                }
            )
    return pd.DataFrame(rows)


def _rank_candidates_at_n(
    df_rep: pd.DataFrame,
    rep_count: int,
    objective_key: str,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    confidence_level = _validate_confidence_level(confidence_level)
    if rep_count <= 0:
        raise ValueError("rep_count must be >= 1")

    spec = get_objective_spec(objective_key)
    primary = spec["metric"]
    sub = df_rep[df_rep["rep"] < rep_count].copy()
    rows: list[dict] = []
    tracked_metrics = ["total_cost", "score", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h"]
    for cand, g in sub.groupby("candidate"):
        label = g["candidate_label"].iloc[0] if "candidate_label" in g.columns else cand
        row = {
            "candidate": cand,
            "candidate_label": label,
        }
        for metric in tracked_metrics:
            if metric in g.columns:
                mu, lo, hi = _mean_ci(g[metric].to_numpy(dtype=float), confidence_level=confidence_level)
                row[f"{metric}_mean"] = mu
                row[f"{metric}_ci_lo"] = lo
                row[f"{metric}_ci_hi"] = hi
        row["line_downtime_mean"] = row.get("line_downtime_h_mean", float("nan"))
        row["tech_busy_mean"] = row.get("tech_busy_h_mean", float("nan"))
        rows.append(row)

    df_rank_n = pd.DataFrame(rows)
    if df_rank_n.empty:
        return df_rank_n

    sort_cols = [f"{primary}_mean"]
    ascending = [spec["direction"] == "min"]
    for col, asc in spec.get("tie_breakers", []):
        if col in df_rank_n.columns and col not in sort_cols:
            sort_cols.append(col)
            ascending.append(bool(asc))
    df_rank_n = df_rank_n.sort_values(sort_cols, ascending=ascending)
    df_rank_n = df_rank_n.reset_index(drop=True)
    df_rank_n["rank"] = np.arange(1, len(df_rank_n) + 1)
    df_rank_n["rep_count"] = int(rep_count)
    return df_rank_n


def build_ranking_stability_dataframe(
    df_rep: pd.DataFrame,
    objective_key: str,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    confidence_level = _validate_confidence_level(confidence_level)
    if df_rep.empty:
        return pd.DataFrame()
    max_rep = int(df_rep["rep"].max()) + 1
    frames = []
    for rep_count in range(1, max_rep + 1):
        frames.append(_rank_candidates_at_n(df_rep, rep_count=rep_count, objective_key=objective_key, confidence_level=confidence_level))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_final_ranking_table(
    df_rank: pd.DataFrame,
    objective_key: str,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    confidence_level = _validate_confidence_level(confidence_level)
    spec = get_objective_spec(objective_key)
    metric = spec["metric"]
    objective_label = spec.get("short_label", spec["label"])
    out = df_rank.sort_values("rank").copy()
    out["primary_objective"] = objective_key
    out["primary_metric"] = metric
    out["primary_objective_label"] = objective_label
    out["primary_objective_mean"] = out[f"{metric}_mean"]
    out["confidence_level"] = confidence_level
    out["primary_objective_ci_lo"] = out[f"{metric}_ci_lo"]
    out["primary_objective_ci_hi"] = out[f"{metric}_ci_hi"]
    cols = [
        "rank",
        "candidate",
        "candidate_label",
        "n_rep",
        "primary_objective",
        "confidence_level",
        "primary_metric",
        "primary_objective_label",
        "primary_objective_mean",
        "primary_objective_ci_lo",
        "primary_objective_ci_hi",
        "total_cost_mean",
        "total_cost_ci_lo",
        "total_cost_ci_hi",
        "score_mean",
        "score_ci_lo",
        "score_ci_hi",
        "finished_units_mean",
        "line_downtime_mean",
        "tech_busy_mean",
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols].reset_index(drop=True)


def _save_line_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str,
    out_path: Path,
    xlabel: str,
    ylabel: str,
    title: str,
    invert_y: bool = False,
    integer_y_ticks: bool = False,
    y_tick_min: int | None = None,
    y_tick_max: int | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if not df.empty:
        for label, g in df.groupby(label_col):
            g = g.sort_values(x_col)
            ax.plot(g[x_col].to_numpy(dtype=float), g[y_col].to_numpy(dtype=float), marker="o", markersize=3, label=str(label))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if integer_y_ticks and not df.empty:
        observed_min = int(np.floor(df[y_col].min()))
        observed_max = int(np.ceil(df[y_col].max()))
        tick_min = observed_min if y_tick_min is None else int(y_tick_min)
        tick_max = observed_max if y_tick_max is None else int(y_tick_max)
        if tick_max >= tick_min:
            ticks = np.arange(tick_min, tick_max + 1, 1)
            ax.set_yticks(ticks)
            ax.set_ylim(tick_min - 0.1, tick_max + 0.1)
    if invert_y:
        ax.invert_yaxis()
    if not df.empty:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_latex_table(df: pd.DataFrame, out_path: Path, float_format: str = "%.3f") -> None:
    try:
        latex = df.to_latex(index=False, escape=True, float_format=lambda x: float_format % x)
    except Exception:
        latex = df.to_string(index=False)
    out_path.write_text(latex, encoding="utf-8")


def export_candidate_pnmls(candidate_cfgs: dict[str, dict], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for candidate, cfg in candidate_cfgs.items():
        spn, _ = build_spn(cfg)
        out_path = output_dir / f"{candidate}.pnml"
        export_spn_pnml(
            spn,
            path=str(out_path),
            net_id=f"net_{candidate}",
            net_name=str(cfg.get("candidate_label", candidate)),
            metadata={
                "candidate": candidate,
                "candidate_label": str(cfg.get("candidate_label", candidate)),
                "config": cfg,
            },
        )
        paths[candidate] = str(out_path)
    return paths


def write_execution_spec(
    *,
    output_dir: Path,
    res: dict,
    representative_candidates: list[str],
    ranking_candidates: list[str],
    pnml_paths: dict[str, str],
    ci_mode: Literal["half_width", "width"] = "half_width",
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    label_map = _candidate_label_map(res["df_rank"])
    R = int(res.get("R", 0))
    seed_tag = str(res.get("seed_tag", "default"))
    for cand in res.get("candidate_cfgs", {}).keys():
        for rep in range(R):
            seed_rows.append(
                {
                    "candidate": cand,
                    "candidate_label": label_map.get(cand, cand),
                    "rep": rep,
                    "seed": _stable_seed(seed_tag, cand, str(rep)),
                }
            )
    seed_df = pd.DataFrame(seed_rows)
    seed_csv = output_dir / "seed_assignments.csv"
    seed_df.to_csv(seed_csv, index=False)

    confidence_level = float(res.get("confidence_level", 0.95))
    ci_label = "half-width" if ci_mode == "half_width" else "full width"

    spec = {
        "run_root": str(res.get("run_root")),
        "objective_key": res.get("objective_key", res.get("rank_primary")),
        "rank_primary": res.get("rank_primary"),
        "objective_spec": res.get("objective_spec"),
        "replications_per_candidate": R,
        "seed_tag": seed_tag,
        "confidence_level": confidence_level,
        "base_cfg": res.get("base_cfg"),
        "cost": res.get("cost"),
        "weights": res.get("weights"),
        "repair_policies": list(res.get("repair_policies", [])),
        "pm_options": list(res.get("pm_options", [])),
        "tech_options": list(res.get("tech_options", [])),
        "candidate_cfgs": res.get("candidate_cfgs"),
        "representative_candidates": [
            {"candidate": c, "candidate_label": label_map.get(c, c)} for c in representative_candidates
        ],
        "ranking_candidates": [
            {"candidate": c, "candidate_label": label_map.get(c, c)} for c in ranking_candidates
        ],
        "pnml_files": {k: str(Path(v).relative_to(output_dir.parent)) for k, v in pnml_paths.items()},
        "seed_assignment_file": str(seed_csv.relative_to(output_dir.parent)),
        "experiment_formulation": {
            "decision_variable_families": ["repair_policy", "pm_enabled", "n_tech"],
            "decision_goal_key": res.get("objective_key", res.get("rank_primary")),
            "primary_objective": res.get("rank_primary"),
            "confidence_interval": {
                "confidence_level": confidence_level,
                "interval_measure_for_plot": ci_label,
            },
            "sampling_plan": {
                "replications_per_candidate": R,
                "common_seed_tag": seed_tag,
                "deterministic_seed_assignment": True,
            },
        },
    }
    spec_path = output_dir / "execution_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec_path, seed_csv


def _zip_folder(folder: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path != zip_path:
                zf.write(path, arcname=path.relative_to(folder))
    return zip_path


def generate_paper_artifacts(
    res: dict,
    *,
    representative_candidates: list[str] | None = None,
    ranking_candidates: list[str] | None = None,
    top_n_ranking: int = 5,
    ci_mode: Literal["half_width", "width"] = "half_width",
    output_dir: str | Path | None = None,
    confidence_level: float | None = None,
) -> dict:
    df_rep = res["df_rep"].copy()
    df_rank = res["df_rank"].copy()
    objective_key = str(res.get("objective_key", res.get("rank_primary", "min_total_cost")))
    spec = get_objective_spec(objective_key)
    confidence_level = float(res.get("confidence_level", 0.95) if confidence_level is None else confidence_level)
    confidence_level = _validate_confidence_level(confidence_level)
    confidence_pct = round(confidence_level * 100.0, 1)
    confidence_str = f"{confidence_pct:g}%"

    if representative_candidates is None or len(representative_candidates) == 0:
        representative_candidates = default_representative_candidates(df_rank, n=3)
    if ranking_candidates is None or len(ranking_candidates) == 0:
        ranking_candidates = default_ranking_candidates(df_rank, top_n=top_n_ranking)

    representative_candidates = [c for c in representative_candidates if c in set(df_rank["candidate"].tolist())]
    ranking_candidates = [c for c in ranking_candidates if c in set(df_rank["candidate"].tolist())]

    if output_dir is None:
        output_dir = Path(res["run_root"]) / "paper_outputs"
    output_dir = Path(output_dir)
    figs_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    artifacts_dir = output_dir / "artifacts"
    pnml_dir = artifacts_dir / "pnml_models"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    conv_df = build_convergence_dataframe(df_rep, objective_key=objective_key, candidates=representative_candidates, confidence_level=confidence_level)
    conv_csv = tables_dir / "primary_objective_convergence.csv"
    conv_df.to_csv(conv_csv, index=False)
    conv_png = figs_dir / "figure_convergence_primary_objective.png"
    objective_label = spec.get("short_label", spec["label"])
    _save_line_plot(
        conv_df,
        x_col="rep_count",
        y_col="objective_mean",
        label_col="candidate_label",
        out_path=conv_png,
        xlabel="Replication count",
        ylabel=f"Cumulative mean of {objective_label}",
        title=f"Convergence of {objective_label} across replication count",
    )

    ci_col = "objective_ci_half_width" if ci_mode == "half_width" else "objective_ci_width"
    ci_label = f"{confidence_str} CI half-width" if ci_mode == "half_width" else f"{confidence_str} CI width"
    ci_csv = tables_dir / f"primary_objective_ci_{ci_mode}.csv"
    keep_cols = [c for c in ["candidate", "candidate_label", "rep_count", ci_col, "primary_objective", "primary_metric"] if c in conv_df.columns]
    conv_df[keep_cols].assign(confidence_level=confidence_level).to_csv(ci_csv, index=False)
    ci_png = figs_dir / f"figure_ci_{ci_mode}_vs_replication.png"
    _save_line_plot(
        conv_df,
        x_col="rep_count",
        y_col=ci_col,
        label_col="candidate_label",
        out_path=ci_png,
        xlabel="Replication count",
        ylabel=ci_label,
        title=f"{ci_label} versus replication count",
    )

    rank_df = build_ranking_stability_dataframe(df_rep, objective_key=objective_key, confidence_level=confidence_level)
    rank_df = rank_df[rank_df["candidate"].isin(ranking_candidates)].copy()
    ranking_csv = tables_dir / "policy_ranking_stability.csv"
    rank_df.to_csv(ranking_csv, index=False)
    ranking_png = figs_dir / "figure_policy_ranking_stability.png"
    _save_line_plot(
        rank_df,
        x_col="rep_count",
        y_col="rank",
        label_col="candidate_label",
        out_path=ranking_png,
        xlabel="Replication count",
        ylabel="Rank",
        title="Policy ranking as a function of replication count",
        integer_y_ticks=True,
        y_tick_min=1,
        y_tick_max=max(5, int(np.ceil(rank_df["rank"].max()))) if not rank_df.empty else 5,
    )

    final_table = build_final_ranking_table(df_rank, objective_key=objective_key, confidence_level=confidence_level)
    final_csv = tables_dir / "final_policy_ranking.csv"
    final_tex = tables_dir / "final_policy_ranking.tex"
    final_table.to_csv(final_csv, index=False)
    _save_latex_table(final_table, final_tex)

    pnml_paths = export_candidate_pnmls(res.get("candidate_cfgs", {}), output_dir=pnml_dir)
    spec_path, seed_csv = write_execution_spec(
        output_dir=artifacts_dir,
        res=res,
        representative_candidates=representative_candidates,
        ranking_candidates=ranking_candidates,
        pnml_paths=pnml_paths,
        ci_mode=ci_mode,
    )

    bundle_zip = _zip_folder(output_dir, output_dir / "decision_package_bundle.zip")

    return {
        "output_dir": str(output_dir),
        "zip_path": str(bundle_zip),
        "figures": {
            "convergence": str(conv_png),
            "ci": str(ci_png),
            "ranking_stability": str(ranking_png),
        },
        "tables": {
            "convergence_csv": str(conv_csv),
            "ci_csv": str(ci_csv),
            "ranking_csv": str(ranking_csv),
            "final_ranking_csv": str(final_csv),
            "final_ranking_tex": str(final_tex),
        },
        "artifacts": {
            "execution_spec": str(spec_path),
            "seed_assignments": str(seed_csv),
            "pnml_dir": str(pnml_dir),
        },
        "representative_candidates": representative_candidates,
        "ranking_candidates": ranking_candidates,
        "ci_mode": ci_mode,
        "confidence_level": confidence_level,
    }
