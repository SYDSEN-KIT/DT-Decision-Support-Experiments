import time
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from dt_experiment import run_experiment, strategy_explanations, get_objective_spec, list_objective_keys
from paper_outputs import generate_paper_artifacts, default_representative_candidates, default_ranking_candidates

from spn_model import build_spn
from components.spn_visualization import draw_spn


st.set_page_config(page_title="DT Simulation Decision Support", layout="wide")

def _inject_css():
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        /* Sidebar background */
        section[data-testid='stSidebar'] { background-color: #2F9682; }
        section[data-testid='stSidebar'] a { color: white !important; }
        section[data-testid='stSidebar'] label { color: white !important; }
        section[data-testid='stSidebar'] input, section[data-testid='stSidebar'] textarea {
            background: rgba(255,255,255,0.12) !important;
            color: black !important;
        }
        section[data-testid='stSidebar'] div[data-baseweb='select'] > div {
            background: rgba(255,255,255,0.12) !important;
            color: white !important;
        }

        h1, h2, h3 { letter-spacing: -0.02em; }
        div[data-testid='stMetric'] { padding: 0.75rem 0.75rem; border-radius: 16px; border: 1px solid rgba(49,51,63,0.12); }
        hr { margin: 1.0rem 0; }
        div[data-testid='stDataFrame'] { border-radius: 16px; overflow: hidden; }
                /* Multiselect selected chips/tags in sidebar */
        section[data-testid="stSidebar"] span[data-baseweb="tag"],
        section[data-testid="stSidebar"] div[data-baseweb="tag"] {
            background-color: #585AA6 !important;
            color: #ffffff !important;
            border: 1px solid rgba(255,255,255,0.25) !important;
        }
        section[data-testid="stSidebar"] span[data-baseweb="tag"] svg,
        section[data-testid="stSidebar"] div[data-baseweb="tag"] svg {
            fill: #ffffff !important;
        }

</style>
        """,
        unsafe_allow_html=True,
    )

_inject_css()

st.title("Simulation-Based Decision Support — SPN Digital Twin")
st.caption("Choose experiment variables → run simulations → compare KPIs + uncertainty + recommendation.")


def _metric_display_name(metric: str) -> str:
    return {
        "total_cost": "Total financial cost",
        "line_downtime_h": "System downtime",
        "downtime_total_h": "Total machine downtime",
        "finished_units": "Finished units",
        "backlog": "Backlog",
        "tech_busy_h": "Technician busy time",
        "score": "Weighted performance score",
    }.get(metric, metric.replace("_", " ").title())


def _format_metric_value(metric: str, value: float) -> str:
    try:
        value = float(value)
    except Exception:
        return "—"
    if not np.isfinite(value):
        return "—"
    if metric in {"finished_units", "backlog"}:
        return f"{value:.1f}"
    if metric in {"line_downtime_h", "downtime_total_h", "tech_busy_h"}:
        return f"{value:.2f} h"
    if metric == "score":
        return f"{value:.2f}"
    return f"{value:.2f}"


def _winner_spn_graph(cfg: dict):
    """SPN of one candidate as a graphviz graph. Streamlit draws it in the browser."""
    spn, _ = build_spn(cfg)
    return draw_spn(spn, show=False, render=False)



# Sidebar
with st.sidebar:
    st.image(str(Path(__file__).parent / 'assets' / 'logo.jpeg'), use_container_width=True)
    st.header("Model settings")

    horizon_hours = st.number_input("Simulation horizon (hours)", min_value=1.0, value=168.0, step=1.0)
    expon_param = st.selectbox("Exponential parameter convention", ["mean", "rate"], index=0, help="Matches how your pyspn expects expon(b).")
    fail_only_when_idle = st.checkbox("FAIL_ONLY_WHEN_IDLE", value=True)

    st.divider()
    st.subheader("Arrivals + service times (means, hours)")
    order_interarrival_mean = st.number_input("Order interarrival mean", min_value=0.01, value=3.0, step=0.1)
    m1_service_mean = st.number_input("M1 service mean", min_value=0.01, value=1.0, step=0.1)
    m2_service_mean = st.number_input("M2 service mean", min_value=0.01, value=1.0, step=0.1)
    asm_service_mean = st.number_input("ASM service mean", min_value=0.01, value=1.0, step=0.1)

    st.divider()
    st.subheader("Reliability (MTTF/MTTR, hours)")
    m1_mttf = st.number_input("M1 MTTF", min_value=0.01, value=100.0, step=1.0)
    m2_mttf = st.number_input("M2 MTTF", min_value=0.01, value=100.0, step=1.0)
    asm_mttf = st.number_input("ASM MTTF", min_value=0.01, value=120.0, step=1.0)
    m1_mttr = st.number_input("M1 MTTR", min_value=0.01, value=10.0, step=0.5)
    m2_mttr = st.number_input("M2 MTTR", min_value=0.01, value=10.0, step=0.5)
    asm_mttr = st.number_input("ASM MTTR", min_value=0.01, value=12.0, step=0.5)

    st.divider()
    st.subheader("Candidate design space")
    repair_policies = st.multiselect(
        "Repair dispatch policies",
        ["ASM_FIRST", "M2_FIRST", "FAIR"],
        default=["ASM_FIRST", "M2_FIRST", "FAIR"],
    )
    tech_options = st.multiselect("Technician options", [1, 2, 3], default=[1, 2])

    pm_off = st.checkbox("Include PM OFF candidates", value=True)
    pm_on = st.checkbox("Include PM ON candidates", value=True)
    pm_interval_hours = st.number_input("PM interval (hours)", min_value=1.0, value=72.0, step=1.0, disabled=not pm_on)
    pm_duration_hours = st.number_input("PM duration (hours)", min_value=0.01, value=1.0, step=0.1, disabled=not pm_on)

    callin_enabled = st.checkbox("Enable call-in tech option (applies to all candidates)", value=False)
    callin_delay_hours = st.number_input("Call-in delay (hours)", min_value=0.0, value=4.0, step=1.0, disabled=not callin_enabled)
    callin_amount = st.number_input("Call-in amount (extra tech)", min_value=1, value=1, step=1, disabled=not callin_enabled)

    st.divider()
    st.subheader("Simulation Runs")
    R = st.number_input("Replications per candidate (R)", min_value=1, value=10, step=1)
    confidence_level_pct = st.selectbox(
        "Confidence level for intervals and ranking tables",
        [80, 85, 90, 95, 98, 99],
        index=3,
        help="Used for all reported confidence intervals in the interface, exported tables, and downloadable figures.",
    )
    confidence_level = float(confidence_level_pct) / 100.0
    seed_tag_input = st.text_input(
        "Seed tag (optional)",
        value="",
        help="All random numbers are derived from this tag. Leave empty to use the run timestamp. "
             "Use 20260316_115428 with R = 50 and the default settings to get the results reported in the paper.",
    )
    save_event_log = st.checkbox("Save event log (better downtime)", value=True)
    force_rerun = st.checkbox("Force re-run (ignore cached outputs)", value=False)

    st.divider()
    st.subheader("Decision goal")
    objective_key = st.selectbox(
        "What should the recommendation prioritize?",
        list_objective_keys(),
        index=0,
        format_func=lambda k: get_objective_spec(k)["label"],
        help="Select the main KPI the recommendation should optimize. The app will rank policies using the expected value of that KPI.",
    )
    selected_objective_spec = get_objective_spec(objective_key)
    st.caption(selected_objective_spec.get("description", ""))

    with st.expander("How the recommendation is selected", expanded=False):
        st.markdown(
            "The recommendation is driven by the decision goal you selected above. "
            "For each policy, the app estimates the KPI mean and confidence interval from the replications, then ranks the policies by the selected KPI. "
            "If two policies are very close on the main KPI, the ranking uses supporting KPIs such as output, downtime, or cost as tie-breakers.\n\n"
            "Available goals include reducing total financial cost, reducing system downtime, reducing backlog, increasing productivity, reducing technician workload, or maximizing a weighted multi-KPI score.\n\n"
            "The weighted score is computed as `w_finished·finished_units + w_line_down·line_downtime_h + w_tech_busy·tech_busy_h`. "
            "Total financial cost is computed as `downtime_M1_h·c1 + downtime_M2_h·c2 + downtime_ASM_h·c3 + tech_busy_h·cTech + asm_pm_time_h·cPM + backlog·cBacklog`."
        )


    with st.expander("Cost model", expanded=False):
        st.caption("Used when you choose 'Lower total financial cost' and also shown as a supporting KPI in the results.")
        c_m1 = st.number_input("Cost: downtime M1 per hour", value=200.0, step=10.0)
        c_m2 = st.number_input("Cost: downtime M2 per hour", value=200.0, step=10.0)
        c_asm = st.number_input("Cost: downtime ASM per hour", value=300.0, step=10.0)
        c_tech = st.number_input("Cost: tech busy per hour", value=80.0, step=5.0)
        c_pm = st.number_input("Cost: ASM PM per hour", value=150.0, step=10.0)
        c_backlog = st.number_input("Cost: backlog penalty per unit", value=500.0, step=10.0)

    with st.expander("Weighted score (optional)", expanded=False):
        st.caption("Used when you choose 'Higher overall weighted performance'.")
        w_finished = st.number_input("Weight: finished_units", value=1.0, step=0.1)
        w_line_down = st.number_input("Weight: line_downtime_h", value=-1.0, step=0.1)
        w_tech_busy = st.number_input("Weight: tech_busy_h", value=-0.5, step=0.1)

    st.divider()
    run_clicked = st.button("Run experiment", type="primary")


# Base config from the sidebar
pm_options = []
if pm_off:
    pm_options.append(False)
if pm_on:
    pm_options.append(True)

if not repair_policies:
    st.warning("Select at least one repair policy in the sidebar.")
    st.stop()

if not tech_options:
    st.warning("Select at least one technician option in the sidebar.")
    st.stop()

if not pm_options:
    st.warning("Select at least one PM option (OFF and/or ON).")
    st.stop()

base_cfg = dict(
    horizon_hours=float(horizon_hours),
    expon_param=str(expon_param),

    order_interarrival_mean=float(order_interarrival_mean),
    m1_service_mean=float(m1_service_mean),
    m2_service_mean=float(m2_service_mean),
    asm_service_mean=float(asm_service_mean),

    m1_mttf=float(m1_mttf), m2_mttf=float(m2_mttf), asm_mttf=float(asm_mttf),
    m1_mttr=float(m1_mttr), m2_mttr=float(m2_mttr), asm_mttr=float(asm_mttr),

    # defaults overwritten per candidate
    n_tech=int(tech_options[0]),
    repair_policy=str(repair_policies[0]),

    FAIL_ONLY_WHEN_IDLE=bool(fail_only_when_idle),

    pm_enabled=False,
    pm_interval_hours=float(pm_interval_hours),
    pm_duration_hours=float(pm_duration_hours),

    callin_enabled=bool(callin_enabled),
    callin_delay_hours=float(callin_delay_hours),
    callin_amount=int(callin_amount),
)

cost = dict(
    downtime_M1_per_h=float(c_m1),
    downtime_M2_per_h=float(c_m2),
    downtime_ASM_per_h=float(c_asm),
    tech_busy_per_h=float(c_tech),
    asm_pm_per_h=float(c_pm),
    backlog_per_unit=float(c_backlog),
)

weights = dict(
    finished_units=float(w_finished),
    line_downtime_h=float(w_line_down),
    tech_busy_h=float(w_tech_busy),
)


# Run
if run_clicked:
    run_root = Path("ui_runs") / time.strftime("%Y%m%d_%H%M%S")
    st.session_state["last_run_root"] = str(run_root)

    progress = st.progress(0.0, text="Starting...")

    def progress_cb(frac: float, msg: str):
        progress.progress(min(1.0, max(0.0, float(frac))), text=msg)

    try:
        res = run_experiment(
            base_cfg=base_cfg,
            repair_policies=repair_policies,
            pm_options=pm_options,
            tech_options=tech_options,
            R=int(R),
            run_root=run_root,
            force_rerun=bool(force_rerun),
            save_event_log=bool(save_event_log),
            seed_tag=seed_tag_input.strip() or str(run_root.name),
            progress_cb=progress_cb,
            cost=cost,
            weights=weights,
            objective_key=str(objective_key),
            confidence_level=float(confidence_level),
        )
        progress.progress(1.0, text="Done.")
        st.success(f"Finished. Results saved under: {run_root}")
        st.session_state["last_results"] = res
        st.session_state.pop("paper_artifacts", None)
    except Exception as e:
        progress.empty()
        st.error(f"Run failed: {e}")
        st.stop()

# show last results if present
res = st.session_state.get("last_results", None)
if res is None:
    st.info("Configure the experiment in the sidebar and click **Run experiment**.")
    st.stop()


df_rank = res["df_rank"]
df_rep = res["df_rep"]
df_summary = res["df_summary"]
best = res["best"]
cfgs = res.get("candidate_cfgs", {})
base_cfg_snapshot = res.get("base_cfg", {})
confidence_level = float(res.get("confidence_level", confidence_level if "confidence_level" in locals() else 0.95))
confidence_pct = confidence_level * 100.0
confidence_label = f"{confidence_pct:g}% CI"
objective_key = str(res.get("objective_key", res.get("rank_primary", "min_total_cost")))
objective_spec = res.get("objective_spec", get_objective_spec(objective_key))
primary_metric = str(objective_spec.get("metric", "total_cost"))
primary_label = str(objective_spec.get("label", _metric_display_name(primary_metric)))
primary_short_label = str(objective_spec.get("short_label", primary_label))

expl = strategy_explanations()

tab_overview, tab_plots, tab_drill, tab_guide, tab_export = st.tabs(
    ["🏆 Overview", "📈 Plots", "🔎 Drill-down", "🧭 Strategy guide", "⬇️ Export"]
)

# Overview tab
with tab_overview:
    st.subheader("Recommendation")
    if best:
        colA, colB, colC, colD = st.columns([2.2, 1, 1, 1])
        with colA:
            st.markdown(f"### ✅ {best.get('candidate_label', best.get('candidate',''))}")
            st.caption(f"Decision goal: **{primary_label}** | Replications: {int(best.get('n_rep', 0))}")
            st.markdown(
                "- A *candidate* is a specific combination of: repair dispatch policy × PM ON/OFF × technician count.\n"
                "- Rankings use candidate-level Monte Carlo estimates with the selected confidence interval setting."
            )
        with colB:
            st.metric(primary_short_label, _format_metric_value(primary_metric, best.get('primary_objective_mean', float('nan'))))
            st.caption(f"{confidence_label}: [{_format_metric_value(primary_metric, best.get('primary_objective_ci_lo', float('nan')))}, {_format_metric_value(primary_metric, best.get('primary_objective_ci_hi', float('nan')))}]")
        with colC:
            st.metric("Total financial cost", _format_metric_value('total_cost', best.get('total_cost_mean', float('nan'))))
            st.caption(f"{confidence_label}: [{best.get('total_cost_ci_lo', float('nan')):.2f}, {best.get('total_cost_ci_hi', float('nan')):.2f}]")
        with colD:
            st.metric("Finished units", _format_metric_value('finished_units', best.get('finished_units_mean', float('nan'))))
            st.caption(f"System downtime (mean): {_format_metric_value('line_downtime_h', best.get('line_downtime_mean', float('nan')))}")

        st.divider()

        st.subheader("Winning candidate model (optional)")
        draw_it = st.checkbox("Draw the winning candidate SPN", value=False, help="Drawn in the browser, no Graphviz installation needed.")
        if draw_it:
            cand_id = best.get("candidate", None)
            if cand_id is None or cand_id not in cfgs:
                st.warning("Could not find the winning candidate configuration.")
            else:
                try:
                    st.graphviz_chart(_winner_spn_graph(cfgs[cand_id]).source)
                    st.caption("SPN of the winning candidate")
                except Exception as e:
                    st.warning(f"Could not draw the SPN: {e}")

        st.divider()

        st.subheader("Ranked candidates (top view)")
        show_cols = [
            "rank", "candidate_label", "n_rep",
            "primary_objective_label", "primary_objective_mean", "primary_objective_ci_lo", "primary_objective_ci_hi",
            "total_cost_mean", "finished_units_mean", "backlog_mean", "line_downtime_h_mean", "tech_busy_h_mean",
        ]
        st.dataframe(df_rank[show_cols], use_container_width=True, hide_index=True)

    else:
        st.warning("No ranking could be computed (empty results).")

# Plots tab
with tab_plots:
    st.subheader("Uncertainty-aware comparisons")

    if len(df_rank):
        st.markdown(f"#### {primary_short_label} (mean ± {confidence_pct:g}% CI)")
        cands = df_rank["candidate_label"].tolist()
        x = np.arange(len(cands), dtype=float)
        mu = df_rank["primary_objective_mean"].to_numpy(dtype=float)
        lo = df_rank["primary_objective_ci_lo"].to_numpy(dtype=float)
        hi = df_rank["primary_objective_ci_hi"].to_numpy(dtype=float)
        yerr = np.vstack([mu - lo, hi - mu])

        fig, ax = plt.subplots()
        ax.errorbar(x, mu, yerr=yerr, fmt="o", capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(cands, rotation=30, ha="right")
        ax.set_ylabel(primary_short_label)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, clear_figure=True)

        st.markdown(f"#### Finished units (mean ± {confidence_pct:g}% CI)")
        if "finished_units_mean" in df_summary.columns:
            cands2 = df_summary["candidate_label"].tolist()
            x2 = np.arange(len(cands2), dtype=float)
            mu2 = df_summary["finished_units_mean"].to_numpy(dtype=float)
            lo2 = df_summary["finished_units_ci_lo"].to_numpy(dtype=float)
            hi2 = df_summary["finished_units_ci_hi"].to_numpy(dtype=float)
            yerr2 = np.vstack([mu2 - lo2, hi2 - mu2])

            fig2, ax2 = plt.subplots()
            ax2.errorbar(x2, mu2, yerr=yerr2, fmt="o", capsize=4)
            ax2.set_xticks(x2)
            ax2.set_xticklabels(cands2, rotation=30, ha="right")
            ax2.set_ylabel("Finished units")
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2, clear_figure=True)

        st.markdown("#### Trade-off: cost vs finished units")
        if "finished_units_mean" in df_rank.columns:
            fig3, ax3 = plt.subplots()
            ax3.scatter(df_rank["total_cost_mean"].to_numpy(), df_rank["finished_units_mean"].to_numpy())
            ax3.set_xlabel("Expected total cost (mean)")
            ax3.set_ylabel("Finished units (mean)")
            ax3.grid(True, alpha=0.3)
            st.pyplot(fig3, clear_figure=True)

        st.markdown("#### Distribution across replications (boxplot)")
        metric = st.selectbox(
            "Choose a metric to compare (replication distributions)",
            ["total_cost", "score", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h"],
            index=max(0, ["total_cost", "score", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h"].index(primary_metric) if primary_metric in ["total_cost", "score", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h"] else 0),
        )
        cand_ids = df_rank["candidate"].tolist()
        data = [df_rep[df_rep["candidate"] == cid][metric].dropna().to_numpy() for cid in cand_ids]

        fig4, ax4 = plt.subplots()
        ax4.boxplot(data, labels=df_rank["candidate_label"].tolist(), showfliers=False)
        ax4.set_ylabel(metric)
        ax4.set_xticklabels(df_rank["candidate_label"].tolist(), rotation=30, ha="right")
        ax4.grid(True, alpha=0.3)
        st.pyplot(fig4, clear_figure=True)

        st.divider()
        st.markdown("#### Downtime decomposition (mean) — where the cost comes from")
        try:
            df_merge = df_summary.merge(df_rank[["candidate", "rank"]], on="candidate", how="left").sort_values("rank")
        except Exception:
            df_merge = df_summary.copy()

        if all(c in df_merge.columns for c in ["downtime_M1_h_mean", "downtime_M2_h_mean", "downtime_ASM_h_mean"]):
            labels = df_merge["candidate_label"].tolist()
            x = np.arange(len(labels), dtype=float)
            m1 = df_merge["downtime_M1_h_mean"].to_numpy(dtype=float)
            m2 = df_merge["downtime_M2_h_mean"].to_numpy(dtype=float)
            asm = df_merge["downtime_ASM_h_mean"].to_numpy(dtype=float)

            fig6, ax6 = plt.subplots()
            ax6.bar(x, m1, label="M1 downtime")
            ax6.bar(x, m2, bottom=m1, label="M2 downtime")
            ax6.bar(x, asm, bottom=m1 + m2, label="ASM downtime")
            ax6.set_xticks(x)
            ax6.set_xticklabels(labels, rotation=30, ha="right")
            ax6.set_ylabel("Hours")
            ax6.grid(True, alpha=0.3)
            ax6.legend()
            st.pyplot(fig6, clear_figure=True)
        else:
            st.info("Downtime component means not available in df_summary for this run.")

        st.divider()
        st.markdown("#### Winner vs runner-up uncertainty (replication distributions)")
        if len(df_rank) >= 2:
            top2 = df_rank.sort_values("rank").head(2)["candidate"].tolist()
            top2_labels = df_rank.sort_values("rank").head(2)["candidate_label"].tolist()
            metric_w = st.selectbox(
                "Metric to compare (winner vs runner-up)",
                ["total_cost", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h", "score"],
                index=max(0, ["total_cost", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h", "score"].index(primary_metric) if primary_metric in ["total_cost", "finished_units", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h", "score"] else 0),
                key="winner_runnerup_metric",
            )
            g0 = df_rep[df_rep["candidate"] == top2[0]][metric_w].dropna().to_numpy(dtype=float)
            g1 = df_rep[df_rep["candidate"] == top2[1]][metric_w].dropna().to_numpy(dtype=float)

            fig7, ax7 = plt.subplots()
            ax7.hist(g0, bins=12, alpha=0.6, label=f"Winner: {top2_labels[0]}")
            ax7.hist(g1, bins=12, alpha=0.6, label=f"Runner-up: {top2_labels[1]}")
            ax7.set_xlabel(metric_w)
            ax7.set_ylabel("Frequency")
            ax7.grid(True, alpha=0.3)
            ax7.legend()
            st.pyplot(fig7, clear_figure=True)

            # Probability estimate
            if len(g0) and len(g1):
                lower_is_better = metric_w in ("total_cost", "backlog", "line_downtime_h", "downtime_total_h", "tech_busy_h")
                n = min(len(g0), len(g1))
                if n >= 2:
                    rng = np.random.default_rng(0)
                    i0 = rng.choice(len(g0), size=n, replace=False)
                    i1 = rng.choice(len(g1), size=n, replace=False)
                    prob = float(np.mean(g0[i0] < g1[i1])) if lower_is_better else float(np.mean(g0[i0] > g1[i1]))
                    st.caption(f"Estimated P(winner better than runner-up) on **{metric_w}** ≈ {prob:.2f} (pairwise resampling).")
        else:
            st.info("Need at least 2 candidates for winner vs runner-up comparison.")

        st.divider()
        st.markdown("#### KPI correlation (replication-level, all candidates)")
        corr_cols = [c for c in ["finished_units", "line_downtime_h", "tech_busy_h", "total_cost", "score"] if c in df_rep.columns]
        if len(corr_cols) >= 2:
            X = df_rep[corr_cols].dropna().to_numpy(dtype=float)
            if X.shape[0] >= 3:
                C = np.corrcoef(X.T)
                fig8, ax8 = plt.subplots()
                ax8.imshow(C, aspect="equal")
                ax8.set_xticks(np.arange(len(corr_cols)))
                ax8.set_yticks(np.arange(len(corr_cols)))
                ax8.set_xticklabels(corr_cols, rotation=30, ha="right")
                ax8.set_yticklabels(corr_cols)
                for i in range(len(corr_cols)):
                    for j in range(len(corr_cols)):
                        ax8.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=9)
                ax8.set_title("Correlation matrix")
                st.pyplot(fig8, clear_figure=True)
            else:
                st.info("Not enough replication samples to compute correlations.")
        else:
            st.info("Not enough KPI columns available to compute a correlation matrix.")


    else:
        st.info("No candidates to plot.")

# Drill-down tab
with tab_drill:
    st.subheader("Candidate KPI summary (with CI)")
    cols = [c for c in df_summary.columns if c in (
        "candidate_label","n_rep",
        "finished_units_mean","finished_units_ci_lo","finished_units_ci_hi",
        "backlog_mean","backlog_ci_lo","backlog_ci_hi",
        "line_downtime_h_mean","line_downtime_h_ci_lo","line_downtime_h_ci_hi",
        "downtime_total_h_mean","downtime_total_h_ci_lo","downtime_total_h_ci_hi",
        "tech_busy_h_mean","tech_busy_h_ci_lo","tech_busy_h_ci_hi",
        "throughput_per_h_mean","tech_util_mean",
        "total_cost_mean","total_cost_ci_lo","total_cost_ci_hi",
        "score_mean","score_ci_lo","score_ci_hi",
    )]
    st.dataframe(df_summary[cols], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Replication-level KPIs (drill-down)")

    cand_pick = st.selectbox(
        "Select candidate",
        df_rank["candidate_label"].tolist(),
        index=0 if len(df_rank) else None
    )

    if cand_pick:
        label_to_id = dict(zip(df_rank["candidate_label"], df_rank["candidate"]))
        cand_id = label_to_id[cand_pick]
        g = df_rep[df_rep["candidate"] == cand_id].copy()
        st.dataframe(g.sort_values("rep"), use_container_width=True, hide_index=True)

        drill_metrics = ["total_cost","score","finished_units","backlog","line_downtime_h","downtime_total_h","tech_busy_h"]
        metric2 = st.selectbox("Plot metric over replications", drill_metrics, index=drill_metrics.index(primary_metric) if primary_metric in drill_metrics else 0)
        fig5, ax5 = plt.subplots()
        ax5.plot(g["rep"].to_numpy(), g[metric2].to_numpy(), marker="o")
        ax5.set_xlabel("Replication")
        ax5.set_ylabel(metric2)
        ax5.grid(True, alpha=0.3)
        st.pyplot(fig5, clear_figure=True)

# Strategy guide tab
with tab_guide:
    st.subheader("What do the strategies mean?")
    st.markdown(
        "This section is designed for non-simulation-expert stakeholders. "
        "It explains what each option changes in the simulation and what you would typically expect.\n"
    )

    st.markdown("### Repair dispatch policies")
    for key in ["ASM_FIRST", "M2_FIRST", "FAIR"]:
        st.markdown(f"**{key}** — {expl.get(key, '')}")

    st.markdown("### Preventive maintenance")
    st.markdown(f"**PM ON** — {expl.get('PM_ON','')}")
    st.markdown(f"**PM OFF** — {expl.get('PM_OFF','')}")

    st.markdown("### Call-in staffing")
    st.markdown(f"**CALL-IN** — {expl.get('CALLIN','')}")

    st.markdown("### Failure modeling assumption")
    st.markdown(f"**FAIL_ONLY_WHEN_IDLE** — {expl.get('FAIL_ONLY_WHEN_IDLE','')}")

    st.divider()
    st.subheader("How to interpret the recommendation")
    st.markdown(
        "- **Mean** values indicate expected performance.\n"
        f"- **{confidence_pct:g}% CI** indicates uncertainty from finite replications.\n"
        "- If CIs overlap heavily, the candidates may be statistically indistinguishable at the current R.\n"
        "- In that case: increase R, or reduce candidate space and run a targeted comparison."
    )

# Export tab
with tab_export:
    st.subheader("Export results")

    st.download_button(
        label="Download ranked candidates (CSV)",
        data=df_rank.to_csv(index=False).encode("utf-8"),
        file_name="ranked_candidates.csv",
        mime="text/csv",
    )
    st.download_button(
        label="Download candidate summary (CSV)",
        data=df_summary.to_csv(index=False).encode("utf-8"),
        file_name="candidate_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        label="Download replications (CSV)",
        data=df_rep.to_csv(index=False).encode("utf-8"),
        file_name="replication_kpis.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Downloadable figures and reproducibility package")
    st.caption("Choose which policies to include in the downloadable figures and export a reproducible package of the current decision analysis.")

    candidate_labels = df_rank.sort_values("rank")["candidate_label"].tolist()
    label_to_candidate = dict(zip(df_rank["candidate_label"], df_rank["candidate"]))
    candidate_to_label = dict(zip(df_rank["candidate"], df_rank["candidate_label"]))

    rep_default = default_representative_candidates(df_rank, n=min(3, len(df_rank)))
    rep_default_labels = [candidate_to_label[c] for c in rep_default if c in candidate_to_label]
    representative_labels = st.multiselect(
        "Policies to include in the convergence and uncertainty figures",
        options=candidate_labels,
        default=rep_default_labels,
        key="paper_representative_labels",
    )

    rank_default = default_ranking_candidates(df_rank, top_n=min(5, len(df_rank)))
    rank_default_labels = [candidate_to_label[c] for c in rank_default if c in candidate_to_label]
    ranking_labels = st.multiselect(
        "Policies to include in the ranking-stability figure",
        options=candidate_labels,
        default=rank_default_labels,
        key="paper_ranking_labels",
    )

    ci_mode = st.selectbox(
        "Confidence plot uses",
        ["half_width", "width"],
        index=0,
        format_func=lambda x: f"{confidence_pct:g}% CI half-width" if x == "half_width" else f"{confidence_pct:g}% CI width",
        key="paper_ci_mode",
    )

    if st.button("Generate decision package", key="generate_paper_bundle"):
        try:
            paper_artifacts = generate_paper_artifacts(
                res,
                representative_candidates=[label_to_candidate[x] for x in representative_labels],
                ranking_candidates=[label_to_candidate[x] for x in ranking_labels],
                top_n_ranking=max(1, len(ranking_labels) if ranking_labels else 5),
                ci_mode=str(ci_mode),
                confidence_level=float(confidence_level),
            )
            st.session_state["paper_artifacts"] = paper_artifacts
            st.success(f"Decision package created under: {paper_artifacts['output_dir']}")
        except Exception as e:
            st.error(f"Failed to generate the decision package: {e}")

    paper_artifacts = st.session_state.get("paper_artifacts", None)
    if paper_artifacts and Path(paper_artifacts.get("output_dir", "")).exists():
        st.caption(f"Package folder: {paper_artifacts['output_dir']}")
        zip_path = Path(paper_artifacts["zip_path"])
        if zip_path.exists():
            st.download_button(
                label="Download decision package (ZIP)",
                data=zip_path.read_bytes(),
                file_name=zip_path.name,
                mime="application/zip",
            )

        figure_paths = paper_artifacts.get("figures", {})
        for label, path_str in figure_paths.items():
            path_obj = Path(path_str)
            if path_obj.exists():
                st.download_button(
                    label=f"Download {label.replace('_', ' ')} figure",
                    data=path_obj.read_bytes(),
                    file_name=path_obj.name,
                    mime="image/png",
                )

        table_paths = paper_artifacts.get("tables", {})
        for label, path_str in table_paths.items():
            path_obj = Path(path_str)
            if path_obj.exists():
                mime = "text/plain" if path_obj.suffix == ".tex" else "text/csv"
                st.download_button(
                    label=f"Download {label.replace('_', ' ')}",
                    data=path_obj.read_bytes(),
                    file_name=path_obj.name,
                    mime=mime,
                )

    st.divider()
    st.subheader("Current experiment specification")
    st.json(
        {
            "base_cfg": base_cfg_snapshot,
            "objective_key": res.get("objective_key"),
            "objective_spec": res.get("objective_spec"),
            "rank_primary": res.get("rank_primary"),
            "cost": res.get("cost"),
            "weights": res.get("weights"),
            "run_root": str(res.get("run_root")),
            "seed_tag": res.get("seed_tag"),
            "R": res.get("R"),
            "confidence_level": res.get("confidence_level"),
            "experiment_formulation": {
                "decision_variable_families": ["repair_policy", "pm_enabled", "n_tech"],
                "decision_goal_key": res.get("objective_key"),
                "decision_goal_label": primary_label,
                "primary_objective": res.get("rank_primary"),
                "confidence_interval": {"confidence_level": res.get("confidence_level")},
                "sampling_plan": {
                    "replications_per_candidate": res.get("R"),
                    "seed_tag": res.get("seed_tag"),
                    "deterministic_seed_assignment": True,
                },
            },
        }
    )
