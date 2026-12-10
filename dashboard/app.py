"""
GDaaS Simulator — Interactive Streamlit Dashboard
===================================================
Launch with:
    streamlit run dashboard/app.py

Requires:
    pip install -e ".[dashboard]"
    (installs streamlit in addition to core dependencies)
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page configuration (must be the first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GDaaS Simulator",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

import plotly.express as px

from gdaas_sim.cluster.cluster import GPU_TYPES, MIG_PROFILES, MIG_SLICES, build_cluster
from gdaas_sim.runner import SCHEDULER_LABELS, SCHEDULERS, run_one
from gdaas_sim.service import SERVICE_TIERS
from gdaas_sim.workloads.synthetic import WorkloadConfig

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
COLORS = {
    "FIFO":          "#2196F3",
    "SJF":           "#F44336",
    "Fair Share":    "#4CAF50",
    "EDF":           "#FF9800",
    "Priority":      "#9C27B0",
    "Round Robin":   "#00BCD4",
    "EASY Backfill": "#E91E63",
    "Priority (preemptive)": "#673AB7",
    "EDF (preemptive)":      "#795548",
}


ARRIVAL_LABELS = {
    "poisson": "Steady (Poisson)",
    "diurnal": "Daily cycle (diurnal)",
    "bursty": "Bursty",
}

NO_TIER = "none"


def tier_label(tier: str) -> str:
    if tier == NO_TIER:
        return "No tier"
    t = SERVICE_TIERS[tier]
    sla = f"wait ≤ {t.max_wait:g}" if t.max_wait is not None else "best effort"
    kind = "preemptible" if t.preemptible else "on-demand"
    return f"{tier.title()} ({kind}, {sla}, {t.price_multiplier:g}x price)"


PLACEMENT_LABELS = {
    "best_fit": "Best fit (pack nodes)",
    "first_fit": "First fit",
    "worst_fit": "Worst fit (spread load)",
}


# Jobs needing part of a GPU, added to the default mix when small jobs are on
SMALL_JOBS = (0.1, 0.25, 0.25, 0.5)


def mig_label(profile: str) -> str:
    per_gpu, slices = MIG_PROFILES[profile]
    return f"{profile}: {per_gpu} per GPU, each {slices}/{MIG_SLICES} of a GPU"


def cluster_spec(
    nodes: int, gpus_per_node: int, placement: str, gpu_type: str, quota: int = 0,
    n_tenants: int = 0, mig_nodes: int = 0, mig_profile: str = "2g",
) -> dict:
    groups = [{"type": gpu_type, "nodes": nodes - mig_nodes, "gpus_per_node": gpus_per_node}]
    if mig_nodes:
        groups.append({"type": gpu_type, "nodes": mig_nodes, "gpus_per_node": gpus_per_node,
                       "mig": mig_profile})
    spec = {"nodes": groups, "placement": placement}
    if quota:
        spec["quotas"] = {f"tenant_{i}": quota for i in range(n_tenants)}
    return spec


def gpu_choices(gpus_per_node: int, small_jobs: bool = False) -> tuple:
    """The default job-size mix, without sizes wider than a node, plus small jobs if asked."""
    whole = tuple(g for g in WorkloadConfig().gpu_req_choices if g <= gpus_per_node)
    return (SMALL_JOBS + whole) if small_jobs else whole


# ──────────────────────────────────────────────────────────────────────────────
# Simulation runner (cached so re-renders don't re-run the sim)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_simulation(
    scheduler: str,
    nodes: int,
    gpus_per_node: int,
    placement: str,
    gpu_type: str,
    n_jobs: int,
    load: float,
    n_tenants: int,
    seed: int,
    tiers: tuple = (),
    quota: int = 0,
    arrival_pattern: str = "poisson",
    small_jobs: bool = False,
    mig_nodes: int = 0,
    mig_profile: str = "2g",
) -> dict:
    spec = cluster_spec(nodes, gpus_per_node, placement, gpu_type, quota, n_tenants,
                        mig_nodes, mig_profile)
    tenant_tiers = {f"tenant_{i}": t for i, t in enumerate(tiers) if t != NO_TIER} or None
    workload = WorkloadConfig(n_jobs=n_jobs, n_tenants=n_tenants, seed=seed,
                              gpu_req_choices=gpu_choices(gpus_per_node, small_jobs),
                              tenant_tiers=tenant_tiers, arrival_pattern=arrival_pattern)
    capacity = build_cluster(spec=spec).effective_gpus
    result = run_one(scheduler, workload=workload.with_load(load, capacity), cluster=spec)
    m = result.metrics

    job_records = [
        {
            "job_id":    j.job_id,
            "tenant_id": j.tenant_id,
            "arrival":   round(j.arrival_time, 3),
            "start":     j.start_time,
            "finish":    j.finish_time,
            "wait":      round(j.start_time - j.arrival_time, 3),
            "duration":  round(j.duration, 3),
            "gpus":      j.gpu_fraction if j.gpu_fraction is not None else j.gpus_required,
            "priority":  j.priority,
            "node":      j.node_id,
            "preemptions": j.preemptions,
        }
        for j in result.jobs
        if j.start_time is not None and j.finish_time is not None
    ]

    tenant_records = []
    for tenant, slowdowns in sorted(m.tenant_slowdowns.items()):
        waits = m.tenant_wait_times.get(tenant, [])
        tenant_records.append({
            "tenant_id":     tenant,
            "jobs":          len(slowdowns),
            "mean_wait":     sum(waits) / len(waits) if waits else 0.0,
            "mean_slowdown": sum(slowdowns) / len(slowdowns),
            "gpu_time":      m.tenant_gpu_time.get(tenant, 0.0),
            "bill":          m.tenant_cost.get(tenant, 0.0),
        })

    s = result.summary
    tier_records = [
        {
            "tier":          tier,
            "jobs":          s[f"tier_{tier}_jobs"],
            "avg_wait":      s[f"tier_{tier}_avg_wait"],
            "p95_wait":      s[f"tier_{tier}_p95_wait"],
            "sla_violations": s[f"tier_{tier}_sla_wait_violations"],
            "preemptions":   s[f"tier_{tier}_preemptions"],
            "billed_cost":   s[f"tier_{tier}_billed_cost"],
        }
        for tier in SERVICE_TIERS if f"tier_{tier}_jobs" in s
    ]

    return {
        "label":     SCHEDULER_LABELS[scheduler],
        "summary":   result.summary,
        "job_df":    pd.DataFrame(job_records),
        "tenant_df": pd.DataFrame(tenant_records),
        "tier_df":   pd.DataFrame(tier_records),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration controls
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🖥️ GDaaS Simulator")
    st.caption("GPU-as-a-Service Discrete-Event Simulator")
    st.divider()

    st.subheader("Cluster")
    nodes = st.slider("Nodes", min_value=1, max_value=16, value=2)
    gpus_per_node = st.select_slider("GPUs per node", options=[2, 4, 8, 16], value=8)
    total_gpus = nodes * gpus_per_node
    placement = st.selectbox(
        "Placement policy", list(PLACEMENT_LABELS), format_func=PLACEMENT_LABELS.get,
        help="Which node a job goes to when several have room. A job's GPUs must "
             "all be on one node, so packing nodes leaves room for wide jobs.",
    )
    gpu_type = st.selectbox(
        "GPU type", list(GPU_TYPES),
        format_func=lambda t: (
            f"{'Reference GPU' if t == 'gpu' else t} "
            f"(speed {GPU_TYPES[t].speed:g}x, {GPU_TYPES[t].price:g}/GPU-unit)"
        ),
        help="Speed scales how fast jobs run (durations are on a speed-1.0 GPU); "
             "price is the cost per GPU per time unit. Figures are illustrative.",
    )
    st.caption(f"= {total_gpus} GPUs. Each job runs on a single node.")
    with st.expander("MIG: jobs smaller than a GPU"):
        st.caption(
            "Split some nodes' GPUs into MIG instances. A job needing part of a GPU runs "
            "on an instance at least that large, or takes a whole GPU; jobs needing "
            "whole GPUs never use instances."
        )
        small_jobs = st.checkbox(
            "Add jobs that need part of a GPU",
            help=f"Adds jobs needing {', '.join(f'{g:g}' for g in SMALL_JOBS)} of a GPU "
                 "to the mix, so about 40% of jobs are small.",
        )
        mig_nodes = 0
        if nodes > 1:
            mig_nodes = st.slider("Nodes split into MIG instances", 0, nodes - 1, 0,
                                  help="At least one node keeps whole GPUs.")
        else:
            st.caption("Add a second node to split one into MIG instances.")
        mig_profile = st.selectbox("MIG profile", list(MIG_PROFILES), index=1,
                                   format_func=mig_label)
        if mig_nodes:
            per_gpu = MIG_PROFILES[mig_profile][0]
            st.caption(f"= {mig_nodes * gpus_per_node * per_gpu} instances on "
                       f"{mig_nodes * gpus_per_node} GPUs.")

    st.subheader("Workload")
    n_jobs = st.slider("Number of Jobs", 50, 1000, 300, step=50)
    load = st.slider(
        "Offered Load (ρ)", 0.1, 1.2, 0.85, step=0.05,
        help="GPU demand arriving per time unit divided by cluster capacity. "
             "Schedulers only differ once the cluster is busy (roughly ρ ≥ 0.7). "
             "Above 1.0 the queue grows without bound.",
    )
    rate = WorkloadConfig(gpu_req_choices=gpu_choices(gpus_per_node, small_jobs)).with_load(
        load, total_gpus * GPU_TYPES[gpu_type].speed
    ).arrival_rate
    st.caption(f"= {rate:.3f} jobs per time unit")
    if load > 1.0:
        st.warning("Load above 1.0: the cluster can't keep up and the queue keeps growing.")
    arrival_pattern = st.selectbox(
        "Arrival pattern", list(ARRIVAL_LABELS), format_func=ARRIVAL_LABELS.get,
        help="All patterns have the same average arrival rate, so the same load. "
             "Bursty and diurnal arrivals build queues that a steady stream doesn't.",
    )
    n_tenants = st.slider("Number of Tenants", 1, 8, 3)
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)

    st.subheader("Service")
    with st.expander("Tiers and quotas"):
        st.caption(
            "Gold, silver and bronze are on-demand: never preempted. Spot is cheap and "
            "preemptible. A tier sets its jobs' priority, wait SLA and price. Use "
            "**Priority (preemptive)** to serve tiers in order and evict spot jobs."
        )
        tiers = tuple(
            st.selectbox(
                f"tenant_{i}", [NO_TIER, *SERVICE_TIERS], key=f"tier_{i}",
                format_func=tier_label,
            )
            for i in range(n_tenants)
        )
        largest_job = max(gpu_choices(gpus_per_node))
        quota = 0
        if st.checkbox("Limit GPUs per tenant"):
            quota = st.slider(
                "GPU quota per tenant", largest_job, total_gpus,
                max(largest_job, total_gpus // 2),
                help="The most GPUs one tenant's jobs may hold at once. Jobs over "
                     "the quota wait even if GPUs are free.",
            )

    st.subheader("Schedulers to Compare")
    selected = []
    defaults = {"fifo", "sjf", "backfill"}
    for key in SCHEDULERS:
        if st.checkbox(SCHEDULER_LABELS[key], value=(key in defaults)):
            selected.append(key)

    st.divider()
    if st.button("▶ Run Simulation", type="primary", width="stretch"):
        # Remember what was run, so the results stay on screen when another
        # widget (e.g. the Gantt selector) triggers a rerun
        st.session_state["run_params"] = dict(
            schedulers=list(selected), nodes=nodes, gpus_per_node=gpus_per_node,
            placement=placement, gpu_type=gpu_type, n_jobs=n_jobs, load=load,
            n_tenants=n_tenants, tiers=tiers, quota=quota, arrival_pattern=arrival_pattern,
            seed=int(seed), small_jobs=small_jobs, mig_nodes=mig_nodes,
            mig_profile=mig_profile,
        )

    st.caption(
        "**EASY Backfill** is the algorithm used by SLURM, "
        "the scheduler powering most of the Top500 supercomputers."
    )

# ──────────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────────
st.title("GDaaS Simulator — GPU Scheduling Research Dashboard")
st.markdown(
    f"Compare **{len(SCHEDULERS)} GPU schedulers** across utilization, wait time, slowdown, "
    "SLA compliance, and multi-tenant fairness using a "
    "discrete-event simulation engine built from scratch."
)

params = st.session_state.get("run_params")
if params is None:
    st.info(
        "Configure your experiment in the sidebar, then click **▶ Run Simulation**.",
        icon="ℹ️",
    )
    st.stop()

if not params["schedulers"]:
    st.warning("Select at least one scheduler in the sidebar.", icon="⚠️")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# Run simulations
# ──────────────────────────────────────────────────────────────────────────────
results = []
prog = st.progress(0, text="Starting simulations...")
for i, key in enumerate(params["schedulers"]):
    prog.progress(
        (i + 1) / len(params["schedulers"]), text=f"Running {SCHEDULER_LABELS[key]}..."
    )
    results.append(run_simulation(
        key, params["nodes"], params["gpus_per_node"], params["placement"],
        params["gpu_type"], params["n_jobs"], params["load"], params["n_tenants"], params["seed"],
        params["tiers"], params["quota"], params["arrival_pattern"],
        params.get("small_jobs", False), params.get("mig_nodes", 0),
        params.get("mig_profile", "2g"),
    ))
prog.empty()

st.caption(
    f"{params['nodes']} nodes × {params['gpus_per_node']} "
    f"{'GPUs' if params['gpu_type'] == 'gpu' else params['gpu_type'] + ' GPUs'} · "
    f"{params['placement'].replace('_', ' ')} · {params['n_jobs']} jobs · "
    f"load ρ = {params['load']:.2f} ({params['arrival_pattern']} arrivals) · "
    f"{params['n_tenants']} tenants · seed {params['seed']}"
    + (f" · {params['mig_nodes']} node(s) as MIG {params['mig_profile']}"
       if params.get("mig_nodes") else "")
    + (" · with jobs needing part of a GPU" if params.get("small_jobs") else "")
)

color_map = {r["label"]: COLORS.get(r["label"], "#888888") for r in results}

df_results = pd.DataFrame([
    {
        "Scheduler":       r["label"],
        "Utilization":     r["summary"]["utilization"],
        "Avg Wait":        r["summary"]["avg_wait"],
        "P95 Wait":        r["summary"]["p95_wait"],
        "Max Wait":        r["summary"]["max_wait"],
        "Avg Slowdown":    r["summary"]["avg_slowdown"],
        "SLA Wait Viol.":  r["summary"]["sla_wait_violations"],
        "SLA DL Viol.":    r["summary"]["sla_deadline_violations"],
        "Jain (slowdown)": r["summary"]["jain_slowdown"],
        "Fair-Share Gap":  r["summary"]["fair_share_gap"],
        "Preemptions":     r["summary"]["preemptions"],
        "Useful Util.":    r["summary"]["useful_utilization"],
        "Billed Cost":     r["summary"]["billed_cost"],
        "Cost / Work":     r["summary"]["cost_per_work"],
        "Jobs Finished":   r["summary"]["jobs_finished"],
        "Sim End Time":    r["summary"]["sim_end_time"],
    }
    for r in results
])


def bar(metric: str, title: str, fmt: str, **kwargs) -> None:
    fig = px.bar(
        df_results, x="Scheduler", y=metric, title=title, color="Scheduler",
        color_discrete_map=color_map, text_auto=fmt, **kwargs,
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")


# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab_results, tab_gantt, tab_fairness, tab_tiers, tab_data = st.tabs(
    ["📊 Results", "📅 Job Timeline (Gantt)", "⚖️ Fairness", "🎖️ Service Tiers", "🗂️ Raw Data"]
)

# ── Tab 1: Results ────────────────────────────────────────────────────────────
with tab_results:
    st.subheader("Key Metrics by Scheduler")
    cols = st.columns(len(results))
    for col, r in zip(cols, results):
        s = r["summary"]
        with col:
            st.markdown(f"**{r['label']}**")
            st.metric("GPU Utilization", f"{s['utilization']:.1%}")
            st.metric("Avg Wait",        f"{s['avg_wait']:.2f}")
            st.metric("P95 Wait",        f"{s['p95_wait']:.2f}")
            st.metric("Avg Slowdown",    f"{s['avg_slowdown']:.2f}")
            st.metric("Max Wait",        f"{s['max_wait']:.1f}")
            if "partial_gpu_avg_wait" in s:
                for key, name in (("partial", "part of a GPU"), ("whole", "whole GPUs")):
                    value = s[f"{key}_gpu_avg_wait"]
                    st.metric(f"Avg Wait, {name}", "–" if value is None else f"{value:.2f}")

    if params["load"] < 0.7:
        st.info(
            "At this load the cluster is rarely full, so every scheduler starts jobs "
            "almost immediately and utilization simply tracks the offered load. "
            "Raise the load to see the schedulers diverge.",
            icon="ℹ️",
        )

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        bar("Avg Slowdown", "Average Bounded Slowdown (lower = better)", ".2f")
    with col_b:
        bar("Avg Wait", "Average Wait Time", ".2f")

    col_c, col_d = st.columns(2)
    with col_c:
        bar("P95 Wait", "P95 Wait Time (tail latency)", ".2f")
    with col_d:
        bar("Max Wait", "Max Wait Time (starvation)", ".1f")

    col_e, col_f = st.columns(2)
    with col_e:
        bar("Utilization", "GPU Utilization", ".1%", range_y=[0, 1.05])
    with col_f:
        sla_df = df_results.melt(
            id_vars="Scheduler",
            value_vars=["SLA Wait Viol.", "SLA DL Viol."],
            var_name="Violation Type",
            value_name="Count",
        )
        fig = px.bar(
            sla_df, x="Scheduler", y="Count",
            color="Violation Type", barmode="group",
            title="SLA Violations",
        )
        st.plotly_chart(fig, width="stretch")


# ── Tab 2: Gantt Chart ────────────────────────────────────────────────────────
with tab_gantt:
    if len(results) > 1:
        gantt_label = st.selectbox(
            "Select scheduler for Gantt chart", [r["label"] for r in results]
        )
        gantt_r = next(r for r in results if r["label"] == gantt_label)
    else:
        gantt_r = results[0]

    max_jobs = st.slider("Max jobs to display", 20, 200, 80, step=10)
    rows_by = st.radio("Rows", ["Tenant", "Node"], horizontal=True)
    row_col = "tenant_id" if rows_by == "Tenant" else "node"
    df_gantt = gantt_r["job_df"].head(max_jobs).copy()

    if df_gantt.empty:
        st.info("No completed jobs to display.")
    else:
        # Convert float timestamps to datetime for Plotly timeline
        origin = pd.Timestamp("2024-01-01")
        df_gantt["Start"] = origin + pd.to_timedelta(df_gantt["start"], unit="s")
        df_gantt["Finish"] = origin + pd.to_timedelta(df_gantt["finish"], unit="s")

        fig = px.timeline(
            df_gantt,
            x_start="Start",
            x_end="Finish",
            y=row_col,
            color="tenant_id",
            hover_data={
                "job_id": True,
                "node": True,
                "wait": True,
                "duration": True,
                "gpus": True,
                "priority": True,
                "Start": False,
                "Finish": False,
            },
            title=f"Job Execution Timeline — {gantt_r['label']} "
                  f"(first {len(df_gantt)} jobs)",
            labels={"tenant_id": "Tenant", "node": "Node"},
        )
        fig.update_yaxes(categoryorder="category ascending")
        fig.update_layout(height=400)
        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Each bar = one job (its first start to its finish).  Bars are coloured "
            "by tenant.  Hover for wait time, duration, GPU count, node and priority."
        )


# ── Tab 3: Fairness ───────────────────────────────────────────────────────────
with tab_fairness:
    st.markdown(
        "Two different notions of fairness:\n"
        "- **Fair-share gap**: while jobs are queued, each tenant is entitled to an equal "
        "(max-min fair) share of the cluster, capped at what it asked for. The gap is the "
        "average fraction of the cluster tenants were owed but didn't get. "
        "0 = every tenant always had its share. Fair Share and Round Robin aim to keep it low.\n"
        "- **Jain's index over per-tenant slowdown**: 1.0 means every tenant's jobs were "
        "slowed down by the same factor. FIFO scores well here because it ignores tenants "
        "entirely, even when one tenant floods the queue."
    )
    col_g, col_j = st.columns(2)
    with col_g:
        bar("Fair-Share Gap", "Fair-Share Gap (lower = fairer)", ".3f")
    with col_j:
        bar("Jain (slowdown)", "Jain's Index, per-tenant slowdown (higher = more equal)",
            ".4f", range_y=[0, 1.05])

    tenant_df = pd.concat(
        [r["tenant_df"].assign(Scheduler=r["label"]) for r in results],
        ignore_index=True,
    )
    if not tenant_df.empty:
        fig = px.bar(
            tenant_df, x="tenant_id", y="mean_slowdown", color="Scheduler",
            barmode="group", color_discrete_map=color_map,
            title="Mean Bounded Slowdown per Tenant",
            labels={"tenant_id": "Tenant", "mean_slowdown": "Mean slowdown"},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Per-Tenant Bill")
    st.caption(
        "Each tenant pays for the GPU-time its jobs hold, at the GPU type's price, "
        "including restart overhead and work redone after preemption. Without "
        "preemption these shares follow the workload and are the same for every "
        "scheduler, so they show demand, not fairness."
    )
    cols = st.columns(min(len(results), 4))
    for col, r in zip(cols, results):
        with col:
            tdf = r["tenant_df"]
            if not tdf.empty:
                fig = px.pie(
                    tdf, names="tenant_id", values="bill",
                    title=r["label"],
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_traces(textposition="inside", textinfo="percent+label")
                fig.update_layout(showlegend=False, height=280, margin=dict(t=40, b=0))
                st.plotly_chart(fig, width="stretch")


# ── Tab 4: Service Tiers ──────────────────────────────────────────────────────
with tab_tiers:
    tier_df = pd.concat(
        [r["tier_df"].assign(Scheduler=r["label"]) for r in results if not r["tier_df"].empty],
        ignore_index=True,
    ) if any(not r["tier_df"].empty for r in results) else pd.DataFrame()
    if tier_df.empty:
        st.info("Assign tenants to service tiers in the sidebar (Service → Tiers and quotas).")
    else:
        st.caption(
            "Wait SLA: gold 2, silver 10 time units; bronze and spot are best effort. "
            "Bills include the tier's price multiplier (gold 2x, bronze 0.7x, spot 0.3x)."
        )
        col_w, col_s = st.columns(2)
        with col_w:
            fig = px.bar(tier_df, x="tier", y="avg_wait", color="Scheduler", barmode="group",
                         color_discrete_map=color_map, title="Average Wait by Tier",
                         labels={"tier": "Tier", "avg_wait": "Avg wait"})
            st.plotly_chart(fig, width="stretch")
        with col_s:
            fig = px.bar(tier_df, x="tier", y="sla_violations", color="Scheduler",
                         barmode="group", color_discrete_map=color_map,
                         title="Wait-SLA Violations by Tier",
                         labels={"tier": "Tier", "sla_violations": "Violations"})
            st.plotly_chart(fig, width="stretch")
        st.dataframe(tier_df, width="stretch")


# ── Tab 5: Raw Data ───────────────────────────────────────────────────────────
with tab_data:
    st.subheader("Simulation Summary")
    st.dataframe(df_results, width="stretch")

    st.subheader("Per-Job Records")
    data_label = st.selectbox("Scheduler", [r["label"] for r in results], key="data_sched")
    data_r = next(r for r in results if r["label"] == data_label)
    st.dataframe(data_r["job_df"], width="stretch")

    st.download_button(
        label="Download job records as CSV",
        data=data_r["job_df"].to_csv(index=False).encode(),
        file_name=f"jobs_{data_label.replace(' ', '_')}.csv",
        mime="text/csv",
    )
