import os

import gurobipy as gb
import networkx as nx
import numpy as np
import pandas as pd
from gurobipy import GRB

from solver_diagnostics import (
    configure_gurobi_model,
    log_memory_snapshot,
    optimize_with_diagnostics,
    require_optimal,
)
from table import Table


DEFAULT_MEMORY_LOG_INTERVAL_SEC = 30.0
DEFAULT_THREADS = int(os.environ.get("GUROBI_THREADS", "30"))
DEFAULT_TIME_LIMIT_SEC = 36000
DEFAULT_MIP_GAP = float(os.environ.get("GUROBI_MIP_GAP", "0"))


def aggregate_table_by_fd_projection(t, delta):
    """Aggregate tuples that are identical on all FD-relevant columns.

    Positive-weight tuples with the same FD projection have the same conflict
    neighborhood, so an optimal subset repair either keeps or deletes the whole
    projected group. The aggregate instance stores the summed group weight and
    a private aggregate id that is used only to map the solution back.
    """
    fd_cols = set(delta.get_all_cols())
    group_cols = [col for col in t.df.columns if col in fd_cols]
    if t.representative_column and t.representative_column not in group_cols:
        group_cols.append(t.representative_column)
    if not group_cols:
        raise ValueError("Cannot aggregate without FD-relevant columns")

    agg_id_col = "__agg_id"
    while agg_id_col in t.df.columns:
        agg_id_col = "_" + agg_id_col

    grouped = t.df.groupby(group_cols, sort=False, dropna=False).indices
    original_positions = [np.asarray(pos, dtype=int) for pos in grouped.values()]
    first_positions = [int(pos[0]) for pos in original_positions]
    agg_df = t.df.iloc[first_positions][group_cols].reset_index(drop=True).copy()
    agg_df[agg_id_col] = np.arange(len(agg_df), dtype=int)
    agg_weights = np.asarray(
        [float(t.tuple_weights[pos].sum()) for pos in original_positions],
        dtype=float,
    )
    agg_t = Table(
        t.representative_column,
        agg_df,
        t.labels,
        tuple_weights=agg_weights,
    )
    print(
        "AGGREGATION_SUMMARY "
        f"mode=fd_projection original_rows={t.nrows()} "
        f"aggregated_rows={agg_t.nrows()} "
        f"compression={t.nrows() / max(agg_t.nrows(), 1):.6f} "
        f"group_cols={','.join(group_cols)} "
        f"total_weight={t.total_weight():.6f} "
        f"aggregated_total_weight={agg_t.total_weight():.6f}",
        flush=True,
    )
    return agg_t, original_positions, agg_id_col


def _prepare_model(
    model,
    solver_name,
    seed=None,
    gurobi_mem_limit_gb=None,
    log_to_console=1,
    gurobi_dual_simplex=False,
    model_family="mip",
):
    model.setParam("Threads", DEFAULT_THREADS)
    if seed is not None:
        model.Params.Seed = seed
    configure_gurobi_model(
        model,
        solver_name,
        memory_limit_gb=gurobi_mem_limit_gb,
        log_to_console=log_to_console,
        dual_simplex=gurobi_dual_simplex,
        model_family=model_family,
    )
    if model_family == "mip":
        model.Params.MIPGap = DEFAULT_MIP_GAP
    return model


def _finalize_model_build(model, solver_name, extra_fields=None):
    model.update()
    log_memory_snapshot("model_built", solver_name, model=model, extra_fields=extra_fields)
    print("--- Gurobi Model Stats ---")
    print(f"Variables: {model.NumVars}, Constraints: {model.NumConstrs}, NNZ: {model.NumNZs}")


def _optimize_and_require(model, solver_name, memory_log_interval_sec):
    optimize_with_diagnostics(
        model,
        solver_name,
        memory_log_interval_sec=memory_log_interval_sec,
    )
    require_optimal(model, solver_name)


def exact(
    t,
    delta,
    rc,
    method="GRB_ILP",
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    if method == "GRB_ILP":
        return exact_by_grb_ilp(
            t,
            delta,
            rc,
            seed=seed,
            gurobi_mem_limit_gb=gurobi_mem_limit_gb,
            memory_log_interval_sec=memory_log_interval_sec,
            gurobi_dual_simplex=gurobi_dual_simplex,
        )
    raise ValueError("Not Supported Optimizer")


# globalilp
# input: a Table t, a FDSet delta
# output: a mapping ColorDistribution -> (Sub-)Table (without conflicts)
def exact_by_grb_ilp(
    t,
    delta,
    rc,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    map_res = {t.get_empty_table().color_distribution: t.get_empty_table()}

    solver_name = "global_ilp"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=0,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    n_rows = t.df.shape[0]

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(n_rows)]

    added = {}
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            edge = (min(ii, jj), max(ii, jj))
                            if edge not in added:
                                m.addConstr(x[edge[0]] + x[edge[1]] >= 1)
                                added[edge] = 1

    total_deleted = gb.quicksum(x)
    total_kept = n_rows - total_deleted
    for color in range(t.color_distribution.c):
        color_idxs = t.df[t.df[t.representative_column] == color].index
        color_deleted = gb.quicksum(x[idx] for idx in color_idxs)
        color_kept = len(color_idxs) - color_deleted
        rc_val = rc.constraint[t.labels[color]]
        m.addConstr(color_kept >= rc_val * total_kept, name=f"rc_{color}")

    m.setObjective(total_deleted, GRB.MINIMIZE)
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, v in enumerate(x) if v.X < 0.5]
    t0 = Table(t.representative_column, t.df.iloc[idxs], t.labels)
    map_res[t0.color_distribution] = t0
    return map_res


# relax-ilp-baseline
# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts) together with the LP relaxation objective value Z_LP and the x_i values for all tuples
def relax_lp_baseline(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "lp_pairwise"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=0,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="lp",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.setParam("Presolve", 0)

    n_rows = t.df.shape[0]
    x = [m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name=f"r_{i}") for i in range(n_rows)]

    added = {}
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            if (ii, jj) not in added:
                                m.addConstr(x[ii] + x[jj] >= 1)
                                added[(ii, jj)] = 1

    m.setObjective(gb.quicksum(x), GRB.MINIMIZE)
    print("Start LP Relaxation (Edge Baseline)")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    x_vals = [v.X for v in x]
    df_out = t.df.copy()
    df_out["lp_x_val"] = x_vals

    t_out = Table(representative_column=t.representative_column, df=df_out, labels=t.labels)
    t_out.z_lp = m.ObjVal
    return t_out


# globalilp_equiv_class_rc
# input: a Table t, a FDSet delta, a RC Constraint rc, seed
# output: a mapping ColorDistribution -> (Sub-)Table (without conflicts & satisfying RC)
def exact_by_grb_ilp_equiv_class_rc(
    t,
    delta,
    rc,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    map_res = {t.get_empty_table().color_distribution: t.get_empty_table()}

    solver_name = "ec_ilp_rc"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)

    n_rows = t.df.shape[0]
    x = m.addVars(n_rows, vtype=GRB.BINARY, name="r")

    df_work = t.df.copy()
    df_work["_pos_idx"] = range(n_rows)

    for fd_idx, fd in enumerate(delta.fds):
        lhs_grouped = df_work.groupby(fd.lhs.cols, dropna=False)
        for lhs_idx, (_, group_lhs) in enumerate(lhs_grouped):
            if group_lhs[fd.rhs.col].nunique(dropna=False) <= 1:
                continue

            rhs_grouped = group_lhs.groupby(fd.rhs.col, dropna=False)
            group_count = len(rhs_grouped)
            y = m.addVars(group_count, vtype=GRB.BINARY, name=f"y_{fd_idx}_{lhs_idx}")
            m.addConstr(y.sum() >= group_count - 1)

            for k, (_, group_rhs) in enumerate(rhs_grouped):
                pos_idxs = group_rhs["_pos_idx"].values
                m.addConstrs((y[k] <= x[pos] for pos in pos_idxs), name="bind")

    total_kept = n_rows - x.sum()
    for color in range(t.color_distribution.c):
        color_pos_idxs = df_work[df_work[t.representative_column] == color]["_pos_idx"].values
        color_count = len(color_pos_idxs)
        color_x_sum = gb.quicksum(x[idx] for idx in color_pos_idxs)
        color_kept = color_count - color_x_sum
        rc_val = rc.constraint[t.labels[color]]
        m.addConstr(color_kept >= rc_val * total_kept, name=f"rc_{color}")

    m.setObjective(x.sum(), GRB.MINIMIZE)

    print("Start Optimization (Equivalence Class Encoding with RC Fairness)")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i in range(n_rows) if x[i].X < 0.5]
    t0 = Table(t.representative_column, t.df.iloc[idxs], t.labels)
    map_res[t0.color_distribution] = t0
    return map_res


# ilp-baseline with Yannakakis' Q^{oc}(G) Extended Formulation
# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts)
def exact_by_grb_ilp_with_yannakakis_ef(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "yannakakis_ilp"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.Params.Cuts = 0
    m.Params.Heuristics = 0.0
    m.Params.Presolve = 0
    m.Params.TimeLimit = DEFAULT_TIME_LIMIT_SEC

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(t.df.shape[0])]

    edges = set()
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = [rhs_idxs.tolist() for _, rhs_idxs in rhs_grouped.groups.items()]
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            u, v = min(ii, jj), max(ii, jj)
                            edges.add((u, v))

    active_nodes = set()
    for u, v in edges:
        active_nodes.add(u)
        active_nodes.add(v)
        m.addConstr(x[u] + x[v] >= 1, name=f"edge_{u}_{v}")

    o = {}
    e = {}
    for i in active_nodes:
        for j in active_nodes:
            o[i, j] = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"o_{i}_{j}")
            e[i, j] = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"e_{i}_{j}")

    for i in active_nodes:
        m.addConstr(o[i, i] >= 1.0, name=f"odd_cycle_base_{i}")

    directed_edges = list(edges) + [(v, u) for (u, v) in edges]
    for i, k in directed_edges:
        m.addConstr(o[i, k] <= x[i] + x[k] - 1, name=f"o_bound_{i}_{k}")
        for j in active_nodes:
            m.addConstr(o[i, j] <= o[i, k] + e[k, j], name=f"walk_o_{i}_{k}_{j}")
            m.addConstr(e[i, j] <= o[i, k] + o[k, j], name=f"walk_e_{i}_{k}_{j}")

    m.setObjective(gb.quicksum(x[i] for i in range(len(x))), GRB.MINIMIZE)

    print("Start Optimization with Yannakakis EF")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, var in enumerate(m.getVars()[:len(x)]) if var.X < 0.5]
    return Table(t.representative_column, t.df.iloc[idxs], t.labels)


# ilp-baseline
# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts)
def exact_by_grb_ilp_wo_rc(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "weighted_pairwise_ilp"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.Params.TimeLimit = DEFAULT_TIME_LIMIT_SEC

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(t.df.shape[0])]

    added = {}
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            if (ii, jj) not in added:
                                m.addConstr(x[ii] + x[jj] >= 1)
                                added[(ii, jj)] = 1

    m.setObjective(
        gb.quicksum(float(t.tuple_weights[i]) * x[i] for i in range(len(x))),
        GRB.MINIMIZE,
    )

    print("Start Optimization")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, var in enumerate(m.getVars()) if var.X < 0.5]
    return t.get_subtable_by_positions(idxs)


def exact_by_grb_ilp_wo_rc_aggregated(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    agg_t, original_positions, agg_id_col = aggregate_table_by_fd_projection(t, delta)
    agg_repair = exact_by_grb_ilp_wo_rc(
        agg_t,
        delta,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        memory_log_interval_sec=memory_log_interval_sec,
        gurobi_dual_simplex=gurobi_dual_simplex,
    )
    retained_agg_ids = agg_repair.df[agg_id_col].astype(int).to_numpy()
    if len(retained_agg_ids) == 0:
        retained_positions = np.asarray([], dtype=int)
    else:
        retained_positions = np.concatenate(
            [original_positions[agg_id] for agg_id in retained_agg_ids]
        )
    retained_positions = np.sort(retained_positions)
    repair = t.get_subtable_by_positions(retained_positions)
    print(
        "AGGREGATION_EXPANSION "
        f"retained_aggregated_rows={len(retained_agg_ids)} "
        f"retained_original_rows={repair.nrows()} "
        f"retained_original_weight={repair.total_weight():.6f}",
        flush=True,
    )
    return repair


# ilp-baseline
# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts)
def exact_by_grb_ilp_wo_rc_opt(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "pairwise_ilp_no_opt"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.Params.Cuts = 0
    m.Params.Heuristics = 0.0
    m.Params.Presolve = 0
    m.Params.TimeLimit = DEFAULT_TIME_LIMIT_SEC

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(t.df.shape[0])]

    added = {}
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            if (ii, jj) not in added:
                                m.addConstr(x[ii] + x[jj] >= 1)
                                added[(ii, jj)] = 1

    m.setObjective(gb.quicksum(x[i] for i in range(len(x))), GRB.MINIMIZE)

    print("Start Optimization")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, var in enumerate(m.getVars()) if var.X < 0.5]
    return Table(t.representative_column, t.df.iloc[idxs], t.labels)


# 局部多面体强化模型 (Clique-Enhanced ILP)
# input: a Table t, a FDSet delta
# output: (Sub-)Table (without conflicts)
def exact_by_grb_ilp_clique_enhanced(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "clique_enhanced_ilp"
    m = _prepare_model(
        gb.Model("Clique_Enhanced_Subset_Repair"),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.Params.Cuts = 0
    m.Params.Heuristics = 0.0
    m.Params.Presolve = 0
    m.Params.TimeLimit = DEFAULT_TIME_LIMIT_SEC

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(t.df.shape[0])]

    edges = set()
    for fd in delta.fds:
        lhs_grouped = t.df.groupby(fd.lhs.cols)
        for _, lhs_idxs in lhs_grouped.groups.items():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            u, v = min(ii, jj), max(ii, jj)
                            edges.add((u, v))

    for u, v in edges:
        m.addConstr(x[u] + x[v] >= 1, name=f"edge_{u}_{v}")

    graph = nx.Graph()
    graph.add_nodes_from(range(t.df.shape[0]))
    graph.add_edges_from(edges)

    cliques = list(nx.find_cliques(graph))
    clique_count = 0
    for clique in cliques:
        if len(clique) >= 3:
            m.addConstr(
                gb.quicksum(x[i] for i in clique) >= len(clique) - 1,
                name=f"clique_{clique_count}",
            )
            clique_count += 1

    m.setObjective(gb.quicksum(x[i] for i in range(len(x))), GRB.MINIMIZE)

    print("\nStart Optimization (Clique-Enhanced)")
    _finalize_model_build(
        m,
        solver_name,
        extra_fields={
            "base_edge_constraints": len(edges),
            "maximal_clique_constraints": clique_count,
        },
    )
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, var in enumerate(m.getVars()) if var.X < 0.5]
    return Table(t.representative_column, t.df.iloc[idxs], t.labels)


def relax_lp_equiv_class(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "lp_equiv_class"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=0,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="lp",
    )
    log_memory_snapshot("model_created", solver_name, model=m)
    m.setParam("Presolve", 0)

    n_rows = t.df.shape[0]
    x = [m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name=f"r_{i}") for i in range(n_rows)]

    df_work = t.df.copy()
    df_work["_pos_idx"] = range(n_rows)
    y_var_counter = 0

    for fd in delta.fds:
        lhs_grouped = df_work.groupby(fd.lhs.cols, dropna=False)
        for _, group_lhs in lhs_grouped:
            rhs_grouped = group_lhs.groupby(fd.rhs.col, dropna=False)
            if len(rhs_grouped) <= 1:
                continue

            y_vars = []
            for _, group_rhs in rhs_grouped:
                y = m.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name=f"y_{y_var_counter}")
                y_var_counter += 1
                y_vars.append(y)

                pos_idxs = group_rhs["_pos_idx"].tolist()
                for pos in pos_idxs:
                    m.addConstr(y <= x[pos])

            m.addConstr(gb.quicksum(y_vars) >= len(y_vars) - 1)

    m.setObjective(gb.quicksum(x), GRB.MINIMIZE)
    print("Start LP Relaxation (Equivalence Class Encoding)")
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    x_vals = [v.X for v in x]
    df_out = t.df.copy()
    df_out["lp_x_val"] = x_vals

    t_out = Table(representative_column=t.representative_column, df=df_out, labels=t.labels)
    t_out.z_lp = m.ObjVal
    return t_out


def exact_by_grb_ilp_equiv_class(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    solver_name = "weighted_ec_ilp"
    m = _prepare_model(
        gb.Model(),
        solver_name,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        log_to_console=1,
        gurobi_dual_simplex=gurobi_dual_simplex,
        model_family="mip",
    )
    log_memory_snapshot("model_created", solver_name, model=m)

    n_rows = t.df.shape[0]
    x = m.addVars(n_rows, vtype=GRB.BINARY, name="r")

    df_work = t.df.copy()
    df_work["_pos_idx"] = range(n_rows)

    for fd_idx, fd in enumerate(delta.fds):
        lhs_grouped = df_work.groupby(fd.lhs.cols, dropna=False)
        for lhs_idx, (_, group_lhs) in enumerate(lhs_grouped):
            if group_lhs[fd.rhs.col].nunique(dropna=False) <= 1:
                continue

            rhs_grouped = group_lhs.groupby(fd.rhs.col, dropna=False)
            group_count = len(rhs_grouped)
            y = m.addVars(group_count, vtype=GRB.BINARY, name=f"y_{fd_idx}_{lhs_idx}")
            m.addConstr(y.sum() >= group_count - 1)

            for k, (_, group_rhs) in enumerate(rhs_grouped):
                pos_idxs = group_rhs["_pos_idx"].values
                m.addConstrs((y[k] <= x[pos] for pos in pos_idxs), name="bind")

    m.setObjective(
        gb.quicksum(float(t.tuple_weights[i]) * x[i] for i in range(n_rows)),
        GRB.MINIMIZE,
    )

    m.Params.Presolve = 0
    print("Start Optimization (Equivalence Class Encoding)")
    _finalize_model_build(m, solver_name)
    phase_ts = __import__('time').time()
    _optimize_and_require(m, solver_name, memory_log_interval_sec)
    print(f"PHASE_TIMING solver={solver_name} phase=optimize_call_return elapsed_sec={__import__('time').time() - phase_ts:.6f}", flush=True)

    phase_ts = __import__('time').time()
    x_vals = m.getAttr("X", x)
    print(f"PHASE_TIMING solver={solver_name} phase=get_solution_attr elapsed_sec={__import__('time').time() - phase_ts:.6f}", flush=True)
    phase_ts = __import__('time').time()
    idxs = [i for i in range(n_rows) if x_vals[i] < 0.5]
    print(f"PHASE_TIMING solver={solver_name} phase=build_retained_index_list elapsed_sec={__import__('time').time() - phase_ts:.6f} retained={len(idxs)}", flush=True)
    phase_ts = __import__('time').time()
    repair = t.get_subtable_by_positions(idxs)
    print(f"PHASE_TIMING solver={solver_name} phase=get_subtable_by_positions elapsed_sec={__import__('time').time() - phase_ts:.6f}", flush=True)
    return repair


def exact_by_grb_ilp_equiv_class_aggregated(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    agg_t, original_positions, agg_id_col = aggregate_table_by_fd_projection(t, delta)
    agg_repair = exact_by_grb_ilp_equiv_class(
        agg_t,
        delta,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        memory_log_interval_sec=memory_log_interval_sec,
        gurobi_dual_simplex=gurobi_dual_simplex,
    )
    retained_agg_ids = agg_repair.df[agg_id_col].astype(int).to_numpy()
    if len(retained_agg_ids) == 0:
        retained_positions = np.asarray([], dtype=int)
    else:
        retained_positions = np.concatenate(
            [original_positions[agg_id] for agg_id in retained_agg_ids]
        )
    retained_positions = np.sort(retained_positions)
    repair = t.get_subtable_by_positions(retained_positions)
    print(
        "AGGREGATION_EXPANSION "
        f"retained_aggregated_rows={len(retained_agg_ids)} "
        f"retained_original_rows={repair.nrows()} "
        f"retained_original_weight={repair.total_weight():.6f}",
        flush=True,
    )
    return repair


def partition_and_solve_ilp(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    primary_fd = delta.fds[0]
    partition_cols = primary_fd.lhs.cols

    grouped = t.df.groupby(partition_cols)
    repaired_dfs = []

    for _, group_idxs in grouped.groups.items():
        sub_df = t.df.loc[group_idxs].copy()
        if len(sub_df) <= 1:
            repaired_dfs.append(sub_df)
            continue

        sub_df = sub_df.reset_index(drop=True)
        sub_t = Table(t.representative_column, sub_df, t.labels)
        sub_t_repaired = exact_by_grb_ilp_equiv_class(
            sub_t,
            delta,
            seed=seed,
            gurobi_mem_limit_gb=gurobi_mem_limit_gb,
            memory_log_interval_sec=memory_log_interval_sec,
            gurobi_dual_simplex=gurobi_dual_simplex,
        )
        repaired_dfs.append(sub_t_repaired.df)

    merged_df = pd.concat(repaired_dfs).reset_index(drop=True)

    final_df = merged_df.copy()
    for fd in delta.fds:
        lhs_grouped = final_df.groupby(fd.lhs.cols)
        valid_indices = []

        for _, lhs_idxs in lhs_grouped.groups.items():
            group_df = final_df.loc[lhs_idxs]
            rhs_counts = group_df[fd.rhs.col].value_counts()

            if len(rhs_counts) > 1:
                majority_rhs = rhs_counts.idxmax()
                keep_idxs = group_df[group_df[fd.rhs.col] == majority_rhs].index
                valid_indices.extend(keep_idxs)
            else:
                valid_indices.extend(group_df.index)

        final_df = final_df.loc[valid_indices].reset_index(drop=True)

    return Table(t.representative_column, final_df, t.labels)
