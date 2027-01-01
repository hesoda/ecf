import os
import time

import gurobipy as gb
import numpy as np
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
# The experiment runner enforces the whole-process wall-clock budget.
# Do not silently impose a shorter optimization-only deadline.
DEFAULT_TIME_LIMIT_SEC = float(os.environ.get("GUROBI_TIME_LIMIT_SEC", "inf"))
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
        df=agg_df,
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


def key_rows(table, delta):
    return [list(table.df[list(fd.lhs.cols) + [fd.rhs.col]].itertuples(index=False, name=None))
            for fd in delta.fds]


def violated_edges(keys, retained):
    """A sufficient violated-edge subset; O(|F| n), not all violated pairs.

    Always recheck candidates, including previously submitted lazy rows.
    A remembered edge must NOT suppress rejection of a new violating solution.
    """
    for rows in keys:
        first = {}
        for i in retained:
            row = rows[i]
            lhs, rhs = row[:-1], row[-1]
            if lhs not in first:
                first[lhs] = (rhs, i)
            elif first[lhs][0] != rhs:
                yield first[lhs][1], i


def exact_lazy_ilp(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    """Separate violated FD pairs on integer candidates, starting with no edges."""
    solver_name = "weighted_lazy_ilp"
    keys = key_rows(t, delta)
    errors = []
    with gb.Model() as m:
        _prepare_model(m, solver_name, seed=seed, gurobi_mem_limit_gb=gurobi_mem_limit_gb,
                       gurobi_dual_simplex=gurobi_dual_simplex)
        m.Params.LazyConstraints = 1
        m.Params.MIPGapAbs = 0
        x = [m.addVar(vtype=GRB.BINARY, obj=float(w)) for w in t.tuple_weights]
        _finalize_model_build(m, solver_name)

        def separate(model, where):
            if where != GRB.Callback.MIPSOL:
                return
            try:
                retained = [i for i, v in enumerate(model.cbGetSolution(x)) if v < 0.5]
                for i, j in violated_edges(keys, retained):
                    model.cbLazy(x[i] + x[j] >= 1)
            except Exception as exc:
                errors.append(exc)
                model.terminate()

        optimize_with_diagnostics(m, solver_name, memory_log_interval_sec, callback=separate)
        if errors:
            raise RuntimeError("Lazy constraint separation failed") from errors[0]
        require_optimal(m, solver_name)
        return t.get_subtable_by_positions([i for i, var in enumerate(x) if var.X < 0.5])


def exact_pairwise_ilp(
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
    if np.isfinite(DEFAULT_TIME_LIMIT_SEC):
        m.Params.TimeLimit = DEFAULT_TIME_LIMIT_SEC

    x = [m.addVar(vtype=GRB.BINARY, name=f"r{i}") for i in range(t.df.shape[0])]

    added = set()
    build_started = last_progress = time.monotonic()
    for fd_number, fd in enumerate(delta.fds, 1):
        print(f'PAIRWISE_BUILD fd={fd_number}/{len(delta.fds)} unique_edges={len(added)} phase=fd_start', flush=True)
        lhs_groups = t.df.groupby(fd.lhs.cols).groups if fd.lhs.cols else {(): t.df.index}
        for lhs_idxs in lhs_groups.values():
            rhs_grouped = t.df.loc[lhs_idxs].groupby(fd.rhs.col)
            all_idxs = []
            for _, rhs_idxs in rhs_grouped.groups.items():
                all_idxs.append(rhs_idxs.tolist())
            for i in range(len(all_idxs)):
                for j in range(i + 1, len(all_idxs)):
                    for ii in all_idxs[i]:
                        for jj in all_idxs[j]:
                            edge = (ii, jj) if ii < jj else (jj, ii)
                            if edge not in added:
                                m.addConstr(x[ii] + x[jj] >= 1)
                                added.add(edge)
                                if len(added) % 100000 == 0 and time.monotonic() - last_progress >= 10:
                                    last_progress = time.monotonic()
                                    print(f'PAIRWISE_BUILD fd={fd_number} unique_edges={len(added)} elapsed_seconds={last_progress-build_started:.3f}', flush=True)
        print(f'PAIRWISE_BUILD fd={fd_number} unique_edges={len(added)} phase=fd_done', flush=True)
    print(f'PAIRWISE_BUILD phase=complete unique_edges={len(added)} elapsed_seconds={time.monotonic()-build_started:.3f}', flush=True)
    del added

    m.setObjective(
        gb.quicksum(float(t.tuple_weights[i]) * x[i] for i in range(len(x))),
        GRB.MINIMIZE,
    )

    print("Start Optimization", flush=True)
    _finalize_model_build(m, solver_name)
    _optimize_and_require(m, solver_name, memory_log_interval_sec)

    idxs = [i for i, var in enumerate(m.getVars()) if var.X < 0.5]
    return t.get_subtable_by_positions(idxs)


def exact_pairwise_ilp_aggregated(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
):
    agg_t, original_positions, agg_id_col = aggregate_table_by_fd_projection(t, delta)
    agg_repair = exact_pairwise_ilp(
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


def exact_by_grb_ilp_equiv_class(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
    grouping_backend=None,
    grouping_metrics=None,
    merge_rhs=False,
):
    build_started = time.perf_counter()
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
    position_column = "_pos_idx"
    while position_column in df_work.columns:
        position_column = "_" + position_column
    df_work[position_column] = range(n_rows)
    if grouping_backend is not None:
        from fd_grouping import fd_groups
        if grouping_metrics is None:
            grouping_metrics = {}
        grouping_metrics.update(grouping_seconds=0.0, canonicalization_seconds=0.0)

    keys = list(delta.grouping_keys(merge_rhs=merge_rhs))
    if merge_rhs:
        print(f"EC_FD_UNION scalar={delta.n} grouped={len(keys)} keys={keys}", flush=True)
    for fd_idx, (lhs, rhs) in enumerate(keys):
        if grouping_backend is None:
            blocks = (block for _, block in df_work.groupby(list(lhs), dropna=False)) if lhs else (df_work,)
            # Group by the full RHS tuple, without string concatenation or hash collisions.
            by = rhs[0] if len(rhs) == 1 else list(rhs)
            grouped_positions = ([g[position_column].values for _, g in block.groupby(by, dropna=False)]
                                 for block in blocks)
        else:
            grouped_positions = fd_groups(df_work, lhs, rhs, grouping_backend, grouping_metrics)
        for lhs_idx, rhs_positions in enumerate(grouped_positions):
            group_count = len(rhs_positions)
            if group_count <= 1:
                continue
            y = m.addVars(group_count, vtype=GRB.BINARY, name=f"y_{fd_idx}_{lhs_idx}")
            m.addConstr(y.sum() >= group_count - 1)

            for k, pos_idxs in enumerate(rhs_positions):
                m.addConstrs((y[k] <= x[pos] for pos in pos_idxs), name="bind")

    m.setObjective(
        gb.quicksum(float(t.tuple_weights[i]) * x[i] for i in range(n_rows)),
        GRB.MINIMIZE,
    )

    m.Params.Presolve = 0
    print("Start Optimization (Equivalence Class Encoding)")
    _finalize_model_build(m, solver_name)
    if grouping_backend is not None:
        grouping_metrics.update(model_fingerprint=int(m.Fingerprint),variables=m.NumVars,
                                constraints=m.NumConstrs,nnz=m.NumNZs,
                                build_including_grouping_seconds=time.perf_counter()-build_started)
    phase_ts = time.time()
    _optimize_and_require(m, solver_name, memory_log_interval_sec)
    if grouping_backend is not None:
        grouping_metrics.update(solve_seconds=m.Runtime,objective=m.ObjVal,nodes=m.NodeCount)
    print(f"PHASE_TIMING solver={solver_name} phase=optimize_call_return elapsed_sec={time.time() - phase_ts:.6f}", flush=True)

    phase_ts = time.time()
    x_vals = m.getAttr("X", x)
    print(f"PHASE_TIMING solver={solver_name} phase=get_solution_attr elapsed_sec={time.time() - phase_ts:.6f}", flush=True)
    phase_ts = time.time()
    idxs = [i for i in range(n_rows) if x_vals[i] < 0.5]
    print(f"PHASE_TIMING solver={solver_name} phase=build_retained_index_list elapsed_sec={time.time() - phase_ts:.6f} retained={len(idxs)}", flush=True)
    phase_ts = time.time()
    repair = t.get_subtable_by_positions(idxs)
    print(f"PHASE_TIMING solver={solver_name} phase=get_subtable_by_positions elapsed_sec={time.time() - phase_ts:.6f}", flush=True)
    return repair


def exact_by_grb_ilp_equiv_class_aggregated(
    t,
    delta,
    seed=None,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=DEFAULT_MEMORY_LOG_INTERVAL_SEC,
    gurobi_dual_simplex=False,
    merge_rhs=False,
):
    agg_t, original_positions, agg_id_col = aggregate_table_by_fd_projection(t, delta)
    agg_repair = exact_by_grb_ilp_equiv_class(
        agg_t,
        delta,
        seed=seed,
        gurobi_mem_limit_gb=gurobi_mem_limit_gb,
        memory_log_interval_sec=memory_log_interval_sec,
        gurobi_dual_simplex=gurobi_dual_simplex,
        merge_rhs=merge_rhs,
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
