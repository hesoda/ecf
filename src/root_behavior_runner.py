import argparse
import csv
import itertools
import resource
from pathlib import Path

import gurobipy as gb
import numpy as np
from gurobipy import GRB

from driver import load_data


def ec_scores(table, delta):
    scores = np.zeros(table.nrows())
    work = table.df.copy()
    work["_pos"] = range(table.nrows())
    for fd in delta.fds:
        for _, lhs_group in work.groupby(fd.lhs.cols, dropna=False):
            for _, rhs_group in lhs_group.groupby(fd.rhs.col, dropna=False):
                positions = rhs_group["_pos"].to_numpy(dtype=int)
                scores[positions] += np.log1p(len(positions))
    return scores


def make_weights(table, delta, scheme, seed, weight_max):
    rng = np.random.default_rng(seed)
    n = table.nrows()
    if scheme == "unit":
        return np.ones(n)
    if scheme == "uniform":
        return rng.integers(1, 11, size=n)
    if scheme.startswith("zipf_"):
        alpha = float(scheme.split("_", 1)[1].replace("p", "."))
        return np.minimum(rng.zipf(alpha, size=n), weight_max)
    if scheme in {"ec_independent", "ec_positive", "ec_negative"}:
        weights = np.minimum(rng.zipf(1.5, size=n), weight_max)
        if scheme == "ec_independent":
            return rng.permutation(weights)
        order = np.argsort(ec_scores(table, delta), kind="stable")
        values = np.sort(weights)
        if scheme == "ec_negative":
            values = values[::-1]
        result = np.empty(n)
        result[order] = values
        return result
    raise ValueError(f"Unknown weight scheme: {scheme}")


def build_model(table, delta, formulation):
    model = gb.Model()
    n = table.nrows()
    x = model.addVars(n, vtype=GRB.BINARY, name="r")
    if formulation == "pairwise":
        added = set()
        for fd in delta.fds:
            for _, lhs_group in table.df.groupby(fd.lhs.cols, dropna=False):
                buckets = [
                    idxs.tolist()
                    for idxs in lhs_group.groupby(fd.rhs.col, dropna=False).groups.values()
                ]
                for left, right in itertools.combinations(buckets, 2):
                    for u in left:
                        for v in right:
                            edge = (min(u, v), max(u, v))
                            if edge not in added:
                                model.addConstr(x[edge[0]] + x[edge[1]] >= 1)
                                added.add(edge)
    elif formulation == "ec":
        work = table.df.copy()
        work["_pos"] = range(n)
        for fd_id, fd in enumerate(delta.fds):
            for group_id, (_, lhs_group) in enumerate(
                work.groupby(fd.lhs.cols, dropna=False)
            ):
                rhs_groups = list(lhs_group.groupby(fd.rhs.col, dropna=False))
                if len(rhs_groups) <= 1:
                    continue
                y = model.addVars(
                    len(rhs_groups), vtype=GRB.BINARY, name=f"y_{fd_id}_{group_id}"
                )
                model.addConstr(y.sum() >= len(rhs_groups) - 1)
                for k, (_, rhs_group) in enumerate(rhs_groups):
                    model.addConstrs(y[k] <= x[int(pos)] for pos in rhs_group["_pos"])
    else:
        raise ValueError(formulation)
    model.setObjective(
        gb.quicksum(float(table.tuple_weights[i]) * x[i] for i in range(n)),
        GRB.MINIMIZE,
    )
    model.update()
    return model, x


def run_root(table, delta, formulation, ablation, seed, time_limit):
    model, x = build_model(table, delta, formulation)
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = seed
    model.Params.NodeLimit = 1
    model.Params.TimeLimit = time_limit
    settings = {
        "default": {},
        "raw": {"Presolve": 0, "Cuts": 0, "Heuristics": 0},
        "cuts_off": {"Cuts": 0},
        "heuristics_off": {"Heuristics": 0},
        "aggressive_cuts": {"Cuts": 3},
    }[ablation]
    for key, value in settings.items():
        setattr(model.Params, key, value)

    diag = {
        "root_bound": None,
        "root_incumbent": None,
        "root_cuts": None,
        "root_fractional_vars": None,
        "presolve_rows_removed": None,
        "presolve_cols_removed": None,
    }

    def callback(m, where):
        try:
            if where == GRB.Callback.PRESOLVE:
                diag["presolve_rows_removed"] = m.cbGet(GRB.Callback.PRE_ROWDEL)
                diag["presolve_cols_removed"] = m.cbGet(GRB.Callback.PRE_COLDEL)
            elif where == GRB.Callback.MIP and m.cbGet(GRB.Callback.MIP_NODCNT) <= 0:
                diag["root_bound"] = m.cbGet(GRB.Callback.MIP_OBJBND)
                diag["root_incumbent"] = m.cbGet(GRB.Callback.MIP_OBJBST)
                diag["root_cuts"] = m.cbGet(GRB.Callback.MIP_CUTCNT)
            elif (
                where == GRB.Callback.MIPNODE
                and m.cbGet(GRB.Callback.MIPNODE_NODCNT) <= 0
                and m.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL
            ):
                vals = m.cbGetNodeRel([x[i] for i in range(table.nrows())])
                diag["root_fractional_vars"] = sum(
                    1 for value in vals if 1e-7 < value < 1 - 1e-7
                )
        except Exception:
            pass

    model.optimize(callback)
    incumbent, bound = diag["root_incumbent"], diag["root_bound"]
    gap = None
    if (
        incumbent is not None
        and bound is not None
        and abs(incumbent) < 1e90
        and abs(bound) < 1e90
    ):
        gap = abs(incumbent - bound) / max(1.0, abs(incumbent))
    return {
        "status": model.Status,
        "runtime_sec": model.Runtime,
        "os_peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "nodes": model.NodeCount,
        "num_vars": model.NumVars,
        "num_constraints": model.NumConstrs,
        "num_nz": model.NumNZs,
        "root_gap": gap,
        **diag,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relation", required=True)
    parser.add_argument("--fdset", required=True)
    parser.add_argument("--rc", required=True)
    parser.add_argument(
        "--schemes",
        default="unit,uniform,zipf_1p5,ec_independent,ec_positive,ec_negative",
    )
    parser.add_argument("--weight-seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    parser.add_argument("--formulations", default="pairwise,ec")
    parser.add_argument(
        "--ablations",
        default="default,raw,cuts_off,heuristics_off,aggressive_cuts",
    )
    parser.add_argument("--solver-seed", type=int, default=42)
    parser.add_argument("--weight-max", type=int, default=100)
    parser.add_argument("--time-limit", type=float, default=3600)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base, delta, _ = load_data(args.relation, args.fdset, args.rc)
    rows = []
    for scheme in args.schemes.split(","):
        for weight_seed in args.weight_seeds:
            table = base.copy()
            table.set_tuple_weights(
                make_weights(table, delta, scheme, weight_seed, args.weight_max)
            )
            for formulation in args.formulations.split(","):
                for ablation in args.ablations.split(","):
                    row = {
                        "dataset": Path(args.relation).name,
                        "scheme": scheme,
                        "weight_seed": weight_seed,
                        "formulation": formulation,
                        "ablation": ablation,
                    }
                    row.update(
                        run_root(
                            table,
                            delta,
                            formulation,
                            ablation,
                            args.solver_seed,
                            args.time_limit,
                        )
                    )
                    rows.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
