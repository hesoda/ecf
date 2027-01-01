import argparse
import os
import resource
import warnings
from time import time

import numpy as np

from approx import cc_lp_approx, cc_lp_approx_aggregated, te_lp_approx
from fdcleanser_osr import fdcleanser_osr
from maximal_repair import augment_repair
from exact import (exact_lazy_ilp, exact_pairwise_ilp, exact_pairwise_ilp_aggregated,
                   exact_by_grb_ilp_equiv_class, exact_by_grb_ilp_equiv_class_aggregated)
from functional_dependency import load_fdset
from reduction import AfterReduction, s_repair
from table import Table
from utility import check_fds

warnings.filterwarnings("ignore")


def run_with_profiler(func, *args, **kwargs):
    start_time = time()
    try:
        return func(*args, **kwargs)
    finally:
        end_time = time()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_ram_mb = usage.ru_maxrss / 1024.0
        runtime_sec = end_time - start_time
        print(f"Time: {runtime_sec:.4f}s | True OS Peak RAM: {peak_ram_mb:.2f} MB")
        print(
            f"RESOURCE_DIAGNOSTICS runtime_sec={runtime_sec:.6f} "
            f"os_peak_ram_mb={peak_ram_mb:.2f}"
        )


def load_data(
    table_filename,
    fds_filename,
    weight_column=None,
    weight_mode="unit",
    weight_seed=42,
    weight_max=10,
    preserve_csv_na_tokens=False,
):
    t = Table(
        filename=table_filename,
        delimeter=",",
        dropna=False,
        weight_column=weight_column,
        keep_default_na=not preserve_csv_na_tokens,
    )
    if weight_column is None and weight_mode != "unit":
        rng = np.random.default_rng(weight_seed)
        if weight_mode == "uniform":
            t.set_tuple_weights(rng.integers(1, weight_max + 1, size=t.nrows()))
        elif weight_mode in ("zipf", "zipf_mild"):
            t.set_tuple_weights(np.minimum(rng.zipf(2.0, size=t.nrows()), weight_max))
        elif weight_mode == "zipf_heavy":
            t.set_tuple_weights(np.minimum(rng.zipf(1.3, size=t.nrows()), weight_max))
        else:
            raise ValueError(f"Unsupported weight mode: {weight_mode}")
    delta = load_fdset(fds_filename, t)
    for col in delta.get_all_cols():
        if t.missing_cnt[col] > 0:
            raise ValueError(f"Missing values in column: {col}")
    return t, delta


def solve(
    t,
    delta,
    res_dir,
    solver=("equiv_class_ilp_agg",),
    prefix="default",
    seed=None,
    strict_sanity=False,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=30.0,
    gurobi_dual_simplex=False,
    merge_rhs=False,
):
    os.makedirs(res_dir, exist_ok=True)
    solver_kwargs = {
        "seed": seed,
        "gurobi_mem_limit_gb": gurobi_mem_limit_gb,
        "memory_log_interval_sec": memory_log_interval_sec,
        "gurobi_dual_simplex": gurobi_dual_simplex,
    }
    exact_solvers = {
        "ilp_baseline": exact_pairwise_ilp,
        "ilp_baseline_agg": exact_pairwise_ilp_aggregated,
        "lazy_ilp": exact_lazy_ilp,
        "equiv_class_ilp": exact_by_grb_ilp_equiv_class,
        "equiv_class_ilp_agg": exact_by_grb_ilp_equiv_class_aggregated,
    }
    approximate_solvers = {
        "cc_lp": cc_lp_approx,
        "cc_lp_agg": cc_lp_approx_aggregated,
        "te_lp": te_lp_approx,
    }

    for func_name in solver:
        with open(os.path.join(res_dir, os.path.basename(prefix) + "_" + func_name + ".txt"), "w") as fout:
            start_ts = time()
            repairs = None
            certificate = None
            canonical = func_name.replace("-", "_")
            canonical = {"ec_ilp_agg": "equiv_class_ilp_agg", "baseline_ilp_agg": "ilp_baseline_agg"}.get(canonical, canonical)
            maximal = canonical in ("cc_lp_maximal", "cc_lp_agg_maximal")
            if maximal:
                canonical = canonical.removesuffix("_maximal")
            kwargs = solver_kwargs.copy()
            if merge_rhs:
                if canonical not in ("equiv_class_ilp", "equiv_class_ilp_agg", "cc_lp", "cc_lp_agg"):
                    raise ValueError("--merge_rhs is supported only for ECF and TrimRound")
                kwargs["merge_rhs"] = True
            if canonical in exact_solvers:
                repairs = [run_with_profiler(exact_solvers[canonical], t, delta, **kwargs)]
            elif canonical in approximate_solvers:
                repairs, certificate = run_with_profiler(
                    approximate_solvers[canonical], t, delta, return_certificate=True, **kwargs)
                if maximal:
                    # Folded certificates already refer to the original tuple positions.
                    fout.write(f"Before Augmentation Solver Seconds: {time() - start_ts}\n")
                    ids, stats = augment_repair(t, delta, certificate.retained_ids, merge_rhs=merge_rhs)
                    certificate.retained_ids = set(map(int, ids))
                    repairs = [t.get_subtable_by_positions(ids)]
                    for key, value in stats.items():
                        fout.write(f"Augmentation {key}: {value}\n")
            elif canonical in ("fdcleanser", "fdcleanser_osr"):
                repairs = [run_with_profiler(fdcleanser_osr, t, delta, seed=seed)]
            elif canonical in ("vc_approx_baseline", "dp_baseline"):
                fallback = AfterReduction.APPROX if canonical == "vc_approx_baseline" else AfterReduction.ERROR
                repairs = [run_with_profiler(s_repair, t, delta, fallback, seed=seed)]
            else:
                raise ValueError(f"Unsupported solver: {func_name}")

            optimal = None
            selected_subset_repair = None
            subset_repair_nrows = 0
            candidate_repair_count = len(repairs)
            for repair in repairs:
                # The selected repair is evaluated exactly as returned by the solver.
                if optimal is None or repair.total_weight() > optimal.total_weight():
                    optimal = repair
                    selected_subset_repair = repair
                    subset_repair_nrows = repair.nrows()

            end_ts = time()
            phase_ts = time()
            fd_consistent = check_fds(optimal, delta)
            print(f"PHASE_TIMING driver phase=check_fds solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
            phase_ts = time()
            total_tuple_weight = t.total_weight()
            retained_tuple_weight = optimal.total_weight()
            deletion_cost = t.deletion_cost(optimal)
            print(f"PHASE_TIMING driver phase=weight_summaries solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
            phase_ts = time()
            repair_fingerprint = optimal.repair_fingerprint()
            print(f"PHASE_TIMING driver phase=repair_fingerprint solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
            fout.write(f"Overall Time cost(in secs.): {end_ts - start_ts}\n")
            fout.write(f"Solver: {func_name}\n")
            fout.write(f"Candidate Repair Count: {candidate_repair_count}\n")
            fout.write("Candidate Selection Rule: max retained weight\n")
            fout.write(f"Total Tuple Weight: {total_tuple_weight}\n")
            fout.write(f"Retained Tuple Weight: {retained_tuple_weight}\n")
            fout.write(f"Weighted Deletion Cost: {deletion_cost}\n")
            fout.write(f"Repair Fingerprint: {repair_fingerprint}\n")
            if certificate is not None:
                certificate.validate()
                if abs(certificate.actual_original_deletion_cost - t.deletion_cost(selected_subset_repair)) > 1e-7:
                    raise AssertionError("Certificate retained IDs do not match the selected repair")
                fout.write(f"ActualOriginalDeletionCost: {certificate.actual_original_deletion_cost}\n")
                fout.write(f"TrimCharge: {certificate.trim_charge}\n")
                fout.write(f"ResidualDeletionCost: {certificate.residual_deletion_cost}\n")
                fout.write(f"CertificateCost: {certificate.certificate_cost}\n")
                fout.write(f"CertificateSlack: {certificate.certificate_slack}\n")
            fout.write(f"Size of selected subset repair: {subset_repair_nrows}\n")
            fout.write(f"FD Consistent: {fd_consistent}\n")
            if strict_sanity and not fd_consistent:
                raise AssertionError(f"Sanity check failed for {func_name}: fd_consistent={fd_consistent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="../data/example/",
        help="the (related) input directory",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="../result/example/",
        help="the (related) output directory",
    )
    parser.add_argument(
        "--relation",
        type=str,
        default="example_relation.txt",
        help="the filename of input relation",
    )
    parser.add_argument(
        "--fdset", type=str, default="example_fdset.txt", help="the filename of fdset"
    )
    parser.add_argument(
        "--solvers",
        type=str,
        default="equiv_class_ilp_agg",
        help="comma-separated: equiv_class_ilp,equiv_class_ilp_agg,ilp_baseline,ilp_baseline_agg,cc_lp,cc_lp_agg,cc_lp_maximal,cc_lp_agg_maximal,te_lp,lazy_ilp,fdcleanser_osr,vc_approx_baseline,dp_baseline",
    )
    parser.add_argument(
        "--strict_sanity",
        action="store_true",
        default=False,
        help="fail the run unless the selected subset repair is FD-consistent",
    )
    parser.add_argument("--seed", type=int, default=42, help="(Optional) the random seed")
    parser.add_argument(
        "--weight_column",
        type=str,
        default=None,
        help="CSV column containing non-negative tuple weights; removed from relational attributes",
    )
    parser.add_argument(
        "--weight_mode",
        choices=["unit", "uniform", "zipf", "zipf_mild", "zipf_heavy"],
        default="unit",
        help=(
            "reproducible generated weights when --weight_column is absent: "
            "uniform=U[1,max], zipf/zipf_mild=Zipf(2.0), "
            "zipf_heavy=Zipf(1.3)"
        ),
    )
    parser.add_argument("--weight_seed", type=int, default=42)
    parser.add_argument("--weight_max", type=int, default=10)
    parser.add_argument(
        "--gurobi_mem_limit_gb",
        type=float,
        default=None,
        help="optional Gurobi SoftMemLimit in GB for exact.py solvers",
    )
    parser.add_argument(
        "--memory_log_interval_sec",
        type=float,
        default=30.0,
        help="seconds between MEMORY_DIAGNOSTICS polling logs during Gurobi optimize; 0 disables polling",
    )
    parser.add_argument(
        "--gurobi_dual_simplex",
        action="store_true",
        default=False,
        help="prefer dual simplex for Gurobi LP solves; for MIP this applies to root relaxation and node relaxations",
    )
    parser.add_argument(
        "--preserve_csv_na_tokens",
        action="store_true",
        default=False,
        help="preserve strings such as NA and N/A instead of letting pandas treat them as missing values",
    )
    parser.add_argument(
        "--merge_rhs", action="store_true",
        help="group FDs with the same determinant into one joint RHS for ECF and TrimRound",
    )
    args = parser.parse_args()
    input_dir = args.input_dir
    res_dir = args.result_dir
    t_filename = os.path.join(input_dir, args.relation)
    fds_filename = os.path.join(input_dir, args.fdset)
    solvers = args.solvers.split(",")
    seed = args.seed

    t, delta = load_data(
        t_filename,
        fds_filename,
        weight_column=args.weight_column,
        weight_mode=args.weight_mode,
        weight_seed=args.weight_seed,
        weight_max=args.weight_max,
        preserve_csv_na_tokens=args.preserve_csv_na_tokens,
    )

    for single_solver in solvers:
        print("Working on solver:", single_solver)
        solve(
            t,
            delta,
            res_dir,
            solver=[single_solver],
            prefix=args.relation,
            seed=seed,
            strict_sanity=args.strict_sanity,
            gurobi_mem_limit_gb=args.gurobi_mem_limit_gb,
            memory_log_interval_sec=args.memory_log_interval_sec,
            gurobi_dual_simplex=args.gurobi_dual_simplex,
            merge_rhs=args.merge_rhs,
        )
        print("Finished!")
