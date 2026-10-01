import argparse
import os
import resource
import warnings
from time import time

import numpy as np

from approx import approx
from exact import (
    exact,
    exact_by_grb_ilp_clique_enhanced,
    exact_by_grb_ilp_equiv_class,
    exact_by_grb_ilp_equiv_class_aggregated,
    exact_by_grb_ilp_equiv_class_rc,
    exact_by_grb_ilp_with_yannakakis_ef,
    exact_by_grb_ilp_wo_rc,
    exact_by_grb_ilp_wo_rc_aggregated,
    exact_by_grb_ilp_wo_rc_opt,
    partition_and_solve_ilp,
    relax_lp_baseline,
    relax_lp_equiv_class,
)
from functional_dependency import load_fdset
from reduction import AfterReduction, AfterReduction_wo_rc, s_repair, s_repair_wo_rc
from representative_constraint import load_representative_constraint
from table import Table
from utility import check_fds, check_rc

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
    rc_filename,
    weight_column=None,
    weight_mode="unit",
    weight_seed=42,
    weight_max=10,
    disable_rc=False,
    preserve_csv_na_tokens=False,
):
    representative_column, rc = load_representative_constraint(rc_filename)
    t = Table(
        representative_column,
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
    if disable_rc:
        rc = None
    else:
        rc.set_labels(t.labels)
    delta = load_fdset(fds_filename, t)
    for col in delta.get_all_cols():
        if t.missing_cnt[col] > 0:
            raise ValueError(f"Missing values in column: {col}")
    return t, delta, rc


def solve(
    t,
    delta,
    rc,
    res_dir,
    solver=[],
    prefix="default",
    seed=None,
    report_violation=False,
    strict_sanity=False,
    gurobi_mem_limit_gb=None,
    memory_log_interval_sec=30.0,
    gurobi_dual_simplex=False,
):
    del report_violation
    os.makedirs(res_dir, exist_ok=True)
    exact_kwargs = {
        "seed": seed,
        "gurobi_mem_limit_gb": gurobi_mem_limit_gb,
        "memory_log_interval_sec": memory_log_interval_sec,
        "gurobi_dual_simplex": gurobi_dual_simplex,
    }
    approx_kwargs = {
        "seed": seed,
        "gurobi_mem_limit_gb": gurobi_mem_limit_gb,
        "memory_log_interval_sec": memory_log_interval_sec,
        "gurobi_dual_simplex": gurobi_dual_simplex,
    }

    for func_name in solver:
        with open(res_dir + prefix + "_" + func_name + ".txt", "w") as fout:
            start_ts = time()
            repairs, optimal_srepair = None, None
            certificate = None
            match func_name:
                case "lhschain_dp":
                    repairs = s_repair(t, delta, rc, matching_method="GRB_ILP", seed=seed)
                case "globalilp":
                    repairs = run_with_profiler(exact, t, delta, rc, **exact_kwargs)
                case "lp_greedyrounding":
                    repairs = approx(t, delta, rc, "GRB_LP_GREEDY_ROUNDING", **approx_kwargs)
                case "lp_reprrounding":
                    repairs = approx(t, delta, rc, "GRB_LP_NEW_GREEDY_ROUNDING", **approx_kwargs)
                case "cc_lp" | "cc-lp":
                    repairs, certificate = run_with_profiler(
                        approx,
                        t,
                        delta,
                        rc,
                        method="CC_LP",
                        return_certificate=True,
                        **approx_kwargs,
                    )
                case "cc_lp_agg" | "cc-lp-agg":
                    repairs, certificate = run_with_profiler(
                        approx,
                        t,
                        delta,
                        rc,
                        method="CC_LP_AGG",
                        return_certificate=True,
                        **approx_kwargs,
                    )
                case "te_lp" | "te-lp":
                    repairs, certificate = run_with_profiler(
                        approx,
                        t,
                        delta,
                        rc,
                        method="TE_LP",
                        return_certificate=True,
                        **approx_kwargs,
                    )
                case "et_te_lp" | "et-te-lp":
                    repairs = run_with_profiler(
                        approx,
                        t,
                        delta,
                        rc,
                        method="ET_TE_LP",
                        **approx_kwargs,
                    )
                case "fdcleanser":
                    repairs = run_with_profiler(
                        s_repair,
                        t,
                        delta,
                        rc,
                        AfterReduction.MOST_FREQUENT_COL,
                        seed=seed,
                    )
                case "dp_baseline":
                    optimal_srepair = s_repair_wo_rc(
                        t,
                        delta,
                        AfterReduction_wo_rc.ERROR,
                        seed=seed,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "vc_approx_baseline":
                    optimal_srepair = run_with_profiler(
                        s_repair_wo_rc,
                        t,
                        delta,
                        AfterReduction_wo_rc.APPROX,
                        seed=seed,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "ilp_baseline":
                    optimal_srepair = run_with_profiler(exact_by_grb_ilp_wo_rc, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "ilp_baseline_agg" | "baseline_ilp_agg" | "ilp-baseline-agg":
                    optimal_srepair = run_with_profiler(
                        exact_by_grb_ilp_wo_rc_aggregated,
                        t,
                        delta,
                        **exact_kwargs,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "ilp_baseline_wo_opt":
                    optimal_srepair = run_with_profiler(exact_by_grb_ilp_wo_rc_opt, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "clique_baseline_wo_opt":
                    optimal_srepair = run_with_profiler(
                        exact_by_grb_ilp_clique_enhanced,
                        t,
                        delta,
                        **exact_kwargs,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "ilp_baseline_plus_odd_holes_wo_opt":
                    optimal_srepair = run_with_profiler(
                        exact_by_grb_ilp_with_yannakakis_ef,
                        t,
                        delta,
                        **exact_kwargs,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "partition_ilp":
                    optimal_srepair = run_with_profiler(partition_and_solve_ilp, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "equiv_class_ilp_rc":
                    optimal_srepair = run_with_profiler(
                        exact_by_grb_ilp_equiv_class_rc,
                        t,
                        delta,
                        rc,
                        **exact_kwargs,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "equiv_class_ilp":
                    optimal_srepair = run_with_profiler(exact_by_grb_ilp_equiv_class, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "equiv_class_ilp_agg" | "ec_ilp_agg" | "ec-ilp-agg":
                    optimal_srepair = run_with_profiler(
                        exact_by_grb_ilp_equiv_class_aggregated,
                        t,
                        delta,
                        **exact_kwargs,
                    )
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "relax_lp_baseline":
                    optimal_srepair = run_with_profiler(relax_lp_baseline, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case "relax_lp_equiv_class":
                    optimal_srepair = run_with_profiler(relax_lp_equiv_class, t, delta, **exact_kwargs)
                    repairs = {optimal_srepair.color_distribution: optimal_srepair}
                case _:
                    raise ValueError("Unsupported Solver")

            optimal = None
            selected_subset_repair = None
            subset_repair_nrows = 0
            candidate_repair_count = len(repairs)
            for _, repair in repairs.items():
                # PostClean is intentionally disabled for large-scale FD experiments.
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
            rc_qualified = "disabled" if rc is None else check_rc(optimal, rc)
            print(f"PHASE_TIMING driver phase=check_rc solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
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
            fout.write("Candidate Selection Rule: max retained weight without PostClean\n")
            fout.write("PostClean Enabled: False\n")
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
            fout.write(f"RC Qualified(reported only): {rc_qualified}\n")
            if strict_sanity and not fd_consistent:
                raise AssertionError(f"Sanity check failed for {func_name}: fd_consistent={fd_consistent}")
            if optimal_srepair is not None:
                phase_ts = time()
                backup_distribution = optimal_srepair.get_representative_column_distribution()
                print(f"PHASE_TIMING driver phase=backup_distribution solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
                phase_ts = time()
                backup_fingerprint = optimal_srepair.repair_fingerprint()
                print(f"PHASE_TIMING driver phase=backup_fingerprint solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)
                phase_ts = time()
                with open(res_dir + "[before-postclean]" + prefix + "_" + func_name + ".txt", "w") as fbackup:
                    fbackup.write(
                        f"Distribution of Representative Column : {backup_distribution}\n"
                    )
                    fbackup.write(f"Rows: {optimal_srepair.nrows()}\n")
                    fbackup.write(f"Total Tuple Weight: {optimal_srepair.total_weight()}\n")
                    fbackup.write(f"Repair Fingerprint: {backup_fingerprint}\n")
                    if os.environ.get("WRITE_FULL_REPAIR_BACKUP") == "1":
                        fbackup.write(str(optimal_srepair) + "\n")
                print(f"PHASE_TIMING driver phase=backup_write solver={func_name} elapsed_sec={time() - phase_ts:.6f}", flush=True)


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
        "--rc", type=str, default="example_rc.txt", help="the filename of RC"
    )
    parser.add_argument(
        "--solvers",
        type=str,
        default="globailp",
        help="comma-separated list of solvers, [lhschain_dp,globalilp,lp_greedyrounding,lp_reprrounding,cc_lp/cc-lp,cc_lp_agg/cc-lp-agg,te_lp/te-lp,et_te_lp/et-te-lp,fdcleanser,dp_baseline,vc_approx_baseline,ilp_baseline,ilp_baseline_agg,equiv_class_ilp_agg]",
    )
    parser.add_argument(
        "--report_violation",
        action="store_true",
        default=False,
        help="(Optional) report the violations (in terms of FDs) of the tuples retained by the RS-repair",
    )
    parser.add_argument(
        "--strict_sanity",
        action="store_true",
        default=False,
        help="fail the run unless the selected subset repair and PostClean repair are FD-consistent; RC is reported but not enforced",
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
        "--disable_rc",
        action="store_true",
        default=False,
        help="skip representative-constraint label setup and checks; useful when PostClean is disabled",
    )
    parser.add_argument(
        "--preserve_csv_na_tokens",
        action="store_true",
        default=False,
        help="preserve strings such as NA and N/A instead of letting pandas treat them as missing values",
    )
    args = parser.parse_args()
    input_dir = args.input_dir
    res_dir = args.result_dir
    t_filename = input_dir + args.relation
    fds_filename = input_dir + args.fdset
    rc_filename = input_dir + args.rc
    solvers = args.solvers.split(",")
    seed = args.seed

    t, delta, rc = load_data(
        t_filename,
        fds_filename,
        rc_filename,
        weight_column=args.weight_column,
        weight_mode=args.weight_mode,
        weight_seed=args.weight_seed,
        weight_max=args.weight_max,
        disable_rc=args.disable_rc,
        preserve_csv_na_tokens=args.preserve_csv_na_tokens,
    )

    for single_solver in solvers:
        print("Working on solver:", single_solver)
        solve(
            t,
            delta,
            rc,
            res_dir,
            solver=[single_solver],
            prefix=args.relation,
            seed=seed,
            report_violation=args.report_violation,
            strict_sanity=args.strict_sanity,
            gurobi_mem_limit_gb=args.gurobi_mem_limit_gb,
            memory_log_interval_sec=args.memory_log_interval_sec,
            gurobi_dual_simplex=args.gurobi_dual_simplex,
        )
        print("Finished!")
