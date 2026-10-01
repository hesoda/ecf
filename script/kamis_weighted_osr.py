#!/usr/bin/env python3
"""Run KaMIS weighted_branch_reduce as an exact weighted OSR baseline."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver import load_data  # noqa: E402
from table import Table  # noqa: E402
from utility import check_fds  # noqa: E402


def ru_maxrss_mb(who: int) -> float:
    return resource.getrusage(who).ru_maxrss / 1024.0


def apply_memory_limit(mem_limit_gb: float | None) -> None:
    if mem_limit_gb is not None and mem_limit_gb > 0:
        limit = int(mem_limit_gb * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def read_proc_memory_mb(pid: int) -> tuple[float | None, float | None]:
    """Return current RSS and high-water RSS for a live Linux process."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="ascii") as fin:
            rss_kb = None
            hwm_kb = None
            for line in fin:
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
            rss_mb = None if rss_kb is None else rss_kb / 1024.0
            hwm_mb = None if hwm_kb is None else hwm_kb / 1024.0
            return rss_mb, hwm_mb
    except FileNotFoundError:
        return None, None


def parse_time_verbose_peak_mb(stderr: str) -> float | None:
    for line in stderr.splitlines():
        if "Maximum resident set size" in line:
            try:
                return float(line.rsplit(":", 1)[1].strip()) / 1024.0
            except (IndexError, ValueError):
                return None
    return None


def run_command(cmd, timeout_sec=None, mem_limit_gb=None, cwd=ROOT):
    def limit_memory():
        apply_memory_limit(mem_limit_gb)

    start = perf_counter()
    peak_rss_mb = 0.0
    peak_hwm_mb = 0.0
    timed_out = False
    time_bin = Path("/usr/bin/time")
    popen_cmd = [str(time_bin), "-v", *cmd] if time_bin.exists() else cmd
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stdout_file, tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr_file:
        proc = subprocess.Popen(
            popen_cmd,
            cwd=str(cwd),
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            start_new_session=True,
            preexec_fn=limit_memory if mem_limit_gb is not None else None,
        )
        while proc.poll() is None:
            rss_mb, hwm_mb = read_proc_memory_mb(proc.pid)
            if rss_mb is not None:
                peak_rss_mb = max(peak_rss_mb, rss_mb)
            if hwm_mb is not None:
                peak_hwm_mb = max(peak_hwm_mb, hwm_mb)
            if timeout_sec is not None and perf_counter() - start > timeout_sec:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                break
            sleep(0.25)

        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()

    time_peak_mb = parse_time_verbose_peak_mb(stderr)
    if time_peak_mb is not None:
        peak_hwm_mb = max(peak_hwm_mb, time_peak_mb)
        peak_rss_mb = max(peak_rss_mb, time_peak_mb)

    elapsed = perf_counter() - start
    if timed_out:
        status = "TIMEOUT"
    else:
        status = "ok" if proc.returncode == 0 else "fail"
    return {
        "cmd": [str(x) for x in cmd],
        "status": status,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "peak_rss_mb": peak_rss_mb,
        "peak_hwm_mb": peak_hwm_mb,
        "stdout": stdout,
        "stderr": stderr,
    }


def capture_command(cmd):
    try:
        out = subprocess.check_output(cmd, cwd=str(ROOT), text=True, stderr=subprocess.STDOUT)
        return out.strip()
    except Exception as exc:  # pragma: no cover - metadata best effort
        return f"unavailable: {exc}"


def integral_weights(weights: np.ndarray) -> list[int]:
    result = []
    for idx, weight in enumerate(weights):
        rounded = int(round(float(weight)))
        if not math.isfinite(float(weight)) or abs(float(weight) - rounded) > 1e-9:
            raise ValueError(
                "KaMIS weighted_branch_reduce reads integer NodeWeight values; "
                f"tuple {idx} has non-integral weight {weight!r}"
            )
        if rounded < 0:
            raise ValueError(f"tuple {idx} has negative weight {weight!r}")
        result.append(rounded)
    return result


def build_fd_conflict_graph(table, fdset):
    n = table.nrows()
    adjacency = [set() for _ in range(n)]
    edges = set()
    df = table.df

    for fd in fdset.fds:
        if len(fd.lhs.cols) == 0:
            lhs_groups = {("__consensus__",): df.index.tolist()}
        else:
            lhs_groups = df.groupby(fd.lhs.cols, sort=False, dropna=False).groups

        for _, lhs_idxs in lhs_groups.items():
            rhs_groups = [
                rhs_idxs.tolist()
                for _, rhs_idxs in df.loc[lhs_idxs].groupby(fd.rhs.col, sort=False, dropna=False).groups.items()
            ]
            if len(rhs_groups) <= 1:
                continue
            for i in range(len(rhs_groups)):
                for j in range(i + 1, len(rhs_groups)):
                    for u in rhs_groups[i]:
                        for v in rhs_groups[j]:
                            a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
                            if a == b or (a, b) in edges:
                                continue
                            edges.add((a, b))
                            adjacency[a].add(b)
                            adjacency[b].add(a)

    return adjacency, edges


def write_weighted_metis(path: Path, weights: list[int], adjacency: list[set[int]]) -> int:
    edge_count = sum(len(neighbors) for neighbors in adjacency) // 2
    with path.open("w", encoding="ascii") as fout:
        fout.write(f"{len(adjacency)} {edge_count} 10\n")
        for idx, neighbors in enumerate(adjacency):
            one_based = (str(v + 1) for v in sorted(neighbors))
            tail = " ".join(one_based)
            if tail:
                fout.write(f"{weights[idx]} {tail}\n")
            else:
                fout.write(f"{weights[idx]}\n")
    return edge_count


def parse_kamis_solution(path: Path, n: int) -> list[int]:
    values = []
    with path.open("r", encoding="ascii") as fin:
        for line in fin:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            values.append(int(line))
    if len(values) != n:
        raise ValueError(f"KaMIS output has {len(values)} entries; expected {n}")
    unexpected = sorted(set(values) - {0, 1})
    if unexpected:
        raise ValueError(f"KaMIS output contains values other than 0/1: {unexpected}")
    return [idx for idx, value in enumerate(values) if value == 1]


def parse_mwis_weight(stdout: str) -> int | None:
    found = None
    for line in stdout.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] in {"MIS_weight", "MIS_weight_check"}:
            found = int(parts[1])
    return found


def choose_reduction_style(style: str, n: int, m: int, threshold: float) -> str:
    if style != "auto":
        return style
    possible = n * (n - 1) / 2
    density = 0.0 if possible == 0 else m / possible
    return "dense" if density >= threshold else "normal"


def aggregate_table_by_fd_projection(table, fdset):
    """Aggregate tuples exactly as the EC-ILP-agg FD-projection preprocessing does."""
    fd_cols = set(fdset.get_all_cols())
    group_cols = [col for col in table.df.columns if col in fd_cols]
    if table.representative_column and table.representative_column not in group_cols:
        group_cols.append(table.representative_column)
    if not group_cols:
        raise ValueError("Cannot aggregate without FD-relevant columns")

    agg_id_col = "__agg_id"
    while agg_id_col in table.df.columns:
        agg_id_col = "_" + agg_id_col

    grouped = table.df.groupby(group_cols, sort=False, dropna=False).indices
    original_positions = [np.asarray(pos, dtype=int) for pos in grouped.values()]
    first_positions = [int(pos[0]) for pos in original_positions]
    agg_df = table.df.iloc[first_positions][group_cols].reset_index(drop=True).copy()
    agg_df[agg_id_col] = np.arange(len(agg_df), dtype=int)
    agg_weights = np.asarray([float(table.tuple_weights[pos].sum()) for pos in original_positions], dtype=float)
    agg_table = Table(table.representative_column, agg_df, table.labels, tuple_weights=agg_weights)
    print(
        "AGGREGATION_SUMMARY "
        f"mode=fd_projection original_rows={table.nrows()} "
        f"aggregated_rows={agg_table.nrows()} "
        f"compression={table.nrows() / max(agg_table.nrows(), 1):.6f} "
        f"group_cols={','.join(group_cols)} "
        f"total_weight={table.total_weight():.6f} "
        f"aggregated_total_weight={agg_table.total_weight():.6f}",
        flush=True,
    )
    return agg_table, original_positions, agg_id_col


def write_ids(path: Path, ids: list[int]) -> None:
    with path.open("w", encoding="ascii") as fout:
        for idx in ids:
            fout.write(f"{idx}\n")


def expand_aggregated_ids(retained_agg_ids: list[int], original_positions: list[np.ndarray], n_original: int):
    if retained_agg_ids:
        keep = np.concatenate([original_positions[agg_id] for agg_id in retained_agg_ids]).astype(int)
        keep.sort()
    else:
        keep = np.asarray([], dtype=int)
    keep_set = set(int(idx) for idx in keep)
    delete = [idx for idx in range(n_original) if idx not in keep_set]
    return [int(idx) for idx in keep], delete


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--fdset", required=True)
    parser.add_argument("--rc", required=True)
    parser.add_argument("--weight_column", default=None)
    parser.add_argument("--weight_mode", choices=["unit", "uniform", "zipf", "zipf_mild", "zipf_heavy"], default="unit")
    parser.add_argument("--weight_seed", type=int, default=42)
    parser.add_argument("--weight_max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout_sec", type=float, default=86400)
    parser.add_argument("--mem_limit_gb", type=float, default=64)
    parser.add_argument("--kamis_dir", default=str(ROOT / "external" / "KaMIS"))
    parser.add_argument("--reduction_style", choices=["auto", "normal", "dense"], default="auto")
    parser.add_argument("--dense_density_threshold", type=float, default=0.10)
    parser.add_argument("--preserve_csv_na_tokens", action="store_true")
    parser.add_argument(
        "--aggregate_fd_projection",
        action="store_true",
        help="aggregate tuples identical on FD-relevant columns before building the KaMIS graph",
    )
    args = parser.parse_args()

    out_dir = Path(args.result_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".agg" if args.aggregate_fd_projection else ""
    graph_path = out_dir / f"{Path(args.relation).stem}{suffix}.weighted.metis.graph"
    mwis_path = out_dir / f"{Path(args.relation).stem}{suffix}.mwis.vector"
    keep_path = out_dir / f"{Path(args.relation).stem}{suffix}.mwis_tuple_ids.txt"
    delete_path = out_dir / f"{Path(args.relation).stem}{suffix}.delete_tuple_ids.txt"
    agg_keep_path = out_dir / f"{Path(args.relation).stem}{suffix}.mwis_agg_ids.txt"
    agg_delete_path = out_dir / f"{Path(args.relation).stem}{suffix}.delete_agg_ids.txt"
    summary_path = out_dir / f"{Path(args.relation).stem}{suffix}.kamis_weighted_osr.json"

    total_start = perf_counter()
    deadline = total_start + args.timeout_sec if args.timeout_sec and args.timeout_sec > 0 else None

    def remaining_time():
        if deadline is None:
            return None
        return max(0.0, deadline - perf_counter())

    build_start = perf_counter()
    original_table, fdset, _ = load_data(
        str(Path(args.input_dir) / args.relation),
        str(Path(args.input_dir) / args.fdset),
        str(Path(args.input_dir) / args.rc),
        weight_column=args.weight_column,
        weight_mode=args.weight_mode,
        weight_seed=args.weight_seed,
        weight_max=args.weight_max,
        disable_rc=True,
        preserve_csv_na_tokens=args.preserve_csv_na_tokens,
    )
    original_n = original_table.nrows()
    original_total_weight = int(sum(integral_weights(original_table.tuple_weights)))
    original_positions = None
    agg_id_col = None
    if args.aggregate_fd_projection:
        table, original_positions, agg_id_col = aggregate_table_by_fd_projection(original_table, fdset)
    else:
        table = original_table
    weights = integral_weights(table.tuple_weights)
    adjacency, edges = build_fd_conflict_graph(table, fdset)
    construct_elapsed = perf_counter() - build_start
    construct_peak_mb = ru_maxrss_mb(resource.RUSAGE_SELF)

    serialize_start = perf_counter()
    edge_count = write_weighted_metis(graph_path, weights, adjacency)
    serialize_elapsed = perf_counter() - serialize_start
    graph_size_bytes = graph_path.stat().st_size

    n = table.nrows()
    total_weight = int(sum(weights))
    if total_weight != original_total_weight:
        raise AssertionError(f"aggregated total weight {total_weight} != original total weight {original_total_weight}")
    style = choose_reduction_style(args.reduction_style, n, edge_count, args.dense_density_threshold)
    kamis_dir = Path(args.kamis_dir)
    graphchecker = kamis_dir / "deploy" / "graphchecker"
    solver = kamis_dir / "deploy" / "weighted_branch_reduce"

    checker_timeout = remaining_time()
    if checker_timeout is not None and checker_timeout <= 0:
        checker = {"status": "TIMEOUT", "elapsed_sec": 0.0, "stdout": "", "stderr": "", "cmd": [str(graphchecker), str(graph_path)], "returncode": None}
    else:
        checker = run_command([graphchecker, graph_path], timeout_sec=checker_timeout, mem_limit_gb=None)
    graphchecker_ok = checker["status"] == "ok" and "The graph format seems correct." in checker["stdout"]

    solver_cmd = [
        solver,
        graph_path,
        f"--output={mwis_path}",
        "--weight_source=file",
        f"--reduction_style={style}",
        f"--seed={args.seed}",
        f"--time_limit={args.timeout_sec}",
    ]
    solver_run = {"status": "skipped", "elapsed_sec": 0.0, "peak_rss_mb": 0.0, "peak_hwm_mb": 0.0, "stdout": "", "stderr": "", "cmd": [str(x) for x in solver_cmd]}
    completed = False
    proved_optimal = False
    mwis_ids: list[int] = []
    delete_ids: list[int] = []
    mwis_weight = None
    deletion_cost = None
    fd_consistent = None

    if graphchecker_ok:
        solver_timeout = remaining_time()
        if solver_timeout is not None and solver_timeout <= 0:
            solver_run = {"status": "TIMEOUT", "elapsed_sec": 0.0, "peak_rss_mb": 0.0, "peak_hwm_mb": 0.0, "stdout": "", "stderr": "", "cmd": [str(x) for x in solver_cmd], "returncode": None}
        else:
            solver_run = run_command(solver_cmd, timeout_sec=solver_timeout, mem_limit_gb=args.mem_limit_gb)
        if solver_run["status"] == "TIMEOUT":
            completed = False
            proved_optimal = False
        elif solver_run["status"] == "ok" and "%timeout" in solver_run["stdout"]:
            solver_run["status"] = "TIMEOUT"
            completed = False
            proved_optimal = False
        elif solver_run["status"] == "ok":
            graph_mwis_ids = parse_kamis_solution(mwis_path, n)
            graph_mwis_set = set(graph_mwis_ids)
            graph_delete_ids = [idx for idx in range(n) if idx not in graph_mwis_set]
            mwis_weight = int(sum(weights[idx] for idx in graph_mwis_ids))
            reported = parse_mwis_weight(solver_run["stdout"])
            if reported is not None and reported != mwis_weight:
                raise AssertionError(f"reported MWIS weight {reported} != parsed MWIS weight {mwis_weight}")
            deletion_cost = original_total_weight - mwis_weight
            if args.aggregate_fd_projection:
                assert original_positions is not None
                mwis_ids, delete_ids = expand_aggregated_ids(graph_mwis_ids, original_positions, original_n)
                write_ids(agg_keep_path, graph_mwis_ids)
                write_ids(agg_delete_path, graph_delete_ids)
                kept = original_table.get_subtable_by_positions(mwis_ids)
            else:
                mwis_ids = graph_mwis_ids
                delete_ids = graph_delete_ids
                kept = Table(table.representative_column, table.df.iloc[mwis_ids], table.labels, tuple_weights=table.tuple_weights[mwis_ids])
            fd_consistent = check_fds(kept, fdset)
            if not fd_consistent:
                raise AssertionError("KaMIS MWIS is not FD-consistent when mapped back to tuples")
            write_ids(keep_path, mwis_ids)
            write_ids(delete_path, delete_ids)
            completed = True
            proved_optimal = True

    total_elapsed = perf_counter() - total_start
    construction_process_peak_mb = ru_maxrss_mb(resource.RUSAGE_SELF)
    child_peak_mb = max(checker.get("peak_hwm_mb", 0.0), solver_run.get("peak_hwm_mb", 0.0))
    total_peak_mb = max(construction_process_peak_mb, child_peak_mb)

    solver_text = f"{solver_run.get('stdout', '')}\n{solver_run.get('stderr', '')}".lower()
    solver_memory_limit_exceeded = (
        solver_run.get("peak_hwm_mb", 0.0) > args.mem_limit_gb * 1024.0
        or solver_run.get("peak_rss_mb", 0.0) > args.mem_limit_gb * 1024.0
        or (
            solver_run.get("status") == "fail"
            and any(token in solver_text for token in ("cannot allocate memory", "bad_alloc", "out of memory", "killed"))
        )
    )

    metadata = {
        "repo_commit": capture_command(["git", "rev-parse", "HEAD"]),
        "repo_status_short": capture_command(["git", "status", "--short"]),
        "kamis_tag": capture_command(["git", "-C", str(kamis_dir), "describe", "--tags", "--exact-match", "HEAD"]),
        "kamis_commit": capture_command(["git", "-C", str(kamis_dir), "rev-parse", "HEAD"]),
        "kamis_submodules": capture_command(["git", "-C", str(kamis_dir), "submodule", "status", "--recursive"]),
        "gxx_version": capture_command(["g++", "--version"]),
        "cmake_version": capture_command(["cmake", "--version"]),
        "openmp": "_OPENMP=201511 observed with g++ -fopenmp",
        "compile_command": "cd external/KaMIS && ./compile_withcmake.sh",
        "compile_parameters": "KaMIS v3.2 default compile_withcmake.sh; CMake detected OpenMP 4.5 and native Release-style flags",
        "cpu_info": capture_command(["lscpu"]),
        "run_command": " ".join(str(x) for x in solver_cmd),
    }

    summary = {
        "status": "TIMEOUT" if checker["status"] == "TIMEOUT" or solver_run["status"] == "TIMEOUT" else ("MEMORY_LIMIT" if solver_memory_limit_exceeded else ("ok" if completed else "fail")),
        "completed_within_limits": completed,
        "proved_optimal": proved_optimal,
        "limits": {"wall_clock_sec": args.timeout_sec, "kamis_solver_memory_gb": args.mem_limit_gb, "construction_memory_gb": None},
        "input": {"input_dir": args.input_dir, "relation": args.relation, "fdset": args.fdset, "weight_mode": args.weight_mode},
        "aggregation": {
            "enabled": args.aggregate_fd_projection,
            "original_rows": original_n,
            "aggregated_rows": n,
            "compression": original_n / max(n, 1),
            "agg_id_col": agg_id_col,
        },
        "graph": {"vertices": n, "edges": edge_count, "density": 0.0 if n < 2 else edge_count / (n * (n - 1) / 2)},
        "timing_sec": {
            "conflict_graph_construction": construct_elapsed,
            "graph_serialization": serialize_elapsed,
            "graphchecker_file_read_and_check": checker["elapsed_sec"],
            "kamis_read_and_solve": solver_run["elapsed_sec"],
            "end_to_end": total_elapsed,
        },
        "memory_mb": {"conflict_graph_construction_peak": construct_peak_mb, "construction_and_serialization_process_peak": construction_process_peak_mb, "graphchecker_file_read_and_check_peak": checker.get("peak_hwm_mb", 0.0), "kamis_read_and_solve_peak": solver_run.get("peak_hwm_mb", 0.0), "total_peak": total_peak_mb},
        "serialization": {"graph_file": str(graph_path), "graph_file_bytes": graph_size_bytes},
        "kamis": {
            "weighted_branch_reduce": str(solver),
            "graphchecker": str(graphchecker),
            "reduction_style": style,
            "graphchecker_ok": graphchecker_ok,
            "solver_status": solver_run["status"],
            "solver_memory_limit_exceeded": solver_memory_limit_exceeded,
            "returncode": solver_run.get("returncode"),
        },
        "solution": {
            "total_tuple_weight": total_weight,
            "mwis_weight": mwis_weight,
            "weighted_deletion_cost": deletion_cost,
            "deletion_identity_verified": None if deletion_cost is None else deletion_cost == total_weight - mwis_weight,
            "mwis_tuple_ids_file": str(keep_path) if mwis_ids else None,
            "delete_tuple_ids_file": str(delete_path) if delete_ids or completed else None,
            "mwis_agg_ids_file": str(agg_keep_path) if args.aggregate_fd_projection and completed else None,
            "delete_agg_ids_file": str(agg_delete_path) if args.aggregate_fd_projection and completed else None,
            "fd_consistent": fd_consistent,
        },
        "logs": {
            "graphchecker_stdout": checker["stdout"],
            "graphchecker_stderr": checker["stderr"],
            "solver_stdout": solver_run["stdout"],
            "solver_stderr": solver_run["stderr"],
        },
        "metadata": metadata,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("status", "graph", "timing_sec", "solution")}, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else (124 if summary["status"] == "TIMEOUT" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
