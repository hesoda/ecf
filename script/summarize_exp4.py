#!/usr/bin/env python3
"""Merge the packaged Exp 4 status and solver outputs into one long-form CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


RESOURCE_RE = re.compile(
    r"RESOURCE_DIAGNOSTICS runtime_sec=(?P<runtime>[0-9.]+) "
    r"os_peak_ram_mb=(?P<memory>[0-9.]+)"
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def parse_driver_result(result_path: Path, log_path: Path) -> dict:
    values = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = value.strip()

    runtime = values.get("Overall Time cost(in secs.)", "")
    peak_memory = ""
    if log_path.exists():
        for match in RESOURCE_RE.finditer(
            log_path.read_text(encoding="utf-8", errors="replace")
        ):
            runtime = match.group("runtime")
            peak_memory = match.group("memory")

    return {
        "measured_runtime_sec": runtime,
        "peak_memory_mb": peak_memory,
        "weighted_deletion_cost": values.get("Weighted Deletion Cost", ""),
        "total_tuple_weight": values.get("Total Tuple Weight", ""),
        "retained_tuple_weight": values.get("Retained Tuple Weight", ""),
        "fd_consistent": values.get("FD Consistent", ""),
        "proved_optimal": "True"
        if values.get("Solver") in {"equiv_class_ilp_agg", "ilp_baseline"}
        else "",
    }


def parse_kamis_result(result_path: Path) -> dict:
    if not result_path.exists():
        return {}
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    timing = payload.get("timing_sec", {})
    memory = payload.get("memory_mb", {})
    solution = payload.get("solution", {})
    return {
        "measured_runtime_sec": timing.get("end_to_end", ""),
        "peak_memory_mb": memory.get("total_peak", ""),
        "weighted_deletion_cost": solution.get("weighted_deletion_cost", ""),
        "total_tuple_weight": solution.get("total_tuple_weight", ""),
        "retained_tuple_weight": solution.get("mwis_weight", ""),
        "fd_consistent": solution.get("fd_consistent", ""),
        "proved_optimal": payload.get("proved_optimal", ""),
    }


def summarize(status_path: Path, matrix_path: Path) -> list[dict]:
    matrix = {row["config_id"]: row for row in read_tsv(matrix_path)}
    records = []
    for status in read_tsv(status_path):
        if status.get("experiment") != "4":
            continue
        config_id = status["dataset"]
        config = matrix.get(config_id, {})
        result_dir = Path(status["result_dir"])
        relation = status["relation"]
        solver = status["solver"]
        if solver in {"kamis", "kamis_agg"}:
            suffix = ".agg" if solver == "kamis_agg" else ""
            result_path = result_dir / f"{Path(relation).stem}{suffix}.kamis_weighted_osr.json"
        else:
            result_path = result_dir / f"{relation}_{solver}.txt"
        log_path = Path(status["log"])
        if solver in {"kamis", "kamis_agg"}:
            metrics = parse_kamis_result(result_path)
        else:
            metrics = parse_driver_result(result_path, log_path)
        records.append(
            {
                "config_id": config_id,
                "sensitivity_axes": config.get("sensitivity_axes", ""),
                "rows": config.get("rows", ""),
                "fd_count": config.get("fd_count", ""),
                "ndv_ratio": config.get("ndv_ratio", ""),
                "noise_rate_per_fd_attribute": config.get("noise_rate", ""),
                "weight_mode": status["weight_mode"],
                "solver": status["solver"],
                "backend": solver,
                "status": status["status"],
                "exit_code": status["exit_code"],
                "runner_runtime_sec": status["runtime_sec"],
                **metrics,
                "result_file": str(result_path),
                "log": status["log"],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status",
        type=Path,
        default=Path("result/exp4_sensitivity_v2/run_status.tsv"),
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=Path("data/synthetic/exp4_v2/experiment_matrix.tsv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result/exp4_sensitivity_v2/summary.csv"),
    )
    args = parser.parse_args()

    records = summarize(args.status, args.matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]) if records else [])
        if records:
            writer.writeheader()
            writer.writerows(records)
    print(f"wrote {len(records)} rows to {args.output}")


if __name__ == "__main__":
    main()
