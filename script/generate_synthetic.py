#!/usr/bin/env python3
"""Generate controlled synthetic workloads for Exp 4 sensitivity analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_ipums import FdSpec, fd_columns, inject_attribute_noise


FD_NAMES = [
    ("Zip", "City"),
    ("Municipality", "State"),
    ("SalaryBand", "Rate"),
    ("Employer", "Industry"),
    ("BusinessUnit", "Sector"),
    ("Education", "DegreeLevel"),
    ("VehicleClass", "EmissionBand"),
    ("AccountType", "CreditTier"),
    ("HouseholdType", "TaxBracket"),
]

DEFAULT_ROWS = 10_000
DEFAULT_SEED = 42
DEFAULT_FD_COUNT = 3
DEFAULT_NDV_RATIO = 0.01
DEFAULT_NOISE_RATE = 0.05
NOISE_SWEEP = (0.01, 0.05, 0.10, 0.20)
FD_COUNT_SWEEP = (3, 5, 7, 9)
NDV_SWEEP = (0.1, 0.01, 0.001)
WEIGHT_SWEEP = ("uniform", "zipf_mild", "zipf_heavy")


def format_fraction(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def active_fds(fd_count: int) -> list[FdSpec]:
    if fd_count < 1 or fd_count > len(FD_NAMES):
        raise ValueError(f"fd_count must be in [1, {len(FD_NAMES)}]")
    return [FdSpec(lhs=(lhs,), rhs=(rhs,)) for lhs, rhs in FD_NAMES[:fd_count]]


def target_ndv(num_rows: int, ndv_ratio: float) -> int:
    if num_rows <= 0:
        raise ValueError("rows must be positive")
    if not 0 < ndv_ratio <= 1:
        raise ValueError("ndv_ratio must be in (0, 1]")
    ndv = int(round(num_rows * ndv_ratio))
    if ndv < 2:
        raise ValueError(
            f"rows={num_rows} and ndv_ratio={ndv_ratio} produce NDV={ndv}; "
            "at least two values are required for active-domain noise"
        )
    return ndv


def exact_change_count(num_rows: int, noise_rate: float) -> int:
    if not 0 <= noise_rate <= 1:
        raise ValueError("noise_rate must be in [0, 1]")
    return int(round(num_rows * noise_rate))


def build_clean_table(
    num_rows: int,
    fd_count: int,
    ndv_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Build a clean table where every active FD column has the target NDV."""
    ndv = target_ndv(num_rows, ndv_ratio)
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {}

    for fd_index, (lhs, rhs) in enumerate(FD_NAMES[:fd_count]):
        lhs_ids = np.arange(num_rows, dtype=np.int64) % ndv
        rng.shuffle(lhs_ids)
        rhs_ids = rng.permutation(ndv)[lhs_ids]
        data[lhs] = np.asarray([f"{lhs}_{value}" for value in lhs_ids], dtype=object)
        data[rhs] = np.asarray(
            [f"{rhs}_{fd_index}_{value}" for value in rhs_ids], dtype=object
        )

    data["HasChild"] = np.where(np.arange(num_rows) % 2 == 0, "N", "Y")
    return pd.DataFrame(data)


def fd_conflict_pairs(df: pd.DataFrame, fd: FdSpec) -> int:
    lhs_key = fd.lhs[0] if len(fd.lhs) == 1 else list(fd.lhs)
    rhs_key = fd.rhs[0] if len(fd.rhs) == 1 else list(fd.rhs)
    pair_count = 0
    for _, group in df.groupby(lhs_key, sort=False, dropna=False):
        rhs_counts = group.groupby(rhs_key, sort=False, dropna=False).size().to_numpy()
        size = int(rhs_counts.sum())
        pair_count += (size * size - int(np.dot(rhs_counts, rhs_counts))) // 2
    return pair_count


def validate_dataset(
    clean: pd.DataFrame,
    dirty: pd.DataFrame,
    fds: list[FdSpec],
    ndv: int,
    expected_changes_per_column: int,
) -> tuple[dict[str, int], dict[str, int]]:
    relevant_columns = fd_columns(fds)
    changed_by_column: dict[str, int] = {}
    conflicts_by_fd: dict[str, int] = {}

    for column in relevant_columns:
        if clean[column].nunique(dropna=False) != ndv:
            raise AssertionError(f"Clean column {column} does not have NDV={ndv}")
        changed = int((clean[column] != dirty[column]).sum())
        if changed != expected_changes_per_column:
            raise AssertionError(
                f"Column {column} has {changed} changed cells; "
                f"expected {expected_changes_per_column}"
            )
        changed_by_column[column] = changed

    for fd in fds:
        lhs = fd.lhs[0] if len(fd.lhs) == 1 else list(fd.lhs)
        rhs = fd.rhs[0] if len(fd.rhs) == 1 else list(fd.rhs)
        clean_max_rhs_ndv = clean.groupby(lhs, dropna=False)[rhs].nunique().to_numpy().max()
        if int(clean_max_rhs_ndv) != 1:
            raise AssertionError(f"Clean table violates {fd.lhs} -> {fd.rhs}")
        key = f"{','.join(fd.lhs)}->{','.join(fd.rhs)}"
        conflict_pairs = fd_conflict_pairs(dirty, fd)
        if expected_changes_per_column and conflict_pairs == 0:
            raise AssertionError(f"Noise created no conflict for {key}")
        conflicts_by_fd[key] = conflict_pairs

    return changed_by_column, conflicts_by_fd


def dataset_stem(
    num_rows: int,
    fd_count: int,
    ndv_ratio: float,
    noise_rate: float,
    seed: int,
) -> str:
    return (
        f"n{num_rows}_fd{fd_count}_ndv{format_fraction(ndv_ratio)}_"
        f"noise{format_fraction(noise_rate)}_seed{seed}"
    )


def generate_dataset(
    output_dir: Path,
    num_rows: int,
    fd_count: int,
    ndv_ratio: float,
    noise_rate: float,
    seed: int,
) -> dict:
    fds = active_fds(fd_count)
    relevant_columns = fd_columns(fds)
    clean = build_clean_table(num_rows, fd_count, ndv_ratio, seed)
    injection_seed = (
        seed * 1_000_003
        + fd_count * 10_007
        + int(round(ndv_ratio * 1_000_000)) * 101
        + int(round(noise_rate * 1_000_000))
    )
    dirty = inject_attribute_noise(clean, noise_rate, injection_seed, relevant_columns)
    expected_per_column = exact_change_count(num_rows, noise_rate)
    ndv = target_ndv(num_rows, ndv_ratio)
    changed_by_column, conflicts_by_fd = validate_dataset(
        clean, dirty, fds, ndv, expected_per_column
    )

    changed_mask = (clean[relevant_columns] != dirty[relevant_columns]).any(axis=1)
    stem = dataset_stem(num_rows, fd_count, ndv_ratio, noise_rate, seed)
    relation_path = output_dir / f"{stem}.csv"
    dirty.to_csv(relation_path, index=False)

    return {
        "relation": relation_path.name,
        "fdset": f"fd{fd_count}.txt",
        "rows": num_rows,
        "fd_count": fd_count,
        "ndv_ratio": ndv_ratio,
        "target_ndv": ndv,
        "noise_rate_per_fd_attribute": noise_rate,
        "fd_attribute_count": len(relevant_columns),
        "changed_cells_per_fd_attribute": expected_per_column,
        "total_changed_cells": sum(changed_by_column.values()),
        "dirty_tuples_union": int(changed_mask.sum()),
        "seed": seed,
        "injection_seed": injection_seed,
        "changed_by_column": changed_by_column,
        "conflict_pairs_by_fd": conflicts_by_fd,
        "conflict_pairs_sum": sum(conflicts_by_fd.values()),
    }


def write_fdset(output_dir: Path, fd_count: int) -> Path:
    path = output_dir / f"fd{fd_count}.txt"
    path.write_text(
        "".join(f"{lhs} -> {rhs}\n" for lhs, rhs in FD_NAMES[:fd_count]),
        encoding="ascii",
    )
    return path


def unique_dataset_configurations() -> list[tuple[int, float, float]]:
    base = (DEFAULT_FD_COUNT, DEFAULT_NDV_RATIO, DEFAULT_NOISE_RATE)
    configurations = [base]
    configurations.extend(
        (fd_count, DEFAULT_NDV_RATIO, DEFAULT_NOISE_RATE)
        for fd_count in FD_COUNT_SWEEP
        if fd_count != DEFAULT_FD_COUNT
    )
    configurations.extend(
        (DEFAULT_FD_COUNT, ndv, DEFAULT_NOISE_RATE)
        for ndv in NDV_SWEEP
        if ndv != DEFAULT_NDV_RATIO
    )
    configurations.extend(
        (DEFAULT_FD_COUNT, DEFAULT_NDV_RATIO, noise)
        for noise in NOISE_SWEEP
        if noise != DEFAULT_NOISE_RATE
    )
    return configurations


def sensitivity_axes(fd_count: int, ndv_ratio: float, noise_rate: float) -> list[str]:
    axes = []
    if ndv_ratio == DEFAULT_NDV_RATIO and noise_rate == DEFAULT_NOISE_RATE:
        axes.append("fd_count")
    if fd_count == DEFAULT_FD_COUNT and noise_rate == DEFAULT_NOISE_RATE:
        axes.append("ndv")
    if fd_count == DEFAULT_FD_COUNT and ndv_ratio == DEFAULT_NDV_RATIO:
        axes.append("noise")
    if (
        fd_count == DEFAULT_FD_COUNT
        and ndv_ratio == DEFAULT_NDV_RATIO
        and noise_rate == DEFAULT_NOISE_RATE
    ):
        axes.append("weight")
    return axes


def write_experiment_matrix(output_dir: Path, records: list[dict]) -> Path:
    path = output_dir / "experiment_matrix.tsv"
    fields = [
        "config_id",
        "sensitivity_axes",
        "relation",
        "fdset",
        "weight_mode",
        "rows",
        "fd_count",
        "ndv_ratio",
        "noise_rate",
    ]
    rows = []
    for record in records:
        axes = sensitivity_axes(
            record["fd_count"],
            record["ndv_ratio"],
            record["noise_rate_per_fd_attribute"],
        )
        weight_modes = WEIGHT_SWEEP if "weight" in axes else ("uniform",)
        for weight_mode in weight_modes:
            row_axes = ["weight"] if weight_mode != "uniform" else axes
            rows.append(
                {
                    "config_id": f"cfg{len(rows) + 1:02d}",
                    "sensitivity_axes": ",".join(row_axes),
                    "relation": record["relation"],
                    "fdset": record["fdset"],
                    "weight_mode": weight_mode,
                    "rows": record["rows"],
                    "fd_count": record["fd_count"],
                    "ndv_ratio": record["ndv_ratio"],
                    "noise_rate": record["noise_rate_per_fd_attribute"],
                }
            )

    with path.open("w", newline="", encoding="ascii") as output:
        writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/synthetic/exp4_v2")
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "exp4_rc.txt").write_text("HasChild\nN,Y\n1/2,1/2\n", encoding="ascii")
    for fd_count in FD_COUNT_SWEEP:
        write_fdset(output_dir, fd_count)

    records = []
    for fd_count, ndv_ratio, noise_rate in unique_dataset_configurations():
        stem = dataset_stem(args.rows, fd_count, ndv_ratio, noise_rate, args.seed)
        relation_path = output_dir / f"{stem}.csv"
        if relation_path.exists() and not args.force:
            raise FileExistsError(
                f"Refusing to reuse {relation_path} without validation; pass --force"
            )
        record = generate_dataset(
            output_dir, args.rows, fd_count, ndv_ratio, noise_rate, args.seed
        )
        records.append(record)
        print(
            f"generated {record['relation']}: "
            f"changed_cells={record['total_changed_cells']} "
            f"dirty_tuple_union={record['dirty_tuples_union']} "
            f"conflict_pairs_sum={record['conflict_pairs_sum']}"
        )

    manifest_json = output_dir / "manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "protocol": {
                    "noise_semantics": (
                        "Each distinct attribute participating in the active FD set receives "
                        "round(noise_rate * rows) active-domain cell replacements."
                    ),
                    "ndv_semantics": "NDV ratio is NDV / rows for every active LHS and RHS column.",
                    "default_fd_count": DEFAULT_FD_COUNT,
                    "default_ndv_ratio": DEFAULT_NDV_RATIO,
                    "default_noise_rate": DEFAULT_NOISE_RATE,
                    "weight_modes": list(WEIGHT_SWEEP),
                },
                "datasets": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    matrix_path = write_experiment_matrix(output_dir, records)
    print(f"wrote {manifest_json}")
    print(f"wrote {matrix_path}")


if __name__ == "__main__":
    main()
