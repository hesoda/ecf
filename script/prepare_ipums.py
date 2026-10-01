#!/usr/bin/env python3
"""Generate ACS/IPUMS FD datasets with attribute-level active-domain cell noise."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
DEFAULT_NOISE_RATES = [0.05, 0.1]
NULL_TOKENS = {"", "NA", "N/A", "NULL", "None", "nan"}


@dataclass(frozen=True)
class FdSpec:
    lhs: tuple[str, ...]
    rhs: tuple[str, ...]


def parse_fdset(fdset_path: Path) -> list[FdSpec]:
    fds: list[FdSpec] = []
    for raw in fdset_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "->" not in line:
            raise ValueError(f"Invalid FD line without '->': {raw!r}")
        lhs_raw, rhs_raw = line.split("->", 1)
        lhs = tuple(part.strip() for part in lhs_raw.split(",") if part.strip())
        rhs = tuple(part.strip() for part in rhs_raw.split(",") if part.strip())
        if not lhs or not rhs:
            raise ValueError(f"Invalid FD line with empty side: {raw!r}")
        fds.append(FdSpec(lhs=lhs, rhs=rhs))
    if not fds:
        raise ValueError(f"No FDs loaded from {fdset_path}")
    return fds


def fd_columns(fds: Iterable[FdSpec]) -> list[str]:
    seen: set[str] = set()
    cols: list[str] = []
    for fd in fds:
        for col in (*fd.lhs, *fd.rhs):
            if col not in seen:
                seen.add(col)
                cols.append(col)
    return cols


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return path.open("r", newline="", encoding="utf-8")


def read_header(csv_path: Path) -> list[str]:
    with open_text(csv_path) as fh:
        return next(csv.reader(fh))


def resolve_column_map(header: list[str], logical_cols: list[str]) -> dict[str, str]:
    header_set = set(header)
    mapping: dict[str, str] = {}
    for col in logical_cols:
        candidates = [
            col,
            f"US2019C_{col}",
            f"US2023C_{col}",
            f"ACS_{col}",
        ]
        match = next((candidate for candidate in candidates if candidate in header_set), None)
        if match is None:
            prefixed = [name for name in header if name.endswith(f"_{col}")]
            if len(prefixed) == 1:
                match = prefixed[0]
        if match is None:
            raise ValueError(
                f"FD column {col!r} is missing from CSV header. "
                f"Known columns: {', '.join(header)}"
            )
        mapping[col] = match
    return mapping


def format_noise(noise_rate: float) -> str:
    return f"{noise_rate:g}"


def fd_conflict_mask(df: pd.DataFrame, lhs: tuple[str, ...], rhs: tuple[str, ...]) -> pd.Series:
    lhs_key = lhs[0] if len(lhs) == 1 else list(lhs)
    rhs_key = rhs[0] if len(rhs) == 1 else list(rhs)
    rhs_counts = df.groupby(lhs_key, sort=False, dropna=False)[rhs_key].transform("nunique")
    if isinstance(rhs_counts, pd.DataFrame):
        return rhs_counts.gt(1).any(axis=1)
    return rhs_counts.gt(1)


def remove_fd_conflicting_groups(df: pd.DataFrame, fds: list[FdSpec]) -> tuple[pd.DataFrame, list[dict]]:
    keep = pd.Series(True, index=df.index)
    stats: list[dict] = []
    for fd in fds:
        active = df.loc[keep]
        conflicts = fd_conflict_mask(active, fd.lhs, fd.rhs)
        dropped = int(conflicts.sum())
        stats.append({"lhs": list(fd.lhs), "rhs": list(fd.rhs), "dropped_rows": dropped})
        if dropped:
            keep.loc[active.index[conflicts.to_numpy()]] = False
    return df.loc[keep].reset_index(drop=True), stats


def load_clean_frame(
    input_csv: Path,
    header: list[str],
    logical_cols: list[str],
    column_map: dict[str, str],
    fds: list[FdSpec],
    remove_conflicts: bool,
    fd_columns_only: bool,
) -> tuple[pd.DataFrame, dict]:
    physical_cols = [column_map[col] for col in logical_cols] if fd_columns_only else header
    df = pd.read_csv(
        input_csv,
        compression="infer",
        dtype=str,
        usecols=physical_cols,
        keep_default_na=False,
        na_filter=False,
    )
    rename_map = {physical: logical for logical, physical in column_map.items()}
    df = df.rename(columns=rename_map)
    output_cols = logical_cols if fd_columns_only else [rename_map.get(col, col) for col in header]
    df = df[output_cols]
    raw_rows = int(len(df))

    null_mask = pd.Series(False, index=df.index)
    for col in logical_cols:
        null_mask |= df[col].isin(NULL_TOKENS)
    df = df.loc[~null_mask].reset_index(drop=True)
    after_drop_null = int(len(df))

    df = df.drop_duplicates().reset_index(drop=True)
    after_drop_duplicates = int(len(df))

    conflict_stats: list[dict] = []
    if remove_conflicts:
        df, conflict_stats = remove_fd_conflicting_groups(df, fds)

    stats = {
        "raw_rows": raw_rows,
        "after_drop_null_rows": after_drop_null,
        "after_drop_duplicates_rows": after_drop_duplicates,
        "clean_rows": int(len(df)),
        "fd_conflict_cleanup": conflict_stats,
    }
    return df, stats


def inject_attribute_noise(
    clean_df: pd.DataFrame,
    noise_rate: float,
    seed: int,
    columns: list[str],
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dirty = clean_df.copy(deep=True)
    rows = len(dirty)
    changed_per_column = int(round(rows * noise_rate))
    if changed_per_column == 0:
        return dirty

    for column in columns:
        target_rows = rng.choice(rows, size=changed_per_column, replace=False)
        domain = clean_df[column].drop_duplicates().to_numpy(dtype=object)
        if len(domain) < 2:
            raise ValueError(f"Column {column} has fewer than two active-domain values")
        choices = rng.integers(0, len(domain), size=changed_per_column)
        old_values = dirty.iloc[target_rows][column].to_numpy(dtype=object)
        replacements = domain[choices]
        same = replacements == old_values
        if np.any(same):
            choices[same] = (choices[same] + 1) % len(domain)
            replacements = domain[choices]
        dirty.iloc[target_rows, dirty.columns.get_loc(column)] = replacements
    return dirty


def write_fd_and_rc(output_dir: Path, fdset_path: Path, rc_path: Path | None, rc_col: str) -> None:
    shutil.copyfile(fdset_path, output_dir / "acs_pums_fdset.txt")
    if rc_path is not None and rc_path.exists():
        shutil.copyfile(rc_path, output_dir / "acs_pums_rc.txt")
    else:
        (output_dir / "acs_pums_rc.txt").write_text(f"{rc_col}\n__dummy__\n0/1\n", encoding="utf-8")


def generate(args: argparse.Namespace) -> dict:
    input_csv = Path(args.input)
    fdset_path = Path(args.fdset)
    output_dir = Path(args.output_dir)
    clean_dir = output_dir / "clean"
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    fds = parse_fdset(fdset_path)
    logical_cols = fd_columns(fds)
    header = read_header(input_csv)
    column_map = resolve_column_map(header, logical_cols)
    write_fd_and_rc(output_dir, fdset_path, Path(args.rc) if args.rc else None, args.rc_column)

    clean_df, clean_stats = load_clean_frame(
        input_csv=input_csv,
        header=header,
        logical_cols=logical_cols,
        column_map=column_map,
        fds=fds,
        remove_conflicts=not args.keep_fd_conflicts,
        fd_columns_only=args.fd_columns_only,
    )

    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(len(clean_df))
    clean_df = clean_df.iloc[permutation].reset_index(drop=True)

    manifest: dict = {
        "input_csv": str(input_csv),
        "fdset": str(fdset_path),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "sizes": args.sizes,
        "noise_rates": args.noise_rates,
        "logical_columns": logical_cols,
        "fd_columns_only": args.fd_columns_only,
        "output_columns": list(clean_df.columns),
        "column_map": column_map,
        "fds": [{"lhs": list(fd.lhs), "rhs": list(fd.rhs)} for fd in fds],
        **clean_stats,
        "generated": [],
        "skipped": [],
    }

    for size in args.sizes:
        if len(clean_df) < size:
            manifest["skipped"].append(
                {"size": size, "reason": "insufficient_clean_rows", "clean_rows": int(len(clean_df))}
            )
            continue
        subset = clean_df.iloc[:size].reset_index(drop=True)
        clean_path = clean_dir / f"{size}_clean.csv"
        if args.force or not clean_path.exists():
            subset.to_csv(clean_path, index=False)
        manifest["generated"].append({"size": size, "kind": "clean", "path": str(clean_path)})

        for noise_rate in args.noise_rates:
            dirty_path = output_dir / f"{size}_{format_noise(noise_rate)}_dirty.csv"
            if dirty_path.exists() and not args.force:
                manifest["generated"].append(
                    {
                        "size": size,
                        "noise_rate": noise_rate,
                        "kind": "dirty",
                        "path": str(dirty_path),
                        "skipped_existing": True,
                    }
                )
                continue
            dirty = inject_attribute_noise(
                subset,
                noise_rate,
                args.seed + size + int(round(noise_rate * 1_000_000)),
                logical_cols,
            )
            dirty.to_csv(dirty_path, index=False)
            manifest["generated"].append(
                {"size": size, "noise_rate": noise_rate, "kind": "dirty", "path": str(dirty_path)}
            )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/ipums/usa_00001.csv.gz")
    parser.add_argument("--fdset", default="data/input_data_acs/non_chain_FD/non_chain_fdset.txt")
    parser.add_argument("--rc", default="data/input_data_acs/non_chain_FD/NATIVITY_rc.txt")
    parser.add_argument("--output-dir", default="data/ipums_fd_cell_noise")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--noise-rates", nargs="+", type=float, default=DEFAULT_NOISE_RATES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rc-column", default="NATIVITY")
    parser.add_argument("--keep-fd-conflicts", action="store_true")
    parser.add_argument("--fd-columns-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    manifest = generate(parse_args())
    print(
        "Generated IPUMS FD datasets: "
        f"clean_rows={manifest['clean_rows']} output_dir={manifest['output_dir']}"
    )


if __name__ == "__main__":
    main()
