"""Canonical FD groups for controlled hash and stable-sort comparisons."""
from itertools import groupby
from time import perf_counter


def fd_groups(frame, lhs, rhs, backend, metrics):
    start = perf_counter()
    width = len(lhs)
    rhs_cols = [rhs] if isinstance(rhs, str) else list(rhs)
    rows = list(frame[list(lhs) + rhs_cols].itertuples(index=False, name=None))
    if backend == "hash":
        buckets = {}
        for i, row in enumerate(rows):
            buckets.setdefault(row[:width], {}).setdefault(row[width:], []).append(i)
        metrics["grouping_seconds"] += perf_counter() - start
        # Keep solver input order identical across backends and time this separately.
        start = perf_counter()
        groups = [[sub[key] for key in sorted(sub)] for _, sub in sorted(buckets.items())]
    elif backend == "sort":
        order = sorted(range(len(rows)), key=rows.__getitem__)
        groups = []
        for _, lhs_ids in groupby(order, key=lambda i: rows[i][:width]):
            groups.append([list(ids) for _, ids in groupby(lhs_ids, key=lambda i: rows[i][width:])])
        metrics["grouping_seconds"] += perf_counter() - start
        start = perf_counter()
    else:
        raise ValueError(f"Unknown grouping backend: {backend}")
    metrics["canonicalization_seconds"] += perf_counter() - start
    return groups
