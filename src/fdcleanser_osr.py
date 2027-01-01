"""Weighted, RC-free adaptation of Liu et al. (2024), Algorithm 5.

Each single-FD repair is optimal for nonnegative tuple weights. Sequential
repair of multiple FDs is a heuristic, NOT a general exact OSR algorithm.
No color distribution, representative attribute, matching solver or PostClean
is used. Ties follow FD/attribute input order and first row occurrence.
"""

import numpy as np


def repair_single_fd(t, fd):
    """Keep the maximum-weight RHS class in each LHS class, in input row order."""
    if fd.is_trivial() or t.nrows() == 0:
        return t.copy()
    lhs = list(dict.fromkeys(fd.lhs.cols))
    columns = lhs + [fd.rhs.col]
    missing = set(columns) - set(t.df.columns)
    if missing:
        raise ValueError(f"FD references missing columns: {sorted(missing)}")
    # Integer group codes avoid queries, comma-concatenated keys and repeated
    # full-table scans. Duplicate tuples retain their individual weights.
    codes = t.df.groupby(columns, sort=False, dropna=False, observed=True).ngroup().to_numpy(dtype=np.int64)
    scores = np.bincount(codes, weights=t.tuple_weights)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Tuple-weight sum overflow")
    _, first = np.unique(codes, return_index=True)
    classes = t.df.iloc[first][columns].reset_index(drop=True)
    # np.unique orders by group code, so classes.iloc[k] describes scores[k].
    chosen = np.zeros(len(scores), dtype=bool)
    if lhs:
        for indices in classes.groupby(lhs, sort=False, dropna=False, observed=True).indices.values():
            chosen[indices[np.argmax(scores[indices])]] = True
    else:
        chosen[int(np.argmax(scores))] = True
    return t.get_subtable_by_positions(np.flatnonzero(chosen[codes]))


def fdcleanser_osr(t, delta, seed=None):
    """Algorithm 5's FD order, with weighted pure-OSR single-FD subproblems.

    seed is accepted for driver compatibility; the algorithm is deterministic.
    Input table/FD set are not mutated. Deletions preserve already-fixed FDs.
    """
    del seed
    remaining = delta.copy()
    result = t.copy()
    while not remaining.empty() and result.nrows():
        # Consensus FDs have no LHS attribute; handle them first so even a
        # consensus-only input has a well-defined selection.
        fd_id = remaining.find_consensus_fd_id()
        if fd_id is None:
            _, fd_id = remaining.find_most_frequent_col()
        if fd_id is None:
            raise ValueError("Cannot select a nontrivial FD")
        result = repair_single_fd(result, remaining.fds[fd_id])
        remaining = remaining.get_subfdset_by_ids(
            [i for i in range(remaining.n) if i != fd_id]
        )
    return result
