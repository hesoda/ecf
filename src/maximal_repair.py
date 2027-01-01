"""Weight-ordered FD-only augmentation, using positional IDs (not dataframe labels)."""
from time import perf_counter

import numpy as np
import pandas as pd


def augment_repair(t, delta, retained_ids, *, merge_rhs=False):
    start = perf_counter()
    keep = np.zeros(t.nrows(), dtype=bool)
    ids = np.asarray(sorted(retained_ids), dtype=np.int64)
    keep[ids] = True
    before = float(t.tuple_weights[keep].sum())
    indexes = []
    for lhs_cols, rhs_cols in delta.grouping_keys(merge_rhs=merge_rhs):
        lhs = (t.df.groupby(list(lhs_cols), sort=False, dropna=False, observed=True)
               .ngroup().to_numpy(dtype=np.int64)) if lhs_cols else np.zeros(t.nrows(), dtype=np.int64)
        if len(rhs_cols) == 1:
            rhs = pd.factorize(t.df[rhs_cols[0]], sort=False, use_na_sentinel=False)[0]
        else:
            rhs = t.df.groupby(list(rhs_cols), sort=False, dropna=False, observed=True).ngroup().to_numpy(dtype=np.int64)
        chosen = np.full(int(lhs.max()) + 1 if len(lhs) else 0, -1, dtype=np.int64)
        chosen[lhs[ids]] = rhs[ids]
        if np.any(chosen[lhs[ids]] != rhs[ids]):
            raise ValueError("Initial repair violates an FD; augmentation cannot fix it")
        indexes.append((lhs, rhs, chosen))
    candidates = np.flatnonzero(~keep)
    candidates = candidates[np.argsort(-t.tuple_weights[candidates], kind='stable')]
    for tid in candidates:
        if all(chosen[lhs[tid]] in (-1, rhs[tid]) for lhs, rhs, chosen in indexes):
            keep[tid] = True
            # Update only after every FD passes: rejected tuples must not pollute indexes.
            for lhs, rhs, chosen in indexes:
                chosen[lhs[tid]] = rhs[tid]
    final_ids = np.flatnonzero(keep)
    after = float(t.tuple_weights[keep].sum())
    stats = {
        'Before Rows': len(ids), 'After Rows': len(final_ids),
        'Added Rows': len(final_ids) - len(ids), 'Added Weight': after - before,
        'Before Deletion Cost': t.total_weight() - before,
        'After Deletion Cost': t.total_weight() - after,
        'Seconds': perf_counter() - start,
    }
    return final_ids, stats
