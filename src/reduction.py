"""FD reductions for weighted subset repair (inherited and adapted)."""
import copy
from enum import Enum
import numpy as np
from scipy.optimize import linear_sum_assignment
from exact import exact_pairwise_ilp
from vertex_cover_approx import vertex_cover_approximation


class AfterReduction(Enum):
    ERROR = 0
    APPROX = 1
    ILP = 2


def s_repair(
    t, delta, after_reduction=AfterReduction.APPROX, seed=None
):  # do approximation if no reduction
    # trivial
    delta = delta.copy()
    delta.eliminate_trivial_fds()
    if delta.n == 0:
        # no FD
        return t
    # common lhs
    col = delta.find_common_lhs()
    if col is not None:
        # initialization
        res = t.get_empty_table()
        for val in t.get_distinct_vals_of(col):
            t0 = s_repair(
                t.get_subtable_by_filter(col, val),
                delta.remove_cols([col]), after_reduction=after_reduction, seed=seed,
            )
            res += t0
        return res
    # consensus
    fd_id = delta.find_consensus_fd_id()
    if fd_id is not None:
        # initialization
        col = delta.fds[fd_id].rhs.col
        res = t.get_empty_table()
        for val in t.get_distinct_vals_of(col):
            t0 = s_repair(
                t.get_subtable_by_filter(col, val), delta.remove_cols([col]),
                after_reduction=after_reduction, seed=seed
            )
            if t0.total_weight() > res.total_weight():
                res = t0
        return res
    # lhs marriage
    lhs_marriage_or_none = delta.find_lhs_marriage()
    if lhs_marriage_or_none is not None:
        # initialization
        edges = []
        lhs1, lhs2 = lhs_marriage_or_none
        combos = t.group_by_two_lhs(lhs1, lhs2)
        le_to_idx = {}
        le_cnt = 0
        ri_to_idx = {}
        ri_cnt = 0
        sub_repairs = {}
        for _, row in combos.iterrows():
            mask = np.ones(t.nrows(), dtype=bool)
            for col in combos.columns:
                mask &= (t.df[col] == row[col]).to_numpy()
            t0 = s_repair(
                t.get_subtable_by_positions(np.flatnonzero(mask)),
                delta.remove_cols(list(dict.fromkeys(lhs1.cols + lhs2.cols))),
                after_reduction=after_reduction, seed=seed,
            )
            le = tuple(row[col] for col in lhs1.cols)
            ri = tuple(row[col] for col in lhs2.cols)
            edges.append((le, ri, t0.total_weight()))
            if le not in le_to_idx:
                le_to_idx[le] = le_cnt
                le_cnt += 1
            if ri not in ri_to_idx:
                ri_to_idx[ri] = ri_cnt
                ri_cnt += 1
            sub_repairs[(le_to_idx[le], ri_to_idx[ri])] = t0
        c = np.full(shape=(le_cnt, ri_cnt), fill_value=0.0, dtype=float)
        for edge in edges:
            c[le_to_idx[edge[0]], ri_to_idx[edge[1]]] = -edge[2]
        le_idx, ri_idx = linear_sum_assignment(c)
        res = t.get_empty_table()
        for i in range(len(le_idx)):
            if (le_idx[i], ri_idx[i]) in sub_repairs:
                res += sub_repairs[(le_idx[i], ri_idx[i])]
        return res

    if after_reduction == AfterReduction.ERROR:
        raise ValueError("Reach a failure after reduction")
    elif after_reduction == AfterReduction.APPROX:
        res = vertex_cover_approximation(t, delta, seed=seed)
        return res
    elif after_reduction == AfterReduction.ILP:
        res = exact_pairwise_ilp(t, delta, seed=seed)
        return res
    else:
        raise NotImplementedError


class ReductionState(Enum):
    SUCCESS = 0
    FAILURE = 1
    APPROXIMATION = 2


def validate_reduction(_delta):
    delta = _delta.copy()
    flag = True
    while delta.n > 0 and flag:
        flag = False
        _n = delta.n
        delta.eliminate_trivial_fds()
        if delta.n < _n:
            flag = True
            continue
        col = delta.find_common_lhs()
        if col is not None:
            delta = delta.remove_cols([col])
            flag = True
            continue
        fd_id = delta.find_consensus_fd_id()
        if fd_id is not None:
            col = delta.fds[fd_id].rhs.col
            delta = delta.remove_cols([col])
            flag = True
            continue
        lhs_marriage_or_none = delta.find_lhs_marriage()
        if lhs_marriage_or_none is not None:
            lhs1, lhs2 = lhs_marriage_or_none
            delta = delta.remove_cols(
                copy.deepcopy(lhs1.cols) + copy.deepcopy(lhs2.cols)
            )
            flag = True
            continue
    return delta.n == 0
