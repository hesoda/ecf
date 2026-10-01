import sys
import math
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from approx import CCLPState, cc_lp_approx, te_lp_approx
from exact import (
    exact_by_grb_ilp_equiv_class,
    exact_by_grb_ilp_equiv_class_aggregated,
    exact_by_grb_ilp_wo_rc,
    exact_by_grb_ilp_wo_rc_aggregated,
)
from functional_dependency import FD, FDSet, LHS, RHS
from table import Table
from utility import check_fds
from vertex_cover_approx import vertex_cover_approximation


def make_instance(weights):
    df = pd.DataFrame({
        "A": ["a", "a", "a"],
        "B": ["x", "y", "y"],
        "label": [0, 0, 0],
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=weights)
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])
    return table, delta


def only_repair(repairs):
    return next(iter(repairs.values()))


def test_weight_validation():
    df = pd.DataFrame({"A": ["a", "b"]})
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as csv_file:
        pd.DataFrame({"A": ["a", "b"], "weight": [2, 3]}).to_csv(csv_file.name, index=False)
        loaded = Table(filename=csv_file.name, weight_column="weight")
        assert loaded.total_weight() == 5.0
        assert "weight" not in loaded.df.columns
    for invalid in ([-1, 1], [1, np.nan], [1], ["bad", 1]):
        try:
            Table(df=df, tuple_weights=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid weights: {invalid}")


def test_weighted_solvers():
    table, delta = make_instance([10, 1, 1])
    exact_repairs = [
        exact_by_grb_ilp_wo_rc(table, delta, seed=7),
        exact_by_grb_ilp_equiv_class(table, delta, seed=7),
    ]
    approximate_repairs = [
        only_repair(te_lp_approx(table, delta, seed=7)),
        only_repair(cc_lp_approx(table, delta, rc=None, seed=7)),
    ]
    for repair in exact_repairs:
        assert check_fds(repair, delta)
        assert abs(table.deletion_cost(repair) - 2.0) < 1e-8
        assert repair.total_weight() == 10.0
    for repair in approximate_repairs:
        assert check_fds(repair, delta)
        assert abs(table.deletion_cost(repair) - 2.0) < 1e-8
        assert repair.total_weight() == 10.0


def test_aggregated_ec_ilp_matches_ec_ilp_on_fd_projection_duplicates():
    df = pd.DataFrame({
        "A": ["a", "a", "a", "a", "b"],
        "B": ["x", "x", "y", "y", "z"],
        "extra": ["u0", "u1", "v0", "v1", "w0"],
        "label": [0, 0, 0, 0, 0],
    })
    weights = [5, 4, 3, 2, 7]
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=weights)
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])

    repair = exact_by_grb_ilp_equiv_class(table, delta, seed=7)
    agg_repair = exact_by_grb_ilp_equiv_class_aggregated(table, delta, seed=7)

    assert check_fds(agg_repair, delta)
    assert abs(table.deletion_cost(repair) - table.deletion_cost(agg_repair)) < 1e-8
    assert abs(agg_repair.total_weight() - 16.0) < 1e-8
    assert agg_repair.nrows() == 3


def test_aggregated_pairwise_ilp_matches_pairwise_ilp_on_fd_projection_duplicates():
    df = pd.DataFrame({
        "A": ["a", "a", "a", "a", "b"],
        "B": ["x", "x", "y", "y", "z"],
        "extra": ["u0", "u1", "v0", "v1", "w0"],
        "label": [0, 0, 0, 0, 0],
    })
    weights = [5, 4, 3, 2, 7]
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=weights)
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])

    repair = exact_by_grb_ilp_wo_rc(table, delta, seed=7)
    agg_repair = exact_by_grb_ilp_wo_rc_aggregated(table, delta, seed=7)

    assert check_fds(agg_repair, delta)
    assert abs(table.deletion_cost(repair) - table.deletion_cost(agg_repair)) < 1e-8
    assert abs(agg_repair.total_weight() - 16.0) < 1e-8
    assert agg_repair.nrows() == 3


def test_weighted_vertex_cover_baseline():
    table, delta = make_instance([10, 1, 1])
    repair = vertex_cover_approximation(table, delta, seed=7)
    assert check_fds(repair, delta)
    assert abs(table.deletion_cost(repair) - 2.0) < 1e-8
    assert repair.total_weight() == 10.0


def test_two_phase_certificates():
    df = pd.DataFrame({
        "A": ["a", "a", "a", "a"],
        "B": ["b0", "b1", "b2", "b3"],
        "label": [0, 0, 0, 0],
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=[10, 8, 6, 4])
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])

    for solver in (
        lambda: cc_lp_approx(table, delta, rc=None, seed=7, return_certificate=True),
        lambda: te_lp_approx(table, delta, seed=7, return_certificate=True),
    ):
        repairs, certificate = solver()
        repair = only_repair(repairs)
        certificate.validate()
        assert certificate.trim_charge > 0
        assert abs(certificate.actual_original_deletion_cost - table.deletion_cost(repair)) < 1e-8
        assert certificate.actual_original_deletion_cost <= certificate.certificate_cost
        assert certificate.certificate_slack >= 0
        assert abs(certificate.certificate_cost - certificate.trim_charge - certificate.residual_deletion_cost) < 1e-8


def test_cc_lp_active_ec_membership():
    df = pd.DataFrame({
        "A": ["a", "a", "a", "b"],
        "B": ["x", "y", "z", "x"],
        "C": ["p", "p", "q", "q"],
        "label": [0, 0, 0, 0],
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=[5, 3, 1, 2])
    delta = FDSet([
        FD(LHS(["A"]), RHS("B")),
        FD(LHS(["B"]), RHS("C")),
    ])

    state = CCLPState(table, delta)
    state.intra_fd_bulk_trim()
    residual_tids = [
        tid for tid, tuple_obj in state.tuples.items()
        if tuple_obj["weight"] > 0.0
    ]
    residual_tid_set = set(residual_tids)
    active_tuples_by_ec = state.build_active_tuples_by_ec(residual_tids)

    assert sum(len(cc_ids) for cc_ids in state.fd_to_cc_ids.values()) == len(state.ccs)
    for eid, ec in state.ecs.items():
        expected = [tid for tid in ec["tuple_ids"] if tid in residual_tid_set]
        assert active_tuples_by_ec[eid] == expected
    for tid in residual_tids:
        assert all(tid in active_tuples_by_ec[eid] for eid in state.tuples[tid]["ec_refs"])
    for tid, tuple_obj in state.tuples.items():
        if tuple_obj["weight"] == 0.0:
            assert all(tid not in tids for tids in active_tuples_by_ec.values())


def cc_weights(state, cc_id):
    return [state._compute_ec_weight(eid) for eid in state.ccs[cc_id]["ec_ids"]]


def make_single_cc_state(weights):
    df = pd.DataFrame({
        "A": ["a"] * len(weights),
        "B": [f"b{i}" for i in range(len(weights))],
        "label": [0] * len(weights),
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=weights)
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])
    state = CCLPState(table, delta)
    cc_id = state.fd_to_cc_ids[0][0]
    return state, cc_id


def assert_close_list(actual, expected, tol=1e-9):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert math.isclose(a, e, rel_tol=tol, abs_tol=tol), (actual, expected)


def test_cc_lp_stage1_third_largest_basic():
    state, cc_id = make_single_cc_state([5, 4, 3, 2])
    assert state._third_largest_weight(state._active_ec_snapshot(cc_id)) == 3
    state._bulk_trim_one_cc(cc_id)
    assert_close_list(cc_weights(state, cc_id), [2, 1, 0, 0])
    assert state.get_active_ec_count(cc_id) == 2


def test_cc_lp_stage1_equal_weights():
    state, cc_id = make_single_cc_state([5, 5, 5, 5])
    assert state._third_largest_weight(state._active_ec_snapshot(cc_id)) == 5
    state._bulk_trim_one_cc(cc_id)
    assert_close_list(cc_weights(state, cc_id), [0, 0, 0, 0])
    assert state.get_active_ec_count(cc_id) == 0


def test_cc_lp_stage1_sequential_deduction():
    df = pd.DataFrame({
        "A": ["a", "a", "a"],
        "B": ["x", "x", "x"],
        "label": [0, 0, 0],
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=[2, 3, 5])
    delta = FDSet([FD(LHS(["A"]), RHS("B"))])
    state = CCLPState(table, delta)
    eid = state.ccs[state.fd_to_cc_ids[0][0]]["ec_ids"][0]
    actual = state._materialize_ec_deduction(eid, 4.0, state._compute_ec_weight(eid))
    assert math.isclose(actual, 4.0, rel_tol=1e-12, abs_tol=1e-12)
    assert_close_list([state.tuples[i]["weight"] for i in range(3)], [0.0, 1.0, 5.0])


def test_cc_lp_stage1_tiny_positive_deduction():
    state, cc_id = make_single_cc_state([1.0])
    eid = state.ccs[cc_id]["ec_ids"][0]
    deduction = 1e-12
    before = state._compute_ec_weight(eid)
    actual = state._materialize_ec_deduction(eid, deduction, before)
    after = state._compute_ec_weight(eid)
    assert actual > 0.0
    assert math.isclose(before - after, deduction, rel_tol=1e-9, abs_tol=1e-15)
    assert state.tuples[0]["weight"] < 1.0


def test_cc_lp_stage1_overlapping_fd_uses_live_tuple_weights():
    df = pd.DataFrame({
        "A": ["a", "a", "a"],
        "B": ["x", "y", "z"],
        "C": ["c", "c", "c"],
        "D": ["u", "v", "w"],
        "label": [0, 0, 0],
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=[5, 4, 3])
    delta = FDSet([
        FD(LHS(["A"]), RHS("B")),
        FD(LHS(["C"]), RHS("D")),
    ])
    state = CCLPState(table, delta)
    first_cc = state.fd_to_cc_ids[0][0]
    second_cc = state.fd_to_cc_ids[1][0]
    state._bulk_trim_one_cc(first_cc)
    assert_close_list(cc_weights(state, second_cc), [2, 1, 0])
    assert state.get_active_ec_count(second_cc) == 2


def test_cc_lp_stage1_final_invariant_live_weights():
    df = pd.DataFrame({
        "A": ["a", "a", "a", "a", "b", "b", "b"],
        "B": ["w", "x", "y", "z", "u", "v", "w"],
        "C": ["c", "c", "c", "c", "d", "d", "d"],
        "D": ["p", "q", "r", "s", "p", "q", "r"],
        "label": [0] * 7,
    })
    table = Table("label", df=df, labels=np.array(["0"]), tuple_weights=[5, 4, 3, 2, 7, 6, 1])
    delta = FDSet([
        FD(LHS(["A"]), RHS("B")),
        FD(LHS(["C"]), RHS("D")),
    ])
    state = CCLPState(table, delta)
    state.intra_fd_bulk_trim()
    for cc_id in state.ccs:
        assert state.get_active_ec_count(cc_id) <= 2


if __name__ == "__main__":
    test_weight_validation()
    test_weighted_solvers()
    test_weighted_vertex_cover_baseline()
    test_aggregated_ec_ilp_matches_ec_ilp_on_fd_projection_duplicates()
    test_aggregated_pairwise_ilp_matches_pairwise_ilp_on_fd_projection_duplicates()
    test_two_phase_certificates()
    test_cc_lp_active_ec_membership()
    test_cc_lp_stage1_third_largest_basic()
    test_cc_lp_stage1_equal_weights()
    test_cc_lp_stage1_sequential_deduction()
    test_cc_lp_stage1_tiny_positive_deduction()
    test_cc_lp_stage1_overlapping_fd_uses_live_tuple_weights()
    test_cc_lp_stage1_final_invariant_live_weights()
    print("weighted OSR tests passed")
