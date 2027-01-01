"""Small exhaustive checks for the FD-only migration; requires Gurobi."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from approx import cc_lp_approx_aggregated, te_lp_approx, _normalize_cc_lp_endpoint
from driver import load_data, solve
from exact import (aggregate_table_by_fd_projection, exact_lazy_ilp, exact_pairwise_ilp,
                   exact_pairwise_ilp_aggregated, exact_by_grb_ilp_equiv_class,
                   exact_by_grb_ilp_equiv_class_aggregated)
from functional_dependency import FD, FDSet, LHS, RHS
from reduction import AfterReduction, s_repair
from table import Table
from utility import check_fds


def brute_weight(table, delta):
    return max(table.get_subtable_by_positions(ids).total_weight()
               for mask in range(1 << table.nrows())
               if check_fds(table.get_subtable_by_positions(
                   ids := [i for i in range(table.nrows()) if mask & (1 << i)]), delta))


class FDOnlyTests(unittest.TestCase):
    def test_exact_against_exhaustive_subsets(self):
        rng = np.random.default_rng(29)
        for case in range(8):
            frame = pd.DataFrame(rng.integers(0, 3, (7, 3)), columns=['A', 'B', 'C'])
            frame['unrelated'] = range(7)
            table = Table(df=frame, tuple_weights=rng.integers(0, 8, 7))
            delta = FDSet([FD(LHS(['A']), RHS('B')), FD(LHS(['B']), RHS('C'))])
            expected = brute_weight(table, delta)
            with contextlib.redirect_stdout(io.StringIO()):
                for method in (exact_lazy_ilp, exact_pairwise_ilp, exact_pairwise_ilp_aggregated,
                               exact_by_grb_ilp_equiv_class, exact_by_grb_ilp_equiv_class_aggregated):
                    repair = method(table, delta, seed=7, memory_log_interval_sec=0)
                    self.assertTrue(check_fds(repair, delta), (case, method.__name__))
                    self.assertAlmostEqual(repair.total_weight(), expected)

    def test_merged_rhs_and_maximal_extension_after_full_trim(self):
        # Three joint RHS values with equal total mass. The first has two rows.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / 'input.csv').write_text(
                'A,B,C,D,w\na,b,x,y,1\na,b,x,y,1\na,b,x,z,2\na,b,z,y,2\n')
            (root / 'fds.txt').write_text('A, B -> C, D\nB,A -> C\n')
            table, delta = load_data(root / 'input.csv', root / 'fds.txt', weight_column='w')
            self.assertEqual(list(delta.grouping_keys(merge_rhs=True)), [(('A', 'B'), ('C', 'D'))])
            expected = brute_weight(table, delta)
            for backend in (None, 'sort', 'hash'):
                repair = exact_by_grb_ilp_equiv_class(
                    table, delta, merge_rhs=True, grouping_backend=backend, memory_log_interval_sec=0)
                self.assertAlmostEqual(repair.total_weight(), expected)
                self.assertTrue(check_fds(repair, delta))
            methods = ('equiv_class_ilp_agg', 'cc_lp_agg_maximal', 'cc_lp_maximal')
            solve(table, delta, root, solver=methods, merge_rhs=True,
                  strict_sanity=True, memory_log_interval_sec=0)
            for method in methods:
                text = (root / f'default_{method}.txt').read_text()
                self.assertIn('Weighted Deletion Cost: 4.0', text)
                if method.endswith('_maximal'):
                    self.assertIn('Augmentation Before Rows: 0', text)
                    self.assertIn('Augmentation Added Weight: 2.0', text)
                    self.assertIn('ActualOriginalDeletionCost: 4.0', text)

    def test_lp_endpoints(self):
        self.assertEqual(_normalize_cc_lp_endpoint(-1e-7), 0)
        self.assertEqual(_normalize_cc_lp_endpoint(1 - 1e-7), 1)
        self.assertEqual(_normalize_cc_lp_endpoint(0.005), 0.005)
        with self.assertRaises(ValueError):
            _normalize_cc_lp_endpoint(1.01)

    def test_folding_ignores_unrelated_attributes(self):
        table = Table(df=pd.DataFrame({'A': ['a'] * 4, 'B': ['x', 'x', 'y', 'y'],
                                       'label': ['p', 'q', 'r', 's']}), tuple_weights=[5, 4, 3, 2])
        delta = FDSet([FD(LHS(['A']), RHS('B'))])
        with contextlib.redirect_stdout(io.StringIO()):
            folded, groups, _ = aggregate_table_by_fd_projection(table, delta)
            self.assertEqual(folded.nrows(), 2)
            self.assertEqual(folded.total_weight(), 14)
            self.assertEqual(sorted(map(len, groups)), [2, 2])
            candidates, cert = cc_lp_approx_aggregated(table, delta, return_certificate=True)
        repair = candidates[0]
        self.assertTrue(check_fds(repair, delta))
        self.assertAlmostEqual(cert.actual_original_deletion_cost, table.deletion_cost(repair))
        self.assertEqual(set(repair.df['label']), {'p', 'q'})

    def test_weighted_reductions(self):
        # Consensus chooses a heavy singleton, not a larger light group.
        table = Table(df=pd.DataFrame({'A': ['x', 'y', 'y']}), tuple_weights=[10, 1, 1])
        delta = FDSet([FD(LHS([]), RHS('A'))])
        repair = s_repair(table, delta, AfterReduction.ERROR, seed=7)
        self.assertEqual(repair.total_weight(), 10)
        self.assertTrue(check_fds(repair, delta))
        self.assertEqual(delta.n, 1)
        # Marriage uses weighted edges and accepts strings containing quotes/commas.
        frame = pd.DataFrame({'A': ["a,'", "a,'", 'b', 'b', 'b'],
                              'B': ['x', 'y', 'x', 'x', 'y']})
        table = Table(df=frame, tuple_weights=[10, 1, 1, 1, 10])
        delta = FDSet([FD(LHS(['A']), RHS('B')), FD(LHS(['B']), RHS('A'))])
        repair = s_repair(table, delta, AfterReduction.ERROR, seed=7)
        self.assertTrue(check_fds(repair, delta))
        self.assertEqual(repair.total_weight(), brute_weight(table, delta))

    def test_no_fds_and_empty_table(self):
        table = Table(df=pd.DataFrame({'A': ['a', 'b']}), tuple_weights=[0, 2])
        delta = FDSet([])
        self.assertEqual(s_repair(table, delta).total_weight(), 2)
        empty = table.get_empty_table()
        self.assertTrue(check_fds(empty, delta))
        with contextlib.redirect_stdout(io.StringIO()):
            candidates, certificate = te_lp_approx(empty, delta, return_certificate=True)
        self.assertEqual(candidates[0].nrows(), 0)
        self.assertEqual(certificate.actual_original_deletion_cost, 0)

    def test_loader_and_all_paper_driver_methods_without_rc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({'A': ['a', 'a', 'b'], 'B': ['x', 'y', 'z'],
                          'note': ['NA', 'quoted', 'misc'], 'w': [10, 1, 2]}).to_csv(root / 'input.csv', index=False)
            (root / 'fds.txt').write_text('A -> B\n')
            table, delta = load_data(root / 'input.csv', root / 'fds.txt', weight_column='w', preserve_csv_na_tokens=True)
            self.assertEqual(table.df['note'][0], 'NA')
            self.assertEqual(table.total_weight(), 13)
            self.assertNotIn('w', table.df.columns)
            methods = ('ilp_baseline', 'ilp_baseline_agg', 'equiv_class_ilp',
                       'equiv_class_ilp_agg', 'cc_lp', 'cc_lp_agg', 'te_lp', 'vc_approx_baseline',
                       'cc_lp_agg_maximal', 'cc_lp_maximal', 'lazy_ilp', 'fdcleanser_osr')
            with contextlib.redirect_stdout(io.StringIO()):
                solve(table, delta, root / 'results', solver=methods, strict_sanity=True, memory_log_interval_sec=0)
            for method in methods:
                result = (root / 'results' / f'default_{method}.txt').read_text()
                self.assertIn('FD Consistent: True', result)
                self.assertIn('Weighted Deletion Cost: 1.0', result)
                self.assertNotIn('PostClean', result)
                self.assertNotIn('RC Qualified', result)


if __name__ == '__main__':
    unittest.main()
