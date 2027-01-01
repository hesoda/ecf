import hashlib

import numpy as np
import pandas as pd


class Table:
    def __init__(
        self,
        df=None,
        filename=None,
        delimeter=",",
        index_col=None,
        dropna=True,
        tuple_weights=None,
        weight_column=None,
        keep_default_na=True,
    ):

        if filename is not None:
            self.df = pd.read_csv(
                filename,
                delimiter=delimeter,
                index_col=index_col,
                keep_default_na=keep_default_na,
            )
            if dropna:
                self.df = self.df.dropna().reset_index(drop=True)
            self.missing_cnt = self.df.isnull().sum()
            if not keep_default_na:
                self.missing_cnt = self.missing_cnt + (self.df == "").sum()
            if weight_column is not None:
                if weight_column not in self.df.columns:
                    raise ValueError(f"Unknown tuple-weight column: {weight_column}")
                if tuple_weights is not None:
                    raise ValueError("Specify tuple_weights or weight_column, not both")
                tuple_weights = self.df.pop(weight_column).to_numpy()
            self.df = self.df.astype(str)

        elif df is not None:
            self.df = df
        else:
            raise ValueError("Create a new table without data source")

        self.set_tuple_weights(tuple_weights)

    def set_tuple_weights(self, tuple_weights=None):
        if tuple_weights is None:
            weights = np.ones(self.nrows(), dtype=float)
        else:
            try:
                weights = np.asarray(tuple_weights, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Tuple weights must be numeric") from exc
            if weights.ndim != 1 or len(weights) != self.nrows():
                raise ValueError(
                    f"Expected {self.nrows()} tuple weights, got shape {weights.shape}"
                )
            if not np.all(np.isfinite(weights)):
                raise ValueError("Tuple weights must be finite")
            if np.any(weights < 0):
                raise ValueError("Tuple weights must be non-negative")
        self.tuple_weights = weights.copy()

    def tuple_weight_dict(self):
        return {i: float(weight) for i, weight in enumerate(self.tuple_weights)}

    def total_weight(self):
        return float(self.tuple_weights.sum())

    def deletion_cost(self, repair):
        return self.total_weight() - repair.total_weight()

    def repair_fingerprint(self):
        row_hashes = pd.util.hash_pandas_object(self.df, index=False).to_numpy()
        records = sorted(
            (int(row_hash), float(weight))
            for row_hash, weight in zip(row_hashes, self.tuple_weights)
        )
        return hashlib.sha256(repr(records).encode("ascii")).hexdigest()

    def get_subtable_by_positions(self, positions, reset_index=True):
        positions = list(positions)
        df = self.df.iloc[positions]
        if reset_index:
            df = df.reset_index(drop=True)
        return Table(
            df=df,
            tuple_weights=self.tuple_weights[positions],
        )


    def nrows(self):
        return self.df.shape[0]

    def npairs(self):
        return self.nrows() * (self.nrows() - 1) // 2

    def ncols(self):
        return self.df.shape[1]

    def _get_subrows_by_filter(self, column_name, equal_to):
        return self.df[self.df[column_name] == equal_to]

    def get_subtable_by_filter(self, column_name, equal_to):
        positions = np.flatnonzero((self.df[column_name] == equal_to).to_numpy())
        return self.get_subtable_by_positions(positions)

    def get_empty_table(self):
        return self.get_subtable_by_positions([])

    def get_distinct_vals_of(self, col):
        return self.df[col].unique().tolist()


    def __add__(self, other):
        _df = pd.concat([self.df, other.df], axis=0, ignore_index=True)
        weights = np.concatenate([self.tuple_weights, other.tuple_weights])
        return Table(df=_df, tuple_weights=weights)

    def __iadd__(self, other):
        self.df = pd.concat([self.df, other.df], axis=0, ignore_index=True)
        self.tuple_weights = np.concatenate([self.tuple_weights, other.tuple_weights])
        return self

    def group_by_two_lhs(self, lhs1, lhs2):
        return self.df[lhs1.cols + lhs2.cols].drop_duplicates(ignore_index=True)

    def get_subtable_by_query(self, query):
        selected = self.df.query(query).index
        positions = self.df.index.get_indexer(selected)
        return self.get_subtable_by_positions(positions)


    def copy(self):
        return Table(
            df=self.df.copy(),
            tuple_weights=self.tuple_weights.copy(),
        )


    def __str__(self):
        return self.df.to_string(index=False)
