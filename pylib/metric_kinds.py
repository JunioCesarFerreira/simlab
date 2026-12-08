"""The kinds of reduction a data conversion metric can use.

The evaluator (:mod:`pylib.statistics`) implements them; this module only
names them, without pandas, so the REST API can check a conversion before it
is stored. ``pylib/tests/test_statistics.py`` keeps the two lists equal.
"""

#: Every kind the evaluator knows.
KINDS = frozenset({
    "quantile", "mean", "median", "sum_all", "sum_max", "ratio_sum",
    "ratio_sum_max", "node_coverage", "sum_last_minus_first", "sum_rate",
    "inverse_median",
})

#: Kinds that divide by a second column, named in the item's "denominator".
RATIO_KINDS = frozenset({"ratio_sum", "ratio_sum_max"})

#: Kinds that count or add up what was reported: with no report, 0.
COUNTING_KINDS = frozenset({"sum_all", "sum_max", "sum_last_minus_first", "sum_rate"})
