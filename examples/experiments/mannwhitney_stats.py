"""Generic Mann-Whitney U tests with Holm correction and Cliff's delta.

This is the molecule-level (pooled) test used for the significance tables.

For each pair of groups (A, B) this computes

* a two-sided Mann-Whitney U test,
* Cliff's delta ``= P(A > B) - P(A < B) = 2U / (n_A n_B) - 1``, and
* Holm-adjusted p-values across a family of comparisons.

Effect orientation: positive delta means group A (``group_1``) tends to have
larger values. Whether that is "better" depends on the metric (higher is better
for similarity/QED, lower is better for strain/RMSD).

Python usage
------------
>>> from mannwhitney_stats import pairwise_mannwhitney
>>> res = pairwise_mannwhitney(
...     df_long,                  # one row per sample
...     value_col="value",
...     group_col="Model",
...     by="Metric",              # run separately per metric
...     holm_by="Metric",         # Holm family = all pairs within a metric
...     group_order=["ShEPhERD", "ShEPhERD-2"],  # sets pair order / delta sign
... )

>>> from mannwhitney_stats import combine_runs
>>> df_long = combine_runs(       # wide per-run results -> long table
...     {"ShEPhERD-2": "out/run_a/combined_results.pkl",
...      "ShEPhERD-2 Max": "out/run_b/combined_results.pkl"},
...     metrics=["sims_esp_target_relax_optimal", "sims_pharm_target_relax_optimal"],
...     max_graph_similarity=0.3,
... )

>>> from mannwhitney_stats import compare_two
>>> compare_two(x_values, y_values, label_1="ShEPhERD", label_2="ShEPhERD-2")

Command line
------------
    python examples/experiments/mannwhitney_stats.py data.csv --value value --group Model \
        --by Metric --holm-by Metric --out stats.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def _finite(values) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjustment; keeps input order and passes NaNs through."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    finite = np.isfinite(p_values)
    if not finite.any():
        return adjusted
    p = p_values[finite]
    order = np.argsort(p)
    ranked = np.minimum(1.0, p[order] * np.arange(len(p), 0, -1))
    ranked = np.maximum.accumulate(ranked)
    restored = np.empty_like(ranked)
    restored[order] = ranked
    adjusted[finite] = restored
    return adjusted


def cliffs_delta_magnitude(delta: float) -> str:
    """Romano et al. (2006) thresholds: negligible/small/medium/large."""
    if not np.isfinite(delta):
        return "n/a"
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n.s."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def compare_two(x, y, label_1: str = "A", label_2: str = "B") -> dict:
    """Two-sided Mann-Whitney U test and Cliff's delta for one pair of samples."""
    x, y = _finite(x), _finite(y)
    n1, n2 = len(x), len(y)
    if n1 and n2:
        u_stat, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")
        delta = 2 * u_stat / (n1 * n2) - 1
    else:
        u_stat = p_value = delta = np.nan
    return {
        "group_1": label_1,
        "group_2": label_2,
        "n_1": n1,
        "n_2": n2,
        "median_1": np.median(x) if n1 else np.nan,
        "median_2": np.median(y) if n2 else np.nan,
        "U": float(u_stat),
        "p_mannwhitney": float(p_value),
        "cliffs_delta": float(delta),
        "delta_magnitude": cliffs_delta_magnitude(delta),
    }


def add_holm(
    results: pd.DataFrame,
    holm_by: str | Sequence[str] | None = None,
    p_col: str = "p_mannwhitney",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Add ``p_holm``, ``significant`` and ``stars`` columns.

    ``holm_by`` names the column(s) that define a family of tests; ``None``
    corrects across every row of ``results``.
    """
    results = results.copy()
    if holm_by is None or (not isinstance(holm_by, str) and not len(holm_by)):
        results["p_holm"] = holm_adjust(results[p_col])
    else:
        results["p_holm"] = results.groupby(holm_by, sort=False, dropna=False)[p_col].transform(
            lambda s: pd.Series(holm_adjust(s.to_numpy()), index=s.index)
        )
    results["significant"] = results["p_holm"] < alpha
    results["stars"] = results["p_holm"].map(p_to_stars)
    return results


def pairwise_mannwhitney(
    df: pd.DataFrame,
    value_col: str = "value",
    group_col: str = "Model",
    by: str | Sequence[str] | None = None,
    holm_by: str | Sequence[str] | None = "__same_as_by__",
    group_order: Sequence | None = None,
    pairs: Sequence[tuple] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Pairwise Mann-Whitney U tests between groups of a long-format table.

    Parameters
    ----------
    df : one row per observation.
    value_col : column with the metric values.
    group_col : column identifying the arm/model being compared.
    by : optional column(s); tests are run separately within each combination
        (e.g. ``"Metric"`` or ``["Metric", "atom_pharm"]``).
    holm_by : column(s) defining the Holm family. Defaults to ``by`` (correct
        across pairs within each subset); pass ``None`` to correct across all rows.
    group_order : order of groups; for each pair the earlier group is
        ``group_1`` and a positive delta favors larger values in ``group_1``.
    pairs : explicit list of ``(group_1, group_2)`` pairs, e.g. only
        comparisons against a baseline. Defaults to all combinations.
    """
    by_cols = [] if by is None else ([by] if isinstance(by, str) else list(by))
    if holm_by == "__same_as_by__":
        holm_by = by_cols or None

    if group_order is None:
        group_order = list(pd.unique(df[group_col].dropna()))
    if pairs is None:
        pairs = list(combinations(group_order, 2))

    subsets = df.groupby(by_cols, sort=False, dropna=False) if by_cols else [((), df)]
    rows = []
    for key, sub in subsets:
        key = key if isinstance(key, tuple) else (key,)
        groups = {g: s[value_col].to_numpy() for g, s in sub.groupby(group_col, sort=False)}
        for g1, g2 in pairs:
            if g1 not in groups or g2 not in groups:
                continue
            row = dict(zip(by_cols, key))
            row.update(compare_two(groups[g1], groups[g2], g1, g2))
            rows.append(row)

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    return add_holm(results, holm_by=holm_by, alpha=alpha)


def compare_dict(
    samples_1: dict,
    samples_2: dict,
    label_1: str = "A",
    label_2: str = "B",
    key_name: str = "setting",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compare two models across matching keys, e.g. ``{metric: values}``.

    Holm is applied across all keys.
    """
    rows = []
    for key in samples_1:
        if key not in samples_2:
            continue
        row = {key_name: key}
        row.update(compare_two(samples_1[key], samples_2[key], label_1, label_2))
        rows.append(row)
    return add_holm(pd.DataFrame(rows), holm_by=None, alpha=alpha)


def combine_runs(
    runs: dict,
    metrics: Sequence[str],
    group_col: str = "Model",
    metric_col: str = "Metric",
    value_col: str = "value",
    max_graph_similarity: float | None = None,
    graph_similarity_col: str = "graph_similarities_post_opt",
) -> pd.DataFrame:
    """Stack wide per-run tables into the long table ``pairwise_mannwhitney`` takes.

    ``runs`` maps a model name to its wide results (one row per sample, one
    column per metric), given as a DataFrame or a path such as a run's
    ``combined_results.pkl``. ``max_graph_similarity`` keeps only samples at or
    below that graph similarity (0.3 for the similarity metrics).
    """
    frames = []
    for name, run in runs.items():
        df = _read_table(str(run)) if not isinstance(run, pd.DataFrame) else run
        if max_graph_similarity is not None:
            df = df[df[graph_similarity_col] <= max_graph_similarity]
        long = df.melt(value_vars=list(metrics), var_name=metric_col, value_name=value_col)
        frames.append(long.assign(**{group_col: name}))
    return pd.concat(frames, ignore_index=True)


def _read_table(path: str) -> pd.DataFrame:
    if path.endswith((".pkl", ".pickle")):
        return pd.read_pickle(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    sep = "\t" if path.endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("table", help="long-format CSV/TSV/pickle/parquet")
    parser.add_argument("--value", default="value", help="value column")
    parser.add_argument("--group", default="Model", help="group/model column")
    parser.add_argument("--by", nargs="*", default=None, help="stratify by these columns")
    parser.add_argument(
        "--holm-by", nargs="*", default=None,
        help="Holm family columns (default: same as --by; pass with no names for global)",
    )
    parser.add_argument("--order", nargs="*", default=None, help="group order")
    parser.add_argument("--baseline", default=None, help="only compare each group to this one")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out", default=None, help="write results CSV here")
    args = parser.parse_args(argv)

    df = _read_table(args.table)
    order = args.order or list(pd.unique(df[args.group].dropna()))
    pairs = [(args.baseline, g) for g in order if g != args.baseline] if args.baseline else None
    holm_by = "__same_as_by__" if args.holm_by is None else (args.holm_by or None)

    res = pairwise_mannwhitney(
        df, args.value, args.group, by=args.by, holm_by=holm_by,
        group_order=order, pairs=pairs, alpha=args.alpha,
    )
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(res.to_string(index=False))
    if args.out:
        res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
