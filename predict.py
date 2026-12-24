"""Can we guess, at the moment a C. elegans cell is born, how long until it divides?"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cells import load_cells


def guess_waits(cells):
    """Each guess for a cell comes from families that cell is not part of."""
    y = cells["wait"]
    folds = list(GroupKFold(5).split(cells, y, cells["family"]))
    typical = np.empty(len(y))
    for train, test in folds:
        assert not set(cells["mother"].iloc[train]) & set(cells["mother"].iloc[test]), "sisters were split"
        typical[test] = y.iloc[train].median()
    return pd.DataFrame({
        "typical wait": typical,
        "same as mother": cells["mother_wait"],
    })


def main():
    cells = load_cells(*sys.argv[1:2])
    y = cells["wait"]
    guesses = guess_waits(cells)
    errors = guesses.sub(y, axis=0).abs()

    print(f"{len(cells)} cells, {cells['family'].nunique()} families, "
          f"wait {y.min()} to {y.max()}, median {y.median():.0f}\n")
    print(pd.DataFrame({
        "mean error": errors.mean().round(1),
        "median error": errors.median().round(1),
        "rank match": guesses.corrwith(y, method="spearman").round(2),
    }).to_string())


if __name__ == "__main__":
    main()
