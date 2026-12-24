"""Can we guess, at the moment a C. elegans cell is born, how long until it divides?"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cells import load_cells

INPUTS = ["born", "mother_wait", "depth", "x", "y", "z", "founder"]


def guess_waits(cells):
    """Each guess for a cell comes from families that cell is not part of."""
    X, y = pd.get_dummies(cells[INPUTS], dtype=float), cells["wait"]
    folds = list(GroupKFold(5).split(X, y, cells["family"]))
    typical = np.empty(len(y))
    for train, test in folds:
        assert not set(cells["mother"].iloc[train]) & set(cells["mother"].iloc[test]), "sisters were split"
        typical[test] = y.iloc[train].median()
    linear = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12)))
    forest = RandomForestRegressor(500, min_samples_leaf=5, random_state=0, n_jobs=-1)
    return pd.DataFrame({
        "typical wait": typical,
        "same as mother": cells["mother_wait"],
        "linear model": cross_val_predict(linear, X, y, cv=folds),
        "random forest": cross_val_predict(forest, X, y, cv=folds),
    })


def gain_range(errors, family):
    """95% range of the gain over the typical wait. Whole families are resampled, because relatives are alike."""
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(family == f) for f in family.unique()]
    gain = errors["typical wait"].to_numpy()[:, None] - errors.to_numpy()
    means = [gain[np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])].mean(axis=0)
             for _ in range(5000)]
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return [f"{a:.1f} to {b:.1f}" for a, b in zip(low, high)]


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
        "gain over typical (95%)": gain_range(errors, cells["family"]),
    }).to_string())

    sisters = cells.groupby("mother")["wait"].agg(["count", np.ptp])
    print(f"\nFor scale: sister cells differ by {sisters.loc[sisters['count'] == 2, 'ptp'].mean():.1f} on average.")
    worst = cells.assign(guess=guesses["random forest"].round(), error=errors["random forest"].round())
    print("\nWorst misses of the random forest:")
    print(worst.nlargest(5, "error")[["cell", "wait", "guess", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
