"""Harder tests of predict.py: does the result survive, and which inputs matter?"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut

from cells import load_cells
from predict import INPUTS

cells = load_cells(*sys.argv[1:2])
wait = cells["wait"]
# left/right twins such as ABpl and ABpr develop alike, so hold them out together
twins = cells["family"].replace({"ABpl": "ABp", "ABpr": "ABp"}).replace(r"^(MS|C|D|E)[ap]$", r"\1", regex=True)


def errors(inputs, groups, y=wait):
    X = pd.get_dummies(cells[inputs], dtype=float)
    model, typical = np.empty(len(y)), np.empty(len(y))
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        forest = RandomForestRegressor(200, min_samples_leaf=5, random_state=0, n_jobs=-1)
        model[test] = forest.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        typical[test] = y.iloc[train].median()
    return pd.DataFrame({"model": (model - y).abs(), "typical": (typical - y).abs()})


by_founder = errors(INPUTS, cells["founder"])
shuffled = pd.Series(np.random.default_rng(1).permutation(wait), index=wait.index)
print(pd.DataFrame({
    "twins held out": errors(INPUTS, twins).mean(),
    "whole founder held out": by_founder.mean(),
    "without position": errors(["born", "mother_wait", "depth", "founder"], twins).mean(),
    "position only": errors(["x", "y", "z"], twins).mean(),
    "shuffled answers (must fail)": errors(INPUTS, twins, shuffled).mean(),
}).T.round(1).to_string())
print("\nWhole founder held out, per founder:")
print(by_founder.groupby(cells["founder"]).mean().assign(cells=cells.groupby("founder").size()).round(1).to_string())
