"""Draw the random forest guesses against the true waits."""
import sys

import matplotlib.pyplot as plt

from cells import load_cells
from predict import guess_waits

cells = load_cells(*sys.argv[1:2])
guess = guess_waits(cells)["random forest"]
shown = cells["wait"] <= 220  # two cells wait over 500 and would squash the plot

fig, ax = plt.subplots(figsize=(6, 5))
for founder, group in cells[shown].groupby("founder"):
    ax.scatter(group["wait"], guess[group.index], s=14, alpha=0.7, label=founder)
ax.plot([0, 220], [0, 220], color="grey", linewidth=1)
ax.set(xlabel="true wait until division", ylabel="guessed wait",
       title=f"Guesses for unseen families ({(~shown).sum()} long waits not shown)")
ax.legend(title="founder")
fig.tight_layout()
fig.savefig("guesses.png", dpi=130)
