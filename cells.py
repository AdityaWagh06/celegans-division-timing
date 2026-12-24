"""Load the cells and what is known about each one when it is born."""
import numpy as np
import pandas as pd

CSV = ("https://raw.githubusercontent.com/DevoLearn/DevoGraph/1fc6bbc/"
       "NDP-HNN/data/cells_birth_and_pos.csv")
FOUNDERS = ["AB", "MS", "E", "C", "D", "P"]


def load_cells(path=CSV):
    """One row per cell with a known birth and a known division."""
    df = pd.read_csv(path).drop_duplicates("Parent Cell").set_index("Parent Cell")
    divides = df["Birth Time"]  # despite the name, this is when the cell divides
    mother = {}
    # earliest first: P1-P4 are listed again later, as different cells
    for cell, row in df.sort_values("Birth Time", kind="stable").iterrows():
        for daughter in row[["Daughter 1", "Daughter 2"]].dropna():
            mother.setdefault(daughter, cell)

    rows = []
    for cell in df.index:
        mum = mother.get(cell)
        if mum is None:
            continue
        gran = mother.get(mum)
        founder = next((f for f in FOUNDERS if cell.startswith(f)), "other")
        rows.append({
            "cell": cell, "mother": mum, "founder": founder,
            "wait": divides[cell] - divides[mum],
            # everything below is known when the cell is born
            "born": divides[mum],
            "mother_wait": divides[mum] - divides[gran] if gran else np.nan,
            "depth": len(cell),
            # the cell's own row holds its position at division, so use the mother's
            "x": df.at[mum, "parent_x"], "y": df.at[mum, "parent_y"], "z": df.at[mum, "parent_z"],
        })
    cells = pd.DataFrame(rows).dropna().reset_index(drop=True)
    # keep relatives together: AB cells by their first two divisions, others by one.
    # the first few cells, above that level, form one family of their own
    size = np.where(cells["founder"] == "AB", 4, cells["founder"].str.len() + 1)
    cells["family"] = [c[:n] if c[:n] == m[:n] else "early"
                       for c, m, n in zip(cells["cell"], cells["mother"], size)]
    return cells
