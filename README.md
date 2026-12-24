# When will this cell divide?

A small test for [DevoGraph](https://github.com/DevoLearn/DevoGraph): at the moment a *C. elegans* embryo cell is born, can we guess how long it waits before it divides?

**Answer: partly.** On families of cells the model never saw, its mean error is 12.8 time steps. Always guessing the typical wait gives 21.4.

| Guess | Mean error | Median error | Rank match |
|---|---|---|---|
| Typical wait | 21.4 | 17.0 | -0.08 |
| Same wait as the mother | 19.5 | 14.0 | 0.74 |
| Linear model | 14.6 | 10.8 | 0.82 |
| Random forest | **12.8** | **8.3** | **0.84** |

Times are in the units of the csv file. For scale, two sister cells differ by 8.2 on average.

![Guessed against true wait](guesses.png)

## How it is tested

- Data: 555 cells from `cells_birth_and_pos.csv` whose birth, division and mother's birth are all known.
- Inputs are only what is known at birth: birth time, the mother's wait, depth in the tree, founder lineage, and where the mother divided.
- Whole families are held out, so sisters are never split between training and test.

## Harder checks

| Check | Model | Typical wait |
|---|---|---|
| Left/right twin families held out together | 13.6 | 21.4 |
| Whole founder lineage held out | 14.3 | 21.3 |
| Without position | 14.1 | 21.4 |
| Position only | 25.4 | 21.4 |
| Shuffled answers (must fail) | 26.9 | 21.3 |

## What it does not show

- **It fails on the gut (E) lineage** when E is held out: 23.9, against 21.1 for the typical wait.
- **Position hardly helps.** Birth time and lineage do almost all the work.
- **It only covers cells that do divide.** It does not say whether a cell will divide.
- **Two cells with very long waits (507 and 520) are missed** by about 400.
- One embryo table and 13 families, so small differences mean little.

## Next question

Do neighbours and movement over time add anything beyond birth time and lineage? A graph model such as NDP-HNN is worth using here only if it beats 12.8 on the same split.

## Run it

```
pip install -r requirements.txt
python predict.py   # the main table
python checks.py    # the harder checks
python plot.py      # the picture
```

Tested with scikit-learn 1.6.1 and pandas 2.2.3. The data comes from DevoGraph (MIT license) and is downloaded when you run it.
