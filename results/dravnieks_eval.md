# An independent panel: Dravnieks 1985 (phase 7, step 30)

138 molecules at the higher concentration (127 also in GS-LF, 11 not); 87 of our labels matched to a Dravnieks descriptor. Per label: Spearman correlation across molecules with Dravnieks applicability.

- **recorded**: our GS-LF 0/1 label (molecules in GS-LF only): how far the two sources agree.
- **heldout**: logreg_desc trained on GS-LF with all 138 Dravnieks molecules removed (all molecules).
- **served**: the served model, on the 40 Dravnieks molecules outside its training set.

|        |   recorded |   heldout |   served_outside_training |
|:-------|-----------:|----------:|--------------------------:|
| mean   |      0.23  |     0.309 |                     0.36  |
| median |      0.243 |     0.31  |                     0.386 |

Held-out predictions correlate better with Dravnieks than our recorded labels do for 63 of 87 labels.

Best and worst labels (held-out):

| label       | dravnieks                |   recorded |   heldout |   served_outside_training |
|:------------|:-------------------------|-----------:|----------:|--------------------------:|
| floral      | FLORAL                   |       0.5  |      0.68 |                      0.79 |
| sweet       | SWEET                    |       0.45 |      0.62 |                      0.69 |
| citrus      | FRUITY,CITRUS            |       0.33 |      0.62 |                      0.59 |
| fruity      | FRUITY,OTHER THAN CITRUS |       0.37 |      0.58 |                      0.57 |
| herbal      | HERBAL, GREEN,CUTGRASS   |       0.31 |      0.56 |                      0.67 |
| nutty       | NUTTY, WALNUT ETC.       |       0.44 |      0.53 |                      0.5  |
| camphoreous | CAMPHOR                  |       0.4  |      0.52 |                      0.68 |
| rose        | ROSE                     |       0.22 |      0.52 |                      0.58 |
| vanilla     | VANILLA                  |       0.28 |      0.51 |                      0.58 |
| meaty       | MEATY ( COOKED,GOOD)     |       0.32 |      0.51 |                      0.57 |
| ethereal    | ETHERISH, ANAESTHETIC    |       0.09 |      0.11 |                     -0.12 |
| oily        | OILY, FATTY              |       0.27 |      0.08 |                      0.35 |
| musk        | MUSK                     |       0.26 |      0.07 |                      0.43 |
| popcorn     | POPCORN                  |       0.16 |      0.07 |                      0.11 |
| cognac      | OAK WOOD,COGNAC          |      -0.07 |     -0.01 |                     -0.08 |
| apple       | APPLE, FRUIT             |      -0.06 |     -0.04 |                     -0.15 |
| bitter      | BITTER                   |      -0.02 |     -0.05 |                     -0.36 |
| cheesy      | CHEESY                   |      -0.18 |     -0.11 |                     -0.28 |

Per label: `results/dravnieks_eval.csv`.
