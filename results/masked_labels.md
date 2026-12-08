# Unknown instead of 'no' (phase 7, step 25b)

Unknown for Leffingwell-only molecules: amber, bergamot, cedar, celery, clean, clove, cooling, cortex, geranium, hawthorn, hyacinth, lavender, lily, muguet, natural, orangeflower, ozone, powdery, raspberry, sandalwood, soapy, sweaty, vetiver, weedy.

logreg_desc, test set. 'usual' = all test labels as before; 'known only' = test entries that are unknown under the same rule are left out of scoring.

|                                   |   roc_usual |   pr_usual |   roc_known_only |   pr_known_only |   train_entries_masked |
|:----------------------------------|------------:|-----------:|-----------------:|----------------:|-----------------------:|
| ('random', 'all labels')          |      0.8711 |     0.3605 |           0.8703 |          0.3634 |                    0   |
| ('random', 'unknowns left out')   |      0.8704 |     0.3598 |           0.8699 |          0.3633 |                19610.7 |
| ('scaffold', 'all labels')        |      0.7715 |     0.1765 |           0.77   |          0.1774 |                    0   |
| ('scaffold', 'unknowns left out') |      0.7716 |     0.1763 |           0.7702 |          0.1772 |                21634   |

Gain from leaving unknowns out of training, per seed:

|                 |   roc_usual |   pr_usual |   roc_known_only |   pr_known_only |
|:----------------|------------:|-----------:|-----------------:|----------------:|
| ('random', 0)   |     -0.0006 |    -0.0022 |          -0.0002 |         -0.0019 |
| ('random', 1)   |     -0.0009 |    -0.0005 |          -0.0005 |         -0.0006 |
| ('random', 2)   |     -0.0007 |     0.0008 |          -0.0005 |          0.0021 |
| ('scaffold', 0) |      0.0001 |    -0.0002 |           0.0002 |         -0.0002 |
| ('scaffold', 1) |      0.0001 |    -0.0002 |           0.0002 |         -0.0001 |
| ('scaffold', 2) |      0.0001 |    -0.0002 |           0.0002 |         -0.0001 |
