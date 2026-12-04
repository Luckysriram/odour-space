# Label cleanup (phase 6, step 19)

Logistic regression on Morgan counts + RDKit descriptors (`logreg_desc`), 3 seeds per split, test set. Taxonomy: `data/label_taxonomy.csv` (138 labels → 20 odour families plus 'general').

## A. Are apparent synonyms used interchangeably?

| a        | b          |   n_a |   n_b |   both |   jaccard |   P(b|a) |   P(a|b) |
|:---------|:-----------|------:|------:|-------:|----------:|---------:|---------:|
| lily     | muguet     |    71 |    56 |     25 |      0.25 |     0.35 |     0.45 |
| cocoa    | chocolate  |   117 |    68 |     27 |      0.17 |     0.23 |     0.4  |
| garlic   | onion      |   120 |   177 |     91 |      0.44 |     0.76 |     0.51 |
| garlic   | alliaceous |   120 |   126 |     63 |      0.34 |     0.52 |     0.5  |
| onion    | alliaceous |   177 |   126 |     69 |      0.29 |     0.39 |     0.55 |
| cognac   | brandy     |   112 |    42 |     14 |      0.1  |     0.12 |     0.33 |
| dairy    | milky      |   123 |    87 |     34 |      0.19 |     0.28 |     0.39 |
| creamy   | milky      |   189 |    87 |     35 |      0.15 |     0.19 |     0.4  |
| meaty    | beefy      |   299 |    43 |     38 |      0.12 |     0.13 |     0.88 |
| orris    | violet     |    59 |    66 |     13 |      0.12 |     0.22 |     0.2  |
| mint     | cooling    |   226 |    81 |     50 |      0.19 |     0.22 |     0.62 |
| lactonic | coconut    |    67 |    91 |     25 |      0.19 |     0.37 |     0.27 |
| fresh    | clean      |   533 |    97 |     47 |      0.08 |     0.09 |     0.48 |
| ethereal | solvent    |   287 |    59 |     25 |      0.08 |     0.09 |     0.42 |

## B. Consistency fixes

Rules: odorless is removed when a molecule also has a smell; a child word gets its family's parent word (e.g. banana → fruity) where the training data already has the parent on ≥80% of that child's molecules.

Changes per split: {"random_s0": {"parent_added": 198, "odorless_removed": 5, "rules": 25}, "random_s1": {"parent_added": 189, "odorless_removed": 5, "rules": 25}, "random_s2": {"parent_added": 226, "odorless_removed": 6, "rules": 28}, "scaffold_s0": {"parent_added": 313, "odorless_removed": 6, "rules": 30}, "scaffold_s1": {"parent_added": 313, "odorless_removed": 6, "rules": 30}, "scaffold_s2": {"parent_added": 313, "odorless_removed": 6, "rules": 30}}

|                                    |   ('roc', 'mean') |   ('roc', 'std') |   ('pr', 'mean') |   ('pr', 'std') |
|:-----------------------------------|------------------:|-----------------:|-----------------:|----------------:|
| ('random', 'cleaned', 'cleaned')   |             0.871 |            0.006 |            0.361 |           0.01  |
| ('random', 'cleaned', 'raw')       |             0.871 |            0.006 |            0.361 |           0.01  |
| ('random', 'raw', 'cleaned')       |             0.871 |            0.006 |            0.361 |           0.01  |
| ('random', 'raw', 'raw')           |             0.871 |            0.006 |            0.36  |           0.01  |
| ('scaffold', 'cleaned', 'cleaned') |             0.772 |            0.002 |            0.179 |           0.001 |
| ('scaffold', 'cleaned', 'raw')     |             0.772 |            0.002 |            0.176 |           0.001 |
| ('scaffold', 'raw', 'cleaned')     |             0.772 |            0.002 |            0.179 |           0.001 |
| ('scaffold', 'raw', 'raw')         |             0.772 |            0.002 |            0.177 |           0.001 |

Gain from training on cleaned labels, scored on untouched test labels (per seed):

|                 |   roc_gain |   pr_gain |
|:----------------|-----------:|----------:|
| ('random', 0)   |    -0.0001 |    0.0002 |
| ('random', 1)   |     0      |    0.0002 |
| ('random', 2)   |     0      |   -0.0002 |
| ('scaffold', 0) |     0.0001 |   -0.0003 |
| ('scaffold', 1) |     0.0001 |   -0.0003 |
| ('scaffold', 2) |     0.0001 |   -0.0003 |

## C. Odour families

Molecules per family: fruity 2171, sweet 1732, green 1486, floral 1329, fatty 1116, herbal 920, nutty_roasted 798, earthy_vegetable 786, woody 720, chemical 703, alcoholic 633, spicy 555, dairy 554, sulfurous 536, balsamic 505, citrus 491, meaty 472, minty 326, animal 260, odorless 155

|                                                         |   ('roc', 'mean') |   ('roc', 'std') |   ('pr', 'mean') |   ('pr', 'std') |
|:--------------------------------------------------------|------------------:|-----------------:|-----------------:|----------------:|
| ('random', 'chemprop_tuned: max of fine predictions')   |             0.848 |            0.001 |            0.6   |           0.009 |
| ('random', 'logreg_desc: direct family model')          |             0.849 |            0.004 |            0.603 |           0.016 |
| ('random', 'logreg_desc: fine labels (reference)')      |             0.871 |            0.006 |            0.36  |           0.01  |
| ('random', 'logreg_desc: max of fine predictions')      |             0.848 |            0.002 |            0.599 |           0.012 |
| ('scaffold', 'chemprop_tuned: max of fine predictions') |             0.76  |            0.005 |            0.393 |           0.002 |
| ('scaffold', 'logreg_desc: direct family model')        |             0.763 |            0.002 |            0.397 |           0.003 |
| ('scaffold', 'logreg_desc: fine labels (reference)')    |             0.772 |            0.002 |            0.177 |           0.001 |
| ('scaffold', 'logreg_desc: max of fine predictions')    |             0.76  |            0.002 |            0.398 |           0.003 |
