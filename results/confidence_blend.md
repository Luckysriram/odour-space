# Served four-model blend (phase 7, step 27)

Weights (chosen on validation, results/blend.md): {'chemprop': 0.1, 'shape': 0.3, 'chemeleon': 0.5, 'openpom': 0.1}. Served blend on random_s0 test: ROC-AUC 0.8861, PR-AUC 0.3947.

Parts alone on random_s0 test (ROC, PR): chemprop 0.8723 / 0.3585, shape 0.8725 / 0.3563, chemeleon 0.8785 / 0.3762, openpom 0.8820 / 0.3817.

Platt map on validation: a = 1.241, b = 0.143; mean probability 0.047 -> 0.037 (label rate 0.036); ECE 0.0115 -> 0.0019.

API vs offline, max difference per part: chemprop 1.8e-07, shape 1.4e-07, chemeleon 2.5e-04, openpom 1.2e-07, blend 1.5e-04 (CheMeleon stored in float16).

'Likely' threshold (validation F1): 0.24.

Confident predictions (≥ 0.5) by max Tanimoto to the training set, test sets of all 6 split/seeds pooled:

| level                      |   tanimoto_from |   tanimoto_to |   molecules |   scaffold_share |   confident_predictions |   mean_predicted |   observed |    ece |
|:---------------------------|----------------:|--------------:|------------:|-----------------:|------------------------:|-----------------:|-----------:|-------:|
| unlike the training data   |             0   |           0.5 |        1398 |             0.79 |                    1798 |            0.673 |      0.524 | 0.0048 |
| somewhat similar           |             0.5 |           0.7 |         931 |             0.28 |                    1896 |            0.709 |      0.624 | 0.0025 |
| close to the training data |             0.7 |           1   |         623 |             0.17 |                    1558 |            0.719 |      0.7   | 0.0024 |
