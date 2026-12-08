# Confidence numbers for the served 50/50 average (phase 6, step 24)

Served average on random_s0 test: ROC-AUC 0.8839, PR-AUC 0.3915; its OpenPOM half alone 0.8820 / 0.3817.

Platt calibration fitted on random_s0 validation: a = 1.685, b = -0.135. On random_s0 test, mean probability 0.088 -> 0.037 (label rate 0.036); ECE 0.0521 -> 0.0026. ROC/PR unchanged (asserted).

'Likely' threshold (chosen on random_s0 validation, F1 over all labels): 0.22.

Confident predictions (≥ 0.5) by max Tanimoto to the training set, test sets of all 6 split/seeds pooled:

| level                      |   tanimoto_from |   tanimoto_to |   molecules |   scaffold_share |   confident_predictions |   mean_predicted |   observed |    ece |
|:---------------------------|----------------:|--------------:|------------:|-----------------:|------------------------:|-----------------:|-----------:|-------:|
| unlike the training data   |             0   |           0.5 |        1398 |             0.79 |                    1942 |            0.677 |      0.527 | 0.0051 |
| somewhat similar           |             0.5 |           0.7 |         931 |             0.28 |                    1971 |            0.71  |      0.611 | 0.0027 |
| close to the training data |             0.7 |           1   |         623 |             0.17 |                    1636 |            0.721 |      0.692 | 0.0016 |
