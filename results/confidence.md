# Confidence (phase 6, step 20)

Tuned Chemprop ensemble (5 members, descriptor inputs clipped to ±5 SD as served), 3 seeds per split. Everything fitted on validation, reported on test.

## A. Calibration (pooled over all molecule × label pairs)

| split    |   seed |      T |   ece_raw |   ece_temp |   nll_raw |   nll_temp |   macro_roc |
|:---------|-------:|-------:|----------:|-----------:|----------:|-----------:|------------:|
| random   |      0 | 1.0250 |    0.0009 |     0.0021 |    0.0964 |     0.0964 |      0.8723 |
| random   |      1 | 1.0240 |    0.0023 |     0.0015 |    0.0970 |     0.0968 |      0.8792 |
| random   |      2 | 1.0160 |    0.0012 |     0.0018 |    0.0930 |     0.0930 |      0.8851 |
| scaffold |      0 | 1.0430 |    0.0075 |     0.0066 |    0.0957 |     0.0955 |      0.8008 |
| scaffold |      1 | 1.0770 |    0.0075 |     0.0061 |    0.0955 |     0.0948 |      0.7983 |
| scaffold |      2 | 1.0310 |    0.0071 |     0.0064 |    0.0955 |     0.0953 |      0.7938 |

Reliability curves: `results/reliability.png`.

## B. Which signal predicts a bad prediction?

Per-molecule quality = average precision of that molecule's true labels among its 138 predictions. Mean over seeds.

|                                               |   spearman_vs_AP |   AP_least_confident_quarter |   AP_most_confident_quarter |
|:----------------------------------------------|-----------------:|-----------------------------:|----------------------------:|
| ('random', 'ensemble_spread')                 |           0.1794 |                       0.494  |                      0.6039 |
| ('random', 'max_tanimoto_to_train')           |           0.143  |                       0.5078 |                      0.6045 |
| ('random', 'max_cosine_to_train_embedding')   |           0.1982 |                       0.4818 |                      0.6101 |
| ('random', 'max_predicted_probability')       |           0.2766 |                       0.4662 |                      0.6288 |
| ('scaffold', 'ensemble_spread')               |           0.1019 |                       0.3715 |                      0.4662 |
| ('scaffold', 'max_tanimoto_to_train')         |          -0.0461 |                       0.4522 |                      0.4179 |
| ('scaffold', 'max_cosine_to_train_embedding') |           0.1593 |                       0.3561 |                      0.4397 |
| ('scaffold', 'max_predicted_probability')     |           0.2821 |                       0.371  |                      0.5374 |

Per-molecule AP by max Tanimoto similarity to the training set:

|                         |        n |     AP |
|:------------------------|---------:|-------:|
| ('random', '0.0–0.3')   |  11.6667 | 0.6351 |
| ('random', '0.3–0.4')   |  30.6667 | 0.5229 |
| ('random', '0.4–0.5')   |  54.6667 | 0.4785 |
| ('random', '0.5–0.7')   | 222.333  | 0.5439 |
| ('random', '0.7–1.0')   | 172.667  | 0.6019 |
| ('scaffold', '0.0–0.3') | 168.333  | 0.4425 |
| ('scaffold', '0.3–0.4') | 126.667  | 0.4072 |
| ('scaffold', '0.4–0.5') |  74      | 0.3812 |
| ('scaffold', '0.5–0.7') |  88      | 0.429  |
| ('scaffold', '0.7–1.0') |  35      | 0.3974 |

## C. Turning probabilities into yes/no

|                                        |   threshold |   macro_F1 |   micro_F1 |   labels_per_mol |
|:---------------------------------------|------------:|-----------:|-----------:|-----------------:|
| ('random', 'fixed 0.5')                |      nan    |     0.1492 |     0.353  |           1.7764 |
| ('random', 'global (val-chosen)')      |        0.26 |     0.2949 |     0.477  |           5.0833 |
| ('random', 'per label (val-chosen)')   |      nan    |     0.3238 |     0.4231 |           7.2825 |
| ('scaffold', 'fixed 0.5')              |      nan    |     0.066  |     0.2566 |           1.3103 |
| ('scaffold', 'global (val-chosen)')    |        0.24 |     0.1329 |     0.3425 |           4.6463 |
| ('scaffold', 'per label (val-chosen)') |      nan    |     0.1691 |     0.291  |           7.2486 |

## D. Calibration by novelty (both splits, all seeds pooled)

Confident predictions = probability ≥ 0.5. 'Observed' = how often the label is really there.

| level                      |   tanimoto_from |   tanimoto_to |   molecules |   scaffold_share |   confident_predictions |   mean_predicted |   observed |    ece |
|:---------------------------|----------------:|--------------:|------------:|-----------------:|------------------------:|-----------------:|-----------:|-------:|
| unlike the training data   |             0   |           0.5 |        1398 |             0.79 |                    1618 |            0.65  |      0.528 | 0.0062 |
| somewhat similar           |             0.5 |           0.7 |         931 |             0.28 |                    1650 |            0.663 |      0.604 | 0.0022 |
| close to the training data |             0.7 |           1   |         623 |             0.17 |                    1288 |            0.677 |      0.7   | 0.0023 |
