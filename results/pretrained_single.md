# Pretrained foundation model, single model (phase 6, step 24b)

|                                                                          |   seeds |    roc |   roc_sd |     pr |
|:-------------------------------------------------------------------------|--------:|-------:|---------:|-------:|
| ('random', 'Chemprop tuned + descriptors, one member (mean of 5)')       |       3 | 0.877  |   0.0062 | 0.3567 |
| ('random', 'CheMeleon fine-tuned, one model')                            |       1 | 0.872  | nan      | 0.3631 |
| ('random', 'logreg_desc (baseline)')                                     |       3 | 0.8711 |   0.0059 | 0.3605 |
| ('random', 'Chemprop tuned + descriptors, 5-member ensemble, clipped')   |       3 | 0.8789 |   0.0064 | 0.3606 |
| ('scaffold', 'Chemprop tuned + descriptors, one member (mean of 5)')     |       3 | 0.794  |   0.0035 | 0.1851 |
| ('scaffold', 'CheMeleon fine-tuned, one model')                          |       1 | 0.779  | nan      | 0.2081 |
| ('scaffold', 'logreg_desc (baseline)')                                   |       3 | 0.7715 |   0.0023 | 0.1765 |
| ('scaffold', 'Chemprop tuned + descriptors, 5-member ensemble, clipped') |       3 | 0.7976 |   0.0035 | 0.1882 |
