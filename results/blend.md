# Blend weights chosen on validation (phase 7, step 27)

Pooled validation choice: **chemprop 0.1 shape 0.3 chemeleon 0.5 openpom 0.1** (mean validation ROC 0.8589).

Test, mean ± sd of 3 seeds:

|                                                       |   ('test_roc', 'mean') |   ('test_roc', 'std') |   ('test_pr', 'mean') |   ('test_pr', 'std') |
|:------------------------------------------------------|-----------------------:|----------------------:|----------------------:|---------------------:|
| ('random', 'chemprop alone')                          |                 0.8789 |                0.0064 |                0.3606 |               0.0058 |
| ('random', 'shape alone')                             |                 0.8762 |                0.0051 |                0.3586 |               0.0014 |
| ('random', 'chemeleon alone')                         |                 0.8836 |                0.0041 |                0.3716 |               0.0113 |
| ('random', 'openpom alone')                           |                 0.8842 |                0.0068 |                0.3705 |               0.0053 |
| ('random', '50/50 chemprop + openpom (served now)')   |                 0.8874 |                0.0067 |                0.3806 |               0.0071 |
| ('random', 'pooled validation-chosen')                |                 0.8909 |                0.0059 |                0.3865 |               0.0079 |
| ('random', 'per-run validation-chosen')               |                 0.8903 |                0.0059 |                0.3886 |               0.0114 |
| ('scaffold', 'chemprop alone')                        |                 0.7976 |                0.0035 |                0.1882 |               0.0045 |
| ('scaffold', 'shape alone')                           |                 0.7927 |                0.0017 |                0.1892 |               0.0024 |
| ('scaffold', 'chemeleon alone')                       |                 0.7769 |                0.0072 |                0.2061 |               0.0076 |
| ('scaffold', 'openpom alone')                         |                 0.7808 |                0.005  |                0.1925 |               0.0086 |
| ('scaffold', '50/50 chemprop + openpom (served now)') |                 0.7944 |                0.0034 |                0.2062 |               0.0073 |
| ('scaffold', 'pooled validation-chosen')              |                 0.8065 |                0.0036 |                0.2145 |               0.007  |
| ('scaffold', 'per-run validation-chosen')             |                 0.8053 |                0.0007 |                0.212  |               0.0032 |

Pooled-choice gain over the served 50/50, per seed:

|                 |   roc vs 50/50 |   pr vs 50/50 |
|:----------------|---------------:|--------------:|
| ('random', 0)   |         0.0044 |        0.0091 |
| ('random', 1)   |         0.0036 |        0.0046 |
| ('random', 2)   |         0.0026 |        0.0038 |
| ('scaffold', 0) |         0.0137 |        0.0087 |
| ('scaffold', 1) |         0.0137 |        0.0048 |
| ('scaffold', 2) |         0.009  |        0.0114 |

Per-run choices:

| split    |   seed | weights                                          |   test_roc |   test_pr |
|:---------|-------:|:-------------------------------------------------|-----------:|----------:|
| random   |      0 | chemprop=0.2 shape=0.2 chemeleon=0.4 openpom=0.2 |     0.8834 |    0.3938 |
| random   |      1 | chemprop=0.1 shape=0.3 chemeleon=0.4 openpom=0.2 |     0.894  |    0.3755 |
| random   |      2 | shape=0.3 chemeleon=0.3 openpom=0.4              |     0.8934 |    0.3964 |
| scaffold |      0 | shape=0.4 chemeleon=0.6                          |     0.8059 |    0.2141 |
| scaffold |      1 | chemprop=0.1 shape=0.4 chemeleon=0.4 openpom=0.1 |     0.8056 |    0.2083 |
| scaffold |      2 | chemprop=0.2 shape=0.2 chemeleon=0.5 openpom=0.1 |     0.8045 |    0.2136 |
