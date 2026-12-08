# 3D shape descriptors (phase 7, step 26)

logreg_desc with extra 3D descriptors averaged over up to 5 conformers. Mean of 3 seeds.

|                                    |   val_roc |   val_pr |   test_roc |   test_pr |
|:-----------------------------------|----------:|---------:|-----------:|----------:|
| ('random', 'base (logreg_desc)')   |    0.8665 |   0.3495 |     0.8711 |    0.3605 |
| ('random', '+ shape')              |    0.8668 |   0.3482 |     0.8699 |    0.3607 |
| ('random', '+ full3d')             |    0.8598 |   0.3384 |     0.8651 |    0.3446 |
| ('scaffold', 'base (logreg_desc)') |    0.8069 |   0.2124 |     0.7715 |    0.1765 |
| ('scaffold', '+ shape')            |    0.8113 |   0.2183 |     0.7768 |    0.1812 |
| ('scaffold', '+ full3d')           |    0.7963 |   0.202  |     0.7698 |    0.1642 |

Chosen on validation: **+ shape** (mean validation ROC 0.8391 vs 0.8367 without).

Test gain of the chosen variant over logreg_desc, per seed:

|                 |   test_roc_gain |   test_pr_gain |
|:----------------|----------------:|---------------:|
| ('random', 0)   |         -0.0018 |        -0.0011 |
| ('random', 1)   |          0.0012 |         0.0025 |
| ('random', 2)   |         -0.0031 |        -0.0006 |
| ('scaffold', 0) |          0.0052 |         0.0054 |
| ('scaffold', 1) |          0.0051 |         0.0053 |
| ('scaffold', 2) |          0.0056 |         0.0035 |
