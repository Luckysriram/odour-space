# Phase 8 evaluation

## Five-fold scaffold benchmark v1

The fixed radius-2 Morgan logistic regression reached **0.773 macro ROC-AUC and 0.190 macro average precision**. These are unweighted means over five folds. The previous scaffold test sets shared 480 of 492 molecules pairwise. This benchmark tests each of 2,728 ring-containing molecules once. It does not measure generalization to acyclic molecules.

| Test fold | Train | Validation | Test | Labels scored | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3,666 | 492 | 761 | 134 | 0.744 | 0.179 |
| 1 | 3,935 | 492 | 492 | 130 | 0.766 | 0.198 |
| 2 | 3,936 | 491 | 492 | 132 | 0.795 | 0.205 |
| 3 | 3,936 | 492 | 491 | 133 | 0.782 | 0.180 |
| 4 | 3,666 | 761 | 492 | 136 | 0.776 | 0.188 |

[Fold assignments](folds.csv) use whole Murcko scaffolds, largest first into the least populated fold, with seeded tie breaking. Fold -1 contains all 2,191 acyclic molecules and stays in training. For test fold i, validation uses (i + 1) modulo 5. Fold 0 contains one scaffold, benzene. Its size and smaller training set complicate comparisons. Fold SD measures variation across these particular groups. Training sets overlap.

[Baseline results](baseline.csv) omit constant targets per fold. The secondary scoring rule from Phase 7 excludes 24,871 possible missing annotations across the catalog while retaining recorded positives. Masking changes mean ROC to 0.772 and average precision to 0.192. It affects evaluation only. Remaining zeros can still mean unrecorded descriptors. [Baseline calibration](baseline_calibration.csv) pools masked out-of-fold predictions.

A [two-model experiment](morgan_blend.csv) selected weights for radius-2 and radius-3 Morgan models separately on each validation fold, maximizing macro ROC on a 0.1 grid. It reached 0.7733 ROC and 0.1919 average precision. The gain over radius 2 alone is small. Both use log-transformed counts, 2,048 bits and C=0.1.

The four neural ensembles have **not** been retrained on these folds. Old checkpoints can contain training examples from the new test folds. Never use them to claim v1 test performance.

## Shipped blend audit on earlier data

[Calibration by label](blend_calibration.csv) uses fresh inference on the 492 historical random seed 0 test molecules. Ten equal-width probability bins give a mean per-label expected calibration error of 0.0122 and mean Brier score of 0.0247. The historical pooled ECE combines labels, allowing opposite errors to cancel. Green averages 34.3% predicted versus 28.3% recorded, with ECE 0.079. Fruity has ECE 0.077. Twenty-one descriptors have fewer than five positives. Interpret those estimates cautiously. [Masked sensitivity analysis](blend_calibration_masked.csv) gives mean ECE 0.0126. Pooled model selection previously exposed some test identities through other validation sets, so this is a diagnostic.

[Dravnieks results](panel.csv) use the shipped blend on 40 higher-concentration molecules outside its training set. Mean Spearman correlation over 87 mapped labels is **0.368** with a 95% percentile interval **0.306–0.413**. We resampled molecules jointly across labels 2,000 times with seed 8, recomputing ranks and excluding constant columns in each replicate. This quantifies molecule sampling uncertainty conditional on this model, mapping and panel. It does not account for rater variability or model selection. The previous report used an earlier deployment. These samples are insufficient to infer superiority over recorded labels on a different cohort.

## External reserve

The [Keller manifest](keller_reserve.json) freezes a descriptor mapping and a checksum of sorted, flattened SMILES outside both the full catalog and the Dravnieks panel. Only **eight** unique molecules qualify. Descriptor ratings were left unscored. Earlier perception work used Keller data, so this is a small descriptor-specific reserve. A larger independent cohort is still needed for a final benchmark.

## Reproduce from the project root

Use the shipped assets and the API plus research dependencies. The local run used Python 3.11, RDKit 2026.09.2, scikit-learn 1.9.1, Chemprop 2.3.1 and CPU PyTorch 2.8.0. The shipped perception artifact requires compatible scikit-learn. Phase 8 uses the catalog labels in api/chemprop_assets.npz and [Pyrfume data](https://github.com/pyrfume/pyrfume-data) under the respective source terms. Raw CSV files stay under the ignored data/external directory.

```sh
python src/phase8_inputs.py
python src/phase8.py
python src/phase8_reserve.py
python src/phase8_panel.py
python -m pytest -q
```

The first script verifies the [input checksums](inputs.json). The second writes data/splits/phase8 and checks the frozen assignment before fitting. The reserve script refuses cohort or protocol changes. The panel script requires the full blend. To train fresh Chemprop members, use a unique NAME, SPLITDIR=data/splits/phase8 and VAL_PREDS=1 with src/chemprop_members.sh scaffold for fold IDs 0 through 4. Fit weights and calibration separately inside each fold. Keep earlier checkpoints and predictions separate.
