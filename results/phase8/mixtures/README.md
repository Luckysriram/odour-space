# Step 34 • Predicting odour mixtures

**Keep the equal-weight average as the descriptor-ranking baseline.** The full pair model improves the chance of naming one recorded note, but most of that gain also appears when a linear model sees only the average. There is little evidence here that the interaction terms justify a new production predictor.

## Which pairs fit a particular descriptor?

The [Sisson et al. source dataset](https://github.com/odor-pair/odor-pair/tree/6e2b4967eaeb7a9fd268a86e9c6e3ad3a704b12a/dataset) contains GoodScents recommendations. These are catalog labels. They do not establish what a human would smell at a given concentration. The [Pyrfume extract](https://github.com/pyrfume/pyrfume-data/tree/8054ea98ed675005ec10e67359902f500e4911b0/sisson_2024) had just 28 rows, so this analysis uses the authors' full.json.

| Method | Macro average precision | Macro ROC-AUC | Top descriptor recorded |
|---|---:|---:|---:|
| Equal mean of component profiles | **0.1843** | **0.8920** | 48.42% |
| Ridge using only that mean | 0.1423 | 0.7281 | 58.49% |
| Ridge using mean, absolute difference and product | 0.1416 | 0.7163 | **58.68%** |
| Per-label ridge using the same three features for that label only | 0.1347 | 0.7112 | 56.66% |

Macro scores give every descriptor equal weight. Top descriptor accuracy asks whether the single highest ranked label appears among a pair's recorded notes. It rewards common notes more strongly. Ridge outputs are ranking scores, not calibrated probabilities.

- **67 of 78** descriptors have higher average precision under simple averaging than under full pair ridge. Restricting to the 61 labels with at least 100 positives gives 0.227 versus 0.181. The rarest label has only two positives.
- Full pair ridge improves fruity from 0.684 to 0.715 AP and floral from 0.716 to 0.728. Woody drops from 0.512 to 0.465. [All label results](descriptors.csv).
- Of 166,814 source rows, 153,399 distinct unordered pairs remained after removing invalid structures, stripping stereochemistry, keeping the largest fragment, excluding self-pairs and merging repeated label sets by union. **151,022 pairs of 2,709 structures** retained at least one exact match to the predictor vocabulary. Scoring is conditional on this inclusion rule. Zeros indicate missing annotations, which may include unrecorded positives.
- All learned descriptor models use fixed ridge penalty 10 with unpenalized intercept. The per-label model and the frequent-label subset are exploratory checks added after the first run. No hyperparameter search was performed.

## What did human assessors rate?

### Binary mixtures

[Pyrfume Ma 2021](https://github.com/pyrfume/pyrfume-data/tree/8054ea98ed675005ec10e67359902f500e4911b0/ma_2021) provides intensity and pleasantness ratings. We averaged 6,660 rows from 222 trials into **198 distinct CID pairs** before splitting. All repeats stay together. Geraniol and nerol have the same flattened structure, giving 71 split identities for 72 ingredients.

| Inputs and method | Intensity MAE | Intensity Spearman | Pleasantness MAE | Pleasantness Spearman |
|---|---:|---:|---:|---:|
| Measured component ratings, averaged | 0.700 | 0.702 | 0.342 | 0.897 |
| Measured averages, calibrated by ridge | **0.270** | 0.687 | 0.337 | 0.888 |
| Measured component ratings, pair ridge | 0.275 | 0.673 | **0.333** | 0.894 |
| Predicted profiles, mean ridge | 0.421 | -0.094 | 0.742 | 0.300 |
| Predicted profiles, pair ridge | 0.426 | -0.037 | 0.735 | 0.364 |

Errors use the original 0–10 rating scale. Rows 1–3 require the measured component scores from the same experiment, so they cannot be used for arbitrary SMILES. Only IA, IB, PA and PB enter these predictors. Ratings of components within a mixture are excluded. Calibrating the two measured averages jointly reduces intensity error substantially. The additional pair terms give little further benefit. With only predicted profiles, the intensity ranking is unreliable.

### Similarity of larger mixtures

[Pyrfume Snitz 2013](https://github.com/pyrfume/pyrfume-data/tree/8054ea98ed675005ec10e67359902f500e4911b0/snitz_2013) supplies similarity ratings. We excluded comparisons of two single molecules and comparisons of identical sorted compositions, then averaged repeated unordered comparisons. **235 comparisons** remained with up to 43 components per stimulus.

| Method | MAE on 0–100 scale | Spearman |
|---|---:|---:|
| Cosine of averaged profiles times 100 | 41.57 | 0.306 |
| Calibrated cosine | 10.93 | 0.162 |
| Mixture sizes and ingredient overlap alone | **9.39** | 0.474 |
| Sizes, overlap, cosine and profile distance | 9.49 | **0.476** |

Raw cosine is a similarity score on a different scale. The calibrated comparison is more informative for absolute error. Adding profile features to log component counts and ingredient Jaccard overlap did not improve MAE. The rank correlation difference of 0.002 is small relative to split variation (SD about 0.044). This task holds out whole stimuli. Ingredients can recur in different stimuli.

## Evaluation protocol and scope

Each endpoint is assigned to one of five balanced groups by shuffled identity. For each unordered pair of groups, train only on pairs involving neither group, then predict the corresponding test block. This covers every pair once per seed. For the binary tasks both ingredients are unseen by the fitted mixture model. This does **not** make them unseen by the frozen single-molecule networks. GoodScents is also a source for those networks. The catalog benchmark is therefore not independent panel validation.

We used cached float16 single-molecule predictions from api/search_assets.npz with the catalog order in api/chemprop_assets.npz. Eight absent structures were scored with the verified ONNX export. Each component has equal weight because no consistent perceptual mixing ratios are available. The experiment does not model evaporation, dose, solvents or concentration-dependent interactions.

Descriptor scores use seed 34. Human-panel tables report means over seeds 34–43. These are repeated partitions of the same observations, not independent samples. The fixed penalties are 1 for measured mean calibration, 10 for other Ma models, 0.01 for Snitz cosine calibration and 0.1 for other Snitz models. [Individual splits](panel_splits.csv) · [Seed 34 metrics](metrics.json) · [Pinned sources and hashes](inputs.json).

## Reproduction

From the project root in the existing research environment run

```bash
python src/mixtures.py
python -m pytest tests -q
```

The first run downloads five CSV/JSON inputs into the ignored data/external/mixtures folder and verifies SHA-256 hashes. If the ONNX file exists, install the ONNX runtime requirements. Without that file the script uses the shipped PyTorch blend for missing profiles. Use the same backend and RDKit version for exact reproduction. No GPU is required. No mixture labels, trained weights or changes to the serving API are needed for the live demo.
