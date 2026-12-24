# How much to trust a prediction

For vanillin, Chemprop and Chemprop with shape descriptors rank **vanilla** first. CheMeleon and OpenPOM rank **sweet** first. Both descriptors can apply to a molecule. The split tells you to examine more than the first result.

## Reading the response

The demo and single-molecule CLI use the same `confidence` object as `POST /predict`.

| Field | Interpretation |
| --- | --- |
| `summary` | Plain-language guidance combining training similarity, votes and the leading probability. |
| `in_training` | The model’s cleaned SMILES occurs in the training split. A prediction for a training example is not an independent test. |
| `neighbours` | Up to three other training structures, ranked by Tanimoto similarity of radius-2, 2,048-bit Morgan fingerprints. |
| `agreement` | The blend’s leading label, the number of ensembles ranking it first and each ensemble’s first choice. This field is null for other predictors. |
| `note` | Historical performance of blend predictions at or above 50% in the relevant [similarity bin](../confidence_blend.md). |

The maximum similarity includes the query itself when present. A fingerprint score of 1 alone cannot establish training membership. The existing novelty bins use boundaries of 0.5 and 0.7. A close match can still smell different, and even unanimous votes warrant caution for an unfamiliar structure or a low leading probability.

Each ensemble contributes one vote for its highest-scoring descriptor. The prediction still uses the original weights and calibration. A descriptor that ranks second across several ensembles can lead the weighted blend with zero first-place votes. The vote count measures agreement on rank only. It cannot show how far apart the scores are or give the chance that a particular prediction is correct.

## Held-out check

Run `python -m src.evaluate_uncertainty` from the repository root with the four model bundles installed. The [evaluation](../../src/evaluate_uncertainty.py) checks that the 492 random_s0 test molecules are outside training. It counts a match when the blend’s top descriptor appears among the molecule’s recorded labels.

| Votes for the leading descriptor | Recorded matches | Match rate |
| ---: | ---: | ---: |
| 0 | 4 / 8 | 50.0% |
| 1 | 18 / 36 | 50.0% |
| 2 | 53 / 81 | 65.4% |
| 3 | 66 / 100 | 66.0% |
| 4 | 211 / 267 | 79.0% |

Unanimous predictions matched more often than the remaining predictions combined (141/225, 62.7%). The groups differ in size and the models share training data. These results describe one test split, and recorded labels can be incomplete.

The [recomputed scores](uncertainty.json) match the [step 32 PyTorch reference](onnx.json) at full precision. Macro ROC-AUC was 0.886095 and macro average precision was 0.394245. Both runs used batches of 16.
