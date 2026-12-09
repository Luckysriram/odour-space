# Atom attributions (phase 6, step 21)

Served model (BlendPredictor; integrated gradients on its Chemprop half). Molecules: random_s0 validation + test (never trained on), containing the group and predicted ≥ 0.24 for the label. Hit = top-scoring atom lies on the group; chance = the group's share of heavy atoms.

|                                                                       |   molecules |   chance |   occlusion |   integrated_gradients |
|:----------------------------------------------------------------------|------------:|---------:|------------:|-----------------------:|
| ('aldehydic', 'aldehyde group')                                       |          29 |     0.27 |        0.93 |                   0.14 |
| ('alliaceous', 'sulfur atom')                                         |          48 |     0.25 |        0.79 |                   0.08 |
| ('cheesy', 'carboxylic acid')                                         |          16 |     0.36 |        0.44 |                   0    |
| ('fishy', 'amine nitrogen')                                           |          11 |     0.2  |        0.73 |                   0.36 |
| ('fruity', 'ester group')                                             |         330 |     0.33 |        0.99 |                   0.51 |
| ('nutty', 'aromatic ring nitrogen (pyrazine, pyridine, thiazole...)') |          36 |     0.16 |        0.08 |                   0    |
| ('nutty ', 'whole aromatic ring that contains the nitrogen')          |          36 |     0.59 |        1    |                   0.33 |
| ('phenolic', 'phenol OH')                                             |          25 |     0.2  |        0.2  |                   0    |
| ('phenolic ', 'phenol OH or its ring')                                |          24 |     0.65 |        1    |                   0.08 |
| ('sulfurous', 'sulfur atom')                                          |         115 |     0.17 |        0.9  |                   0.07 |
| ('all', '')                                                           |         610 |     0.27 |        0.85 |                   0.31 |

Integrated gradients can only assign the part of the logit that comes from the molecular graph (logit minus the logit of an all-zero graph with the same descriptors). Median share of the logit that is graph: 25%. The RDKit descriptors include functional-group counts (e.g. thiols, esters), so much of the chemistry reaches the model through them, where integrated gradients on the graph can't see it.

Occlusion deletes each atom (neighbours get hydrogens; aromatic rings are kekulised first) and recomputes everything, descriptors included. Deleting a ring atom also breaks the ring, so ring atoms tend to score high together.

Examples (occlusion; blue raises the label, orange lowers it): `results/attribution_examples.png`.
