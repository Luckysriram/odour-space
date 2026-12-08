# Atom attributions (phase 6, step 21)

Served model (CombinedPredictor; integrated gradients on its Chemprop half). Molecules: random_s0 validation + test (never trained on), containing the group and predicted ≥ 0.22 for the label. Hit = top-scoring atom lies on the group; chance = the group's share of heavy atoms.

|                                                                       |   molecules |   chance |   occlusion |   integrated_gradients |
|:----------------------------------------------------------------------|------------:|---------:|------------:|-----------------------:|
| ('aldehydic', 'aldehyde group')                                       |          33 |     0.27 |        1    |                   0.12 |
| ('alliaceous', 'sulfur atom')                                         |          44 |     0.26 |        0.77 |                   0.09 |
| ('cheesy', 'carboxylic acid')                                         |          11 |     0.37 |        0.73 |                   0    |
| ('fishy', 'amine nitrogen')                                           |          11 |     0.2  |        1    |                   0.36 |
| ('fruity', 'ester group')                                             |         342 |     0.32 |        1    |                   0.5  |
| ('nutty', 'aromatic ring nitrogen (pyrazine, pyridine, thiazole...)') |          42 |     0.16 |        0.02 |                   0    |
| ('nutty ', 'whole aromatic ring that contains the nitrogen')          |          41 |     0.6  |        1    |                   0.32 |
| ('phenolic', 'phenol OH')                                             |          25 |     0.2  |        0.08 |                   0    |
| ('phenolic ', 'phenol OH or its ring')                                |          24 |     0.65 |        1    |                   0.08 |
| ('sulfurous', 'sulfur atom')                                          |         114 |     0.17 |        0.89 |                   0.07 |
| ('all', '')                                                           |         622 |     0.27 |        0.85 |                   0.31 |

Integrated gradients can only assign the part of the logit that comes from the molecular graph (logit minus the logit of an all-zero graph with the same descriptors). Median share of the logit that is graph: 25%. The RDKit descriptors include functional-group counts (e.g. thiols, esters), so much of the chemistry reaches the model through them, where integrated gradients on the graph can't see it.

Occlusion deletes each atom (neighbours get hydrogens; aromatic rings are kekulised first) and recomputes everything, descriptors included. Deleting a ring atom also breaks the ring, so ring atoms tend to score high together.

Examples (occlusion; blue raises the label, orange lowers it): `results/attribution_examples.png`.
