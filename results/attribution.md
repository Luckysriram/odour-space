# Atom attributions (phase 6, step 21)

Served model (random_s0 ensemble, descriptors clipped). Molecules: random_s0 validation + test (never trained on), containing the group and predicted ≥ 0.26 for the label. Hit = top-scoring atom lies on the group; chance = the group's share of heavy atoms.

|                                                                       |   molecules |   chance |   occlusion |   integrated_gradients |
|:----------------------------------------------------------------------|------------:|---------:|------------:|-----------------------:|
| ('aldehydic', 'aldehyde group')                                       |          33 |     0.27 |        1    |                   0.12 |
| ('alliaceous', 'sulfur atom')                                         |          38 |     0.26 |        0.87 |                   0.11 |
| ('cheesy', 'carboxylic acid')                                         |          15 |     0.35 |        0.6  |                   0    |
| ('fishy', 'amine nitrogen')                                           |          10 |     0.21 |        1    |                   0.4  |
| ('fruity', 'ester group')                                             |         340 |     0.32 |        0.99 |                   0.5  |
| ('nutty', 'aromatic ring nitrogen (pyrazine, pyridine, thiazole...)') |          38 |     0.16 |        0.08 |                   0    |
| ('nutty ', 'whole aromatic ring that contains the nitrogen')          |          38 |     0.6  |        1    |                   0.34 |
| ('phenolic', 'phenol OH')                                             |          24 |     0.2  |        0.25 |                   0    |
| ('phenolic ', 'phenol OH or its ring')                                |          23 |     0.65 |        1    |                   0.09 |
| ('sulfurous', 'sulfur atom')                                          |         114 |     0.17 |        0.86 |                   0.07 |
| ('all', '')                                                           |         612 |     0.27 |        0.87 |                   0.31 |

Integrated gradients can only assign the part of the logit that comes from the molecular graph (logit minus the logit of an all-zero graph with the same descriptors). Median share of the logit that is graph: 25%. The RDKit descriptors include functional-group counts (e.g. thiols, esters), so much of the chemistry reaches the model through them, where integrated gradients on the graph can't see it.

Occlusion deletes each atom (neighbours get hydrogens; aromatic rings are kekulised first) and recomputes everything, descriptors included. Deleting a ring atom also breaks the ring, so ring atoms tend to score high together.

Examples (occlusion; blue raises the label, orange lowers it): `results/attribution_examples.png`.
