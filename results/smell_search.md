# Smell search and substitutes (phase 6, steps 22–23)

Served model's predicted profiles (`api/search_assets.npz`). Evaluated on the 984 molecules it never trained on (random_s0 val + test).

## 22. Search by smell

Rank the unseen molecules by the joint predicted probability of the query; precision@10 = share of the top 10 whose recorded labels satisfy the query.

| query type   |   queries |   precision_at_10 |   base_rate |   median_matches |
|:-------------|----------:|------------------:|------------:|-----------------:|
| one label    |       137 |             0.449 |       0.036 |               18 |
| two labels   |       758 |             0.228 |       0.012 |                8 |
| A but not B  |       589 |             0.485 |       0.072 |               30 |

Largest multi-label queries:

| query type   | query             |   p@10 |   base rate |   matches |
|:-------------|:------------------|-------:|------------:|----------:|
| A but not B  | fruity − hay      |    0.9 |        0.4  |       394 |
| A but not B  | fruity − savory   |    0.9 |        0.4  |       393 |
| A but not B  | fruity − lemon    |    0.9 |        0.4  |       391 |
| A but not B  | fruity − phenolic |    0.9 |        0.4  |       390 |
| A but not B  | fruity − roasted  |    0.9 |        0.4  |       389 |
| A but not B  | fruity − leafy    |    1   |        0.39 |       387 |
| A but not B  | fruity − musty    |    0.9 |        0.39 |       386 |
| A but not B  | fruity − meaty    |    0.9 |        0.39 |       386 |

## 23. Substitutes: similar smell, different structure

Each unseen molecule is a query; candidates are training molecules under a Tanimoto cap to it (median candidates per query: Tanimoto < 0.4 3924, Tanimoto < 0.25 3823, no structure cap 3935). Score = mean label Jaccard between the query's recorded labels and the top 5 candidates'.

| ranking                                                      |   label Jaccard, top 5, Tanimoto < 0.4 |   label Jaccard, top 5, Tanimoto < 0.25 |   label Jaccard, top 5, no structure cap |
|:-------------------------------------------------------------|---------------------------------------:|----------------------------------------:|-----------------------------------------:|
| predicted profile (cosine)                                   |                                  0.221 |                                   0.202 |                                    0.246 |
| predicted profile, rare labels weighted (IDF cosine)         |                                  0.221 |                                   0.199 |                                    0.246 |
| query prediction vs candidate's recorded labels (IDF cosine) |                                  0.294 |                                   0.282 |                                    0.301 |
| learned embedding (cosine)                                   |                                  0.203 |                                   0.171 |                                    0.239 |
| most similar structure (Tanimoto)                            |                                  0.152 |                                   0.109 |                                    0.208 |
| random                                                       |                                  0.061 |                                   0.058 |                                    0.059 |

Macrocyclic musks among the unseen molecules (12), top 10 substitutes by 'query prediction vs candidate's recorded labels (IDF cosine)':

| query                    |   musks in top 10 |   non-macrocyclic musks in top 10 |
|:-------------------------|------------------:|----------------------------------:|
| O=C1CCCCCCCCCCCCCCCO1    |                10 |                                 7 |
| CC1CCCCCCCCCCCCC(=O)C1   |                10 |                                 8 |
| O=C1CCCCCCCCCCCCCCO1     |                10 |                                 7 |
| CC1CCCCCCCCCCCCC(=O)O1   |                10 |                                 6 |
| O=C1CCCCCCCCCOCCCCCO1    |                10 |                                 7 |
| O=C1CCCCCCCCCCC(=O)OCCO1 |                10 |                                 9 |
| O=C1CCCCCCCCCCCCCCCC1    |                10 |                                 7 |
| O=C1CCCC=CCCCCCCCCCC1    |                10 |                                 8 |
| C1=CC2COCC2CCCCCCCC1     |                 8 |                                 5 |
| CC(CO)C1CCCCCCCCCCC1     |                10 |                                 8 |
| CC1CC=CCCCCCCCCCC(=O)C1  |                10 |                                 7 |
| O=C1C=CCCCCCCCCCCCCO1    |                10 |                                 6 |
