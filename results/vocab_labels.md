# Which source describes what (phase 7, step 25a)

Molecules by source:

|                       |    0 |
|:----------------------|-----:|
| molecules             | 4919 |
| GS only               | 1528 |
| LF only               | 1037 |
| both                  | 2354 |
| neither (not matched) |    0 |

Words missing from GoodScents' raw vocabulary: black_currant, fruit_skin

Words missing from Leffingwell's vocabulary: amber, bergamot, bitter, cedar, celery, clean, clove, cooked, cooling, cortex, fruit_skin, gassy, geranium, hawthorn, hyacinth, juicy, lactonic, lavender, lily, muguet, natural, orangeflower, ozone, powdery, raspberry, sandalwood, soapy, sweaty, terpenic, vetiver, weedy

Labels that appear on molecules from a source whose vocabulary lacks the word (would mean the mapping isn't by exact word):

| label         | gs_vocab   |   gs_token_count | lf_vocab   |   pos_gs_only |   pos_lf_only |   pos_both |   pos_neither |
|:--------------|:-----------|-----------------:|:-----------|--------------:|--------------:|-----------:|--------------:|
| amber         | True       |               85 | False      |            72 |             2 |         27 |             0 |
| bitter        | True       |               15 | False      |            11 |            13 |         40 |             0 |
| black_currant | False      |                0 | True       |            13 |             6 |         24 |             0 |
| celery        | True       |               38 | False      |            13 |             1 |         28 |             0 |
| clove         | True       |               31 | False      |             5 |             1 |         28 |             0 |
| cooked        | True       |               46 | False      |            18 |            13 |         56 |             0 |
| cooling       | True       |               76 | False      |            23 |             1 |         57 |             0 |
| fruit_skin    | False      |                0 | False      |             5 |             4 |         43 |             0 |
| gassy         | True       |               12 | False      |             1 |            14 |         20 |             0 |
| geranium      | True       |               56 | False      |            22 |             2 |         37 |             0 |
| juicy         | True       |               34 | False      |             4 |             6 |         41 |             0 |
| lactonic      | True       |               48 | False      |            13 |            13 |         41 |             0 |
| lily          | True       |               44 | False      |            32 |             1 |         38 |             0 |
| natural       | True       |               68 | False      |            36 |             2 |         39 |             0 |
| ozone         | True       |               37 | False      |            22 |             1 |         16 |             0 |
| raspberry     | True       |               37 | False      |            13 |             1 |         29 |             0 |
| soapy         | True       |               50 | False      |            11 |             1 |         38 |             0 |
| sweaty        | True       |               29 | False      |             4 |             2 |         32 |             0 |
| terpenic      | True       |               48 | False      |            10 |             4 |         35 |             0 |
| vetiver       | True       |               33 | False      |            29 |             1 |          8 |             0 |
| weedy         | True       |               44 | False      |            13 |             1 |         30 |             0 |

Per label: `data/label_sources.csv`.
