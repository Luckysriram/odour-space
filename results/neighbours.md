# Nearest neighbours by space

Neighbour test (random_s0 test vs train, k=10):

| space       |   label_jaccard@10 |   knn_macro_roc |   knn_macro_pr |
|:------------|-------------------:|----------------:|---------------:|
| fingerprint |              0.191 |           0.766 |          0.252 |
| gnn         |              0.216 |           0.784 |          0.279 |
| tanimoto    |              0.187 |           0.76  |          0.255 |


Musk check (share of the 10 train neighbours of musk test molecules that are musks; cross_class = share of those musk neighbours from the other structural class):

| space       |   musk_neighbours_all |   musk_neighbours_macrocyclic |   cross_class_macrocyclic |   musk_neighbours_other |   cross_class_other |
|:------------|----------------------:|------------------------------:|--------------------------:|------------------------:|--------------------:|
| fingerprint |                 0.524 |                         0.756 |                     0     |                   0.262 |               0     |
| gnn         |                 0.559 |                         0.767 |                     0.014 |                   0.325 |               0.038 |
| tanimoto    |                 0.441 |                         0.611 |                     0.018 |                   0.25  |               0     |



## vanillin `COc1cc(C=O)ccc1O`
labels: chocolate, creamy, sweet, vanilla


**tanimoto**

| neighbour | labels |
|---|---|
| `COc1ccc(C=O)cc1O` | floral, hay, herbal, vanilla |
| `COc1cc(C=CC=O)ccc1O` | balsamic, cinnamon, dairy, roasted, spicy, sweet, vanilla |
| `COc1ccc(C=O)cc1OC` | creamy, herbal, phenolic, powdery, sweet, vanilla, woody |
| `C=Cc1ccc(O)c(OC)c1` | clove, phenolic, powdery, smoky, spicy, sweet, woody |
| `CCOc1cc(C=O)ccc1O` | caramellic, chocolate, creamy, milky, rummy, sweet, vanilla |

**fingerprint**

| neighbour | labels |
|---|---|
| `COc1ccc(C=O)cc1O` | floral, hay, herbal, vanilla |
| `COc1cc(C=CC=O)ccc1O` | balsamic, cinnamon, dairy, roasted, spicy, sweet, vanilla |
| `COc1ccc(C=O)cc1OC` | creamy, herbal, phenolic, powdery, sweet, vanilla, woody |
| `C=Cc1ccc(O)c(OC)c1` | clove, phenolic, powdery, smoky, spicy, sweet, woody |
| `CCOc1cc(C=O)ccc1O` | caramellic, chocolate, creamy, milky, rummy, sweet, vanilla |

**gnn**

| neighbour | labels |
|---|---|
| `COc1ccc(C=O)cc1O` | floral, hay, herbal, vanilla |
| `COc1ccc(C=O)c(O)c1` | aromatic, bitter, sweet, vanilla |
| `CCOc1cc(C=O)ccc1O` | caramellic, chocolate, creamy, milky, rummy, sweet, vanilla |
| `COc1cc(CC=O)ccc1O` | floral, vanilla |
| `COc1cccc(C=O)c1O` | medicinal, pungent, sweet, vanilla |

## ethyl butyrate `CCCC(=O)OCC`
labels: banana, buttery, cognac, ethereal, fruity, juicy, pineapple, ripe


**tanimoto**

| neighbour | labels |
|---|---|
| `CCOC(=O)CCC(=O)OCC` | apple, ethereal, fruity, grape, green, winey |
| `CCCCC(=O)OCC` | apple, berry, fruity, green, pineapple, sweet, tropical |
| `CCOC(=O)CCCC(=O)OCC` | fruity, winey |
| `CCOC(=O)CCCCC(=O)OCC` | fruity, oily, winey |
| `CCCCCC(=O)OCC` | banana, fatty, fruity, green, pear, pineapple, strawberry, sweet, tropical, waxy |

**fingerprint**

| neighbour | labels |
|---|---|
| `CCOC(=O)CCC(=O)OCC` | apple, ethereal, fruity, grape, green, winey |
| `CCCCC(=O)OCC` | apple, berry, fruity, green, pineapple, sweet, tropical |
| `CCOC(=O)CCCC(=O)OCC` | fruity, winey |
| `CCCC(=O)CCCC(=O)OCC` | fruity |
| `CCCOC(=O)CCC` | apricot, ethereal, fruity, pineapple, sweaty, sweet |

**gnn**

| neighbour | labels |
|---|---|
| `CCCOC(=O)CC` | ethereal, fruity, pineapple, pungent, rummy, sharp, sweet, winey |
| `CCCCOC(C)=O` | banana, ethereal, fruity, pear, pineapple, sharp, solvent, sweet |
| `CCCOC(=O)CCC` | apricot, ethereal, fruity, pineapple, sweaty, sweet |
| `CCCCC(=O)OCC` | apple, berry, fruity, green, pineapple, sweet, tropical |
| `CCCOC(C)=O` | alcoholic, celery, ethereal, fruity, pear, pungent, raspberry, solvent, sweet |

## linalool `C=CC(C)(O)CCC=C(C)C`
labels: citrus, floral, fresh, green, lavender, natural, rose, sweet, woody


**tanimoto**

| neighbour | labels |
|---|---|
| `C=CC(C)(O)CCC=C(C)CCC=C(C)C` | citrus, floral, green, sweet, waxy, woody |
| `C=CC(C)(O)CCC=C(C)CCC=C(C)CCC=C(C)C` | balsamic, floral, rose, sweet |
| `C=CC(C)(O)CCC=C(C)CC` | bergamot, floral, fresh, green, herbal, lavender, rose |
| `C=CC(C)(S)CCC=C(C)C` | bitter, fresh, fruity, grapefruit |
| `CCC(C)(O)CCC=C(C)C` | citrus, floral, lemon, rose, weedy, woody |

**fingerprint**

| neighbour | labels |
|---|---|
| `C=CC(C)(O)CCC=C(C)CCC=C(C)C` | citrus, floral, green, sweet, waxy, woody |
| `C=CC(C)(O)CCC=C(C)CC` | bergamot, floral, fresh, green, herbal, lavender, rose |
| `C=CC(C)(O)CCC=C(C)CCC=C(C)CCC=C(C)C` | balsamic, floral, rose, sweet |
| `C=CC(C)(S)CCC=C(C)C` | bitter, fresh, fruity, grapefruit |
| `C=CC(C)(O)CCC=C(C)CCCC=CC(=C)C` | balsamic, floral, woody |

**gnn**

| neighbour | labels |
|---|---|
| `C=CC(C)(O)CCC=C(C)CC` | bergamot, floral, fresh, green, herbal, lavender, rose |
| `C=CC(=C)CCCC(C)(C)O` | citrus, floral, fresh, lavender, lemon, woody |
| `C=CC(C)=CCCC(C)(C)O` | citrus, fresh, lemon, sweet |
| `C=CC(C)(O)CC=CC(=C)C` | citrus, floral, fresh, fruity, grape, tropical, woody |
| `CCC(C)(O)CCC=C(C)C` | citrus, floral, lemon, rose, weedy, woody |

## limonene `C=C(C)C1CC=C(C)CC1`
labels: aromatic, citrus, fresh, herbal, lemon, orange, phenolic, pine, sweet, terpenic, woody


**tanimoto**

| neighbour | labels |
|---|---|
| `C=C(CO)C1CC=C(C)CC1` | citrus, clean, floral, fruity, herbal, mint, sweet |
| `CC1=CCC(C(=O)O)CC1` | cedar, leathery, sweaty |
| `C=C(C)C1CC=C(CO)CC1` | aromatic, citrus, floral, fruit_skin, green, orange, spicy, sweet, terpenic, violet, waxy, woody |
| `C=C(C)C1CC=C(C=O)CC1` | cherry, cinnamon, citrus, clove, fatty, fresh, grassy, green, herbal, lemon, mint, oily, orange, pungent, spicy, sweet |
| `C=C(CCC=C(C)C)C1CC=C(C)CC1` | balsamic, citrus, floral, sweet, tropical, woody |

**fingerprint**

| neighbour | labels |
|---|---|
| `C=C(CO)C1CC=C(C)CC1` | citrus, clean, floral, fruity, herbal, mint, sweet |
| `CC1=CCC(C(=O)O)CC1` | cedar, leathery, sweaty |
| `C=C(C)C1CC=C(CO)CC1` | aromatic, citrus, floral, fruit_skin, green, orange, spicy, sweet, terpenic, violet, waxy, woody |
| `C=C(COC(C)=O)C1CC=C(C)CC1` | fruity, herbal, mint, sweet, woody |
| `C=C(CCC=C(C)C)C1CC=C(C)CC1` | balsamic, citrus, floral, sweet, tropical, woody |

**gnn**

| neighbour | labels |
|---|---|
| `C=C1C=CC(C(C)C)CC1` | citrus, fresh, mint, spicy, terpenic |
| `C=C(C)C1C=CC(C)=CC1` | roasted |
| `C=C(C)C1=CC=C(C)CC1` | camphoreous, cooling, herbal, oily, pine, terpenic, tropical, woody |
| `CC1=CCC(C(C)C)C=C1` | citrus, fresh, green, herbal, medicinal, mint, spicy, terpenic, woody |
| `CC1=CC=C(C(C)C)CC1` | camphoreous, citrus, fresh, herbal, juicy, lemon, medicinal, spicy, terpenic, woody |

## muscone `CC1CCCCCCCCCCCCC(=O)C1`
labels: animal, fatty, floral, musk, natural, powdery, soapy, sweet


**tanimoto**

| neighbour | labels |
|---|---|
| `CC1CCCC(=O)C1` | camphoreous, cooling, ethereal, fresh, ketonic, medicinal, mint, solvent |
| `CC1CCC=CCCCCCCCCCC(=O)C1` | creamy, musk, powdery, warm, woody |
| `CC1CC=CCCCCCCCCC(=O)C1` | amber, animal, anisic, fatty, musk, powdery, woody |
| `CC1CC=CCCCCCCCCCC(=O)C1` | animal, musk, soapy |
| `CC1CCCCC1=O` | almond, cooling, earthy, herbal, ketonic, mint |

**fingerprint**

| neighbour | labels |
|---|---|
| `O=C1CCCCCCCCCCCCCCCC1` | musk |
| `O=C1CCCCCCCCCCCCCCC1` | animal, musk, powdery |
| `O=C1CCCCCCCCCCCCCC1` | animal, musk, natural, powdery |
| `O=C1CCCCCCCCCCCCC1` | musk |
| `CC1CCC=CCCCCCCCCCC(=O)C1` | creamy, musk, powdery, warm, woody |

**gnn**

| neighbour | labels |
|---|---|
| `O=C1CCCCCCCCCCCCCCC1` | animal, musk, powdery |
| `O=C1CCCCCCCCCCCCCCCC1` | musk |
| `O=C1CCCCCCCCCCCCCC1` | animal, musk, natural, powdery |
| `CC1CCC=CCCCCCCCCCC(=O)C1` | creamy, musk, powdery, warm, woody |
| `O=C1CCCC=CCCCCCCCCCC1` | amber, dry, musk, powdery |

## galaxolide `CC1COCc2cc3c(cc21)C(C)(C)C(C)C3(C)C`
labels: floral, musk, sweet


**tanimoto**

| neighbour | labels |
|---|---|
| `CC1COCc2cc3c(cc21)C(C)(C)CCC3(C)C` | musk |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)C2(C)C` | amber, dry, fruity, musk, powdery, sweet |
| `CC(=O)c1ccc2c(c1)C(C)(C)C(C)C2(C)C` | musk |
| `CC1C(C)(C)c2ccc(-c3ccncn3)cc2C1(C)C` | floral |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)CC2(C)C` | amber, fruity, musk, powdery, sweet |

**fingerprint**

| neighbour | labels |
|---|---|
| `CC1COCc2cc3c(cc21)C(C)(C)CCC3(C)C` | musk |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)C2(C)C` | amber, dry, fruity, musk, powdery, sweet |
| `CC(=O)c1ccc2c(c1)C(C)(C)C(C)C2(C)C` | musk |
| `CC1C(C)(C)c2ccc(-c3ccncn3)cc2C1(C)C` | floral |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)CC2(C)C` | amber, fruity, musk, powdery, sweet |

**gnn**

| neighbour | labels |
|---|---|
| `CC1COCc2cc3c(cc21)C(C)(C)CCC3(C)C` | musk |
| `CC(C)c1ccc2c(c1)CCC1C(C)(C)CCCC21C` | herbal, spicy, woody |
| `CC1(C)CCCC2(C)C1CCC1(C)OCCC12` | amber, cedar, dry, green, musk, pine, sweet, tea, woody |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)C2C(C)C` | amber, creamy, dry, herbal, musk, sweet |
| `CC(=O)c1cc2c(cc1C)C(C)(C)C(C)CC2(C)C` | amber, fruity, musk, powdery, sweet |

## ambroxide `CC1(C)CCCC2(C)C1CCC1(C)OCCC12`
labels: amber, cedar, dry, green, musk, pine, sweet, tea, woody


**tanimoto**

| neighbour | labels |
|---|---|
| `CC1(C)CCCC2(C)C1CCC1(C)OC(=O)CC12` | amber, aromatic, cedar, dry, tobacco, woody |
| `CC12CCC3C(CCC4C(C)(C)CCCC43C)(CO1)O2` | amber, dry, musk, powdery, woody |
| `CC1(C)CCCC2(C)C3CCOC3CCC12` | amber, cedar, dry, green, musk, pine, woody |
| `C=CC(C)=CCC1C(C)(O)CCC2C(C)(C)CCCC21C` | amber, balsamic, woody |
| `C=CC(C)(O)CCC1C(C)(O)CCC2C(C)(C)CCCC21C` | amber, balsamic, bitter, sweet, weedy, woody |

**fingerprint**

| neighbour | labels |
|---|---|
| `CC1(C)CCCC2(C)C1CCC1(C)OC(=O)CC12` | amber, aromatic, cedar, dry, tobacco, woody |
| `CC12CCC3C(CCC4C(C)(C)CCCC43C)(CO1)O2` | amber, dry, musk, powdery, woody |
| `CC1(C)CCCC2(C)C3CCOC3CCC12` | amber, cedar, dry, green, musk, pine, woody |
| `C=CC(C)=CCC1C(C)(O)CCC2C(C)(C)CCCC21C` | amber, balsamic, woody |
| `C=CC(C)(O)CCC1C(C)(O)CCC2C(C)(C)CCCC21C` | amber, balsamic, bitter, sweet, weedy, woody |

**gnn**

| neighbour | labels |
|---|---|
| `CC1(C)CCCC2(C)C3CCOC3CCC12` | amber, cedar, dry, green, musk, pine, woody |
| `C=C1C2CCC(C)(OCC)C1CCC2(C)C` | amber, orris, tobacco, woody |
| `COC1(C)CCC23CC1C(C)(C)C2CCC3C` | amber, cedar, dry, earthy, vetiver, woody |
| `CC1C2CCC(C3(O)CCCCC3)(C2)C1(C)C` | clean, sandalwood, sweet, woody |
| `CC1CCC2C1C1C(CCC2(C)O)C1(C)C` | floral, fruity, green, herbal, mint, oily, rose, sweet, tropical, woody |
