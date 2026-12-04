# Stereo experiment (Pyrfume Leffingwell, grouped 5-fold CV)

3522 molecules (677 written with stereo), 113 labels with >= 5 positives. Chemprop d5/h600/p0.2, 40 epochs, one model per fold, no RDKit descriptors.

| input | out-of-fold macro ROC-AUC | macro PR-AUC |
|---|---|---|
| iso | 0.8294 | 0.1628 |
| flat | 0.8302 | 0.1631 |

Stereo pairs whose labels differ (after dropping rare labels): is the correct assignment more likely than the swap? 1 = right, 0 = wrong, 0.5 = tie (the flat model always ties).

| kind | pairs | iso right | iso wrong | flat |
|---|---|---|---|---|
| EZ | 44 | 21 | 23 | all ties |
| diastereomers | 2 | 2 | 0 | all ties |
| enantiomers | 4 | 3 | 1 | all ties |

All pairs: iso model right on 26, wrong on 24 (sign test p = 0.89).

| pair | kind | iso right? | margin (nats) |
|---|---|---|---|
| (e)-beta-ocimene / (z)-beta-ocimene | EZ | yes | +0.11 |
| 3,6-nonadien-1-ol / 53046-97-2 | EZ | yes | +0.16 |
| 53046-97-2 / (3e,6z)-3,6-nonadien-1-ol | EZ | yes | +0.15 |
| maleic acid / fumaric acid | EZ | yes | +0.03 |
| geranyl crotonate / 71648-17-4 | EZ | yes | +0.06 |
| 6-nonenal / cis-6-nonenal | EZ | no | -0.02 |
| trans-2-hexen-1-ol / cis-2-hexen-1-ol | EZ | no | -0.09 |
| ethyl trans-4-decenoate / ethyl (z)-4-decenoate | EZ | yes | +0.16 |
| diethyl fumarate / diethyl maleate | EZ | no | -0.00 |
| cis-3-hexen-1-ol / trans-3-hexen-1-ol | EZ | yes | +0.09 |
| tiglic acid / angelic acid | EZ | no | -0.39 |
| trans-2-octen-1-ol / (z)-2-octen-1-ol | EZ | yes | +0.17 |
| trans-2-dodecenal / (z)-2-dodecenal | EZ | no | -0.02 |
| trans-2-hexenyl acetate / (z)-hex-2-enyl acetate | EZ | no | -0.08 |
| trans-2-decenal / (z)-2-decenal | EZ | yes | +0.15 |
| isobutyl tiglate / isobutyl angelate | EZ | no | -0.00 |
| cis-jasmone / jasmone, (e)- | EZ | yes | +0.03 |
| ethyl cis-4-octenoate / ethyl trans-4-octenoate | EZ | no | -0.13 |
| trans-2-nonen-1-ol / cis-2-nonen-1-ol | EZ | yes | +0.03 |
| pentyl 2-methylisocrotonate / pentyl 2-methylcrotonate | EZ | yes | +0.07 |
| ethyl 3-hexenoate / ethyl (z)-hex-3-enoate | EZ | no | -0.14 |
| 3,6-nonadien-1-ol / (3e,6z)-3,6-nonadien-1-ol | EZ | no | -0.03 |
| 4-heptenal / cis-4-heptenal | EZ | no | -0.06 |
| neryl butyrate / geranyl butyrate | EZ | no | -0.14 |
| geraniol / nerol | EZ | no | -0.02 |
| neryl isobutyrate / geranyl isobutyrate | EZ | yes | +0.03 |
| geranyl propionate / neryl propionate | EZ | no | -0.03 |
| trans-3-hexenyl acetate / cis-3-hexenyl acetate | EZ | no | -0.04 |
| trans-2-hexenal / cis-2-hexenal | EZ | yes | +0.09 |
| propyl 2,4-decadienoate / propyl (2e,4z)-2,4-decadienoate | EZ | no | -0.07 |
| 17587-33-6 / trans-2,cis-6-nonadienal | EZ | yes | +0.10 |
| trans-2-hexenyl hexanoate / (z)-hex-2-enyl hexanoate | EZ | no | -0.13 |
| neryl acetate / geranyl acetate | EZ | yes | +0.02 |
| citral / neral | EZ | yes | +0.04 |
| cis-3-hexenyl hexanoate / hex-3-enyl hexanoate | EZ | yes | +0.04 |
| 10482-55-0 / isoamyl tiglate | EZ | yes | +0.03 |
| cis-2-penten-1-ol / trans-2-penten-1-ol | EZ | no | -0.03 |
| 3-hepten-1-ol / cis-3-hepten-1-ol | EZ | no | -0.03 |
| 3-hexenal / cis-3-hexenal | EZ | yes | +0.05 |
| butyl tiglate / butyl angelate | EZ | no | -0.01 |
| (e)-3-nonen-1-ol / cis-3-nonen-1-ol | EZ | no | -0.00 |
| 4-hexen-1-ol / cis-4-hexen-1-ol | EZ | yes | +0.04 |
| (2e,6z)-3,6-nonadien-1-ol acetate / (z,z)-3,6-nonadienyl acetate | EZ | no | -0.04 |
| (z,z)-3,6-nonadienyl acetate / 211323-05-6 | EZ | no | -0.03 |
| (-)-bornyl acetate / isobornyl acetate | diastereomers | yes | +0.03 |
| l-menthol / (+)-neomenthol | diastereomers | yes | +0.01 |
| (-)-limonene / d-limonene | enantiomers | yes | +0.01 |
| 7540-51-4 / d-citronellol | enantiomers | yes | +0.10 |
|  einecs 232-107-5 / (+)-1,3,3-trimethyl-2-norbornanone | enantiomers | yes | +0.00 |
| d-piperitone / l-piperitone | enantiomers | no | -0.05 |
