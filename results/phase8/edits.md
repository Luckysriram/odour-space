# Directed edits • Step 35

For ethyl butyrate, adding one methyl group to give `CCCC(=O)OC(C)C` reduced predicted green from 52.9% to 47.5%. Fruity went from 99.4% to 99.6%. This small fruity change may reflect noise. For vanillin, no tested edit met both of those goals.

## Search

[Edit rules](../../api/edits.py) cover selected methyl and hydroxyl additions and removals, O-methyl changes, and alcohol/carbonyl bond changes. Inputs follow the prediction API's largest-fragment and stereo handling. The search accepts neutral, unmapped structures without radicals, up to 40 heavy atoms, using C, N, O, F, P, S, Cl, Br and I. Each proposal changes at most one heavy atom or one bond order. RDKit sanitization, connectivity and radical checks filter products. Canonicalization removes duplicates and unchanged structures.

To bound CPU time, the search scores the 32 most similar unique candidates at most, using radius-2 Morgan fingerprint Tanimoto similarity for preselection. It reports both generated and scored counts. The original and all selected candidates are evaluated by the same calibrated blend. Scores for the last 32 source structures are cached in the process so changing targets can reuse them.

For each requested increase use candidate probability minus original probability. Reverse the sign for decreases. Require every signed change to be at least 0.001 and sort by their equal-weight mean, breaking ties by higher structural similarity and then canonical SMILES. The displayed change uses the original sign. A highlight identifies the new atom, retained attachment atom for a deletion, or carbon in a bond order change.

These are model hypotheses. The filter is not a statistical significance test. Chemical validity alone does not establish stability, synthetic feasibility, safety, or human perception. The search does not account for concentration or stereochemistry.

## Catalog check

Run `python src/evaluate_edits.py` from the project root. [Raw counts](edits.json) use archived float16 profile scores, saving a full rerun of the neural models. Live edit requests use fresh model predictions.

- Among 984 validation and test structures outside the served model's training set, 29 were unsupported and one supported structure had no edits. There were 14,310 unique proposals counted per query before truncation. The 32-result scoring cap applied to 20 queries.
- Both ends of 119 distinct unordered edit pairs occurred in this held-out catalog. Among 897 pair-label differences, the higher predicted probability was on the recorded-positive side 558 times (62.2%), with one tie.
- For the ranking check, restrict each source to its held-out catalog neighbours. Choose labels absent from the source, with at least one matching and one nonmatching neighbour, and a best predicted gain of at least 0.001. In 148 such source-label cases the top score matched the recorded label 66.2% of the time (ties averaged). Uniform selection among the same neighbours gave 46.8% in expectation.

The ranking check is conditional on available catalog contrasts. It covers single-label increases only. Shared molecules and labels make these observations dependent. Catalog labels are incomplete, and a proposal outside the catalog has no independent validation here. The experiment does not measure success on arbitrary molecules or multi-target requests.
