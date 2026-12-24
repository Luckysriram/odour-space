# Smell Predictor: setup status and work plan

## 1. Environment (done, 2026-12-03)

| Item | State |
|---|---|
| Python | 3.12 venv at `.venv/` (matches CI and Dockerfile) |
| Core deps (`requirements.txt`) | installed: rdkit 2026.09.2, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, umap-learn, fastapi 0.165, pytest |
| Phase 3 deps | torch 2.15.0 **CPU build** + chemprop 2.3.1 + lightning 2.6.6 |
| Dataset | `data/curated_GS_LF_merged_4983.csv` downloaded (4,983 rows × 140 cols) |
| Hardware | 4 CPU cores, 15 GB RAM, no GPU. That's enough for every phase except OpenPOM/DGL |
| Docker | CLI is present; image not built yet |

Activate with `source .venv/bin/activate`. Phases 1–5 are done except hosting (see section 4). The API image builds and runs.

## 2. What's already in the repo

| Phase | File | Status |
|---|---|---|
| 1 EDA | `src/eda.py` | works; `data/label_freq.csv` already present |
| 1 Clean + splits | `src/splits.py` | written: largest fragment, dedupe (OR labels), snake_case, 3 seeds × {random, scaffold} |
| 2 Baseline | `src/baseline.py` | LogReg + RF on Morgan counts, but **uses its own splits on raw data** (see issue A) |
| 3 GNN | `src/gnn.sh`, `src/score_preds.py` | Chemprop script; three-file `--data-path` confirmed valid in chemprop 2.3 |
| 3 own MPNN | — | **missing** (and `torch_geometric` isn't in requirements) |
| 4a Results table | — | **missing** aggregator script; outputs are inconsistent (issue B) |
| 4b Chirality | `src/chirality.py`, `data/enantiomer_pairs.csv` | only carvone filled in; CIP check is broken for multi-centre molecules (issue D) |
| 4c Odour map | `src/embed.py` | works with fingerprints; GNN mode needs `results/embeddings.npz` |
| 5 API | `api/app.py`, `api/train_and_save.py`, `tests/`, `Dockerfile`, CI | baseline API + 5 tests; **no demo web page** |

## 3. Issues found while reading (fix before producing numbers)

- **A. FIXED 2026-12-03.** `baseline.py` now reads `data/splits/` and writes `results/{prior,logreg,rf}_<split>_s<seed>.json` (score_preds schema). The old split leaked 11–13 test molecules (random) or 4–5 (scaffold) into train. Random s0 after the fix: logreg 0.852 / 0.317, rf 0.841 / 0.322 (492 test molecules, 136 labels scored). Also added `pytest.ini` (`pythonpath = .`): plain `pytest -q`, as used in CI, couldn't import `api`.
- **A (original note). Baseline and GNN aren't evaluated on the same molecules.** `baseline.py` loads the *raw* CSV and splits it itself, so the 64 salt duplicates can land in both train and test. Its 499-molecule test set isn't the `data/splits/*_test.csv` that Chemprop uses (about 492 molecules after dedupe). The README's 0.855 / 0.748 numbers come from this path. Fix: make `baseline.py` read `data/splits/{kind}_s{seed}_*.csv`, then regenerate the numbers. `results/logreg_clean_random_s0.json` (0.852) suggests someone already tried this once.
- **B. No single results format.** `baseline.py` prints JSON to stdout, while `score_preds.py` writes `results/<model>_<split>_s<seed>.json` with different keys. Fix: every run writes the `score_preds.py` schema, and a new `src/results_table.py` builds the mean ± sd table.
- **C. The scaffold split is skewed.** 2,236 of 4,983 molecules (45%) are acyclic and share the empty scaffold `""`. That group is the largest, so it always goes to train. The scaffold test set therefore contains **only ring-containing molecules**. That's why the split "barely changes with seed", and it's part of why the 0.11 AUC drop happens. Decide whether to keep it and document it, or to group acyclic molecules differently, e.g. by a generic skeleton or by functional group. Report this whichever way you go.
- **D. `chirality.py` CIP comparison.** `cip()` joins the labels in atom order without locants (menthol → `SRR`). Configs like `1R2S5R` or `4R4aS6R` can never match, so they'll always print MISMATCH. Compare letter sequences with locants removed, or map locants to atom indices.
- **E. `embed.py` query lookup** uses exact string match against canonical SMILES. Canonicalise the `QUERIES` first, or some molecules will report "not in dataset".
- **F. Minor:** the docx says Python 3.11, while CI and Docker use 3.12 (fine either way). `requirements.txt` comments out chemprop, so CI never tests phase 3 (fine). The plan's "/health returns version" isn't implemented.

## 4. Work plan (ordered, with gates)

**Phase 1: data (½–1 day). DONE 2026-12-03.** Outputs: `src/explore.py` → `results/molecules_sample.png`, `results/label_cooccurrence.png`.
1. ✅ `python src/eda.py`: confirm the numbers match the plan's table.
2. ✅ `python src/splits.py`: "140 multi-fragment, 64 merged → 4,919".
3. ✅ 20 random molecules drawn next to their labels, plus a label co-occurrence heatmap. Surprises: odorless is a label (6 molecules contradict it), synonym pairs such as lily/muguet, flavour words mixed in.
4. ✅ Issue C decided: scaffold split kept as-is (acyclic molecules stay in train), documented in the README.

**Phase 2: baseline (1–2 days). DONE 2026-12-03.**
5. ✅ Fix A and B. Run LogReg and RF × {random, scaffold} × seeds 0–2 into `results/`.
6. ✅ `src/results_table.py`.
7. ✅ Ablations (`results/ablation_val.md`, validation) and per-label AUC (`results/per_label_logreg.csv`).
8. ✅ README headline updated.

Findings: RDKit descriptors are the one clear gain (val ROC +0.018 random / +0.012 scaffold, PR +0.055 / +0.019). Radius 2 ≈ 3 > 1. Counts ≥ bits. C=0.3 is slightly better than 0.1. The MLP overfits on scaffold.
Scaffold val (0.795) is much easier than scaffold test (0.741) because val gets mid-sized scaffold groups. Scaffold test also lacks 12 labels entirely, and mostly-acyclic labels (sour, apple, cheesy…) have only 1–4 positives there.
Decided 2026-12-03: `logreg_desc` (Morgan r2 counts + RDKit descriptors, C=0.1) is the baseline. Test: **0.871 ± 0.006 random / 0.772 ± 0.002 scaffold** (PR 0.360 / 0.177). The phase 3 gate is to beat these on both splits.

**Phase 3: GNN (planned 1–1½ weeks). DONE 2026-12-04. Gate passed on ROC.**
9. ✅ `src/gnn.sh` (now takes `EPOCHS`/`ENSEMBLE`/`NAME`/`FEATURIZER` and passes seeds) smoke test, then default Chemprop × 6. Test: 0.848 / 0.761 ROC, which **fails** the gate (still improving at epoch 60).
10. ✅ `src/sweep_chemprop.py`, validation only (seed 0; `results/sweep_chemprop_val*.csv`). The best graph-only config is d5/h600/p0.2 (0.857 / 0.773). Adding `rdkit_2d` features lifts it to **0.866 / 0.805** at 60 epochs; 120 epochs adds ≤0.002. logreg_desc val is 0.861 / 0.807.
11. ✅ `src/mpnn.py` own GINEConv MPNN (chirality tag, `pos_weight` BCE, early stopping, 5-model ensemble; `torch_geometric` in requirements). Test, untuned: **0.875 / 0.319** random, **0.765 / 0.164** scaffold. This **fails** the gate (scaffold −0.007 ROC, random PR −0.04). Its validation overstates scaffold (0.80 val vs 0.765 test).
12. ✅ **Gate:** tuned Chemprop (`chemprop_tuned`: rdkit_2d, d5, h600, p0.2, 60 epochs, 5-model ensemble, via `src/chemprop_members.sh`, which trains one model at a time and resumes after container restarts). Test, 3 seeds:
   - Random: **0.876 ± 0.007 / 0.357**. That's +0.005 ROC on every seed vs logreg_desc. PR is a tie (−0.003; per seed −0.008, +0.002, −0.005).
   - Scaffold: **0.790 ± 0.002 / 0.184**. That's +0.017 to +0.021 ROC and +0.003 to +0.009 PR on every seed.
   - Check: the scaffold runs were repeated on a Colab T4 GPU (same config and seeds; `colab/`, scores in `results/archive/chemprop_tuned_gpu_*`) and agree within 0.002 ROC per seed.

Takeaways: descriptors are what close the gap. The graph alone doesn't beat descriptor-augmented logreg on scaffold. Random PR is not improved. CPU cost: about 9 min per Chemprop model here vs about 3 min on a T4.

**Phase 4: analysis (planned 1 week). DONE 2026-12-04.**
13. ✅ Final results table (`results/results_table.md`) plus per-label deltas, `src/per_label_compare.py` → `results/per_label_chemprop_tuned_vs_logreg_desc.{csv,png}`. `baseline.py` now also saves test predictions; the scores are unchanged.
   - Chemprop beats logreg_desc on ROC on 86/138 labels (random, sign test p=0.005) and 76/125 (scaffold, p=0.02). The gain isn't tied to label frequency (Spearman ≈ 0).
   - Largest scaffold swings (soapy +0.28, orange −0.21, cabbage −0.20, …) come from labels with only 1–4 scaffold test positives, so they're noise. On the 50 scaffold labels with ≥10 test positives, Chemprop is better on 32, mean +0.018.
   - Real effects with many positives: **musk +0.14** (50 scaffold test positives, mostly macrocycles) and **odorless −0.11** (30 positives).
14. ✅ Chirality.
   - Fix D: `src/chirality.py` now checks CIP per locant via atom-map numbers.
   - `data/enantiomer_pairs.csv` has 14 pairs from Leffingwell's *Chirality & Odour Perception* pages (13 that smell different, plus camphor as a same-odour control). Each SMILES is built from locants + config; all pass the mirror-image check. Seven isomers in six pairs match the stereo SMILES that Pyrfume Leffingwell gives for the same named compound (both citronellols, l-menthol, (+)-α-terpineol, (R)-α-phellandrene, (R)-1-octen-3-ol, (−)-cis-rose oxide). This is an independent check of the locant assignment.
   - All 14 are in our training data as one non-stereo molecule, so our models give each pair a single prediction.
   - The Pyrfume "camphore" entry is a geometrically impossible bridged stereoisomer (RDKit can't embed it): an external-data error.
   - Experiment (`src/stereo_experiment.py`, `results/stereo_experiment.md`): Chemprop on Pyrfume Leffingwell (3,522 molecules, 677 with stereo), 5-fold CV grouped by non-stereo SMILES, isomeric vs flat input.
     - Overall macro ROC: **0.829 isomeric vs 0.830 flat**, no gain.
     - On the 50 stereoisomer pairs with different labels (44 E/Z, 4 enantiomers, 2 diastereomers), the isomeric model picks the right assignment 26 times and the wrong one 24 times (p=0.89). The median margin is 0.04 nats.
     - **Negative result:** with this data, the model doesn't use stereo. It has too few stereo pairs to learn from, and GS-LF (the main set) has no stereo at all.
   - `data/external/` (Pyrfume download, license restrictions) is gitignored.
15. ✅ Embeddings: `chemprop fingerprint --ffn-block-index 1` (first FFN layer, 300-d, tuned model random_s0 member 0) → `results/embeddings_ffn1_0.npz`. Index 0 gives 817-d (600 graph + 217 descriptors) and is also saved.
   - Fix E: queries are canonicalised; all 7 are found.
   - `src/embed.py` neighbour test: random_s0 test molecules vs their 10 nearest train molecules, so the GNN never saw these labels.
     - GNN space: label Jaccard 0.216, kNN ROC 0.784.
     - Count fingerprint: 0.191 / 0.766.
     - Tanimoto: 0.187 / 0.760.
     - So the learned space groups by smell somewhat better.
   - Musk check (17 test musks): GNN 56% musk neighbours vs 52% fingerprint and 44% Tanimoto. Almost none of those musk neighbours come from the other structural class (macrocycle vs other; 1–4%). The GNN space doesn't bridge structurally different musks.
   - The UMAPs (`results/umap_{gnn,fingerprint}.png`) show tighter odour clusters for the GNN, but 80% of those molecules were its training set, so the picture overstates it. The neighbour test is the fair comparison.
   - Example in `results/neighbours.md`: Tanimoto's top neighbour for muscone is 3-methylcyclohexanone (minty); the GNN and count fingerprints return macrocyclic musks.

**Phase 5: ship (planned 1 week). Done 2026-12-04, except hosting (waiting on your decision).**
16. ✅ Chemprop-backed API, same endpoints (`api/chemprop_predictor.py`, `api/app.py` v0.2.0).
   - The served model is the tuned random_s0 ensemble (the one in the results table: test 0.872 / 0.356). `api/build_chemprop_assets.py` copies it to `api/models/chemprop/` and writes `api/chemprop_assets.npz` (embeddings plus UMAP), about 24 MB, committed.
   - In-process predictions match `chemprop predict` to 1.5e-7.
   - Input cleaning matches training (LargestFragmentChooser, stereo dropped).
   - New endpoints: `/map`, `/depict`. `/predict` now reports known labels for molecules in the dataset; `/neighbours` uses the learned embedding and gives map positions.
   - `/health` returns version, model and metrics (issue F).
   - `MODEL_KIND=logreg` keeps the baseline; it's also the automatic fallback if Chemprop is missing.
17. ✅ Demo page `api/static/index.html`, served at `/`.
   - Contents: SMILES box, 8 example molecules, top-10 bars with known-label ticks, 8 neighbour cards (click to predict), canvas UMAP of 4,919 molecules with a descriptor selector and hover tooltips.
   - Shows a stereo-ignored notice when the input has stereo marks.
   - Light and dark mode; map colours validated for colour-blind safety.
   - Checked in a headless browser, no console errors.
18. Ship.
   - ✅ Tests: 13 API tests, run in CI for both backends (Chemprop, then `MODEL_KIND=logreg`). CI installs CPU torch plus chemprop 2.3.1.
   - ✅ Dockerfile: CPU torch, healthcheck, `.dockerignore`. Image built and run here: about 524 MB compressed, `/health` healthy, `/predict` and the demo page work. Building in this sandbox needed its proxy certificate passed in separately; the repo Dockerfile is unchanged.
   - ✅ README: demo GIF `docs/demo.gif`, run instructions, endpoint table. ✅ Blog draft `docs/blog_draft.md`.
   - Hosting: Cloudflare Tunnel on your own machine. `deploy/docker-compose.quick.yml` gives a free `*.trycloudflare.com` address (no domain); `deploy/docker-compose.yml` is for a named tunnel if a domain is added later. Not yet run on your machine.
   - Not yet committed: the project is not a git repo yet.

**Phase 6: make it useful (started 2026-12-04).** Order: 19 → 20 → 21 → 22/23 (all done 2026-12-04). Phase 6 done 2026-12-08. Each step is tested on its own and keeps the phase-3 gate (no metric may get worse on either split without saying so).
19. ✅ Label cleanup (`src/label_cleanup.py` → `results/label_cleanup.md`; logreg_desc, 3 seeds per split). Done 2026-12-04.
   - ✅ Taxonomy `data/label_taxonomy.csv`: 138 labels → 20 odour families plus 'general'; kind is odour (125), quality (10: fresh, clean, dry, ...), taste (bitter, sour) or none (odorless).
   - **No synonym merges.** None of the 14 candidate pairs is used interchangeably: Jaccard 0.08–0.44 (lily/muguet 0.25, cocoa/chocolate 0.17, garlic/onion 0.44). Merging would throw information away.
   - **Consistency fixes don't matter.** Removing odorless from the 5–6 molecules that also have a smell, and adding the family's parent word where the data already has it on ≥80% of a child's molecules (190–313 labels added), changes test ROC and PR by at most 0.0003. My earlier guess that cleanup would lift every metric was wrong; the labels are noisy but not in a way these rules fix.
   - Apparent vocabulary bias, not resolved: some words come almost only from Leffingwell molecules (fermented 33×, cognac 16× more often than in the other molecules). That is partly a different chemistry mix, so it can't be separated without the raw GoodScents data.
   - **Families:** a model trained on family targets ranks no better than taking the max over each family's fine predictions (random 0.849 vs 0.848 ROC, PR 0.60 vs 0.60; scaffold 0.763 vs 0.760). So families are a presentation layer, not a new model. Family ROC is lower than fine-label ROC (0.85 vs 0.87); PR is higher only because families are more common. Grouping tuned-Chemprop predictions gives no edge over logreg_desc at family level (0.848 / 0.760).
   - ✅ API v0.3.0: `/predict` returns `families` (probability = max member, plus which member); the demo shows the top 4 as chips. Test added (14 tests, both backends).
20. ✅ Confidence (`src/confidence.py` → `results/confidence.md`, `results/reliability.png`; tuned Chemprop, 3 seeds per split). Done 2026-12-04.
   - **Descriptor clipping (a free gain).** A perfluorinated test molecule got floral 100%, soapy 100% and odorless 83% at once: one RDKit descriptor was 188 SD from the training mean. Clipping the scaled descriptors to ±5 SD at prediction time (the baseline's existing rule, not tuned on test) improves every seed on both splits without retraining: random 0.876 → **0.879** ROC, 0.357 → **0.361** PR; scaffold 0.790 → **0.798**, 0.184 → **0.188** (`results/descriptor_clip.csv`, `chemprop_tuned_clip` in the results table). The API now serves this; the molecule's top label became odorless (65%).
   - **Calibration is already good on familiar chemistry** (pooled ECE 0.001–0.002 on random; temperature fitted on validation is 1.02–1.08 and changes nothing). On new ring systems the model is overconfident: on scaffold test, predictions around 0.6 are right about 40% of the time.
   - **Novelty explains it.** Pooled over both splits, for molecules with max Tanimoto < 0.5 to the training set, predictions ≥ 0.5 average 65% but are right 53% of the time; at 0.5–0.7, 66% vs 60%; above 0.7, 68% vs 70%.
   - **But no signal ranks individual molecules well.** Spearman with per-molecule AP: max predicted probability 0.28, embedding cosine to the nearest training molecule 0.16–0.20, ensemble spread 0.10–0.18, Tanimoto 0.14 on random and −0.05 on scaffold. So the API reports similarity as a calibration warning with the measured numbers, not as a per-molecule error bar.
   - **Yes/no threshold:** one global threshold chosen on validation (0.26 for the served model) doubles macro F1 over 0.5 (0.15 → 0.29 random, 0.07 → 0.13 scaffold) and predicts about 5 labels per molecule, matching the true average of 4.9. Per-label thresholds give higher macro F1 (0.32) but lower micro F1 and 7.3 labels per molecule, so the API uses the global one.
   - ✅ API v0.4.0: `/predict` returns `likely_labels` (≥ threshold) and `confidence` (max similarity to the served model's training set, nearest training molecule, level and the measured hit rate for that level). `api/confidence.json` is built by `api/build_confidence.py`. The demo shows the level under the molecule (⚠ when unlike the training data) and the cut-off as a dashed line on the bars. 16 tests, both backends.
21. ✅ Explanations (`api/explain.py`, `src/attribution.py` → `results/attribution.md`, `results/attribution_examples.png`). Done 2026-12-04.
   - Two methods, tested on molecules the served model never trained on (random_s0 val + test). For 8 labels with a textbook group (sulfur for sulfurous and alliaceous, ester for fruity, aldehyde, amine for fishy, acid for cheesy, aromatic N for nutty, phenol OH), take the molecules that have the group and are predicted likely; hit = the top-scoring atom is on the group.
   - **Occlusion** (delete each atom, give neighbours hydrogens, re-predict with descriptors recomputed): **87% hits vs 27% by chance** over 612 molecule-label pairs (ester 99%, aldehyde 100%, sulfur 86–87%, amine 100%, acid 60%).
   - It misses the aromatic nitrogen of nutty molecules (8%) and the phenol OH (25%), because deleting any ring atom also destroys the ring and its group. Scored against the whole aromatic ring instead, both reach 100% (chance 60–65%). So read occlusion maps at the level of groups and rings, not single ring atoms.
   - **Integrated gradients** on the graph is near chance (31%): only about 25% of a logit comes from the graph at all (median). RDKit descriptors include functional-group counts, so most of the chemistry reaches the model through them, where gradients on the graph can't see it.
   - ✅ API v0.5.0: `GET /explain?smiles=&label=` returns per-atom occlusion scores and an SVG (blue raises the label, orange lowers it; about 0.1 s). Chemprop only (404 for logreg). In the demo, clicking a descriptor shows the map in place of the drawing. 17 tests, both backends.
22. ✅ Search by smell (`api/search.py`, `src/smell_search.py` → `results/smell_search.md`). Done 2026-12-04.
   - `api/build_search_assets.py` stores the served model's predicted profile for all 4,919 known molecules (`api/search_assets.npz`, 1.3 MB).
   - Ranking by the joint predicted probability (p for wanted labels, 1−p for unwanted), tested on the 984 molecules the served model never trained on, against their recorded labels: precision@10 **0.45** for one label (base rate 0.04, 137 queries), **0.23** for two labels (base 0.01, 758 queries), **0.49** for "A but not B" (base 0.07, 589 queries).
   - ✅ `GET /search?include=woody,amber&exclude=smoky`: molecules whose recorded labels match come first (65 for that query), then the model's suggestions, labelled as such. Demo: a search panel with label suggestions.
23. ✅ Substitutes: similar smell, different structure. Done 2026-12-04.
   - Test: each unseen molecule is a query, candidates are training molecules under a Tanimoto cap, score = label Jaccard of the top 5 with the query's recorded labels.
   - **Best ranking: the query's predicted profile against each candidate's *recorded* labels, rare labels weighted (IDF cosine): Jaccard 0.29** at Tanimoto < 0.4 and 0.28 at < 0.25. Predicted vs predicted profiles 0.22, learned embedding 0.20, most similar structure 0.15, random 0.06.
   - Unlike the learned embedding (phase 4: musk neighbours stayed in their structural class), this bridges musk classes: for the 12 unseen macrocyclic musks, 8–10 of the top 10 substitutes are musks and 5–9 of them are *not* macrocyclic.
   - A Tanimoto cap of 0.4 removes few candidates (median 3,924 of 3,935 remain), because most pairs of odorants are already that different. The API takes `max_similarity` for a stricter cut.
   - ✅ `GET /substitutes?smiles=&k=&max_similarity=0.4` (odour match, structure similarity, shared likely labels). Demo: a "Similar smell, different structure" panel under the neighbours. Both endpoints work with either backend (they use the stored profiles and recorded labels; the query profile comes from the active model). 19 tests, both backends.
24. Batch predictions, a pretrained model, OpenPOM (started 2026-12-04).
   - ✅ **24a CSV batch:** `POST /predict_csv` (CSV body, `smiles` column or the first column, ≤ 5,000 rows) returns a CSV in input order: canonical SMILES, an error per unparseable row, known labels, likely labels, top 5, top families, novelty and optionally all 138 probabilities. 984 rows in 4.7 s. Demo: file upload that downloads the result. 20 tests, both backends.
   - ✅ **24b Pretrained foundation model: CheMeleon** (Chemprop `--from-foundation CHEMELEON`, 8.7M-parameter message passing pretrained on molecular descriptors). Recipe fixed in advance: CheMeleon defaults, V2 atom features, default FFN and schedule, 40 epochs, best epoch by validation loss, 5-model ensemble, no extra descriptors. Run on Colab T4 (`colab/chemeleon_colab.ipynb`); the runtime disconnected before the download, so the scores in `results/chemeleon_*.json` were transcribed from the notebook output and the prediction files were lost. Three single models were also trained on CPU here (`chemeleon_single`, `src/compare_single.py` → `results/pretrained_single.md`).
     - **Random split: the best model so far.** ROC 0.884 ± 0.004 vs 0.879 (served Chemprop) and PR 0.372 vs 0.361, better on every seed.
     - **Scaffold split: worse ranking, better precision.** ROC 0.777 ± 0.007 vs 0.798, worse on every seed, and below logreg_desc on seed 1 (0.769 vs 0.771). PR 0.206 vs 0.188, the best of any model, better on every seed.
     - **Gate: fails** (must beat logreg_desc on ROC on every seed of both splits). The served model stays tuned Chemprop + clipped descriptors. CheMeleon ranks the top predictions well, but generalises worse across new ring systems overall. A Chemprop+CheMeleon average, or CheMeleon with the RDKit descriptors, chosen on validation, is the obvious next try; it needs the prediction files, so it needs a rerun.
     - Note: CheMeleon used about 1–2 GB of GPU memory; the model and batches are small, and the GPU mostly waits on CPU-side featurisation. That's expected.
   - **24c OpenPOM** on our splits.
     - The original (`src/openpom_run.py`) needs DGL, whose last GPU builds stop at PyTorch 2.4 / Python 3.12; current Colab runs Python 3.13, and DGL's wheel server drops connections. Tested end to end on CPU here (torch 2.2.1 + dgl 2.1.0 from PyPI), but about 220 s per epoch.
     - So OpenPOM's model is rebuilt in plain PyTorch (`src/pom_torch.py`) with the same layers and parameter names, on OpenPOM's own features (`src/openpom_features.py` → `data/openpom_features.npz`, gitignored, shipped in the Colab zip).
     - ✅ Equivalence (`src/pom_equivalence.py` → `results/pom_equivalence.json`): OpenPOM's weights (2,088,027 parameters) load into the rebuild strictly; on 64 molecules, probabilities differ by ≤ 6e-8 and the training loss (including OpenPOM's softmax-over-[1−z, z] cross-entropy, imbalance weights and L1+L2 regularisation) is identical (5.6359). Only the random initialisation and batch order differ from a run of the original.
     - The rebuild is about 7× faster on CPU (31 s per epoch). Running on Colab GPU: `colab/openpom_torch_colab.ipynb` (5-model ensembles, 62 epochs, downloads results after each split/seed). Speed-ups that keep the recipe: batches are built on the GPU by index operations (same results: the 2-epoch check gives the identical validation score), and `--parallel 3` trains ensemble members at once in separate processes (more GPU memory, batch size unchanged at 128; 5 at once ran out of T4 memory on random seed 2).
     - ✅ Results (Colab T4, 5-model ensembles, all 6 split/seeds; random seed 2's models 0 and 2 were retrained after running out of GPU memory). Prediction files rescored here and match the logs.
       - Random split: **0.886 ± 0.006 ROC / 0.372 PR**, the best single model (CheMeleon 0.884 / 0.372); better than served Chemprop (0.879 / 0.361) on every seed.
       - Scaffold split: 0.786 ± 0.005 / 0.191. Beats logreg_desc on every seed (so it passes the gate, unlike CheMeleon), but trails served Chemprop (0.798 / 0.188) on ROC on every seed.
     - ✅ **50/50 average of OpenPOM and served Chemprop** (`src/combine_models.py` → `results/combine_models.md`), fixed in advance; no weight was tuned (OpenPOM's validation predictions weren't kept):
       - Random: **0.889 / 0.384**, best of everything; vs Chemprop alone +0.010 ROC and +0.023 PR on average, better on every seed.
       - Scaffold: **0.798 / 0.205**: ROC the same as Chemprop alone (−0.001, −0.004, +0.007 per seed) and PR better on every seed (+0.012, +0.016, +0.023). Beats logreg_desc on every seed of both splits, so it passes the gate.
       - So the average matches Chemprop on new ring systems and is better everywhere else. It is the best candidate to serve.
     - **Conclusion of step 24:** neither pretraining (CheMeleon) nor the specialised odour architecture (OpenPOM) beats tuned Chemprop + descriptors on new ring systems; both beat it on familiar chemistry. Averaging OpenPOM with Chemprop keeps Chemprop's scaffold ROC and adds the others' gains. Serving it needs an OpenPOM ensemble trained on the served split (random_s0 train) with its weights kept, plus OpenPOM's featurizer in the API.
     - ✅ **Served (API 0.8.0), done 2026-12-08.**
       - OpenPOM ensemble trained here on CPU on random_s0 train (`--save-models`, 5 members, best validation ROC 0.865–0.868); weights in `api/models/openpom/` (5 × 8 MB).
       - OpenPOM's features with RDKit only (`api/pom_features.py`), identical to OpenPOM's own for all 4,919 molecules (`api/check_pom_features.py`). Deepchem quietly renumbers atoms by canonical rank first; that is copied.
       - `api/combined_predictor.py`: 50/50 average; neighbours, map and embedding stay Chemprop's. `MODEL_KIND=auto` serves it; `chemprop` and `logreg` still work.
       - Served average on random_s0 test: **ROC 0.884, PR 0.392** (Chemprop alone 0.872 / 0.359; OpenPOM half alone 0.882 / 0.382). The API reproduces the offline numbers to 2.6e-7.
       - **Calibration:** OpenPOM's raw probabilities run high (mean 0.14 against a 0.036 label rate; its loss never ties outputs to probabilities), which made the average's displayed percentages too high (ECE 0.052). Fixed with one increasing Platt map fitted on random_s0 validation (a = 1.68, b = −0.13): mean probability 0.037, ECE 0.003; ROC/PR unchanged (asserted). Rankings, search and substitutes don't depend on it.
       - Re-derived for the served model (`api/build_openpom_models.py` → `api/confidence.json`, `results/confidence_combo.md`): 'likely' threshold 0.22 (validation); novelty bins (unlike the training data: confident predictions average 68%, right 53%; close: 72% vs 69%). Search profiles rebuilt. Atom maps re-checked on the served model: top atom on the textbook group 85% (chance 27%; Chemprop alone 87%).
       - Latency on this CPU: /predict 0.13 s, /substitutes 0.13 s, /explain 0.7 s. Tests: 20, passing for MODEL_KIND auto, chemprop and logreg.

**Phase 7: more context in the data, shape, and better use of the models (started 2026-12-08).** Same rules: decisions on validation only, the phase-3 gate on both splits, every number on test reported. External data (Pyrfume GoodScents, Keller 2016, Dravnieks 1985) goes to `data/external/` (gitignored, not redistributed); only derived statistics are committed.
25. ✅ Vocabulary-aware labels (A1): **negative result, labels left as they are.** Done 2026-12-08.
   - `src/vocab_labels.py` (→ `data/label_sources.csv`, `results/vocab_labels.md`): Pyrfume GoodScents + Leffingwell matched onto all 4,919 molecules: 1,528 GoodScents only, 1,037 Leffingwell only, 2,354 both, 0 unmatched. GoodScents' vocabulary covers the 138 words (black currant and fruit skin under other spellings); Leffingwell's lacks 31, mostly perfumery words (amber, sandalwood, muguet, lily, vetiver, powdery...). OpenPOM's merge also mapped some other Leffingwell words onto a few of those (cooked, gassy, lactonic, bitter carry 13–14 Leffingwell-only positives).
   - Rule: for Leffingwell-only molecules, words Leffingwell lacks and that ≤ 2 Leffingwell-only molecules carry (24 words) are unknown, not "no"; about 20,000 training entries (4%).
   - `src/masked_labels.py` (→ `results/masked_labels.md`), logreg_desc, 3 seeds × 2 splits, leaving unknowns out of each label's fit: overall change ≤ 0.002 ROC/PR in either direction, scored on the usual labels or on known entries only. On the 24 affected labels alone: random 0.856 → 0.852 ROC, scaffold 0.765 → 0.765.
   - Reading: Leffingwell-only molecules are mostly flavour chemicals that really don't smell of amber or sandalwood, so those "no"s are mostly true and carry information. Not worth a Chemprop/Colab run.
26. 3D shape (B).
   - ✅ `src/shape3d.py` → `data/shape3d.npz` (gitignored): up to 5 conformers per molecule (ETKDGv3 + MMFF94), descriptors averaged over conformers; 4,917 of 4,919 embedded (2 imputed); 3 minutes on 4 cores.
   - ✅ Baseline test (`src/shape_eval.py` → `results/shape_eval.md`), logreg_desc, chosen on validation:
     - **+ shape (23: PMI/NPR, radius of gyration, asphericity, spherocity, PBF, USR): chosen.** Scaffold test +0.005 ROC and +0.004 PR, better on all 3 seeds (0.772 → 0.777 / 0.177 → 0.181); random neutral (−0.001 / +0.000).
     - + full3d (651: also WHIM, 3D autocorrelation, RDF, MoRSE): worse everywhere (random 0.865, scaffold 0.770): too many noisy features for 4k molecules.
     - Fits the musk observation: shape matters most for unfamiliar chemistry.
   - Chemprop + shape: `src/chemprop_members.sh` takes `SPLITDIR=data/splits_shape DESC_PREFIX=shp_` (shape as extra descriptor columns; Chemprop puts them before the RDKit 2D set in x_d), plus `PARALLEL` and `VAL_PREDS`.
   - ✅ Run on Kaggle (2 × T4, `colab/phase7_kaggle.ipynb`, all 18 prediction files rescored here): `chemprop_shape` random 0.876 / 0.359, scaffold **0.793 / 0.189**, against the same recipe without shape (unclipped) 0.876 / 0.357 and 0.790 / 0.184. Scaffold ROC +0.002, +0.003, +0.003 by seed: small, consistent, same direction as the baseline. Clipping (step 20) was worth more (+0.008).
27. ✅ Blend with weights chosen on validation (`src/blend.py` → `results/blend.md`), done 2026-12-09.
   - Reruns on Kaggle kept validation predictions: `chemeleon_r2` is identical to the Colab run to every decimal (same seeds, different machine); `openpom_torch_r2` random 0.884 / 0.371, scaffold 0.781 / 0.193 (first run 0.887 / 0.372 and 0.786 / 0.191).
   - Four models (served Chemprop clipped, Chemprop + shape, CheMeleon, OpenPOM), weights on a 0.1 grid, objective validation macro ROC pooled over the 6 split/seeds: **Chemprop 0.1, shape 0.3, CheMeleon 0.5, OpenPOM 0.1**.
   - Test: random **0.891 / 0.387**, scaffold **0.807 / 0.215**; the served 50/50 (with the rerun OpenPOM) 0.887 / 0.381 and 0.794 / 0.206; Chemprop alone 0.879 / 0.361 and 0.798 / 0.188. Better than the 50/50 on every seed of both splits (scaffold ROC +0.009 to +0.014), and the first thing to raise Chemprop's scaffold ROC (+0.009).
   - CheMeleon, the weakest single model on scaffold ROC, gets the largest weight: its errors differ from the others'. Per-run choices agree (CheMeleon 0.3–0.6, shape 0.2–0.4; test 0.890 / 0.389 and 0.805 / 0.212), so the choice is stable.
   - Serving it would need Chemprop + shape and CheMeleon trained on random_s0 train with their weights kept (Kaggle, about 1 h), shape descriptors at request time (already computed for the perception estimate), a new calibration, and about +200 MB of model files.
   - ✅ Served (API 0.10.0), done 2026-12-09. Chemprop + shape and CheMeleon trained here on CPU on random_s0 train (5 members each, validation predictions kept). `api/blend_predictor.py` serves the blend; `api/build_blend.py` packages the models (CheMeleon in float16: 90 MB), fits Platt on validation and rebuilds the confidence numbers.
     - random_s0 test: blend **0.886 / 0.395**; parts chemprop 0.872 / 0.359, shape 0.873 / 0.356, CheMeleon 0.879 / 0.376, OpenPOM 0.882 / 0.382; previous 50/50 0.884 / 0.392.
     - Platt a = 1.24, b = 0.14; ECE 0.011 → 0.002. 'Likely' threshold 0.24. Novelty bins (`results/confidence_blend.md`): unlike the training data, confident predictions average 67%, right 52%; close: 72% vs 70%.
     - API vs offline: max difference 2.5e-4. Latency: /predict about 0.3 s (3D conformers dominate), /explain about 1 s.
     - Atom maps re-checked on the blend (`results/attribution.md`): top atom on the textbook group 85% (chance 27%), same as the 50/50; cheesy/carboxylic acid fell (0.73 → 0.44, 16 molecules), phenol OH rose (0.08 → 0.20).
28. ✅ Tuning (C6), done 2026-12-17 on Kaggle (2 × T4): `src/tune.py`, `colab/tune_kaggle.ipynb` → `results/tuning/{openpom,chemeleon}.md`.
   - Method: the current recipe + 16 random configs, one model each, scored on the random_s0 and scaffold_s0 **validation** sets (test never read); the top 3 and the current recipe rerun on the seed-1 validation sets; the best mean over the 4 sets wins. Only a winner other than the current recipe is retrained as 5-model ensembles on all 6 split/seeds and scored on test.
   - **OpenPOM: the current recipe stays** (validation ROC 0.829; the best alternative, d 64 / 3 steps / dropout 0.3, 0.829 with lower PR). Nothing retrained.
   - **CheMeleon: wider head (FFN 2048 instead of 300), batch 32, 60 epochs** (lr 1e-3, no dropout). Validation 0.837 / 0.281 → 0.846 / 0.301. `--freeze-encoder` was dropped from the search: Chemprop 2.3.1 accepts it only with `--checkpoint`.
     - Test (`chemeleon_tuned`): random 0.884 / 0.372 → **0.887 / 0.386**, scaffold 0.777 / 0.206 → **0.787 / 0.211**; better ROC on 5 of 6 split/seeds.
     - In the four-model blend (weights re-chosen on validation: Chemprop 0, shape 0.3, CheMeleon 0.6, OpenPOM 0.1): random 0.891 / 0.387 → 0.892 / 0.394, scaffold 0.807 / 0.215 → 0.808 / 0.216; better on all 6 split/seeds but small. Keeping the served weights 0.1/0.3/0.5/0.1 with the tuned CheMeleon gives 0.892 / 0.394 and 0.809 / 0.214.
     - Not served yet: serving needs the 5 served CheMeleon members retrained with the new recipe (GPU) and the blend, calibration and atom maps rebuilt.
29. New outputs (A2): intensity and pleasantness.
   - Data: Keller & Vosshall 2016 (BMC Neuroscience 17:55; Pyrfume `keller_2016`, in `data/external/`, gitignored): 55 people, 480 molecules at two dilutions; ratings 0–100 for intensity, pleasantness, familiarity and 20 descriptors. `src/keller_targets.py`: panel means over people who smelled something; intensity at the 1/1000 dilution (410 of our molecules), the rest at the higher concentration (DREAM-challenge conventions). 468 of its 477 usable molecules are in our 4,919, so Keller is not an external test for the 138 labels (Dravnieks is the candidate for step 30).
   - ✅ `src/keller_eval.py` (→ `results/keller_eval.md`): ridge, 5-fold CV × 3. Feature sets: fp+desc, +shape, the 138-label odour profile from a model trained on GS-LF without the fold's molecules (cross-fitted), and all together.
     - Intensity r 0.60 (R² 0.35), pleasantness r 0.57 (R² 0.32), familiarity r 0.37 (R² 0.13).
     - The odour profile transfers: it beats raw features for intensity (0.60 vs 0.57), familiarity and most descriptors; shape adds 0.01–0.05 on several.
     - Keller's 20 descriptors are mostly not predictable (r 0.0–0.25, fruit 0.46 and sweet 0.39 the best): untrained panellists on a 0–100 scale; our 138 labels already cover them. Not served.
   - ✅ Served (API 0.9.0): `api/build_perception.py` → `api/perception.joblib` (1.2 MB): ridge on all 468 molecules with 'all' features (the odour profile from logreg_desc trained on all of GS-LF; shape from fresh conformers at request time). `/predict` returns `perception` (intensity, pleasantness, panel mean ± SD, CV r); the demo shows it under the family chips with its caveat. Sanity: propanethiol 62 / 24, butyric acid 61 / 31, ethyl butyrate 68 / 52, vanillin 64 / 65, muscone 40 / 55, methane 17 / 44 (intensity / pleasantness). /predict now 0.4 s (conformers). 21 tests, all three model settings.
30. ✅ Independent panel (A3), done 2026-12-08: `src/dravnieks_eval.py` → `results/dravnieks_eval.md`.
   - Dravnieks 1985 (Pyrfume `dravnieks_1985`, `data/external/`, gitignored): a trained panel's applicability ratings, 146 descriptors, 138 molecules (higher concentration). Only 11 are not in GS-LF, so this is a second, independent judgement of mostly known molecules, not a new-chemistry test.
   - 87 of our labels matched to a Dravnieks descriptor. Spearman across molecules with Dravnieks applicability, mean over labels: our recorded 0/1 labels **0.23**; logreg_desc trained with every Dravnieks molecule removed **0.31** (better than the recorded labels for 63 of 87); the served model on the 40 Dravnieks molecules outside its training set **0.36**.
   - Best: floral 0.68, sweet 0.62, citrus 0.62, fruity 0.58, herbal 0.56, camphor 0.52, rose 0.52, vanilla 0.51. Cheesy, bitter, apple and cognac are around 0 or negative even for recorded labels: the two panels use these words differently.
   - Caveat on "model beats labels": a graded probability can correlate better with a graded rating than any 0/1 label can, so this shows the probabilities carry real 'how much' information, not that the model corrects the labels.

## Phase 8: from a good model to something people can use (added 2026-12-22)

Gate for every step: the served blend's test numbers must not drop, and `pytest tests` must pass.

31. [x] Installable package + command line. `pip install -e .`, then `smell predict "CCOC(=O)C"`, `smell predict molecules.csv -o out.csv`, `smell similar "..."`. Wraps the existing predictors; no server needed. Exit codes and a stable CSV schema so it can be scripted.
32. [x] ONNX export of the served blend (`src/export_onnx.py`). Gate: max |ONNX - PyTorch| < 1e-3 on the random_s0 test set; record size and load time against the current checkpoints.
   - [Verification](results/phase8/onnx.json) passed on all 67,896 outputs. Maximum absolute error 1.79e-7. Both fresh runs scored 0.886095 ROC and 0.394245 AP. The historical 0.394659 AP differs slightly from both reruns. Cause unverified.
   - CPU load 0.566 s PyTorch vs 1.273 s ONNX. Checkpoints 180.0 MB vs graph 273.8 MB. Warm single 298 vs 61 ms, batch of 16 1,684 vs 826 ms. [Portable CPU inference](docs/onnx.md).
33. [x] Demo page: name or drawn structure as input (PubChem name lookup, server-side, cached), 2-3 molecules side by side, and a downloadable PNG/PDF report of a prediction.
34. [x] Mixtures. Pyrfume mixture datasets; a simple baseline (weighted average of component profiles) against a model that sees the mixture. Honest reporting if the baseline wins.
   - [Offline benchmark](results/phase8/mixtures/README.md) on 151,022 Sisson pairs, 198 Ma panel pairs and 235 Snitz comparisons. Averaging beats full pair ridge on AP for 67 of 78 labels. Pair ridge improves top-1 accuracy, but most of the gain comes from fitting the average alone. No model promoted.
35. [x] Directed edits ("more fruity, less green"): enumerate small, chemically sane edits of a query molecule, score each with the served blend, rank by the requested profile change. Builds on src/smell_search.py and the attribution code.
   - [Results](results/phase8/edits.md). Served-blend scoring via POST /edits and demo controls. Top-ranked edit had the requested recorded label in 98/148 eligible held-out catalog cases, against 46.8% for uniform selection. No retraining.
36. [x] Ingredient context: mark whether a molecule appears on public flavour/fragrance reference lists. Public lists only; licence-restricted sources stay out of the repo as before.
   - [Coverage and attribution](results/phase8/ingredients.md). The demo, GET /ingredients and POST /predict use an offline ChEBI snapshot. Full Standard InChIKeys matched 154 of 4,919 catalogue entries.
37. [x] Per-molecule uncertainty note in plain language: nearest training molecules, whether the four models disagree, and what that means for trust. Extends the existing novelty bins.
   - [Agreement audit](results/phase8/uncertainty.md). The demo and POST /predict show training membership, three nearby training structures and each ensemble’s first choice. Unanimous predictions matched a recorded label in 211/267 cases. The served scores match step 32.
38. [x] Feedback: a `/feedback` endpoint and a demo control to flag a wrong prediction. Stored for review, never trusted automatically; a documented path from flags to a retrain.
   - [Review and retraining guide](results/phase8/feedback.md). POST /feedback writes to a private SQLite queue. Operators can inspect and resolve reports locally. The training data and model remain unchanged.

**Stretch:** GraphNOSE comparison, OpenPOM reproduction (needs a GPU and the CUDA build of DGL, which isn't possible here).

### Supporting scientific validation (in progress)

- [x] Freeze whole-scaffold cross-validation folds and test identity separation.
- [x] Run fingerprint baselines, select blend weights within each fold and evaluate source-aware missing-label masking.
- [x] Audit the deployed model per descriptor and bootstrap Dravnieks correlations by molecule.
- [x] Freeze a small Keller descriptor reserve. Only eight molecules survive both exclusions.
- [ ] Train fresh neural ensembles on the five folds. Fit calibration and blend weights separately per fold.
- [ ] Expand the independent descriptor cohort before final evaluation.

[Protocol, files and results](results/phase8/README.md)

## 5. Decisions needed from you
- ~~Scaffold-split handling (issue C)~~: kept as-is. ~~README numbers~~: replaced with the fixed-split results.
- ~~Hosting~~: Cloudflare quick tunnel (trycloudflare), decided 2026-12-04.
- Whether this should become a git repo with a GitHub remote. Recommended: the container is temporary and has restarted several times.
