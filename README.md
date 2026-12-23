# Smell predictor

Predict what a molecule smells like from its structure: SMILES in, probabilities for 138 odour descriptors out.

![Demo: predicting odour descriptors, nearest-smelling molecules and the odour map](docs/demo.gif)

## Command line

Install from this directory in a virtual environment. The commands use local checkpoints and require no server.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
smell predict "CCOC(=O)C" -k 5
smell similar "CCCS" -k 3
smell predict molecules.csv -o out.csv
smell predict molecules.csv --probabilities -o full.csv
```

Single-molecule output is JSON. Similarity uses the learned embedding. Batch input accepts a UTF-8 .csv file with a smiles column or - for stdin, up to 5,000 rows and 2 MB. By default output goes to stdout. The -o option creates a new file and refuses overwrites.

CSV columns in order are `input,smiles,error,in_dataset,known_labels,likely_labels,top_5,top_families,max_train_similarity,novelty`. The --probabilities flag appends all 138 descriptor columns. Invalid molecules retain their rows with an error message. Exit status 0 indicates successful processing including row-level errors, 1 indicates a file or runtime failure, and 2 indicates invalid arguments, an invalid single SMILES or a rejected batch.

## Standalone ONNX inference

The [ONNX guide](docs/onnx.md) covers CPU inference, export and the full 492-molecule parity check. The optional standalone runner returns calibrated odour probabilities. The web API and the `smell` command continue to use the original models.

## Directed molecular edits

After a prediction, open **Explore molecular edits**. Choose a descriptor under **More**, **Less** or both and press **Find edits**. For example, select ethyl butyrate and request more fruity and less green. Select **View prediction** on a result to inspect the whole profile. Add the original to comparison first if you want to see them side by side.

```bash
curl -X POST http://localhost:8000/edits -H "Content-Type: application/json" -d '{"smiles":"CCCC(=O)OCC","more":["fruity"],"less":["green"],"k":5}'
```

The API accepts up to three descriptor names per direction and 1–10 results. It requires the four-ensemble blend. Each target must improve by at least 0.1 percentage point. Values in the API are fractions, so a delta of -0.05 means a decrease of five percentage points. The edit site is a zero-based atom index in the returned SMILES. Use it with `/depict?smiles=...&site=...` to see the change.

[Method, limits and catalog evaluation](results/phase8/edits.md)

## Run the demo

Choose **SMILES**, **Name** or **Draw**. Name queries go to PubChem through the server. Successful lookups are cached in memory (512 entries per process). Check the returned structure and CID for ambiguous names. The other input modes work offline.

The sketcher supports neutral C, N, O, S, P, F, Cl, Br and I with implicit hydrogens and single, double or triple bonds. Tap to extend a chain, select an atom to branch, or drag between existing atoms to close a ring. Benzene starts a new ring template. Undo restores the previous sketch. Use SMILES for charged atoms. The predictor ignores stereochemistry.

Choose **Add to comparison** on each result to compare up to three distinct canonical structures. The table shows the union of their top five descriptors, using all 138 probabilities to fill the rows. Comparisons last until removed or the page reloads. **Download PDF** and **Download PNG** export the displayed molecule, including its structure, ten leading descriptors, family scores and available confidence and perception estimates.

```bash
docker build -t smell-api . && docker run -p 8000:8000 smell-api
# open http://localhost:8000 (demo page) or http://localhost:8000/docs (API)
```
Without Docker: `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-api.txt`, then `uvicorn api.app:app`.
The image is CPU-only (about 520 MB compressed). The model files ship in the repo (`api/models/` contains about 180 MB of weights and metadata), so nothing is trained at build time.

| Endpoint | What it returns |
|---|---|
| `POST /edits` | Single-edit neighbours ranked by predicted descriptor changes |
| `GET /resolve?name=vanillin` | PubChem title, CID and SMILES |
| `POST /sketch` | atoms and indexed bonds, e.g. `{"atoms":["C","O"],"bonds":[[0,1,1]]}`, to validated canonical SMILES |
| `GET /report/pdf?smiles=CCO` or `/report/png?smiles=CCO` | downloadable single-molecule profile |
| `GET /` | demo page: SMILES box, example molecules, label bars, neighbours, 2D odour map |
| `POST /predict` `{"smiles", "top_k"}` | top-k descriptor probabilities; `likely_labels` (above a cut-off chosen on validation); all 20 odour families (`data/label_taxonomy.csv`) ranked; `confidence` (similarity to the training set and how often confident predictions were right at that similarity in testing); `perception` (estimated intensity and pleasantness on the Keller 2016 panel's 0–100 scale; rough, cross-validated r ≈ 0.6); for molecules in the training data, their known labels |
| `GET /neighbours?smiles=&k=` | nearest known molecules in the model's learned embedding, with their labels and map position |
| `POST /predict_csv?probabilities=` | batch: CSV body (`smiles` column, up to 5,000 rows) in, CSV out with likely labels, top 5, families, novelty and optionally all 138 probabilities. `curl -X POST --data-binary @mols.csv -H "Content-Type: text/csv" localhost:8000/predict_csv` |
| `GET /search?include=&exclude=&k=` | known molecules that smell of every `include` label and none of the `exclude` ones: recorded matches first, then the model's suggestions |
| `GET /substitutes?smiles=&k=&max_similarity=` | known molecules predicted to smell alike but built differently (Tanimoto below the cap) |
| `GET /map` | 2D UMAP coordinates of all 4,919 molecules and which carry each label |
| `GET /explain?smiles=&label=&dark=` | which atoms raise or lower one descriptor (delete each atom, re-predict), with an SVG map; Chemprop only |
| `GET /depict?smiles=&dark=` | SVG drawing of the molecule |
| `GET /health` | status, version, model name, test metrics |

The served model is a **blend of four 5-model ensembles with weights chosen on validation data**: tuned Chemprop with clipped descriptors (0.1), Chemprop with 3D shape descriptors (0.3), CheMeleon, a fine-tuned pretrained foundation model (0.5), and OpenPOM's architecture rebuilt in PyTorch (0.1). All four are trained on 80% of the data (random split, seed 0: test ROC-AUC 0.886, PR-AUC 0.395, against 0.884 / 0.392 for the previous 50/50 Chemprop + OpenPOM average and 0.872 / 0.359 for Chemprop alone). The blend goes through one increasing Platt map fitted on validation data, which leaves every score unchanged and brings the mean probability to the true label rate (calibration error 0.011 → 0.002; `results/confidence_blend.md`). `api/build_blend.py` packages it and checks the API against offline predictions (max difference 2.5e-4, from storing CheMeleon in float16). `MODEL_KIND=combined` serves the 50/50 average and `MODEL_KIND=chemprop` Chemprop alone (their confidence numbers in `api/confidence.json` are then the blend's, so slightly off). Its probabilities are well calibrated for molecules like the training data; for molecules unlike it (max Tanimoto < 0.5), predictions of 50% or more were right 53% of the time rather than the 68% claimed, and the API says so. `api/build_chemprop_assets.py` and `api/build_openpom_models.py` package the two halves; the first checks that the API's predictions match `chemprop predict` (max difference 1.5e-7). Input goes through the same cleaning as training (largest fragment, stereo removed). Set `MODEL_KIND=logreg` to serve the logistic-regression baseline instead (`python api/train_and_save.py` first); the endpoints are identical.

## Host it (Cloudflare Tunnel)
The app runs on your own machine (Linux, macOS or Windows with Docker; x86-64 or ARM64; ~1 GB free RAM). Cloudflare Tunnel gives it a public HTTPS address without opening any ports.

**Free address, no account or domain needed** (`*.trycloudflare.com`). From the repo root:
```bash
docker compose -f deploy/docker-compose.quick.yml up -d --build
docker compose -f deploy/docker-compose.quick.yml logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```
The first build takes a few minutes. The tunnel only starts once the API is healthy (about 30 s after start), so if `grep` prints nothing, wait and run it again. The address changes every time the tunnel container restarts, and quick tunnels have no uptime guarantee, so use them for demos.

**Permanent address on your own domain** (the domain must use Cloudflare DNS):
1. Cloudflare dashboard → Zero Trust → Networks → Tunnels → *Create a tunnel* → type *Cloudflared*, name it e.g. `odour-space`.
2. Copy the token from the install command it shows (the long string after `--token`) into `deploy/.env` as `TUNNEL_TOKEN=...` (start from `deploy/.env.example`).
3. In the tunnel's *Public Hostname* tab add e.g. `smell.yourdomain.com` → service `HTTP` → `api:8000`.
4. From the repo root: `docker compose -f deploy/docker-compose.yml up -d --build`.

Both containers restart on reboot (`restart: unless-stopped`). The API isn't published on any host port; only the tunnel reaches it. The first build downloads about 520 MB.

## Phase 8 evaluation

The [five-fold scaffold benchmark and calibration audit](results/phase8/README.md) cover 2,728 distinct ring-containing test molecules. The radius-2 Morgan baseline scores 0.773 macro ROC-AUC and 0.190 macro average precision. Neural retraining on these folds is pending.

### Mixture experiments

[Step 34 results and reproduction](results/phase8/mixtures/README.md) compare equal-weight profiles with learned mixture models. Across 151,022 binary pairs, averaging wins on macro average precision (0.184 vs 0.142), while pair ridge more often places a recorded descriptor first (58.7% vs 48.4%). Separate human-panel tests cover intensity, pleasantness and similarity. The live predictor still accepts individual molecules only.

## Historical results through Phase 7

The three historical scaffold tests share 480 of 492 molecules pairwise. For the four-model blend, prefer the [per-run validation choices](results/blend.md) for comparison. They score 0.8903 / 0.3886 random and 0.8053 / 0.2120 scaffold. The deployed weights used pooled validation across runs, where some molecules are test examples in other runs. The tables below describe the original experiments.

Macro ROC-AUC / PR-AUC, mean ± sd of 3 seeds, 492 test molecules after salt stripping and deduplication:

| Model | Random split | Scaffold split |
|---|---|---|
| Logistic regression, Morgan counts | 0.853 ± 0.002 / 0.310 | 0.741 ± 0.002 / 0.145 |
| Logistic regression, Morgan counts + RDKit descriptors | 0.871 ± 0.006 / 0.360 | 0.772 ± 0.002 / 0.177 |
| Chemprop D-MPNN + RDKit descriptors (depth 5, hidden 600, dropout 0.2, 5-model ensemble) | 0.876 ± 0.007 / 0.357 | 0.790 ± 0.002 / 0.184 |
| **Same, descriptor inputs clipped to ±5 SD at prediction time** (served) | 0.879 ± 0.006 / 0.361 | **0.798 ± 0.004** / 0.188 |
| CheMeleon (pretrained foundation model, fine-tuned, 5-model ensemble) | 0.884 ± 0.004 / 0.372 | 0.777 ± 0.007 / **0.206** |
| CheMeleon, tuned on validation (FFN 2048, batch 32, 60 epochs) | 0.887 ± 0.010 / 0.386 | 0.787 ± 0.004 / 0.211 |
| OpenPOM's model (rebuilt in PyTorch, verified against the original; 5-model ensemble) | 0.886 ± 0.006 / 0.372 | 0.786 ± 0.005 / 0.191 |
| 50/50 average of OpenPOM and served Chemprop (served until 0.10) | 0.889 ± 0.006 / 0.384 | 0.798 ± 0.004 / 0.205 |
| **Blend chosen on validation: Chemprop 0.1, Chemprop + 3D shape 0.3, CheMeleon 0.5, OpenPOM 0.1** (served) | **0.891 ± 0.006 / 0.387** | **0.807 ± 0.004 / 0.215** |

Chemprop beats the descriptor baseline on ROC-AUC on every seed of both splits (+0.005 random, +0.019 scaffold; +0.008 and +0.026 with clipping). PR-AUC ties on the random split. Clipping needs no retraining; it stops unusual molecules (e.g. perfluorinated ones, with descriptors over 100 SD from the training mean) from getting confident nonsense. Without the descriptors, Chemprop (0.848 / 0.761) and a hand-written GINE MPNN (0.875 / 0.765) don't beat the baseline on scaffold.

Stereo is a blind spot: the training data has no stereo, so enantiomers such as (R)-carvone (spearmint) and (S)-carvone (caraway) get identical predictions. Training Chemprop on stereo-specific Leffingwell SMILES didn't help either (0.829 vs 0.830 ROC; right on 26 of 50 stereoisomer pairs). Details: `PLAN.md`, phase 4.

Atom maps: on molecules the model never trained on, the atom whose deletion most lowers a descriptor sits on the textbook group (sulfur, ester, aldehyde, amine...) 87% of the time, against 27% by chance (`results/attribution.md`).

Smell search on molecules the model never trained on: precision@10 0.45 for one descriptor (base rate 0.04). Substitutes ranked by recorded labels against the query's predicted profile share 0.29 label Jaccard with it at Tanimoto < 0.4, against 0.15 for the most similar structure, and cross musk classes (`results/smell_search.md`).

A pretrained foundation model (CheMeleon) is the best on the random split and has the best PR-AUC on both, but ranks new ring systems worse (scaffold ROC 0.777, below the baseline on one seed), so it failed the original standalone selection criterion. It now contributes 50% of the served blend. OpenPOM's architecture (rebuilt without DGL; its weights reproduce the original's outputs to 1e-7) does the same on random but passes the gate; averaged with Chemprop it matches Chemprop on scaffold ROC and beats everything else (`results/combine_models.md`).

Against an independent trained panel (Dravnieks 1985, 87 matched descriptors), predictions from a model that never saw those molecules correlate with the panel's ratings (Spearman 0.31 on average; floral 0.68, sweet 0.62) better than our own recorded labels do (0.23) (`results/dravnieks_eval.md`).

Hyperparameter tuning on validation only (`results/tuning/`): OpenPOM's recipe was already the best of 17; CheMeleon gained from a wider head and longer training (above), which lifts the blend by about 0.001–0.003 ROC and 0.007 random PR. The served blend still uses the untuned CheMeleon.

Full table: `results/results_table.md`. The scaffold split puts the 45% of molecules with no ring (one shared empty scaffold) in training, so its test set is ring-containing molecules only.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
curl -L -o data/curated_GS_LF_merged_4983.csv \
  https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv
python src/eda.py                                  # phase 1: dataset report
python src/splits.py                               # clean salts, dedupe, write 18 split files
python src/explore.py                              # 20 molecules drawn + label co-occurrence
python src/baseline.py --split random --seed 0     # phase 2: fingerprint baselines
python src/baseline.py --split scaffold --seed 0
python src/results_table.py                        # results/*.json -> results/results_table.md
python src/ablate.py                               # feature/model ablations, validation set only
python src/per_label.py                            # per-label test AUC, best/worst labels
pip install chemprop && bash src/gnn.sh random 0   # phase 3: Chemprop GNN (defaults)
FEATURIZER=rdkit_2d bash src/chemprop_members.sh scaffold 0 --depth 5 --message-hidden-dim 600 --dropout 0.2  # tuned, resumable
python src/sweep_chemprop.py                       # validation-only hyperparameter grid
python src/mpnn.py --split scaffold --seed 0       # own PyG MPNN
python src/per_label_compare.py                    # phase 4a: per-label Chemprop vs logreg_desc (needs saved preds)
python src/chirality.py                            # phase 4b: 14 enantiomer pairs, CIP checks per locant
python src/stereo_pairs.py && python src/stereo_experiment.py   # phase 4b: stereo vs flat Chemprop on Pyrfume Leffingwell (download to data/external/leffingwell)
chemprop fingerprint --test-path data/clean.csv --smiles-columns smiles --model-paths runs/chemprop_tuned_random_s0/m0/model_0/best.pt \
  --ffn-block-index 1 --molecule-featurizers rdkit_2d -o results/embeddings_ffn1.npz
python src/embed.py                                # phase 4c: UMAP maps, neighbour test, musk check
python src/label_cleanup.py                        # phase 6: synonyms, consistency fixes, odour families
python src/confidence.py && python api/build_confidence.py   # phase 6: calibration, novelty warning, yes/no threshold
python src/attribution.py                          # phase 6: do atom attributions point at the known functional groups?
python api/build_search_assets.py && python src/smell_search.py   # phase 6: smell search and substitutes
python src/shape3d.py && python src/shape_eval.py   # phase 7: 3D shape descriptors
python src/keller_targets.py && python src/keller_eval.py && python api/build_perception.py   # phase 7: intensity/pleasantness (Pyrfume keller_2016 in data/external)
python src/dravnieks_eval.py                       # phase 7: independent panel check (Pyrfume dravnieks_1985 in data/external)
python src/pom_torch.py random 0 --save-models --name openpom_served && python api/build_openpom_models.py && python api/build_search_assets.py   # served OpenPOM half + calibration
python api/build_chemprop_assets.py                # phase 5: package the tuned ensemble for the API
uvicorn api.app:app --reload                       # http://127.0.0.1:8000 (demo) and /docs
pytest -q
```

## Layout
- `src/eda.py` dataset report · `src/splits.py` cleaning + splits · `src/baseline.py` fingerprint models
- `src/gnn.sh` Chemprop train/predict · `src/chemprop_members.sh` resumable per-model ensemble · `src/sweep_chemprop.py` tuning · `src/mpnn.py` own MPNN · `src/score_preds.py` same metrics for any predictions file
- `src/per_label_compare.py` per-label deltas · `src/chirality.py` + `data/enantiomer_pairs.csv` enantiomer pairs · `src/stereo_pairs.py`, `src/stereo_experiment.py` stereo test
- `src/embed.py` UMAP map and nearest neighbours
- `api/app.py` FastAPI service · `api/chemprop_predictor.py` Chemprop inference · `api/explain.py` atom maps · `api/search.py` smell search and substitutes · `api/static/index.html` demo page · `tests/` API tests (run for both model backends in CI)

## Data
Curated GoodScents + Leffingwell merge from OpenPOM (4,983 molecules, 138 labels).
Stereochemistry is stripped in this file, so enantiomers are indistinguishable by construction.
